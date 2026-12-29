"""Exercise all four Table 4 models on CPU, offline, with a one-block backbone."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
SIZES = ("small", "base", "large", "huge-plus")


def exercise(size, output):
    import timm
    import torch
    sys.path.insert(0, str(ROOT))
    from scripts import launch
    import main
    from src.quantizer.uniform import LSQ_quantizer
    from src.utils import solver

    torch.set_num_threads(1)
    torch.manual_seed(1)
    new_model = timm.create_model
    checkpoint = output / "linear_probe_best.pth"

    def tiny_model(*args, **kwargs):
        kwargs.update(pretrained=False, depth=1, embed_dim=64, num_heads=4, img_size=64)
        return new_model(*args, **kwargs)

    class Replica(torch.nn.Module):
        # Match the module names used by the single-process distributed launcher.
        def __init__(self, net):
            super().__init__()
            self.module = net

        def forward(self, images):
            return self.module(images)

    images = torch.randn(2, 3, 64, 64)
    data = [(images, torch.tensor([40, 22]))]
    reference = None
    for mode, diagnostics in (("probe", False), ("u6", False), ("i2lp", False), ("i2lp", True)):
        args = launch.command(f"dinov3-{size}-{mode}", output, output, checkpoint)
        if diagnostics:
            args.extend(["bitselection.eval_during_search", "True"])
        opts = main.engine.default_args().parse_args(args[6:])
        cfg = main.configs.get_config().clone()
        main.configs.parse_yaml(cfg, opts.config_files)
        cfg.merge_from_list(opts.opts)
        main.validate_preset(cfg)
        cfg.device = "cpu"
        cfg.ddp = False
        cfg.verbose = False
        cfg.optim.nepochs = 1
        cfg.bitselection.max_epochs_for_bit_selection = 2
        cfg.bitselection.sweep_list_first_epoch = []
        cfg.bitselection.sweep_list = [2]
        cfg.freeze()
        trainer = main.Trainer(cfg, 0, 0)
        trainer.dataloader = {"train": data, "train_noaug": data, "val": None, "test": data}

        with patch.object(timm, "create_model", tiny_model), patch.object(torch.cuda, "synchronize"):
            if mode == "probe":
                trainer.run_train_fp32_head_only()
                state = torch.load(checkpoint, map_location="cpu", weights_only=True)["state_dict"]
                assert state["head.weight"].shape == (1000, 128)
                continue

            setup_model = trainer.setup_model

            def setup_replica():
                setup_model()
                trainer.net = Replica(trainer.net)

            with patch.object(trainer, "setup_model", setup_replica):
                if mode == "i2lp":
                    trainer.setup_scale_bias_dict()
                trainer.initialize()
            head = trainer.net.module.head
            assert head.w_quantizer is None and head.x_quantizer is None
            assert torch.equal(head.weight, state["head.weight"])
            if mode == "i2lp":
                trainer.switching_bitselection_mode(True)
                # Solve the first epoch, then propose the same allocation. The
                # final report must keep the accepted cost and epoch.
                solve = solver.mip_update_blocks
                accepted = []

                def repeat_assignment(problem, limit, current, update_size):
                    if not accepted:
                        accepted.append(solve(problem, limit, current, update_size))
                        return accepted[0]
                    assert current == accepted[0][2]
                    return 0.0, accepted[0][1], list(current)

                with patch.object(solver, "mip_update_blocks", side_effect=repeat_assignment) as calls, \
                        unittest.TestCase().assertLogs("I2LP.trainer") as logs:
                    search_s = trainer.run_bit_selection(first_time=True)
                assert calls.call_count == 2
                # Compare the retained model before cached scales are reapplied.
                passes = [msg.split(" @ ")[1].split()[0] for msg in logs.output
                          if "test after bit selection @ " in msg]
                labels = ["soft", "hard"] if size in ("small", "large") else ["hard"]
                checks = 1 if size == "huge-plus" else (4 if diagnostics else 2)
                assert passes == labels * checks, passes
                timing = [msg for msg in logs.output if "Bit selection timing:" in msg]
                assert len(timing) == 1
                assert f"search_s={search_s:.6f} " in timing[0]
                # One call covers both soft and hard modes. Post-search tests are outside the timer.
                expected_calls = (1 if size == "huge-plus" else 3) if diagnostics else 0
                assert timing[0].endswith(f"val_test_calls={expected_calls}"), timing
                before, after = "\n".join(logs.output).split(timing[0])
                assert before.count("test after bit selection @ hard mode") == expected_calls
                retained = after.split("Reset init_state")[0]
                assert retained.count("test after bit selection @ hard mode") == int(not diagnostics)
                assert retained.count("Selected allocation: test_top1=") == 1
                result = (accepted[0][2], retained.split("test_top1=")[1].split()[0])
                if diagnostics:
                    assert result == reference, (result, reference)
                else:
                    reference = result
                assert any("epoch=1, best_update_size=0" in msg for msg in logs.output)
                assert any("best_epoch=0," in msg for msg in logs.output)
                assert any(msg.endswith(f"selected_resource={accepted[0][1]}") for msg in logs.output)
                # Start from the feasible assignment and keep it on the first solve.
                with patch.object(solver, "mip_update_blocks", side_effect=repeat_assignment), \
                        unittest.TestCase().assertLogs("I2LP.trainer") as logs:
                    trainer.run_bit_selection(first_time=True)
                assert any("epoch=0, best_update_size=0" in msg for msg in logs.output)
                assert sum("Selected allocation: test_top1=" in msg for msg in logs.output) == 1
                assert any(msg.endswith(f"best_epoch=-1, best_val_loss={trainer.original_total_loss}")
                           for msg in logs.output)
                assert any(msg.endswith(f"selected_resource={accepted[0][1]}") for msg in logs.output)
                # Attention stores the active bit widths in its child quantizers.
                blocks = trainer.target_blocks_in_bit_selection
                assignment = accepted[0][2]
                assert len(blocks) == len(assignment)
                for (name, block), bit in zip(blocks.items(), assignment):
                    widths = {m.num_bits for m in block.modules() if isinstance(m, LSQ_quantizer)}
                    assert bit in cfg.bitselection.bit_list and widths == {bit}, (name, widths, bit)
            else:
                assert trainer.net.module.backbone.patch_embed.proj.w_num_bits == 6
            logits = trainer.net.eval()(images)
            assert logits.shape == (2, 1000) and torch.isfinite(logits).all()


class TestPipeline(unittest.TestCase):
    def test_linear_probe_and_quantization(self):
        for size in SIZES:
            with self.subTest(size=size), tempfile.TemporaryDirectory() as tmp:
                result = subprocess.run(
                    [sys.executable, "-B", __file__, size, tmp], cwd=tmp, capture_output=True, text=True,
                    env=dict(os.environ, CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1"),
                )
                self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] in SIZES:
        exercise(sys.argv[1], Path(sys.argv[2]))
    else:
        unittest.main()
