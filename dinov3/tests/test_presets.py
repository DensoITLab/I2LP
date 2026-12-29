"""Offline validation of the Table 4 routes and merged configuration."""
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import launch


def check_commands(commands):
    import main
    from src.utils import module_utils
    from src.utils.load_model_state import make_file_name

    assert set(main.QUANTIZER_REGISTRY._obj_map) == {"LSQ_quantizer"}
    assert set(main.INITIALISER_REGISTRY._obj_map) == {"uniMSE_initializer"}
    caches = set()
    for model, mode, cmd in commands:
        assert Path(cmd[5]) == ROOT / "main.py"
        args = main.engine.default_args().parse_args(cmd[6:])
        cfg = main.configs.get_config().clone()
        main.configs.parse_yaml(cfg, args.config_files)
        cfg.merge_from_list(args.opts)
        main.validate_preset(cfg)
        cfg.freeze()
        name = "vit_" + model.replace("-", "_") + "_patch16_dinov3.lvd1689m"
        assert cfg.model.name == name + "_linear_probe" and cfg.ddp
        assert cfg.dataset.name == "imagenet" and cfg.eval.protocol == "classification"
        assert cfg.seed == 1 and not cfg.reconstruction
        assert cfg.fp32_head.enabled == (mode == "probe")
        assert cfg.bit_selection == (mode == "i2lp")
        if mode == "probe":
            assert cfg.model.pre_trained and cfg.fp32_head.freeze_backbone
            assert cfg.fp32_head.save_prefix == "linear_probe" and cfg.dataset.calib_size == 0
            assert cfg.optim.nepochs == 10
            continue
        batches = {"small": (256, 256, 128), "base": (128, 64, 512),
                   "large": (32, 32, 128), "huge-plus": (256, 256, 256)}
        u6, i2lp, test = batches[model]
        assert cfg.dataset.batch_size == (u6 if mode == "u6" else i2lp)
        assert cfg.dataset.eval_batch_size == test
        assert cfg.model.init_num == 32 and cfg.dataset.calib_size == 1024
        assert not cfg.model.pre_trained and cfg.model.init_from.endswith("best model.pth")
        bs, q = cfg.bitselection, cfg.quant
        assert bs.model_name == name and bs.resource_method == "BOPs" and bs.resource_bit == 6
        assert bs.bit_list == [2, 4, 6, 8] and bs.init_bit == 8
        assert bs.update_scale and bs.fix_last_layer_in_bit_selection and not bs.fix_first_layer_in_bit_selection
        # With diagnostics enabled, Huge+ skips candidate tests.
        assert cfg.eval.run_soft_pass == (model in ("small", "large"))
        assert bs.skip_test_eval_after_bit_selection == (model == "huge-plus")
        assert bs.stepsize_init_num_batches_mode == ("half" if model == "huge-plus" else "same")
        if mode == "i2lp":
            assert not bs.eval_during_search
            assert bs.max_epochs_for_bit_selection == 10
            candidate_cap, allocation_cap = {
                "small": (1024, 32), "base": (32, 32), "large": (1024, 32), "huge-plus": (16, 16),
            }[model]
            trainer = main.Trainer(cfg, 0, 0)
            trainer.net = object()
            with patch.object(module_utils, "stepsize_init") as init:
                trainer._init_search_scales([], per_candidate=True)
                trainer._init_search_scales([])
            assert [call.kwargs["num_batches"] for call in init.call_args_list] == [candidate_cap, allocation_cap]
            assert all(call.kwargs["batch_size_override"] is None for call in init.call_args_list)
        assert cfg.dataset.augmentation.train_crop_size == 224
        assert (cfg.dataset.augmentation.val_crop_size, cfg.dataset.augmentation.val_resize_size) == (0, 256)
        assert q.w_num_bits == q.x_num_bits == 6
        assert q.w_initializer_search_mode == q.x_initializer_search_mode == "rough"
        objective = "joint_output_mse" if model == "small" else "input_mse"
        assert q.w_initializer_candidate_selection == q.x_initializer_candidate_selection == objective
        assert q.specific_w_quantizer is None and q.specific_x_quantizer is None
        for bit in bs.bit_list:
            cache = Path(make_file_name(bit, cfg))
            assert cache not in caches and cache.is_relative_to(cfg.path.save_path)
            caches.add(cache)


class TestDinoPresets(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="Table 4 ")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.data = self.root / "ImageNet"
        self.weights = self.root / "best model.pth"

    def cli(self, *args, success=True):
        run = subprocess.run(["bash", str(ROOT / "scripts/run_i2lp.bash"), *args],
                             cwd=self.root, capture_output=True, text=True)
        self.assertEqual(run.returncode, 0 if success else 2, run.stderr)
        return run.stdout if success else run.stderr

    def test_every_preset(self):
        models = ("small", "base", "large", "huge-plus")
        modes = ("probe", "u6", "i2lp")
        expected = {f"dinov3-{model}-{mode}" for model in models for mode in modes}
        self.assertEqual(set(self.cli("--list").splitlines()), expected)
        commands = []
        for model in models:
            for mode in modes:
                preset = f"dinov3-{model}-{mode}"
                out = self.root / preset
                extra = [] if mode == "probe" else ["--checkpoint", self.weights]
                cmd = shlex.split(self.cli(preset, "--data-root", self.data, "--output-dir", out,
                                           "--dry-run", *extra))
                self.assertEqual(cmd[1:5], ["-m", "torch.distributed.run", "--standalone", "--nproc_per_node=1"])
                self.assertEqual(cmd[cmd.index("dataset.root")+1], str(self.data))
                self.assertEqual(cmd[cmd.index("path.save_path")+1], str(out))
                self.assertFalse(out.exists())
                commands.append((model, mode, cmd))
        check_commands(commands)

    def test_eval_during_search(self):
        cmd = shlex.split(self.cli("dinov3-base-i2lp", "--checkpoint", self.weights,
                                   "--eval-during-search", "--dry-run"))
        self.assertEqual(cmd[cmd.index("bitselection.eval_during_search") + 1], "True")
        for mode in ("probe", "u6"):
            self.assertIn("I2LP only", self.cli(f"dinov3-base-{mode}", "--eval-during-search", success=False))

    def test_invalid_inputs(self):
        self.assertIn("--checkpoint", self.cli("dinov3-base-u6", success=False))
        self.assertIn("Omit", self.cli("dinov3-small-probe", "--checkpoint", self.weights, success=False))
        opts = ["dinov3-large-i2lp", "--data-root", self.data, "--checkpoint", self.weights]
        self.assertIn("Missing ImageNet", self.cli(*opts, success=False))
        for split in ("train", "val"):
            (self.data / split).mkdir(parents=True)
        self.assertIn("Missing checkpoint", self.cli(*opts, success=False))
        self.weights.touch()
        self.assertIn("outside ImageNet", self.cli(*opts, "--output-dir", self.data / "out", success=False))
        self.assertIn("already exists", self.cli(*opts, "--output-dir", self.root, success=False))

    def test_launch_failure_is_propagated(self):
        for split in ("train", "val"):
            (self.data / split).mkdir(parents=True)
        self.weights.touch()
        args = ["launch", "dinov3-base-i2lp", "--data-root", str(self.data),
                "--output-dir", str(self.root / "out"), "--checkpoint", str(self.weights)]
        with patch.object(sys, "argv", args), patch.object(launch.subprocess, "run") as run:
            run.return_value.returncode = 7
            self.assertEqual(launch.main(), 7)
            self.assertEqual(run.call_args.kwargs["cwd"], ROOT)


if __name__ == "__main__":
    unittest.main()
