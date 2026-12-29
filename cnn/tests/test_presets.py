"""Exercise the Table 1 launchers without a GPU, weights or ImageNet."""
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch

CNN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CNN))
from main import warn_if_timm_resnet
from scripts import launch
from src import Q, configs, create_model, get_initializer, get_quantizer
from src.trainer import Trainer
from src.utils import engine, load_model_state, module_utils, ptq_utils, train_utils

# Preset values are (reference precision or activation bits, memory limit in bits).
EXPECTED = {
    "i2lp": {
        "resnet18-bops6": (6, None),
        "resnet18-bops4": (4, None),
        "mobilenetv2-bops4": (4, None),
    },
    "reci2lp": {
        "resnet18-bops4": (4, None),
        "resnet18-mp4": (4, 46137344),
        "resnet18-mp8": (8, 33554432),
        "mobilenetv2-bops4": (4, None),
        "mobilenetv2-bops4-fl8": (4, None),
        "mobilenetv2-mp8-1.5": (8, 12582912),
        "mobilenetv2-mp8-1.3": (8, 10905192),
    },
}


class TestPresets(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="cnn presets ")
        self.addCleanup(temp.cleanup)
        self.work = Path(temp.name).resolve()
        self.data = self.work / "ImageNet data"
        self.checkpoint = self.work / "model weights.pth.tar"

    def launch(self, method, *args, error=None):
        script = CNN / "scripts" / f"run_{method}.bash"
        env = dict(os.environ, IMAGENET_ROOT=str(self.data),
                   RESNET18_CHECKPOINT=str(self.checkpoint), CUDA_VISIBLE_DEVICES="")
        result = subprocess.run(["bash", str(script), *args], cwd=self.work, env=env,
                                text=True, capture_output=True)
        if error:
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertIn(error, result.stderr)
        else:
            self.assertEqual(result.returncode, 0, result.stderr)
        return result.stdout

    def config(self, method, preset, *args):
        command = shlex.split(self.launch(method, preset, "--dry-run", *args))
        return self.parse_command(command)

    def parse_command(self, command):
        self.assertEqual(command[1:6], ["-m", "torch.distributed.run", "--standalone",
                                        "--nproc_per_node=1", str(CNN / "main.py")])
        parsed = engine.default_args().parse_args(command[6:])
        cfg = configs.get_config().clone()
        configs.parse_yaml(cfg, parsed.config_files)
        cfg.merge_from_list(parsed.opts)
        return cfg

    def test_table_1(self):
        for method, presets in EXPECTED.items():
            self.assertCountEqual(self.launch(method, "--list").splitlines(), presets.keys())
            for preset, (precision, memory) in presets.items():
                with self.subTest(method=method, preset=preset):
                    output = self.work / method / preset
                    cfg = self.config(method, preset, "--output-dir", output)
                    self.assertFalse(output.exists())
                    self.assertEqual(cfg.path.save_path, str(output))
                    search = cfg.bitselection
                    self.assertEqual(search.max_epochs_for_bit_selection, 10)
                    self.assertFalse(search.eval_during_search)
                    self.assertEqual(search.scale_bias_save_path, str(output / "scale_bias"))
                    self.assertEqual(cfg.dataset.root, str(self.data))
                    resnet = preset.startswith("resnet18")
                    self.assertEqual(cfg.model.init_from, str(self.checkpoint) if resnet else None)
                    self.assertEqual(cfg.model.name, "resnet18.tv_in1k" if resnet else "mobilenetv2_100.ra_in1k")
                    self.assertTrue(cfg.ddp and cfg.bit_selection)
                    self.assertEqual(cfg.model.pre_trained, not resnet)
                    if resnet:
                        self.assertEqual(cfg.model.init_format, "pth")
                    joint = method == "i2lp" and preset == "resnet18-bops4"
                    self.assertEqual((cfg.seed, cfg.dataset.calib_size, cfg.dataset.batch_size,
                                      cfg.model.init_num), (1, 1024, 32, 50 if joint else 32))
                    self.assertEqual(search.skip_eval_test_each_sweep, joint)
                    self.assertEqual(search.bit_list, list(range(2, 9)))
                    self.assertEqual(search.resource_constraint, memory)
                    self.assertEqual(search.resource_method.lower(), "memory" if memory else "bops")
                    self.assertEqual((search.var_w, search.var_x), (True, memory is None))
                    if memory:
                        self.assertEqual(cfg.quant.x_num_bits, precision)
                    else:
                        self.assertEqual(search.resource_bit, precision)
                        endpoint = 8 if preset.endswith("-fl8") else precision
                        self.assertEqual(search.first_layer_resource_bit, endpoint)
                        self.assertEqual(search.last_layer_resource_bit, endpoint)
                    mode = "rough" if method == "i2lp" and resnet else "fine"
                    selection = "joint_output_mse" if joint else "input_mse"
                    self.assertEqual(cfg.quant.w_initializer_candidate_selection, selection)
                    self.assertEqual(cfg.quant.x_initializer_candidate_selection, selection)
                    self.assertEqual(cfg.quant.w_initializer_search_mode, mode)
                    self.assertEqual(cfg.quant.x_initializer_search_mode, mode)
                    self.assertEqual(cfg.reconstruction, method == "reci2lp")
                    if cfg.reconstruction:
                        self.assertEqual(search.niter_in_recloss_opt, 1000)
                        self.assertEqual(cfg.reconst.niter, 20000)

    @torch.no_grad()
    def test_quantized_models(self):
        # Exercise the same module replacement and class resolution as the launchers.
        # Skip calibration so no pretrained weights, downloads or examples are needed.
        for method, presets in EXPECTED.items():
            for preset in presets:
                with self.subTest(method=method, preset=preset):
                    cfg = self.config(method, preset)
                    cfg.device = "cpu"
                    cfg.ddp = False
                    cfg.model.pre_trained = False
                    cfg.model.init_from = None
                    cfg.model.stepsize_initialization = False
                    cfg.freeze()
                    trainer = Trainer(cfg, 0, 0)
                    trainer.dataloader = {"train": (), "train_noaug": ()}
                    trainer.setup_model()
                    trainer.build_target_blocks_in_bit_selection()
                    layers = {name: m for name, m in trainer.net.named_modules() if isinstance(m, Q.QModule)}
                    self.assertEqual(list(trainer.target_blocks_in_bit_selection), list(layers))
                    self.assertEqual(len(layers), 21 if preset.startswith("resnet18") else 53)
                    self.assertEqual(sum(isinstance(m, Q.QLinear) for m in layers.values()), 1)
                    weight = "LSQ_quantizer" if method == "i2lp" else "Adaround_quantizer"
                    for layer in layers.values():
                        self.assertEqual(layer.w_initializer_candidate_selection, cfg.quant.w_initializer_candidate_selection)
                        self.assertEqual(layer.x_initializer_candidate_selection, cfg.quant.x_initializer_candidate_selection)
                        self.assertIs(type(layer.w_quantizer), get_quantizer(weight))
                        self.assertIs(type(layer.x_quantizer), get_quantizer("LSQ_quantizer"))
                        self.assertIs(layer.w_initializer, get_initializer("uniMSE_initializer"))
                        self.assertIs(layer.x_initializer, get_initializer("uniMSE_initializer"))
                    if cfg.reconstruction:
                        for cls in cfg.reconst.target_class:
                            target = ptq_utils.resolve_class(cls, model_name=cfg.model.name)
                            self.assertTrue(any(isinstance(m, target) for m in trainer.net.modules()), cls)

    def projection_search(self, method, bits, iterations, *args):
        cfg = self.config(method, "resnet18-bops4", "--output-dir", self.work / "search", *args)
        cfg.device, cfg.ddp, cfg.write_log = "cpu", False, False
        cfg.bitselection.max_epochs_for_bit_selection = iterations
        cfg.bitselection.bit_list = bits
        cfg.bitselection.bit_list_for_last_layer = bits
        trainer = Trainer(cfg, 0, 0)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(1)
            trainer.teacher_net = torch.nn.Linear(8, 6).eval()
            data = [(torch.randn(6, 8), torch.arange(6))]
        trainer.dataloader = {"train_noaug": data, "val": data, "test": data}
        trainer.setup_criterion()
        for bit in cfg.bitselection.bit_list:
            cfg.bitselection.init_bit = bit
            quantize = trainer._make_replacement_dict()[torch.nn.Linear]
            trainer.net = torch.nn.Sequential(quantize(trainer.teacher_net))
            module_utils.stepsize_init(trainer.net, data, "cpu", max_epochs=1)
            load_model_state.save_scale_bias(load_model_state.make_scale_bias(trainer.net), bit, cfg)
        trainer.build_target_blocks_in_bit_selection()
        trainer.layers_info_dict = {"0": {"macs": 48}}
        trainer.make_total_resource_constraint()
        return trainer

    @torch.no_grad()
    @patch("torch.cuda.synchronize", return_value=None)
    def test_first_solve_keeps_initial_allocation(self, _synchronize):
        trainer = self.projection_search("i2lp", [4], 2)
        # Leave budget slack so the log must distinguish the cost from the limit.
        trainer.resource_constraint += 100
        with self.assertLogs("I2LP.trainer") as logs:
            trainer.run_bit_selection()
        log = "\n".join(logs.output)
        self.assertIn("No update in bit selection at epoch 0", log)
        self.assertIn("best_epoch=-1, best_loss=", log)
        self.assertIn("resource_constraint=868, selected_resource=768", log)
        self.assertIn("selected_combination={'0': 4}", log)
        self.assertIn("test after scale init @ hard mode", log)
        self.assertIn("val_test_calls=0", log)
        self.assertNotIn("best_epoch=-1, best_loss=inf", log)
        self.assertNotIn("ratio of loss increase after bit selection: nan", log)

    @torch.no_grad()
    @patch("torch.cuda.synchronize", return_value=None)
    def test_i2lp_eval_during_search(self, _synchronize):
        for diagnostics in (False, True):
            extra = ["--eval-during-search"] if diagnostics else []
            trainer = self.projection_search("i2lp", [4, 8], 1, *extra)
            with self.assertLogs("I2LP.trainer") as logs:
                trainer.run_bit_selection()
            before, after = "\n".join(logs.output).split("Bit selection timing:")
            # This preset skips candidate checks even with diagnostics enabled.
            self.assertEqual(before.count("test after bit selection @ hard mode"), int(diagnostics))
            self.assertIn(f"val_test_calls={int(diagnostics)}", after)
            self.assertIn("selected_combination={'0': 4}", after)
            self.assertIn("test after scale init @ hard mode", after)

    def test_search_and_final_reconstruction_timing(self):
        self.check_search_timing("wall_s=8.000000 val_test_s=0.000000 search_s=8.000000 val_test_calls=0")
        self.check_search_timing("wall_s=21.000000 val_test_s=13.000000 search_s=8.000000 val_test_calls=3",
                                 "--eval-during-search")

    @torch.no_grad()
    def check_search_timing(self, expected, *args):
        # One real ILP step. Advance a synthetic clock only in the operations
        # under test so the expected times do not depend on CPU speed.
        trainer = self.projection_search("reci2lp", [4, 8], 1, *args)
        now = 0

        def evaluate(split, stage, track_loss=False):
            nonlocal now
            now += {"val": 7, "test": 3}.get(split, 1)
            if track_loss:
                trainer.track_loss = trainer.original_total_loss + 1

        def during_search(**kwargs):
            nonlocal now
            now += 5
            return True, False

        def after_search(*args, **kwargs):
            nonlocal now
            now += 11

        with patch.object(train_utils, "perf_counter", side_effect=lambda: now), \
             patch.object(trainer, "evaluate_both_modes", evaluate), \
             patch.object(trainer, "recon_model_in_bit_selection", during_search), \
             patch.object(trainer, "recon_model", after_search), \
             self.assertLogs("I2LP.trainer") as logs:
            search_s = trainer.run_bit_selection()
            trainer.run_PTQ()
        log = "\n".join(logs.output)
        # Three train_noaug checks and search reconstruction stay in the loop.
        self.assertEqual(search_s, 8)
        self.assertIn(expected, log)
        self.assertIn("selected_combination={'0': 4}", log)
        self.assertIn("final_qdrop_s=11.000000", log)

    def test_unsupported_models(self):
        with self.assertRaises(ValueError):
            create_model("resnet50.tv_in1k", "imagenet", pretrained=False)
        with self.assertRaises(ValueError):
            create_model("resnet18.tv_in1k", "cifar10", pretrained=False)

    def test_resnet_weight_sources(self):
        default = self.work / "resnet18_tv_like.safetensors"
        with patch.object(launch, "DEFAULT_CHECKPOINT", default), patch.dict(os.environ):
            os.environ.pop("RESNET18_CHECKPOINT", None)
            self.assertIsNone(launch.resnet_checkpoint(None))
            default.touch()
            self.assertEqual(launch.resnet_checkpoint(None), default)
            os.environ["RESNET18_CHECKPOINT"] = str(self.checkpoint)
            self.assertEqual(launch.resnet_checkpoint(None), self.checkpoint)
            self.assertEqual(launch.resnet_checkpoint(default), default)

    def test_resnet_timm_fallback(self):
        for method, presets in EXPECTED.items():
            for preset in presets:
                if not preset.startswith("resnet18"):
                    continue
                with self.subTest(method=method, preset=preset):
                    command = launch.command(method, preset, self.data, None, self.work / "run")
                    model = self.parse_command(command).model
                    self.assertEqual(model.name, "resnet18.tv_in1k")
                    self.assertTrue(model.pre_trained)
                    self.assertIsNone(model.init_from)
                    self.assertIsNone(model.init_format)
                    with self.assertLogs("I2LP", level="WARNING") as logs:
                        warn_if_timm_resnet(model)
                    self.assertEqual(len(logs.output), 1)
                    self.assertIn("resnet18.tv_in1k", logs.output[0])
                    self.assertIn("initial weights differ", logs.output[0])
                    self.assertIn("paper", logs.output[0])

    def test_no_fallback_warning_for_local_weights_or_mobilenet(self):
        with patch("main.logger.warning") as warning:
            for preset in ("resnet18-bops4", "mobilenetv2-bops4"):
                warn_if_timm_resnet(self.config("i2lp", preset).model)
            warning.assert_not_called()

    def test_weights_only_checkpoint(self):
        cfg = self.config("reci2lp", "resnet18-bops4", "--checkpoint", "weights.safetensors")
        self.assertEqual(cfg.model.init_format, "safetensors")
        self.assertEqual(cfg.model.init_from, str(self.work / "weights.safetensors"))
        self.assertFalse(cfg.model.pre_trained)

    def test_path_overrides(self):
        cfg = self.config("i2lp", "resnet18-bops6", "--data-root", "other data",
                          "--checkpoint", "other.pth")
        self.assertEqual(cfg.dataset.root, str(self.work / "other data"))
        self.assertEqual(cfg.model.init_from, str(self.work / "other.pth"))
        self.assertEqual(Path(cfg.path.save_path).parent, CNN / "runs/i2lp/resnet18-bops6")

    def test_invalid_arguments(self):
        self.launch("i2lp", "unknown", error="invalid choice")
        self.launch("reci2lp", "mobilenetv2-bops4", "--checkpoint", self.checkpoint,
                    error="ResNet-18 only")
        self.launch("i2lp", "resnet18-bops6", error="Missing ImageNet directory")
        for split in ("train", "val"):
            (self.data / split).mkdir(parents=True)
        self.launch("i2lp", "resnet18-bops6", error="Missing ResNet-18 weights")
        self.checkpoint.touch()
        self.launch("reci2lp", "resnet18-mp4", "--checkpoint", "missing.safetensors",
                    error="Missing ResNet-18 weights")
        self.launch("i2lp", "mobilenetv2-bops4", "--output-dir", self.data / "new",
                    error="outside ImageNet")
        self.launch("i2lp", "mobilenetv2-bops4", "--output-dir", self.work,
                    error="Output already exists")


if __name__ == "__main__":
    unittest.main()
