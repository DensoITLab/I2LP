"""Offline checks for the Table 2 launcher, configurations and memory budgets."""
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import launch
from src import INITIALISER_REGISTRY, QUANTIZER_REGISTRY, configs, datasets
from src.models import create_model
from src.trainer import Trainer
from src.utils import adalog_bit_selection as ada, engine


class TestPresets(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="DeiT test ")
        self.addCleanup(temp.cleanup)
        self.work = Path(temp.name).resolve()
        self.data = self.work / "ImageNet data"
        self.output = self.work / "run output"

    def cli(self, *args, error=None):
        env = dict(os.environ, IMAGENET_ROOT=str(self.data), CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1")
        result = subprocess.run(["bash", str(ROOT / "scripts/run_i2lp.bash"), *args], env=env,
                                cwd=self.work, capture_output=True, text=True)
        self.assertEqual(result.returncode, 2 if error else 0, result.stderr)
        if error:
            self.assertIn(error, result.stderr)
        return result.stdout.splitlines()

    def dry(self, preset):
        return [shlex.split(line) for line in self.cli(preset, "--dry-run", "--output-dir", self.output)]

    def config(self, cmd):
        self.assertEqual(cmd[1:6], ["-m", "torch.distributed.run", "--standalone",
                                    "--nproc_per_node=1", str(ROOT / "main.py")])
        args = engine.default_args().parse_args(cmd[6:])
        cfg = configs.get_config().clone()
        configs.parse_yaml(cfg, args.config_files)
        cfg.merge_from_list(args.opts)
        return cfg

    def test_all_six_configurations_and_paired_runs(self):
        sizes = ("tiny", "small", "base")
        expected = {f"deit-{s}-{mode}" for s in sizes for mode in ("avg3", "avg4", "pair")}
        self.assertEqual(set(self.cli("--list")), expected)
        caches = set()
        for size in sizes:
            pair = self.dry(f"deit-{size}-pair")
            self.assertEqual(len(pair), 2)
            for bits, cmd in zip((3, 4), pair):
                with self.subTest(size=size, bits=bits):
                    self.assertEqual(self.dry(f"deit-{size}-avg{bits}"), [cmd])
                    cfg = self.config(cmd)
                    configs.validate_experiment(cfg)
                    self.assertEqual(cfg.dataset.root, str(self.data))
                    self.assertEqual(cfg.path.save_path, str(self.output / f"avg{bits}"))
                    self.assertEqual(cfg.model.name, f"deit_{size}_patch16_224.fb_in1k")
                    self.assertTrue(cfg.model.pre_trained and cfg.ddp and cfg.bit_selection)
                    self.assertFalse(cfg.reconstruction or cfg.pre_experiment)
                    self.assertEqual((cfg.seed, cfg.dataset.calib_size, cfg.dataset.batch_size,
                                      cfg.model.init_num), (1, 1024, 32, 1))
                    bs, q = cfg.bitselection, cfg.quant
                    self.assertEqual(bs.max_epochs_for_bit_selection, 10)
                    self.assertEqual(bs.model_name, cfg.model.name)
                    self.assertEqual((bs.strategy, bs.adalog_attention_groups), ("adalog_global", "lampq"))
                    self.assertEqual((bs.resource_method, bs.init_bit, bs.resource_bit), ("memory", bits, bits))
                    self.assertTrue(bs.var_w and bs.var_x and bs.w_fix_first_last_layer and bs.x_fix_first_last_layer)
                    self.assertTrue(bs.adalog_final_raw_calibration)
                    self.assertFalse(bs.update_scale or bs.dataset_augmentation)
                    self.assertEqual(bs.bit_list, list(range(2, 9)))
                    self.assertEqual(bs.sweep_list, [2, 4, 8, 16, 32])
                    self.assertEqual((q.first_w_bits, q.first_x_bits, q.last_w_bits, q.last_x_bits), (4, 8, 4, 4))
                    self.assertEqual((q.calibration_mode, q.attention_qkv_qmode), ("adalog_raw", "head_wise"))
                    self.assertEqual(q.softmax_quantizer, "PostSoftmaxAdaLog_quantizer")
                    self.assertEqual(q.specific_x_quantizer, "PostGeluAdaLog_quantizer")
                    self.assertEqual(bs.scale_bias_save_path, str(self.output / "scale_bias"))
                    files = {ada.candidate_bank_file_name(b, cfg) for b in bs.bit_list}
                    self.assertEqual(len(files), 7)
                    if bits == 3:
                        self.assertTrue(caches.isdisjoint(files))
                        caches.update(files)
                        first = files
                    else:
                        self.assertEqual(files, first)
        self.assertFalse(self.output.exists())

    def test_deit_scope(self):
        self.assertEqual(set(QUANTIZER_REGISTRY._obj_map), {
            "LSQ_quantizer", "PostGeluAdaLog_quantizer", "PostSoftmaxAdaLog_quantizer",
        })
        self.assertEqual(set(INITIALISER_REGISTRY._obj_map), {"uniMSE_initializer", "AdaLogMSE_initializer"})
        with self.assertRaises(ValueError):
            create_model("resnet18", "imagenet", pretrained=False)
        with self.assertRaises(ValueError):
            create_model("deit_tiny_patch16_224.fb_in1k", "cifar10", pretrained=False)

    def test_incompatible_options_fail_before_search(self):
        preset = self.config(self.dry("deit-tiny-avg3")[0])
        for field, value in [
            ("reconstruction", True), ("bit_selection", False),
            ("bitselection.strategy", "legacy"), ("bitselection.update_scale", True),
            ("bitselection.var_w", False), ("bitselection.x_fix_first_last_layer", False),
            ("bitselection.model_name", "another_model"),
        ]:
            with self.subTest(field=field):
                cfg = preset.clone()
                cfg.merge_from_list([field, value])
                with self.assertRaises(ValueError):
                    configs.validate_experiment(cfg)

    def test_calibration_order_and_preprocessing(self):
        cfg = self.config(self.dry("deit-tiny-avg3")[0]).dataset
        cfg.calib_size = 7
        cfg.nworkers = 0
        rng = np.random.RandomState(1)
        with patch.object(datasets, "ImageFolder", side_effect=[range(19), range(5)]) as folder, \
             patch.object(datasets.np.random, "permutation", side_effect=rng.permutation) as sample:
            loaders = datasets.setup_dataloader(cfg)
        sample.assert_called_once_with(19)
        expected = np.random.RandomState(1).permutation(19)[:7].tolist()
        self.assertEqual(list(loaders["train_noaug"].dataset), expected)
        self.assertEqual(list(loaders["test"].dataset), list(range(5)))
        self.assertIs(folder.call_args_list[0].args[1], folder.call_args_list[1].args[1])

    def test_tiny_targets_and_limits(self):
        cfg = self.config(self.dry("deit-tiny-avg3")[0])
        cfg.device, cfg.model.pre_trained, cfg.ddp = "cpu", False, False
        cfg.freeze()
        trainer = Trainer(cfg, 0, 0)
        trainer.setup_model()
        targets = ada.build_layer_targets(trainer.net, cfg.bitselection.adalog_attention_groups)
        names = [f"blocks.{i}.{part}" for i in range(12)
                 for part in ("attn.qkv", "attn.proj", "mlp.fc1", "mlp.fc2")]
        self.assertEqual([t.key for t in targets], names)
        for bits, limit in [(3, 15925248), (4, 21233664)]:
            self.assertEqual(ada.uniform_resource_constraint(targets, bits, "memory"), limit)
        for layer, pair in [(trainer.net.patch_embed.proj, (4, 8)), (trainer.net.head, (4, 4))]:
            self.assertEqual((layer.w_quantizer.num_bits, layer.x_quantizer.num_bits), pair)

    def test_reject_invalid_runs(self):
        self.cli("deit-tiny-avg6", error="invalid choice")
        self.cli("deit-tiny-pair", error="Missing ImageNet")
        for split in ("train", "val"):
            (self.data / split).mkdir(parents=True)
        self.cli("deit-tiny-pair", "--output-dir", self.data / "out", error="outside ImageNet")
        self.output.mkdir()
        self.cli("deit-tiny-pair", "--output-dir", self.output, error="already exists")

    def test_failed_first_budget_stops_pair(self):
        for split in ("train", "val"):
            (self.data / split).mkdir(parents=True)
        args = ["launch", "deit-small-pair", "--data-root", str(self.data), "--output-dir", str(self.output)]
        with patch.object(sys, "argv", args), patch.object(launch.subprocess, "run") as run:
            run.return_value.returncode = 7
            self.assertEqual(launch.main(), 7)
            run.assert_called_once()
            self.assertIn(str(self.output / "avg3"), run.call_args.args[0])


if __name__ == "__main__":
    unittest.main()
