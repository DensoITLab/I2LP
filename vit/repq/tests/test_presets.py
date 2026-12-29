"""Table 1(c) checks that run offline on CPU with no ImageNet data or model weights."""
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import Q, configs, get_initializer, get_quantizer
from src.models import create_model
from src.trainer import Trainer
from src.utils import bit_opt, engine, load_model_state, module_utils
from src.utils.load_model_state import make_file_name

# Integer BOPs limits for the five reference budgets, in the order used by Table 1(c).
BUDGETS = ("6-fl8", "6", "4-fl8", "4", "3-fl8")
LIMITS = {
    "tiny": (45947209728, 45132595200, 21455413248, 20058931200, 12883284480),
    "small": (167188992000, 165559762944, 76375080960, 73582116864, 44590212096),
    "base": (635556274176, 632297816064, 286607179776, 281021251584, 164474996736),
}


def layer_macs(width):
    # DeiT uses 196 image patches and one class token. Each attention module
    # counts the qkv and output projections and both attention matrix products.
    tokens = 197
    layers = {"module.patch_embed.proj": 196 * 3 * 16**2 * width}
    for i in range(12):
        prefix = f"module.blocks.{i}."
        layers[prefix + "attn"] = 4 * tokens * width**2 + 2 * tokens**2 * width
        for fc in ("fc1", "fc2"):
            layers[prefix + "mlp." + fc] = 4 * tokens * width**2
    layers["module.head"] = 1000 * width
    return layers


class TestPresets(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="DeiT test ")
        self.addCleanup(temp.cleanup)
        self.work = Path(temp.name).resolve()
        self.data = self.work / "ImageNet data"

    def launch(self, *args, error=None):
        env = dict(os.environ, IMAGENET_ROOT=str(self.data), CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1")
        result = subprocess.run(["bash", str(ROOT / "scripts/run_i2lp.bash"), *args], env=env,
                                cwd=self.work, capture_output=True, text=True)
        self.assertEqual(result.returncode, 2 if error else 0, result.stderr)
        if error:
            self.assertIn(error, result.stderr)
        return result.stdout

    def config(self, preset, *args):
        cmd = shlex.split(self.launch(preset, "--dry-run", *args))
        self.assertEqual(cmd[1:6], ["-m", "torch.distributed.run", "--standalone",
                                    "--nproc_per_node=1", str(ROOT / "main.py")])
        opts = engine.default_args().parse_args(cmd[6:])
        cfg = configs.get_config().clone()
        configs.parse_yaml(cfg, opts.config_files)
        cfg.merge_from_list(opts.opts)
        return cfg

    def test_table_1c(self):
        expected = [f"deit-{s}-bops{b}" for s in LIMITS for b in BUDGETS]
        self.assertCountEqual(self.launch("--list").splitlines(), expected)
        caches = set()
        for size, width in (("tiny", 192), ("small", 384), ("base", 768)):
            macs = layer_macs(width)
            for budget, limit in zip(BUDGETS, LIMITS[size]):
                preset = f"deit-{size}-bops{budget}"
                with self.subTest(preset=preset):
                    output = self.work / "run results" / preset
                    cfg = self.config(preset, "--output-dir", output)
                    configs.validate_experiment(cfg)
                    self.assertFalse(output.exists())
                    self.assertEqual(cfg.dataset.root, str(self.data))
                    self.assertEqual(cfg.path.save_path, str(output))
                    self.assertEqual(cfg.model.name, f"deit_{size}_patch16_224.fb_in1k")
                    self.assertTrue(cfg.model.pre_trained and cfg.ddp and cfg.bit_selection)
                    self.assertFalse(cfg.reconstruction or cfg.pre_experiment)
                    self.assertEqual((cfg.seed, cfg.dataset.calib_size, cfg.dataset.batch_size,
                                      cfg.model.init_num), (1, 1024, 32, 32))
                    search, q = cfg.bitselection, cfg.quant
                    self.assertEqual(search.max_epochs_for_bit_selection, 10)
                    self.assertFalse(search.eval_during_search)
                    self.assertTrue(search.RepQ_opt and search.update_scale and search.var_x and search.var_w)
                    self.assertEqual(search.scale_bias_save_path, str(output / "scale_bias"))
                    self.assertEqual(search.model_name, cfg.model.name)
                    self.assertEqual(search.init_bit, 8)
                    self.assertEqual(search.bit_list, list(range(2, 9)))
                    self.assertEqual(search.bit_list_for_last_layer, search.bit_list)
                    self.assertFalse(search.w_fix_first_last_layer or search.x_fix_first_last_layer)
                    self.assertEqual(search.resource_method, "BOPs")
                    bits = int(budget.split("-")[0])
                    end = 8 if budget.endswith("-fl8") else bits
                    self.assertEqual((search.resource_bit, search.first_layer_resource_bit,
                                      search.last_layer_resource_bit), (bits, end, end))
                    self.assertEqual((q.w_num_bits, q.x_num_bits), (bits, bits))
                    self.assertEqual((q.first_w_bits, q.first_x_bits, q.last_w_bits, q.last_x_bits), (end,)*4)
                    self.assertEqual(q.reparametrization, "RepQtrick")
                    self.assertEqual((q.w_initializer_search_mode, q.x_initializer_search_mode), ("rough", "rough"))
                    self.assertEqual((q.softmax_quantizer, q.softmax_initializer),
                                     ("Positive_nuLSQ_quantizer", "nuMSE_initializer"))
                    for field, name in q.items():
                        if name and field.endswith("_quantizer"):
                            get_quantizer(name)
                        if name and field.endswith("_initializer"):
                            get_initializer(name)
                    trainer = Trainer(cfg, 0, 0)
                    trainer.layers_info_dict = {name: {"macs": m} for name, m in macs.items()}
                    trainer.target_blocks_in_bit_selection = dict.fromkeys(macs)
                    trainer.make_total_resource_constraint()
                    self.assertEqual(trainer.resource_constraint, limit)
                    caches.update(make_file_name(bit, cfg) for bit in search.bit_list)
        self.assertEqual(len(caches), 105)

    @torch.no_grad()
    def test_tiny_model(self):
        cfg = self.config("deit-tiny-bops4-fl8")
        cfg.device, cfg.ddp, cfg.model.pre_trained = "cpu", False, False
        cfg.freeze()
        trainer = Trainer(cfg, 0, 0)
        trainer.setup_model()
        trainer.build_target_blocks_in_bit_selection()
        blocks = trainer.target_blocks_in_bit_selection
        self.assertEqual(["module." + k for k in blocks], list(layer_macs(192)))
        attention = [m for m in blocks.values() if isinstance(m, Q.QAttention)]
        self.assertEqual(len(attention), 12)
        for m in attention:
            self.assertIs(type(m.softmax_quantizer), get_quantizer("Positive_nuLSQ_quantizer"))

        candidates = bit_opt.make_bit_candidates_list(cfg, blocks, "global", 0)
        self.assertEqual(candidates, [list(range(2, 9))] * 38)
        for bits in ([8] * 38, [2 + i % 7 for i in range(38)]):
            bit_opt.change_bitsets_in_target_blocks(blocks, bits, cfg)
            self.assertEqual([bit_opt.get_original_num_bit_in_block(m, cfg) for m in blocks.values()], bits)
            for m, bit in zip(blocks.values(), bits):
                if isinstance(m, Q.QAttention):
                    self.assertEqual(m.softmax_quantizer.num_bits, bit)
                    self.assertEqual(m.softmax_quantizer.Qp, 2**bit - 1)
                    self.assertEqual(m.qkv.w_quantizer.num_bits, bit)
                    self.assertEqual(m.proj.w_quantizer.num_bits, bit)
                else:
                    self.assertEqual(m.w_quantizer.num_bits, bit)
                    self.assertEqual(m.x_quantizer.num_bits, bit)
        self.assertTrue(blocks["patch_embed.proj"].first_layer)
        self.assertFalse(blocks["head"].first_layer)

    @patch("torch.cuda.synchronize", return_value=None)
    def test_search_and_final_evaluation(self, _synchronize):
        self.check_search(0)
        self.check_search(3, "--eval-during-search")

    @torch.no_grad()
    def check_search(self, expected_calls, *args):
        # A single projection keeps calibration and the real ILP small enough for CPU.
        cfg = self.config("deit-tiny-bops4", "--output-dir", self.work / "search", *args)
        cfg.device, cfg.ddp = "cpu", False
        cfg.bitselection.bit_list = [4, 8]
        cfg.bitselection.bit_list_for_last_layer = [4, 8]
        cfg.bitselection.max_epochs_for_bit_selection = 2
        cfg.bitselection.sweep_list = [1]
        configs.validate_experiment(cfg)
        trainer = Trainer(cfg, 0, 0)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(1)
            teacher = torch.nn.Linear(8, 6)
            batches = [(torch.randn(6, 8), torch.arange(6))]
        trainer.teacher_net = teacher.eval()
        trainer.setup_criterion()
        trainer.dataloader = {"train_noaug": batches, "test": batches}
        for bit in cfg.bitselection.bit_list:
            cfg.bitselection.init_bit = bit
            quantize = trainer._make_replacement_dict()[torch.nn.Linear]
            trainer.net = torch.nn.Sequential(quantize(teacher))
            module_utils.stepsize_init(trainer.net, batches, "cpu", max_epochs=1)
            load_model_state.save_scale_bias(load_model_state.make_scale_bias(trainer.net), bit, cfg)
        trainer.build_target_blocks_in_bit_selection()
        trainer.layers_info_dict = {"0": {"macs": 8 * 6}}
        trainer.make_total_resource_constraint()
        with self.assertLogs("I2LP.trainer") as logs:
            search_s = trainer.run_bit_selection()
        self.assertEqual(trainer.net[0].x_num_bits, 4)
        self.assertEqual(trainer.net[0].w_num_bits, 4)
        log = "\n".join(logs.output)
        self.assertIn("No update in bit selection at epoch 1", log)
        self.assertEqual(log.count("Bit selection timing:"), 1)
        self.assertIn(f"search_s={search_s:.6f} ", log)
        self.assertIn(f"val_test_calls={expected_calls}", log)
        self.assertEqual(log.split("Bit selection timing:")[0].count("test after bit selection @ hard mode"),
                         expected_calls)
        self.assertLess(log.index("Bit selection timing:"), log.index("selected_resource="))
        self.assertIn("selected_resource=768", log)
        self.assertIn("test after bit selection @ hard mode", log.split("selected_resource=768")[-1])

        # Start a fresh search at the only feasible allocation.
        with self.assertLogs("I2LP.trainer") as logs:
            trainer.run_bit_selection()
        log = "\n".join(logs.output)
        self.assertIn("No update in bit selection at epoch 0", log)
        self.assertIn("best_epoch=-1, best_loss=", log)
        self.assertIn("selected_resource=768", log)
        self.assertIn("selected_combination={'0': 4}", log)
        self.assertNotIn("best_epoch=-1, best_loss=inf", log)
        self.assertNotIn("ratio of loss increase after bit selection: nan", log)

    def test_unsupported_settings(self):
        cfg = self.config("deit-tiny-bops4-fl8")
        for key, value in (
            ("reconstruction", True),
            ("bitselection.update_scale", False),
            ("bitselection.w_fix_first_last_layer", True),
            ("bitselection.search_method", "local"),
            ("bitselection.model_name", "deit_small_patch16_224.fb_in1k"),
            ("quant.x_num_bits", 3),
            ("quant.softmax_quantizer", "LSQ_quantizer"),
        ):
            with self.subTest(key=key):
                modified = cfg.clone()
                modified.merge_from_list([key, value])
                with self.assertRaises(ValueError):
                    configs.validate_experiment(modified)
        with self.assertRaises(ValueError):
            create_model("resnet18", "imagenet", pretrained=False)
        with self.assertRaises(ValueError):
            create_model(cfg.model.name, "cifar100", pretrained=False)

    def test_paths(self):
        preset = "deit-small-bops6"
        cfg = self.config(preset, "--data-root", "other data")
        self.assertEqual(Path(cfg.dataset.root), self.work / "other data")
        self.assertEqual(Path(cfg.path.save_path).parent, ROOT / "runs/i2lp" / preset)
        self.launch("deit-base-bops3", error="invalid choice")
        self.launch(preset, error="Missing ImageNet directory")
        for split in ("train", "val"):
            (self.data / split).mkdir(parents=True)
        self.launch(preset, "--output-dir", self.data / "results", error="outside ImageNet")
        self.launch(preset, "--output-dir", self.work, error="Output already exists")


if __name__ == "__main__":
    unittest.main()
