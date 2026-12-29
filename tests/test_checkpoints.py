"""Check that incomplete or incompatible weights fail before evaluation."""
import argparse
from pathlib import Path
import tempfile
import unittest

import torch
from safetensors.torch import save_file

from cnn.src.utils import module_utils as cnn
from dinov3.src.utils import module_utils as dinov3
from vit.adalog.src.utils import module_utils as adalog


LOADERS = (cnn, adalog, dinov3)


def model():
    net = torch.nn.Module()
    net.backbone = torch.nn.Linear(4, 3)
    net.head = torch.nn.Linear(3, 2)
    return net


class TestCheckpoints(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "weights"
        self.state = model().state_dict()

    def test_full_checkpoint(self):
        for fmt in ("pth", "safetensors"):
            if fmt == "pth":
                weights = {"module." + k: v for k, v in self.state.items()}
                torch.save({"state_dict": weights, "epoch": 1}, self.path)
            else:
                save_file(self.state, self.path)
            for loader in LOADERS:
                with self.subTest(loader=loader.__name__, fmt=fmt):
                    result = loader.load_from_FP32_model(self.path, fmt, model())
                    torch.testing.assert_close(result.state_dict(), self.state, rtol=0, atol=0)

    def test_incomplete_or_incompatible_weights(self):
        cases = {
            "empty": {},
            "backbone only": {k: v for k, v in self.state.items() if k.startswith("backbone.")},
            "head only": {k: v for k, v in self.state.items() if k.startswith("head.")},
            "wrong shape": {**self.state, "head.bias": torch.zeros(3)},
            "duplicate": {**self.state, "module.head.bias": self.state["head.bias"]},
            "extra": {**self.state, "unused": torch.zeros(1)},
        }
        for name, weights in cases.items():
            torch.save(weights, self.path)
            for loader in LOADERS:
                with self.subTest(loader=loader.__name__, case=name):
                    net = model()
                    before = {k: v.clone() for k, v in net.state_dict().items()}
                    with self.assertRaises(ValueError):
                        loader.load_from_FP32_model(self.path, "pth", net)
                    torch.testing.assert_close(net.state_dict(), before, rtol=0, atol=0)

    def test_legacy_cnn_checkpoint(self):
        torch.save({"state_dict": self.state, "args": argparse.Namespace()}, self.path)
        result = cnn.load_from_FP32_model(self.path, "pth", model())
        torch.testing.assert_close(result.state_dict(), self.state, rtol=0, atol=0)
