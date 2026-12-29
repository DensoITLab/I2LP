"""Exercise uniform MSE calibration on CPU with collapsed percentile ranges."""
import unittest
from importlib import import_module

import torch


PACKAGES = ("cnn", "dinov3", "vit.adalog", "vit.repq")


def implementation(package):
    init = import_module(f"{package}.src.initializer.mse_init").uniMSE_initializer
    quantizer = import_module(f"{package}.src.quantizer.uniform").LSQ_quantizer
    return init, quantizer


class TestUniformMSE(unittest.TestCase):
    @torch.no_grad()
    def calibrate(self, init, q, x, mode="rough"):
        init(x, q, False, q.bias, activation="straight_through", mode=mode)
        self.assertTrue(torch.isfinite(q.init_scale).all() and (q.init_scale > 0).all())
        self.assertTrue(torch.isfinite(q.init_Qbias).all())
        q.set_init_scale_bias_to_Qparms()
        return q(x, x.numel(), True)

    def test_zero_inputs(self):
        x = torch.zeros(2, 4)
        for package in PACKAGES:
            with self.subTest(package=package):
                init, quantizer = implementation(package)
                for mode in ("rough", "fine"):
                    for kind, bias in (("weight", False), ("activation", True)):
                        with self.subTest(mode=mode, kind=kind):
                            q = quantizer(4, kind, bias=bias, layer_type="Linear")
                            self.assertTrue(torch.equal(self.calibrate(init, q, x, mode), x))

    def test_constant_channels_preserve_other_channels(self):
        x = torch.arange(8, dtype=torch.float32).reshape(2, 4, 1)
        mixed = torch.cat((x, torch.zeros_like(x), torch.full_like(x, -2.25)), dim=-1)
        for package in PACKAGES:
            with self.subTest(package=package):
                init, quantizer = implementation(package)
                kwargs = dict(bias=True, qmode="channel_wise", layer_type="Linear")
                single = quantizer(8, "activation", num_features=1, **kwargs)
                q = quantizer(8, "activation", num_features=3, **kwargs)
                reference = self.calibrate(init, single, x)
                y = self.calibrate(init, q, mixed)
                self.assertTrue(torch.equal(y[..., :1], reference))
                self.assertTrue(torch.equal(y[..., 1:], mixed[..., 1:]))
                self.assertTrue(torch.equal(q.init_scale[:1], single.init_scale))

    def test_sparse_input_uses_full_range(self):
        # Even the largest percentile in the search excludes the lone nonzero value.
        x = torch.zeros(120000)
        x[-1] = 1.0
        for package in PACKAGES:
            with self.subTest(package=package):
                init, quantizer = implementation(package)
                q = quantizer(8, "activation", bias=True, layer_type="Linear")
                y = self.calibrate(init, q, x)
                self.assertAlmostEqual(q.init_scale.item(), 1 / 255)
                self.assertTrue(torch.equal(y, x))

    def test_joint_output_mse_single_channel(self):
        x, w = torch.zeros(3, 1), torch.zeros(1, 1)
        for package in ("cnn", "dinov3"):
            with self.subTest(package=package):
                init, quantizer = implementation(package)
                kwargs = dict(bias=True, qmode="channel_wise", layer_type="Linear", num_features=1)
                qx = quantizer(4, "activation", **kwargs)
                qw = quantizer(4, "weight", **kwargs)
                init(x, qx, False, True, candidate_selection="joint_output_mse",
                     paired_tensor=w, paired_quantizer=qw, paired_bias=True)
                for q, tensor in ((qx, x), (qw, w)):
                    q.set_init_scale_bias_to_Qparms()
                    self.assertTrue(torch.equal(q(tensor, tensor.numel(), True), tensor))

    def test_keep_existing_parameters_on_zero_batch(self):
        x = torch.arange(8, dtype=torch.float32)
        for package in PACKAGES:
            with self.subTest(package=package):
                init, quantizer = implementation(package)
                q = quantizer(4, "activation", bias=True, layer_type="Linear")
                self.calibrate(init, q, x)
                previous = q.init_scale.clone(), q.init_Qbias.clone()
                self.calibrate(init, q, torch.zeros_like(x))
                self.assertTrue(torch.equal(q.init_scale, previous[0]))
                self.assertTrue(torch.equal(q.init_Qbias, previous[1]))
