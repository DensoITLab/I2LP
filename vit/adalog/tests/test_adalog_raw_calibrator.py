import unittest

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.initializer.adalog_init import AdaLogMSE_initializer
from src.initializer.mse_init import uniMSE_initializer
from src.quantizer.module_quantization import QAttention, QConv2d, QLinear
from src.quantizer.nonuniform import (
    PostGeluAdaLog_quantizer,
    PostSoftmaxAdaLog_quantizer,
)
from src.quantizer.uniform.lsq import LSQ_quantizer
from src.utils.adalog_calibrator import AdaLogRawCalibrator
from src.utils.adalog_output_search import _uniform_candidates
from src.utils import ptq_utils


Attention = ptq_utils.resolve_timm_attention()


def tiny_output_search():
    return {
        "enabled": True,
        "eq_n": 8,
        "search_rounds": 1,
        "fpcs_steps": 2,
        "fpcs_width": 2,
        "parallel_candidates": 2,
        "calibration_batch_size": 2,
        "post_gelu_base_candidates": 2,
        "post_gelu_scale_candidates": 4,
        "post_gelu_fpcs_width": 2,
    }


def make_qlinear(in_features=4, out_features=3):
    return QLinear(
        nn.Linear(in_features, out_features),
        w_num_bits=4,
        x_num_bits=4,
        w_quantizer=LSQ_quantizer,
        x_quantizer=LSQ_quantizer,
        w_initializer=uniMSE_initializer,
        x_initializer=uniMSE_initializer,
        w_qmode="channel_wise",
        x_qmode="layer_wise",
        w_bias=True,
        x_bias=True,
        x_initializer_act="straight_through",
        reparm_trick="RepQtrick",
    )


class LayerNormLinearModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(4)
        self.fc1 = make_qlinear()

    def forward(self, x):
        return self.fc1(self.norm(x))


class ClassifierHeadModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(4)
        self.head = make_qlinear()

    def forward(self, x):
        return self.head(self.norm(x))


class AdaLogRawCalibratorTest(unittest.TestCase):
    def test_output_search_uses_official_zero_point_candidate_centers(self):
        activation = LSQ_quantizer(
            4,
            "activation",
            bias=True,
            qmode="layer_wise",
            layer_type="Linear",
        )
        _, activation_zp = _uniform_candidates(
            torch.randn(8, 4),
            activation,
            eq_n=128,
        )
        torch.testing.assert_close(
            torch.unique(activation_zp),
            torch.arange(0, 16, dtype=activation_zp.dtype),
        )

        headwise = LSQ_quantizer(
            4,
            "activation",
            bias=True,
            qmode="channel_wise",
            num_features=3,
            layer_type="Attention",
        )
        _, headwise_zp = _uniform_candidates(
            torch.randn(2, 3, 4, 5),
            headwise,
            eq_n=128,
            max_zero_points=8,
        )
        torch.testing.assert_close(
            torch.unique(headwise_zp),
            torch.arange(4, 12, dtype=headwise_zp.dtype),
        )

        weight = LSQ_quantizer(
            4,
            "weight",
            bias=True,
            qmode="channel_wise",
            num_features=3,
            layer_type="Linear",
        )
        _, weight_zp = _uniform_candidates(
            torch.randn(3, 5),
            weight,
            eq_n=128,
        )
        torch.testing.assert_close(
            torch.unique(weight_zp),
            torch.arange(4, 12, dtype=weight_zp.dtype),
        )

    def test_raw_forward_bypasses_initialization_and_quantization(self):
        module = make_qlinear()
        module.set_forward_mode("raw")
        x = torch.randn(8, 4)

        actual = module(x)
        expected = nn.functional.linear(x, module.weight, module.bias)

        torch.testing.assert_close(actual, expected)
        self.assertFalse(module.x_init_state.item())
        self.assertFalse(module.w_init_state.item())
        self.assertIsNone(module.x_quantizer.init_scale)
        self.assertIsNone(module.w_quantizer.init_scale)

    def test_modulewise_calibration_reparams_and_finishes_in_quant_mode(self):
        torch.manual_seed(1)
        model = LayerNormLinearModel()
        inputs = torch.randn(12, 4)
        labels = torch.zeros(12, dtype=torch.long)
        loader = DataLoader(
            TensorDataset(inputs, labels),
            batch_size=6,
            shuffle=False,
        )

        model.fc1.set_forward_mode("raw")
        raw_before = model(inputs)
        calibrator = AdaLogRawCalibrator(
            model,
            loader,
            device="cpu",
            num_batches=2,
            reparameterize=True,
        )
        summary = calibrator.calibrate()

        self.assertEqual(summary["samples"], 12)
        self.assertEqual(summary["leaf_modules"], 1)
        self.assertEqual(summary["reparameterized_modules"], 1)
        self.assertEqual(model.fc1.forward_mode, "quant_forward")
        self.assertTrue(model.fc1.x_init_state.item())
        self.assertTrue(model.fc1.w_init_state.item())
        self.assertEqual(model.fc1.x_quantizer.qmode, "layer_wise")
        self.assertEqual(model.fc1.x_quantizer.scale.numel(), 1)
        self.assertTrue((model.fc1.x_quantizer.scale > 0).all())
        self.assertTrue((model.fc1.w_quantizer.scale > 0).all())

        # RepQ changes LN/Linear parameters but must preserve their raw mapping.
        model.fc1.set_forward_mode("raw")
        raw_after = model(inputs)
        torch.testing.assert_close(raw_after, raw_before, atol=1e-5, rtol=1e-5)

        model.fc1.set_forward_mode("quant_forward")
        quantized = model(inputs)
        self.assertTrue(torch.isfinite(quantized).all())

    def test_output_aware_fpcs_reparams_linear(self):
        torch.manual_seed(3)
        model = LayerNormLinearModel()
        inputs = torch.randn(6, 4)
        loader = DataLoader(
            TensorDataset(inputs, torch.zeros(6, dtype=torch.long)),
            batch_size=2,
            shuffle=False,
        )

        model.fc1.set_forward_mode("raw")
        raw_before = model(inputs)
        summary = AdaLogRawCalibrator(
            model,
            loader,
            device="cpu",
            num_batches=3,
            reparameterize=True,
            output_search=tiny_output_search(),
        ).calibrate()

        self.assertTrue(summary["output_aware_fpcs"])
        self.assertEqual(summary["reparameterized_modules"], 1)
        self.assertTrue((model.fc1.x_quantizer.scale > 0).all())
        self.assertTrue((model.fc1.w_quantizer.scale > 0).all())
        model.fc1.set_forward_mode("raw")
        torch.testing.assert_close(
            model(inputs),
            raw_before,
            atol=1e-5,
            rtol=1e-5,
        )

    def test_channelwise_rebuild_preserves_absorber_dtype_and_device(self):
        model = LayerNormLinearModel().double()
        _, pairs = ptq_utils.set_channel_wise_after_ln(
            model,
            return_pairs=True,
            absorber_modules={model.fc1},
        )

        self.assertEqual(len(pairs), 1)
        self.assertEqual(
            model.fc1.x_quantizer.scale.device,
            model.fc1.weight.device,
        )
        self.assertEqual(
            model.fc1.x_quantizer.Qbias.device,
            model.fc1.weight.device,
        )
        self.assertEqual(
            model.fc1.x_quantizer.scale.dtype,
            model.fc1.weight.dtype,
        )
        self.assertEqual(
            model.fc1.x_quantizer.Qbias.dtype,
            model.fc1.weight.dtype,
        )

    def test_classifier_head_is_not_a_reparam_target(self):
        model = ClassifierHeadModel()
        norm_weight = model.norm.weight.detach().clone()
        inputs = torch.randn(6, 4)
        loader = DataLoader(
            TensorDataset(inputs, torch.zeros(6, dtype=torch.long)),
            batch_size=3,
            shuffle=False,
        )

        summary = AdaLogRawCalibrator(
            model,
            loader,
            device="cpu",
            num_batches=2,
            reparameterize=True,
        ).calibrate()

        self.assertEqual(summary["reparameterized_modules"], 0)
        torch.testing.assert_close(model.norm.weight, norm_weight)
        self.assertEqual(model.head.x_quantizer.qmode, "layer_wise")

    def test_attention_internal_quantizers_use_cached_raw_input(self):
        torch.manual_seed(2)
        attention = QAttention(
            Attention(dim=24, num_heads=3),
            w_num_bits=4,
            x_num_bits=4,
            w_quantizer=LSQ_quantizer,
            x_quantizer=LSQ_quantizer,
            softmax_quantizer=PostSoftmaxAdaLog_quantizer,
            w_initializer=uniMSE_initializer,
            x_initializer=uniMSE_initializer,
            softmax_initializer=AdaLogMSE_initializer,
            w_qmode="channel_wise",
            x_qmode="layer_wise",
            attention_qkv_qmode="head_wise",
            w_bias=True,
            x_bias=True,
            x_initializer_act="straight_through",
        )
        model = nn.Sequential(attention)
        inputs = torch.randn(4, 5, 24)
        labels = torch.zeros(4, dtype=torch.long)
        loader = DataLoader(
            TensorDataset(inputs, labels),
            batch_size=2,
            shuffle=False,
        )

        summary = AdaLogRawCalibrator(
            model,
            loader,
            device="cpu",
            num_batches=2,
            reparameterize=False,
        ).calibrate()

        self.assertEqual(summary["leaf_modules"], 2)
        self.assertEqual(summary["attention_modules"], 1)
        for quantizer in (
            attention.q_quantizer,
            attention.k_quantizer,
            attention.v_quantizer,
        ):
            self.assertEqual(tuple(quantizer.scale.shape), (3,))
            self.assertTrue((quantizer.scale > 0).all())
        self.assertTrue(attention.softmax_quantizer.q_initialized.item())
        self.assertEqual(attention.forward_mode, "quant_forward")
        self.assertTrue(torch.isfinite(model(inputs)).all())

    def test_output_aware_attention_searches_both_matmuls(self):
        torch.manual_seed(4)
        attention = QAttention(
            Attention(dim=12, num_heads=3),
            w_num_bits=4,
            x_num_bits=4,
            w_quantizer=LSQ_quantizer,
            x_quantizer=LSQ_quantizer,
            softmax_quantizer=PostSoftmaxAdaLog_quantizer,
            w_initializer=uniMSE_initializer,
            x_initializer=uniMSE_initializer,
            softmax_initializer=AdaLogMSE_initializer,
            w_qmode="channel_wise",
            x_qmode="layer_wise",
            attention_qkv_qmode="head_wise",
            w_bias=True,
            x_bias=True,
            x_initializer_act="straight_through",
        )
        model = nn.Sequential(attention)
        inputs = torch.randn(4, 3, 12)
        loader = DataLoader(
            TensorDataset(inputs, torch.zeros(4, dtype=torch.long)),
            batch_size=2,
            shuffle=False,
        )

        summary = AdaLogRawCalibrator(
            model,
            loader,
            device="cpu",
            num_batches=2,
            reparameterize=False,
            output_search=tiny_output_search(),
        ).calibrate()

        self.assertTrue(summary["output_aware_fpcs"])
        for quantizer in (
            attention.q_quantizer,
            attention.k_quantizer,
            attention.v_quantizer,
        ):
            self.assertEqual(tuple(quantizer.scale.shape), (3,))
            self.assertTrue(torch.isfinite(quantizer.scale).all())
            self.assertTrue((quantizer.scale > 0).all())
        self.assertTrue(attention.softmax_quantizer.q_initialized.item())
        self.assertLessEqual(
            int(attention.softmax_quantizer.q.item()),
            attention.softmax_quantizer.q_min + 7,
        )
        self.assertTrue(torch.isfinite(model(inputs)).all())

    def test_output_aware_post_gelu_searches_range_q_and_weight(self):
        torch.manual_seed(5)
        module = QLinear(
            nn.Linear(6, 4),
            w_num_bits=4,
            x_num_bits=4,
            w_quantizer=LSQ_quantizer,
            x_quantizer=PostGeluAdaLog_quantizer,
            w_initializer=uniMSE_initializer,
            x_initializer=AdaLogMSE_initializer,
            w_qmode="channel_wise",
            x_qmode="layer_wise",
            w_bias=True,
            x_bias=False,
            x_initializer_act="straight_through",
        )
        raw_input = nn.functional.gelu(torch.randn(4, 3, 6))
        raw_output = nn.functional.linear(
            raw_input,
            module.weight,
            module.bias,
        )

        module.calibrate_output_aware(
            raw_input,
            raw_output,
            tiny_output_search(),
        )

        self.assertTrue(module.x_quantizer.q_initialized.item())
        self.assertLessEqual(
            int(module.x_quantizer.q.item()),
            module.x_quantizer.q_min + 7,
        )
        self.assertTrue((module.x_quantizer.scale > 0).all())
        self.assertTrue((module.w_quantizer.scale > 0).all())

    def test_output_aware_conv_searches_weight_against_output(self):
        torch.manual_seed(6)
        conv = QConv2d(
            nn.Conv2d(2, 3, kernel_size=3, padding=1),
            w_num_bits=4,
            x_num_bits=8,
            w_quantizer=LSQ_quantizer,
            x_quantizer=LSQ_quantizer,
            w_initializer=uniMSE_initializer,
            x_initializer=uniMSE_initializer,
            w_qmode="channel_wise",
            x_qmode="layer_wise",
            w_bias=True,
            x_bias=False,
            first_layer=True,
        )
        model = nn.Sequential(conv)
        inputs = torch.randn(4, 2, 5, 5)
        loader = DataLoader(
            TensorDataset(inputs, torch.zeros(4, dtype=torch.long)),
            batch_size=2,
            shuffle=False,
        )

        summary = AdaLogRawCalibrator(
            model,
            loader,
            device="cpu",
            num_batches=2,
            reparameterize=False,
            output_search=tiny_output_search(),
        ).calibrate()

        self.assertTrue(summary["output_aware_fpcs"])
        self.assertTrue((conv.x_quantizer.scale > 0).all())
        self.assertTrue((conv.w_quantizer.scale > 0).all())
        self.assertTrue(torch.isfinite(model(inputs)).all())


if __name__ == "__main__":
    unittest.main()
