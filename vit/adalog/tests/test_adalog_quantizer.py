import math
import unittest

import torch

from src import get_initializer, get_quantizer
from src.initializer.adalog_init import AdaLogMSE_initializer
from src.quantizer.nonuniform import (
    PostGeluAdaLog_quantizer,
    PostSoftmaxAdaLog_quantizer,
)
from src.utils import bit_opt


def reference_adalog(x, scale, q, num_bits, shift=0.0):
    n_levels = 2 ** (num_bits - 1)
    scaled = ((x + shift) / scale).clamp(min=1e-15, max=1.0)
    code = torch.round(-scaled.log2() * 37.0 / q)
    mask = code < 2 * n_levels
    code = code.clamp(0, 2 * n_levels - 1).long()

    table1 = []
    table2 = []
    denominator = 4 * n_levels - 2
    for i in range(2 * n_levels):
        table1.append(math.floor(i * q / 37.0))
        value = round(2 ** (-((q * i) % 37.0) / 37.0) * denominator)
        table2.append(value / denominator)

    table1 = torch.tensor(table1, dtype=x.dtype, device=x.device)
    table2 = torch.tensor(table2, dtype=x.dtype, device=x.device)
    dequant = torch.pow(2.0, -table1[code]) * table2[code] * scale
    return dequant * mask - shift


class AdaLogQuantizerTest(unittest.TestCase):
    def test_registry(self):
        self.assertIs(
            get_quantizer("PostSoftmaxAdaLog_quantizer"),
            PostSoftmaxAdaLog_quantizer,
        )
        self.assertIs(
            get_quantizer("PostGeluAdaLog_quantizer"),
            PostGeluAdaLog_quantizer,
        )
        self.assertIs(
            get_initializer("AdaLogMSE_initializer"),
            AdaLogMSE_initializer,
        )

    def test_post_softmax_matches_reference_lookup(self):
        quantizer = PostSoftmaxAdaLog_quantizer(
            4, "activation", None, False, False, "layer_wise"
        )
        quantizer.set_adalog_q(41)
        quantizer.eval()
        x = torch.tensor([0.0, 1e-4, 0.01, 0.1, 0.5, 1.0])

        actual = quantizer(x, x.numel(), init_state=True)
        expected = reference_adalog(x, scale=1.0, q=41, num_bits=4)
        torch.testing.assert_close(actual, expected)

    def test_training_path_matches_exact_adalog_and_has_gradient(self):
        quantizer = PostSoftmaxAdaLog_quantizer(
            4, "activation", None, False, False, "layer_wise"
        )
        quantizer.set_adalog_q(41)
        quantizer.train()
        x = torch.tensor([0.01, 0.1, 0.5, 1.0], requires_grad=True)

        actual = quantizer(x, x.numel(), init_state=True)
        scaled = x.clamp(min=1e-15, max=1.0)
        raw_code = -scaled.log2() * 37.0 / 41.0
        code = (raw_code.round() - raw_code).detach() + raw_code
        expected = torch.pow(2.0, -code * 41.0 / 37.0)
        torch.testing.assert_close(actual, expected)

        actual.sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all())

    def test_log2_special_case_and_underflow(self):
        quantizer = PostSoftmaxAdaLog_quantizer(
            4, "activation", None, False, False, "layer_wise"
        )
        quantizer.set_adalog_q(37)
        quantizer.eval()
        x = torch.tensor([1.0, 0.5, 0.25, 2.0**-15, 2.0**-16])
        expected = torch.tensor([1.0, 0.5, 0.25, 2.0**-15, 0.0])
        torch.testing.assert_close(
            quantizer(x, x.numel(), init_state=True), expected
        )

    def test_post_gelu_shift_and_initializer_scale_conversion(self):
        quantizer = PostGeluAdaLog_quantizer(
            4, "activation", None, False, False, "layer_wise"
        )
        quantizer.set_init_scale(torch.tensor([0.1]))
        quantizer.set_init_Qbias(torch.tensor([0.0]))
        quantizer.set_init_scale_bias_to_Qparms()

        self.assertAlmostEqual(quantizer.scale.item(), 1.5)
        self.assertAlmostEqual(
            quantizer.Qbias.item(), PostGeluAdaLog_quantizer.input_shift
        )

        quantizer.set_adalog_q(43)
        quantizer.eval()
        x = torch.tensor([-PostGeluAdaLog_quantizer.input_shift, 0.0, 1.0])
        actual = quantizer(x, x.numel(), init_state=True)
        expected = reference_adalog(
            x,
            scale=1.5,
            q=43,
            num_bits=4,
            shift=PostGeluAdaLog_quantizer.input_shift,
        )
        torch.testing.assert_close(actual, expected)

    def test_q_search_only_runs_in_initializer_and_never_worsens_mse(self):
        quantizer = PostSoftmaxAdaLog_quantizer(
            3, "activation", None, False, False, "layer_wise"
        )
        quantizer.eval()
        x = torch.softmax(torch.linspace(-8.0, 3.0, 4096), dim=0)

        # Quantizer.forward must not initialize q, regardless of init_state.
        baseline = quantizer(x, x.numel(), init_state=False)
        baseline_mse = (baseline - x).square().mean()
        self.assertFalse(quantizer.q_initialized.item())
        self.assertEqual(quantizer.q.item(), quantizer.default_q)

        AdaLogMSE_initializer(
            x,
            quantizer,
            ddp=False,
            bias=False,
            activation="straight_through",
        )
        quantizer.set_init_scale_bias_to_Qparms()
        calibrated = quantizer(x, x.numel(), init_state=True)
        calibrated_mse = (calibrated - x).square().mean()

        self.assertTrue(quantizer.q_initialized.item())
        self.assertGreaterEqual(quantizer.q.item(), quantizer.q_min)
        self.assertLessEqual(quantizer.q.item(), quantizer.q_max)
        self.assertLessEqual(calibrated_mse.item(), baseline_mse.item() + 1e-12)

    def test_q_is_checkpointed(self):
        quantizer = PostSoftmaxAdaLog_quantizer(
            4, "activation", None, False, False, "layer_wise"
        )
        quantizer.set_adalog_q(73)
        state = quantizer.state_dict()

        restored = PostSoftmaxAdaLog_quantizer(
            4, "activation", None, False, False, "layer_wise"
        )
        restored.load_state_dict(state)
        self.assertEqual(restored.q.item(), 73)
        self.assertTrue(restored.q_initialized.item())

    def test_q_is_saved_in_bit_selection_scale_cache(self):
        quantizer = PostSoftmaxAdaLog_quantizer(
            4, "activation", None, False, False, "layer_wise"
        )
        quantizer.set_adalog_q(73)
        state = {}
        bit_opt._save_adalog_state(quantizer, state, "softmax")

        quantizer.set_adalog_q(11)
        bit_opt._load_adalog_state(quantizer, state, "softmax")
        self.assertEqual(quantizer.q.item(), 73)
        self.assertTrue(quantizer.q_initialized.item())

        bit_opt._load_adalog_state(quantizer, {}, "softmax")
        self.assertEqual(quantizer.q.item(), quantizer.default_q)

    def test_reset_exports_adalog_range_and_reenables_q_search(self):
        quantizer = PostGeluAdaLog_quantizer(
            4, "activation", None, False, False, "layer_wise"
        )
        quantizer.scale.data.fill_(1.5)
        quantizer.set_adalog_q(73)

        bit_opt._copy_current_quantizer_to_init(quantizer)
        self.assertAlmostEqual(quantizer.init_scale.item(), 0.1)
        self.assertFalse(quantizer.q_initialized.item())


if __name__ == "__main__":
    unittest.main()
