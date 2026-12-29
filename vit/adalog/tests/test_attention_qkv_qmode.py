import unittest

import torch

from src.initializer.mse_init import uniMSE_initializer
from src.quantizer.module_quantization import QAttention
from src.quantizer.nonuniform import PostSoftmaxAdaLog_quantizer
from src.quantizer.uniform.lsq import LSQ_quantizer
from src.utils import ptq_utils


Attention = ptq_utils.resolve_timm_attention()


class AttentionQKVQModeTest(unittest.TestCase):
    def _make_attention(self, qmode):
        module = Attention(dim=24, num_heads=3)
        return QAttention(
            module,
            w_num_bits=4,
            x_num_bits=4,
            x_quantizer=LSQ_quantizer,
            softmax_quantizer=PostSoftmaxAdaLog_quantizer,
            x_qmode="layer_wise",
            attention_qkv_qmode=qmode,
            x_bias=True,
        )

    def test_head_wise_qkv_keeps_softmax_layer_wise(self):
        attention = self._make_attention("head_wise")

        for quantizer in (
            attention.q_quantizer,
            attention.k_quantizer,
            attention.v_quantizer,
        ):
            self.assertEqual(quantizer.qmode, "channel_wise")
            self.assertEqual(quantizer.num_Qparms, attention.num_heads)
            self.assertEqual(tuple(quantizer.scale.shape), (3,))
            self.assertEqual(
                tuple(quantizer.reshape_Qparams(quantizer.scale, (2, 3, 5, 8)).shape),
                (1, 3, 1, 1),
            )

        self.assertEqual(attention.softmax_quantizer.qmode, "layer_wise")
        self.assertEqual(tuple(attention.softmax_quantizer.scale.shape), (1,))

    def test_layer_wise_is_backward_compatible(self):
        attention = self._make_attention("layer_wise")

        for quantizer in (
            attention.q_quantizer,
            attention.k_quantizer,
            attention.v_quantizer,
        ):
            self.assertEqual(quantizer.qmode, "layer_wise")
            self.assertEqual(tuple(quantizer.scale.shape), (1,))

    def test_unspecified_qmode_preserves_channel_wise_behavior(self):
        module = Attention(dim=24, num_heads=3)
        attention = QAttention(
            module,
            w_num_bits=4,
            x_num_bits=4,
            x_quantizer=LSQ_quantizer,
            x_qmode="channel_wise",
            attention_qkv_qmode=None,
        )

        self.assertEqual(attention.attention_qkv_qmode, "head_wise")
        self.assertEqual(attention.q_quantizer.qmode, "channel_wise")
        self.assertEqual(tuple(attention.q_quantizer.scale.shape), (3,))

    def test_invalid_qmode_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "attention_qkv_qmode"):
            self._make_attention("token_wise")

    def test_head_wise_quantizer_broadcasts_over_tokens(self):
        attention = self._make_attention("head_wise")
        quantizer = attention.q_quantizer
        quantizer.scale.data.copy_(torch.tensor([1.0, 2.0, 4.0]))
        x = torch.full((2, 3, 5, 8), 1.4)

        actual = quantizer(x, x.numel(), init_state=True)

        self.assertEqual(tuple(actual.shape), tuple(x.shape))
        torch.testing.assert_close(actual[:, 0], torch.ones_like(actual[:, 0]))
        torch.testing.assert_close(actual[:, 1], torch.full_like(actual[:, 1], 2.0))
        torch.testing.assert_close(actual[:, 2], torch.zeros_like(actual[:, 2]))

    def test_head_wise_qkv_is_initialized_per_head(self):
        attention = self._make_attention("head_wise")
        quantizer = attention.q_quantizer
        x = torch.randn(2, 3, 5, 8)
        x[:, 1].mul_(2.0)
        x[:, 2].mul_(4.0)

        uniMSE_initializer(
            x,
            quantizer,
            ddp=False,
            bias=True,
            activation="straight_through",
            mode="rough",
        )
        quantizer.set_init_scale_bias_to_Qparms()
        actual = quantizer(x, x.numel(), init_state=True)

        self.assertEqual(tuple(quantizer.init_scale.shape), (3,))
        self.assertTrue(torch.isfinite(quantizer.scale).all())
        self.assertTrue((quantizer.scale > 0).all())
        self.assertEqual(tuple(actual.shape), tuple(x.shape))


if __name__ == "__main__":
    unittest.main()
