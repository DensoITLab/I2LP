"""AdaLog activation quantizers for post-Softmax and post-GELU tensors.

The quantization rule follows the AdaLog implementation used by LampQ:

    code = round(-log2(x / scale) * r / q)
    dequant = 2 ** (-code * q / r) * scale

where ``r`` is fixed to 37 and the integer ``q`` selects the adaptive
logarithmic base.  The inference path uses the same quantized lookup-table
approximation as the reference implementation.
"""

import torch
import torch.nn as nn

from .. import QUANTIZER_REGISTRY
from ..module_quantization import _BaseQuantizer


def _round_ste(x):
    return (x.round() - x).detach() + x


class _AdaLogActivationQuantizer(_BaseQuantizer):
    """Common implementation for the two AdaLog activation distributions."""

    r = 37.0
    q_min = 10
    # The official implementation evaluates ``eq_n=128`` integer bases
    # starting at 10 (the effective candidates are 10..137).
    q_max = 137
    default_q = 37
    eps = 1e-15
    input_shift = 0.0
    fixed_unit_scale = False

    def activation_params_set(self, num_bits, is_first_layer, bias, qmode, **kwargs):
        if qmode != "layer_wise":
            raise NotImplementedError(
                f"{self.__class__.__name__} currently supports layer-wise activation "
                "quantization only."
            )

        self.Qn = 0
        self.Qp = 2**num_bits - 1
        self.Qtype = "Asymmetric"
        self.is_weight = False
        self.scale = nn.Parameter(torch.ones(self.num_Qparms))

        if "q" not in self._buffers:
            self.register_buffer("q", torch.tensor([self.default_q], dtype=torch.long))
        else:
            self.q.fill_(self.default_q)
        if "q_initialized" not in self._buffers:
            self.register_buffer("q_initialized", torch.tensor(False))
        else:
            self.q_initialized.fill_(False)

        # Qbias is the fixed/learnable shift.  Reusing Qbias keeps the
        # repository's scale-bias serialization compatible with post-GELU.
        self.Qbias.data.fill_(float(self.input_shift))

    def weight_params_set(self, num_bits, is_first_layer, bias, qmode, **kwargs):
        raise NotImplementedError(
            f"{self.__class__.__name__} is an activation-only quantizer."
        )

    @property
    def n_levels(self):
        # AdaLog uses codes [0, 2 * n_levels - 1].
        return 2 ** (self.num_bits - 1)

    def _effective_q(self, q=None):
        q = self.q if q is None else q
        return q.round().clamp(self.q_min, self.q_max)

    def set_adalog_q(self, q):
        """Set the integer AdaLog base parameter and mark it initialized."""
        q = int(q)
        if not self.q_min <= q <= self.q_max:
            raise ValueError(f"q must be in [{self.q_min}, {self.q_max}], got {q}")
        with torch.no_grad():
            self.q.fill_(q)
            self.q_initialized.fill_(True)

    def reset_adaptive_state(self):
        """Request a new q search on the next AdaLog initializer call."""
        self.q_initialized.fill_(False)

    def set_init_from_current(self):
        """Export the AdaLog range in the step-size convention of initializers."""
        if self.fixed_unit_scale:
            init_scale = self.scale.detach().clone()
        else:
            init_scale = self.scale.detach().clone() / max(self.Qp, 1)
        self.init_scale = init_scale
        self.init_Qbias = torch.zeros_like(self.Qbias)

    def _range_from_initializer(self, init_scale):
        if self.fixed_unit_scale:
            return torch.ones_like(self.scale)
        return init_scale.detach().reshape_as(self.scale) * max(self.Qp, 1)

    def set_init_scale_bias_to_Qparms(self):
        if self.init_scale is None:
            raise RuntimeError("AdaLog scale initialization has not been run.")
        scale = self._range_from_initializer(self.init_scale).clamp_min(1e-8)
        with torch.no_grad():
            self.scale.copy_(scale)
            self.Qbias.fill_(float(self.input_shift))

    def _lookup_dequantize(self, code, q, scale):
        """Apply the integer/mantissa lookup tables used by AdaLog inference."""
        q = self._effective_q(q).to(dtype=code.dtype).reshape(-1, 1)
        table_code = torch.arange(
            self.Qp + 1,
            device=code.device,
            dtype=code.dtype,
        ).reshape(1, -1)
        exponent = torch.floor(table_code * q / self.r)
        remainder = torch.remainder(table_code * q, self.r)
        denominator = float(4 * self.n_levels - 2)
        mantissa = torch.round(
            torch.pow(2.0, -remainder / self.r) * denominator
        ) / denominator
        table = torch.pow(2.0, -exponent) * mantissa

        if table.shape[0] == 1:
            dequant = table[0][code.long()]
        else:
            # q calibration evaluates one code tensor per q candidate.
            flat_code = code.long().reshape(table.shape[0], -1)
            dequant = table.gather(1, flat_code).reshape_as(code)
        return dequant * scale

    def _quantize_shifted(self, shifted_x, scale, q, use_ste):
        scaled_x = (shifted_x / scale).clamp(min=self.eps, max=1.0)
        raw_code = -scaled_x.log2() * self.r / q
        code = _round_ste(raw_code) if use_ste else torch.round(raw_code)
        mask = code <= self.Qp
        code = code.clamp(0, self.Qp)

        if use_ste:
            dequant = torch.pow(2.0, -code * q / self.r) * scale
        else:
            dequant = self._lookup_dequantize(code, q, scale)
        return dequant * mask.to(dequant.dtype)

    def forward(self, x, num_elements, init_state=False):
        if self.num_bits == 32:
            return x

        shape = x.size()
        scale = self.reshape_Qparams(self.scale.clamp_min(1e-8), shape)
        shift = self.reshape_Qparams(self.Qbias, shape)
        q = self._effective_q()
        use_ste = self.training and torch.is_grad_enabled()

        shifted_dequant = self._quantize_shifted(x + shift, scale, q, use_ste)
        return shifted_dequant - shift

    def __repr__(self):
        return (
            f"{self.__class__.__name__}(num_bits={self.num_bits}, "
            f"q={int(self._effective_q().item())}, r={int(self.r)}, "
            f"scale={self.scale.detach().flatten().tolist()}, "
            f"shift={self.Qbias.detach().flatten().tolist()})"
        )


@QUANTIZER_REGISTRY.register()
class PostSoftmaxAdaLog_quantizer(_AdaLogActivationQuantizer):
    """AdaLog quantizer for non-negative post-Softmax probabilities."""

    fixed_unit_scale = True
    input_shift = 0.0


@QUANTIZER_REGISTRY.register()
class PostGeluAdaLog_quantizer(_AdaLogActivationQuantizer):
    """Shifted AdaLog quantizer for values immediately after GELU."""

    # Absolute minimum of GELU used by the AdaLog reference implementation.
    input_shift = 0.16997124254703522
