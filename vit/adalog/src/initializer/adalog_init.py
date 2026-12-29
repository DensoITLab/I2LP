"""Initializers for AdaLog post-Softmax and post-GELU quantizers."""

import math

import torch

from . import INITIALISER_REGISTRY
from .mse_init import uniMSE_initializer


MAX_SEARCH_SAMPLES = 65536


def _sample_flattened(x, max_samples):
    sample = x.detach().reshape(-1)
    if sample.numel() > max_samples:
        stride = math.ceil(sample.numel() / max_samples)
        sample = sample[::stride][:max_samples]
    return sample.float().unsqueeze(0)


def _adalog_range_from_init(quantizer):
    if quantizer.fixed_unit_scale:
        return torch.ones_like(quantizer.scale)
    return quantizer._range_from_initializer(quantizer.init_scale)


@INITIALISER_REGISTRY.register()
@torch.no_grad()
def AdaLogMSE_initializer(
    xorg,
    quantizer,
    ddp,
    bias,
    activation=None,
    mode="rough",
):
    """Initialize AdaLog range and logarithmic base using activation MSE.

    The surrounding QModule decides when this function runs through its
    ``x_init_state``.  Post-Softmax keeps AdaLog's unit range, while post-GELU
    obtains its range from the repository's existing uniform MSE initializer.
    The integer logarithmic-base parameter ``q`` is then selected by evaluating
    the AdaLog lookup-table reconstruction error.
    """
    required = (
        "q_min",
        "q_max",
        "set_adalog_q",
        "_quantize_shifted",
        "_range_from_initializer",
    )
    if any(not hasattr(quantizer, name) for name in required):
        raise TypeError(
            "AdaLogMSE_initializer requires an AdaLog activation quantizer."
        )
    if quantizer.mode != "activation":
        raise ValueError("AdaLogMSE_initializer only supports activations.")
    if quantizer.qmode != "layer_wise":
        raise NotImplementedError(
            "AdaLogMSE_initializer currently supports layer-wise quantization only."
        )

    if quantizer.fixed_unit_scale:
        quantizer.set_init_scale(torch.ones_like(quantizer.scale))
        quantizer.set_init_Qbias(torch.zeros_like(quantizer.Qbias))
    else:
        # Preserve the repository's existing range initialization behavior.
        uniMSE_initializer(
            xorg,
            quantizer,
            ddp,
            bias,
            activation=activation,
            mode=mode,
        )

    # The generic initializers may update their range over several calibration
    # batches.  Keep AdaLog's discrete q search once per initialization session,
    # as indicated by reset_adaptive_state(), rather than repeating the costly
    # exhaustive search for every batch.
    if bool(quantizer.q_initialized):
        return

    sample = _sample_flattened(xorg, MAX_SEARCH_SAMPLES)
    shift = quantizer.Qbias.detach().float().reshape(1, 1)
    scale = (
        _adalog_range_from_init(quantizer)
        .detach()
        .float()
        .clamp_min(1e-8)
        .reshape(1, 1)
    )
    candidates = torch.arange(
        quantizer.q_min,
        quantizer.q_max + 1,
        device=sample.device,
        dtype=sample.dtype,
    ).reshape(-1, 1)

    shifted = sample + shift
    dequant = quantizer._quantize_shifted(
        shifted,
        scale,
        candidates,
        use_ste=False,
    )
    losses = (dequant - shift - sample).square().mean(dim=1)

    if (
        ddp
        and torch.distributed.is_available()
        and torch.distributed.is_initialized()
    ):
        torch.distributed.all_reduce(losses, op=torch.distributed.ReduceOp.SUM)

    best_q = int(candidates[losses.argmin()].item())
    quantizer.set_adalog_q(best_q)
