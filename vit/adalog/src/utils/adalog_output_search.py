"""Output-aware FPCS calibration used by the AdaLog raw calibration path.

The implementation mirrors the search order of the official AdaLog code while
using this repository's quantizer parameter convention (``scale`` and
``Qbias``):

* ordinary Linear modules first initialize weight/activation ranges with
  tensor reconstruction, then alternate output-aware weight and activation
  searches;
* post-GELU Linear modules jointly search the AdaLog range/base and the
  quantized weight against the Linear output;
* Attention calibrates Q/K against ``Q @ K.T`` and post-Softmax/V against
  ``attention @ V``.

All searches are local to one module and consume cached raw tensors supplied by
``AdaLogRawCalibrator``.  Existing initializers remain the fallback path.
"""

from dataclasses import dataclass
import logging
from typing import Callable, Mapping

import torch
import torch.nn.functional as F


logger = logging.getLogger("I2LP.AdaLogOutputSearch")


@dataclass(frozen=True)
class OutputAwareSearchConfig:
    """Configuration for official-style AdaLog output reconstruction."""

    enabled: bool = False
    eq_n: int = 128
    search_rounds: int = 3
    fpcs_steps: int = 6
    fpcs_width: int = 16
    parallel_candidates: int = 8
    calibration_batch_size: int = 32
    post_gelu_base_candidates: int = 8
    post_gelu_scale_candidates: int = 16
    post_gelu_fpcs_width: int = 32

    @classmethod
    def from_mapping(cls, values=None):
        if values is None:
            return cls()
        if isinstance(values, cls):
            return values
        if not isinstance(values, Mapping):
            raise TypeError(
                "Output-aware search configuration must be a mapping or "
                f"OutputAwareSearchConfig, got {type(values)!r}."
            )
        known = {
            field_name: values[field_name]
            for field_name in cls.__dataclass_fields__
            if field_name in values
        }
        config = cls(**known)
        config.validate()
        return config

    def validate(self):
        positive = (
            "eq_n",
            "search_rounds",
            "fpcs_steps",
            "fpcs_width",
            "parallel_candidates",
            "calibration_batch_size",
            "post_gelu_base_candidates",
            "post_gelu_scale_candidates",
            "post_gelu_fpcs_width",
        )
        for name in positive:
            if int(getattr(self, name)) < 1:
                raise ValueError(f"{name} must be positive.")


def _is_adalog_quantizer(quantizer):
    return (
        quantizer is not None
        and hasattr(quantizer, "_quantize_shifted")
        and hasattr(quantizer, "set_adalog_q")
        and hasattr(quantizer, "q_min")
        and hasattr(quantizer, "q_max")
    )


def _quantizer_axis(quantizer, tensor_or_shape):
    tensor_shape = (
        tuple(tensor_or_shape.shape)
        if torch.is_tensor(tensor_or_shape)
        else tuple(tensor_or_shape)
    )
    tensor_ndim = len(tensor_shape)
    if quantizer.qmode == "layer_wise":
        return None
    if quantizer.is_weight:
        return 0
    layer_type = getattr(quantizer, "layer_type", None)
    if layer_type == "Linear":
        return tensor_ndim - 1
    if layer_type == "Conv2d":
        return 1
    if layer_type == "Attention":
        return 1 if tensor_ndim == 4 else tensor_ndim - 1
    raise ValueError(
        f"Unsupported channel-wise tensor for layer_type={layer_type!r}, "
        f"shape={tensor_shape}."
    )


def _channel_matrix(tensor, quantizer):
    """Return one flattened row per quantization-parameter group."""
    axis = _quantizer_axis(quantizer, tensor)
    if axis is None:
        return tensor.reshape(1, -1)
    order = [axis] + [dim for dim in range(tensor.ndim) if dim != axis]
    return tensor.permute(order).contiguous().reshape(tensor.shape[axis], -1)


def _reshape_candidate_params(values, quantizer, tensor_shape):
    """Broadcast ``[candidate, parameter]`` values over a tensor."""
    if values.ndim != 2:
        raise ValueError(f"Expected [candidate, parameter], got {values.shape}.")
    candidate_count, parameter_count = values.shape
    axis = _quantizer_axis(quantizer, tensor_shape)
    shape = [candidate_count] + [1] * len(tensor_shape)
    if axis is not None:
        if parameter_count != tensor_shape[axis]:
            raise ValueError(
                f"Parameter count {parameter_count} does not match axis "
                f"{axis} of shape {tuple(tensor_shape)}."
            )
        shape[axis + 1] = parameter_count
    elif parameter_count != 1:
        raise ValueError(
            f"Layer-wise quantization expects one parameter, got "
            f"{parameter_count}."
        )
    return values.reshape(shape)


def _uniform_quantize_candidates(tensor, quantizer, scales, zero_points):
    """Fake-quantize one tensor for multiple scale/zero-point candidates."""
    scales = scales.transpose(0, 1).contiguous()
    zero_points = zero_points.transpose(0, 1).contiguous()
    scale = _reshape_candidate_params(scales, quantizer, tensor.shape)
    zero_point = _reshape_candidate_params(
        zero_points,
        quantizer,
        tensor.shape,
    )
    qbias = (float(quantizer.Qn) - zero_point) * scale
    quantized = torch.round((tensor.unsqueeze(0) - qbias) / scale)
    quantized = quantized.clamp(-quantizer.Qn, quantizer.Qp)
    return quantized * scale + qbias


def _uniform_quantize_current(tensor, quantizer):
    if quantizer is None or quantizer.num_bits == 32:
        return tensor
    return quantizer(tensor, tensor.numel(), init_state=True)


def _adalog_quantize_candidates(tensor, quantizer, scales, q_values):
    scales = scales.reshape(-1)
    q_values = q_values.reshape(-1)
    candidate_count = scales.numel()
    shape = [candidate_count] + [1] * tensor.ndim
    scale = scales.reshape(shape)
    q_value = q_values.reshape(shape)
    shift = quantizer.Qbias.detach().reshape(
        [1] + [1] * tensor.ndim
    ).to(tensor.device)
    shifted = tensor.unsqueeze(0) + shift
    dequant = quantizer._quantize_shifted(
        shifted,
        scale,
        q_value,
        use_ste=False,
    )
    return dequant - shift


def _set_uniform_params(quantizer, scales, zero_points):
    scales = scales.detach().reshape_as(quantizer.scale).clamp_min(1e-8)
    zero_points = zero_points.detach().reshape_as(quantizer.scale)
    qbias = (float(quantizer.Qn) - zero_points) * scales
    with torch.no_grad():
        quantizer.scale.copy_(scales)
        quantizer.Qbias.copy_(qbias.reshape_as(quantizer.Qbias))
    quantizer.init_scale = scales.detach().clone()
    quantizer.init_Qbias = qbias.detach().clone()


def _set_adalog_params(quantizer, scale, q_value):
    scale = scale.detach().reshape_as(quantizer.scale).clamp_min(1e-8)
    with torch.no_grad():
        quantizer.scale.copy_(scale)
    quantizer.set_adalog_q(int(q_value))
    quantizer.set_init_from_current()


def _uniform_candidates(
    tensor,
    quantizer,
    eq_n,
    max_zero_points=None,
):
    """Build AdaLog's percentile/zero-point candidate grid."""
    matrix = _channel_matrix(tensor, quantizer).float()
    percentiles = torch.tensor([0.9, 1.0], device=matrix.device)
    uppers = torch.quantile(matrix, percentiles, dim=-1).transpose(0, 1)
    lowers = torch.quantile(
        matrix,
        1.0 - percentiles,
        dim=-1,
    ).transpose(0, 1)
    range_low = (uppers[:, 0] - lowers[:, 0]).clamp_min(1e-8)
    range_high = (uppers[:, 1] - lowers[:, 1]).clamp_min(1e-8)

    if quantizer.bias:
        zero_point_limit = (
            2 ** (quantizer.num_bits - 1)
            if quantizer.is_weight
            else 2 ** quantizer.num_bits
        )
        num_zero_points = min(16, zero_point_limit)
        if max_zero_points is not None:
            num_zero_points = min(num_zero_points, max_zero_points)
        num_zero_points = min(num_zero_points, max(1, eq_n // 2))
    else:
        num_zero_points = 1
    num_scales = max(2, eq_n // num_zero_points)
    scale_factors = torch.linspace(
        0.0,
        1.0,
        steps=num_scales,
        device=matrix.device,
    )
    ranges = range_low[:, None] + (
        range_high - range_low
    )[:, None] * scale_factors[None, :]
    scales_one_zp = (
        ranges / float(quantizer.Qp + quantizer.Qn)
    ).clamp_min(1e-8)

    if quantizer.bias:
        # ``zero_points`` use the reference implementation's unsigned-code
        # convention.  They are converted to this repository's additive
        # Qbias in _set_uniform_params/_uniform_quantize_candidates.  For an
        # asymmetric LSQ activation Qn is 0, but AdaLog still centers its
        # zero-point candidates at n_levels=2**(bits-1), not at Qn.
        center = 2 ** (quantizer.num_bits - 1)
        start = center - num_zero_points // 2
        zero_point_values = torch.arange(
            start,
            start + num_zero_points,
            device=matrix.device,
            dtype=scales_one_zp.dtype,
        )
    else:
        zero_point_values = torch.tensor(
            [float(quantizer.Qn)],
            device=matrix.device,
        )

    scales = scales_one_zp.repeat(1, num_zero_points)
    zero_points = zero_point_values.repeat_interleave(
        num_scales
    ).reshape(1, -1).repeat(matrix.shape[0], 1)
    return scales, zero_points


def _initialize_uniform_penultimate(
    tensor,
    quantizer,
    eq_n,
    max_zero_points=None,
):
    """Use the reference implementation's initial ``[-2]`` candidate."""
    scales, zero_points = _uniform_candidates(
        tensor,
        quantizer,
        eq_n,
        max_zero_points=max_zero_points,
    )
    index = -2 if scales.shape[1] > 1 else -1
    _set_uniform_params(
        quantizer,
        scales[:, index],
        zero_points[:, index],
    )


def _gather_top_candidates(values, indices):
    # values: [parameter, candidate], indices: [topk, parameter]
    return torch.gather(values, 1, indices.transpose(0, 1))


def _fpcs_search(
    scales,
    zero_points,
    evaluator: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    config,
    width=None,
):
    """Run Fast Progressive Combining Search.

    ``evaluator`` returns a ``[candidate, parameter]`` loss tensor.
    """
    width = config.fpcs_width if width is None else width
    candidate_count = scales.shape[1]
    width = min(int(width), candidate_count)
    if candidate_count > 1:
        delta = (scales[:, 1] - scales[:, 0]).abs().clamp_min(1e-8)
    else:
        delta = (scales[:, 0].abs() * 0.1).clamp_min(1e-8)

    losses = evaluator(scales, zero_points)
    if losses.shape != (candidate_count, scales.shape[0]):
        raise RuntimeError(
            "FPCS evaluator returned shape "
            f"{tuple(losses.shape)}, expected "
            f"{(candidate_count, scales.shape[0])}."
        )
    indices = torch.topk(
        losses,
        k=width,
        dim=0,
        largest=False,
    ).indices
    top_scales = _gather_top_candidates(scales, indices)
    top_zero_points = _gather_top_candidates(zero_points, indices)

    remaining = config.fpcs_steps - 1
    while remaining > 0:
        new_count = max(2, config.eq_n // max(width, 1))
        offsets = (
            torch.linspace(
                0.0,
                1.0,
                steps=new_count,
                device=scales.device,
            )
            - 0.5
        )
        refined = (
            top_scales.unsqueeze(-1)
            + delta[:, None, None] * offsets[None, None, :]
        ).reshape(scales.shape[0], -1).clamp_min(1e-8)
        refined_zero_points = top_zero_points.repeat_interleave(
            new_count,
            dim=1,
        )
        delta = delta / (new_count - 0.5)
        losses = evaluator(refined, refined_zero_points)
        next_width = 1 if remaining == 1 else width
        next_width = min(next_width, refined.shape[1])
        indices = torch.topk(
            losses,
            k=next_width,
            dim=0,
            largest=False,
        ).indices
        top_scales = _gather_top_candidates(refined, indices)
        top_zero_points = _gather_top_candidates(
            refined_zero_points,
            indices,
        )
        remaining -= 1
    return top_scales[:, 0], top_zero_points[:, 0]


def _self_uniform_losses(tensor, quantizer, config):
    parameter_count = quantizer.scale.numel()

    def evaluate(scales, zero_points):
        candidate_count = scales.shape[1]
        losses = torch.zeros(
            candidate_count,
            parameter_count,
            device=tensor.device,
        )
        for start in range(0, candidate_count, config.parallel_candidates):
            end = min(candidate_count, start + config.parallel_candidates)
            quantized = _uniform_quantize_candidates(
                tensor,
                quantizer,
                scales[:, start:end],
                zero_points[:, start:end],
            )
            diff = (quantized - tensor.unsqueeze(0)).square()
            axis = _quantizer_axis(quantizer, tensor)
            if axis is None:
                current = diff.reshape(end - start, -1).mean(dim=1, keepdim=True)
            else:
                channel_axis = axis + 1
                reduce_dims = [
                    dim
                    for dim in range(1, diff.ndim)
                    if dim != channel_axis
                ]
                current = diff.mean(dim=reduce_dims)
            losses[start:end] = current
        return losses

    return evaluate


def _initialize_uniform_fpcs(tensor, quantizer, config):
    scales, zero_points = _uniform_candidates(tensor, quantizer, config.eq_n)
    best_scale, best_zero_point = _fpcs_search(
        scales,
        zero_points,
        _self_uniform_losses(tensor, quantizer, config),
        config,
    )
    _set_uniform_params(quantizer, best_scale, best_zero_point)


def _conv_weight_evaluator(
    module,
    raw_input,
    raw_output,
    weight,
    bias,
    config,
):
    output_channels = weight.shape[0]
    parameter_count = module.w_quantizer.scale.numel()

    def evaluate(scales, zero_points):
        candidate_count = scales.shape[1]
        losses = torch.zeros(
            candidate_count,
            parameter_count,
            device=weight.device,
        )
        counts = torch.zeros_like(losses)
        for batch_start in range(
            0, raw_input.shape[0], config.calibration_batch_size
        ):
            batch_end = min(
                raw_input.shape[0],
                batch_start + config.calibration_batch_size,
            )
            x = raw_input[batch_start:batch_end]
            target = raw_output[batch_start:batch_end]
            x_quant = _uniform_quantize_current(x, module.x_quantizer)
            for start in range(
                0, candidate_count, config.parallel_candidates
            ):
                end = min(
                    candidate_count,
                    start + config.parallel_candidates,
                )
                candidate_weights = _uniform_quantize_candidates(
                    weight,
                    module.w_quantizer,
                    scales[:, start:end],
                    zero_points[:, start:end],
                )
                current_count = end - start
                if module.groups == 1:
                    packed_weight = candidate_weights.reshape(
                        current_count * output_channels,
                        *weight.shape[1:],
                    )
                    packed_bias = (
                        bias.repeat(current_count)
                        if bias is not None
                        else None
                    )
                    output = F.conv2d(
                        x_quant,
                        packed_weight,
                        packed_bias,
                        module.stride,
                        module.padding,
                        module.dilation,
                        module.groups,
                    ).reshape(
                        x.shape[0],
                        current_count,
                        output_channels,
                        target.shape[-2],
                        target.shape[-1],
                    ).transpose(0, 1)
                else:
                    output = torch.stack(
                        [
                            F.conv2d(
                                x_quant,
                                candidate_weights[index],
                                bias,
                                module.stride,
                                module.padding,
                                module.dilation,
                                module.groups,
                            )
                            for index in range(current_count)
                        ],
                        dim=0,
                    )
                diff = (output - target.unsqueeze(0)).square()
                if parameter_count == output_channels:
                    losses[start:end] += diff.mean(
                        dim=(3, 4)
                    ).sum(dim=1)
                    counts[start:end] += x.shape[0]
                else:
                    losses[start:end, 0] += diff.reshape(
                        current_count,
                        x.shape[0],
                        -1,
                    ).mean(dim=2).sum(dim=1)
                    counts[start:end, 0] += x.shape[0]
        return losses / counts.clamp_min(1)

    return evaluate


@torch.no_grad()
def calibrate_qconv_output_aware(
    module,
    raw_input,
    raw_output,
    search_config,
):
    """Calibrate the patch-embedding Conv2d against its raw output."""
    config = OutputAwareSearchConfig.from_mapping(search_config)
    config.validate()
    device = module.weight.device
    raw_input = raw_input.detach().to(device)
    raw_output = raw_output.detach().to(device)
    weight = (
        module.get_normalized_weight()[0]
        if module.weight_norm
        else module.weight
    )
    bias = module.bias if module.bias is not None else None

    if module.x_quantizer is not None:
        # AdaLog does not run FPCS over the high-resolution patch input.  This
        # repository really fake-quantizes that input at A8, so initialize it
        # from the same percentile grid without the expensive candidate replay.
        _initialize_uniform_penultimate(
            raw_input,
            module.x_quantizer,
            config.eq_n,
        )
    if module.w_quantizer is None:
        return
    _initialize_uniform_penultimate(
        weight,
        module.w_quantizer,
        config.eq_n,
    )
    for _ in range(config.search_rounds):
        scales, zero_points = _uniform_candidates(
            weight,
            module.w_quantizer,
            config.eq_n,
        )
        best_scale, best_zero_point = _fpcs_search(
            scales,
            zero_points,
            _conv_weight_evaluator(
                module,
                raw_input,
                raw_output,
                weight,
                bias,
                config,
            ),
            config,
        )
        _set_uniform_params(
            module.w_quantizer,
            best_scale,
            best_zero_point,
        )

    logger.info(
        "Output-aware calibrated QConv2d: in=%d out=%d",
        module.in_channels,
        module.out_channels,
    )


def _linear_weight_evaluator(
    raw_input,
    raw_output,
    weight,
    bias,
    x_quantizer,
    w_quantizer,
    config,
):
    output_channels = weight.shape[0]
    parameter_count = w_quantizer.scale.numel()

    def evaluate(scales, zero_points):
        candidate_count = scales.shape[1]
        losses = torch.zeros(
            candidate_count,
            parameter_count,
            device=weight.device,
        )
        counts = torch.zeros_like(losses)
        for batch_start in range(
            0, raw_input.shape[0], config.calibration_batch_size
        ):
            batch_end = min(
                raw_input.shape[0],
                batch_start + config.calibration_batch_size,
            )
            x = raw_input[batch_start:batch_end]
            target = raw_output[batch_start:batch_end]
            x_quant = _uniform_quantize_current(x, x_quantizer)
            for start in range(
                0, candidate_count, config.parallel_candidates
            ):
                end = min(
                    candidate_count,
                    start + config.parallel_candidates,
                )
                weight_quant = _uniform_quantize_candidates(
                    weight,
                    w_quantizer,
                    scales[:, start:end],
                    zero_points[:, start:end],
                )
                output = torch.einsum(
                    "...i,koi->k...o",
                    x_quant,
                    weight_quant,
                )
                if bias is not None:
                    output = output + bias
                diff = (output - target.unsqueeze(0)).square()
                if parameter_count == output_channels:
                    current = diff.reshape(
                        end - start,
                        -1,
                        output_channels,
                    ).sum(dim=1)
                    count = diff[0].numel() // output_channels
                    losses[start:end] += current
                    counts[start:end] += count
                else:
                    current = diff.reshape(end - start, -1).sum(dim=1)
                    losses[start:end, 0] += current
                    counts[start:end, 0] += diff[0].numel()
        return losses / counts.clamp_min(1)

    return evaluate


def _linear_activation_evaluator(
    raw_input,
    raw_output,
    weight,
    bias,
    x_quantizer,
    w_quantizer,
    config,
):
    if x_quantizer.scale.numel() != 1:
        raise NotImplementedError(
            "Output-aware Linear activation search is layer-wise. "
            "Channel-wise post-LN activations use self reconstruction before "
            "reparameterization."
        )
    weight_quant = _uniform_quantize_current(weight, w_quantizer)

    def evaluate(scales, zero_points):
        candidate_count = scales.shape[1]
        losses = torch.zeros(candidate_count, 1, device=weight.device)
        counts = torch.zeros_like(losses)
        for batch_start in range(
            0, raw_input.shape[0], config.calibration_batch_size
        ):
            batch_end = min(
                raw_input.shape[0],
                batch_start + config.calibration_batch_size,
            )
            x = raw_input[batch_start:batch_end]
            target = raw_output[batch_start:batch_end]
            for start in range(
                0, candidate_count, config.parallel_candidates
            ):
                end = min(
                    candidate_count,
                    start + config.parallel_candidates,
                )
                x_quant = _uniform_quantize_candidates(
                    x,
                    x_quantizer,
                    scales[:, start:end],
                    zero_points[:, start:end],
                )
                output = F.linear(x_quant, weight_quant, bias)
                diff = (output - target.unsqueeze(0)).square()
                losses[start:end, 0] += diff.reshape(
                    end - start,
                    -1,
                ).sum(dim=1)
                counts[start:end, 0] += diff[0].numel()
        return losses / counts.clamp_min(1)

    return evaluate


def _adalog_linear_evaluator(
    raw_input,
    raw_output,
    weight,
    bias,
    x_quantizer,
    w_quantizer,
    config,
):
    weight_quant = _uniform_quantize_current(weight, w_quantizer)

    def evaluate(scales, q_values):
        candidate_count = scales.numel()
        losses = torch.zeros(candidate_count, device=weight.device)
        counts = torch.zeros_like(losses)
        for batch_start in range(
            0, raw_input.shape[0], config.calibration_batch_size
        ):
            batch_end = min(
                raw_input.shape[0],
                batch_start + config.calibration_batch_size,
            )
            x = raw_input[batch_start:batch_end]
            target = raw_output[batch_start:batch_end]
            for start in range(
                0, candidate_count, config.parallel_candidates
            ):
                end = min(
                    candidate_count,
                    start + config.parallel_candidates,
                )
                x_quant = _adalog_quantize_candidates(
                    x,
                    x_quantizer,
                    scales[start:end],
                    q_values[start:end],
                )
                output = F.linear(x_quant, weight_quant, bias)
                diff = (output - target.unsqueeze(0)).square()
                losses[start:end] += diff.reshape(
                    end - start,
                    -1,
                ).sum(dim=1)
                counts[start:end] += diff[0].numel()
        return losses / counts.clamp_min(1)

    return evaluate


def _post_gelu_scale_bounds(tensor, quantizer):
    flattened = tensor.detach().reshape(-1).float()
    positive = flattened[flattened > 0]
    shift = float(quantizer.input_shift)
    if positive.numel() == 0:
        upper = (flattened + shift).amax().clamp_min(1e-8)
        return upper, upper
    percentiles = torch.tensor(
        [0.9, 1.0],
        device=positive.device,
    )
    values = torch.quantile(positive, percentiles) + shift
    return values[0].clamp_min(1e-8), values[1].clamp_min(1e-8)


def _adalog_fpcs(
    tensor,
    quantizer,
    evaluator,
    config,
):
    low, high = _post_gelu_scale_bounds(tensor, quantizer)
    q_end = min(
        quantizer.q_max,
        quantizer.q_min + config.eq_n - 1,
    )
    q_candidates = torch.arange(
        quantizer.q_min,
        q_end + 1,
        device=tensor.device,
        dtype=tensor.dtype,
    )
    current_scale = quantizer.scale.detach().reshape(1).to(tensor.device)
    q_losses = evaluator(
        current_scale.repeat(q_candidates.numel()),
        q_candidates,
    )
    base_count = min(
        config.post_gelu_base_candidates,
        q_candidates.numel(),
    )
    best_q_indices = torch.topk(
        q_losses,
        k=base_count,
        largest=False,
    ).indices
    best_q = q_candidates[best_q_indices]

    scale_grid = torch.linspace(
        low,
        high,
        steps=config.post_gelu_scale_candidates,
        device=tensor.device,
    )
    scales = scale_grid.repeat(base_count)
    q_values = best_q.repeat_interleave(scale_grid.numel())
    losses = evaluator(scales, q_values)
    width = min(config.post_gelu_fpcs_width, scales.numel())
    indices = torch.topk(losses, k=width, largest=False).indices
    top_scales = scales[indices]
    top_q = q_values[indices]
    if scale_grid.numel() > 1:
        delta = (scale_grid[1] - scale_grid[0]).abs().clamp_min(1e-8)
    else:
        delta = high.abs().mul(0.1).clamp_min(1e-8)

    remaining = config.fpcs_steps - 1
    while remaining > 0:
        new_count = max(2, config.eq_n // max(width, 1))
        offsets = (
            torch.linspace(
                0.0,
                1.0,
                steps=new_count,
                device=tensor.device,
            )
            - 0.5
        )
        scales = (
            top_scales[:, None] + delta * offsets[None, :]
        ).reshape(-1).clamp_min(1e-8)
        q_values = top_q.repeat_interleave(new_count)
        delta = delta / (new_count - 0.5)
        losses = evaluator(scales, q_values)
        next_width = 1 if remaining == 1 else width
        next_width = min(next_width, scales.numel())
        indices = torch.topk(
            losses,
            k=next_width,
            largest=False,
        ).indices
        top_scales = scales[indices]
        top_q = q_values[indices]
        remaining -= 1
    return top_scales[0], top_q[0]


@torch.no_grad()
def calibrate_qlinear_output_aware(
    module,
    raw_input,
    raw_output,
    search_config,
    activation_only=False,
):
    """Calibrate one QLinear with official-style output reconstruction."""
    config = OutputAwareSearchConfig.from_mapping(search_config)
    config.validate()
    device = module.weight.device
    raw_input = raw_input.detach().to(device)
    raw_output = raw_output.detach().to(device)
    weight = (
        module.get_normalized_weight()[0]
        if module.weight_norm
        else module.weight
    )
    bias = module.bias if module.bias is not None else None

    if module.act_quant_place != "front":
        raise NotImplementedError(
            "Official AdaLog output-aware Linear calibration currently "
            "supports front activation quantization."
        )
    if module.x_quantizer is None:
        if not activation_only and module.w_quantizer is not None:
            _initialize_uniform_fpcs(weight, module.w_quantizer, config)
            for _ in range(config.search_rounds):
                scales, zero_points = _uniform_candidates(
                    weight,
                    module.w_quantizer,
                    config.eq_n,
                )
                best_scale, best_zero_point = _fpcs_search(
                    scales,
                    zero_points,
                    _linear_weight_evaluator(
                        raw_input,
                        raw_output,
                        weight,
                        bias,
                        None,
                        module.w_quantizer,
                        config,
                    ),
                    config,
                )
                _set_uniform_params(
                    module.w_quantizer,
                    best_scale,
                    best_zero_point,
                )
        return

    if activation_only:
        if _is_adalog_quantizer(module.x_quantizer):
            raise TypeError(
                "Post-LayerNorm activation reparameterization expects a "
                "uniform activation quantizer."
            )
        _initialize_uniform_fpcs(raw_input, module.x_quantizer, config)
        return

    if module.w_quantizer is not None:
        _initialize_uniform_fpcs(weight, module.w_quantizer, config)

    if _is_adalog_quantizer(module.x_quantizer):
        low, high = _post_gelu_scale_bounds(raw_input, module.x_quantizer)
        initial_scale = low + (high - low) * (
            max(config.post_gelu_scale_candidates - 2, 0)
            / max(config.post_gelu_scale_candidates - 1, 1)
        )
        _set_adalog_params(
            module.x_quantizer,
            initial_scale.reshape_as(module.x_quantizer.scale),
            module.x_quantizer.default_q,
        )
        for _ in range(config.search_rounds):
            evaluator = _adalog_linear_evaluator(
                raw_input,
                raw_output,
                weight,
                bias,
                module.x_quantizer,
                module.w_quantizer,
                config,
            )
            best_scale, best_q = _adalog_fpcs(
                raw_input,
                module.x_quantizer,
                evaluator,
                config,
            )
            _set_adalog_params(
                module.x_quantizer,
                best_scale.reshape_as(module.x_quantizer.scale),
                best_q,
            )
            if module.w_quantizer is not None:
                scales, zero_points = _uniform_candidates(
                    weight,
                    module.w_quantizer,
                    config.eq_n,
                )
                best_scale, best_zero_point = _fpcs_search(
                    scales,
                    zero_points,
                    _linear_weight_evaluator(
                        raw_input,
                        raw_output,
                        weight,
                        bias,
                        module.x_quantizer,
                        module.w_quantizer,
                        config,
                    ),
                    config,
                )
                _set_uniform_params(
                    module.w_quantizer,
                    best_scale,
                    best_zero_point,
                )
    else:
        _initialize_uniform_fpcs(raw_input, module.x_quantizer, config)
        for _ in range(config.search_rounds):
            if module.w_quantizer is not None:
                scales, zero_points = _uniform_candidates(
                    weight,
                    module.w_quantizer,
                    config.eq_n,
                )
                best_scale, best_zero_point = _fpcs_search(
                    scales,
                    zero_points,
                    _linear_weight_evaluator(
                        raw_input,
                        raw_output,
                        weight,
                        bias,
                        module.x_quantizer,
                        module.w_quantizer,
                        config,
                    ),
                    config,
                )
                _set_uniform_params(
                    module.w_quantizer,
                    best_scale,
                    best_zero_point,
                )
            scales, zero_points = _uniform_candidates(
                raw_input,
                module.x_quantizer,
                config.eq_n,
            )
            best_scale, best_zero_point = _fpcs_search(
                scales,
                zero_points,
                _linear_activation_evaluator(
                    raw_input,
                    raw_output,
                    weight,
                    bias,
                    module.x_quantizer,
                    module.w_quantizer,
                    config,
                ),
                config,
            )
            _set_uniform_params(
                module.x_quantizer,
                best_scale,
                best_zero_point,
            )

    logger.info(
        "Output-aware calibrated QLinear: in=%d out=%d x=%s w=%s",
        module.in_features,
        module.out_features,
        module.x_quantizer.__class__.__name__,
        (
            module.w_quantizer.__class__.__name__
            if module.w_quantizer is not None
            else "None"
        ),
    )


def _attention_loss_reduce(diff, quantizer):
    parameter_count = quantizer.scale.numel()
    if parameter_count == 1:
        return diff.reshape(diff.shape[0], -1).mean(dim=1, keepdim=True)
    # Candidate, batch, head, ...
    reduce_dims = [1] + list(range(3, diff.ndim))
    return diff.mean(dim=reduce_dims)


def _qk_evaluator(
    q,
    k,
    raw_scores,
    candidate_tensor,
    candidate_quantizer,
    fixed_quantizer,
    candidate_is_q,
    config,
):
    fixed_tensor = k if candidate_is_q else q
    fixed = _uniform_quantize_current(fixed_tensor, fixed_quantizer)

    def evaluate(scales, zero_points):
        candidate_count = scales.shape[1]
        losses = torch.zeros(
            candidate_count,
            candidate_quantizer.scale.numel(),
            device=q.device,
        )
        for start in range(
            0, candidate_count, config.parallel_candidates
        ):
            end = min(
                candidate_count,
                start + config.parallel_candidates,
            )
            candidate = _uniform_quantize_candidates(
                candidate_tensor,
                candidate_quantizer,
                scales[:, start:end],
                zero_points[:, start:end],
            )
            if candidate_is_q:
                output = torch.matmul(
                    candidate,
                    fixed.unsqueeze(0).transpose(-2, -1),
                )
            else:
                output = torch.matmul(
                    fixed.unsqueeze(0),
                    candidate.transpose(-2, -1),
                )
            diff = (output - raw_scores.unsqueeze(0)).square()
            losses[start:end] = _attention_loss_reduce(
                diff,
                candidate_quantizer,
            )
        return losses

    return evaluate


def _attention_v_evaluator(
    raw_attention,
    v,
    raw_output,
    softmax_quantizer,
    v_quantizer,
    config,
):
    attention_quant = softmax_quantizer(
        raw_attention,
        raw_attention.numel(),
        init_state=True,
    )

    def evaluate(scales, zero_points):
        candidate_count = scales.shape[1]
        losses = torch.zeros(
            candidate_count,
            v_quantizer.scale.numel(),
            device=v.device,
        )
        for start in range(
            0, candidate_count, config.parallel_candidates
        ):
            end = min(
                candidate_count,
                start + config.parallel_candidates,
            )
            v_quant = _uniform_quantize_candidates(
                v,
                v_quantizer,
                scales[:, start:end],
                zero_points[:, start:end],
            )
            output = torch.matmul(attention_quant.unsqueeze(0), v_quant)
            diff = (output - raw_output.unsqueeze(0)).square()
            losses[start:end] = _attention_loss_reduce(
                diff,
                v_quantizer,
            )
        return losses

    return evaluate


def _attention_adalog_evaluator(
    raw_attention,
    v,
    raw_output,
    softmax_quantizer,
    v_quantizer,
    config,
):
    v_quant = _uniform_quantize_current(v, v_quantizer)

    def evaluate(scales, q_values):
        candidate_count = scales.numel()
        losses = torch.zeros(candidate_count, device=v.device)
        for start in range(
            0, candidate_count, config.parallel_candidates
        ):
            end = min(
                candidate_count,
                start + config.parallel_candidates,
            )
            attention_quant = _adalog_quantize_candidates(
                raw_attention,
                softmax_quantizer,
                scales[start:end],
                q_values[start:end],
            )
            output = torch.matmul(attention_quant, v_quant.unsqueeze(0))
            diff = (output - raw_output.unsqueeze(0)).square()
            losses[start:end] = diff.reshape(end - start, -1).mean(dim=1)
        return losses

    return evaluate


@torch.no_grad()
def calibrate_qattention_output_aware(module, raw_input, search_config):
    """Calibrate Q/K and post-Softmax/V against their MatMul outputs."""
    config = OutputAwareSearchConfig.from_mapping(search_config)
    config.validate()
    device = next(module.parameters()).device
    raw_input = raw_input.detach().to(device)

    qkv = module.qkv(raw_input).reshape(
        raw_input.shape[0],
        raw_input.shape[1],
        3,
        module.num_heads,
        -1,
    ).permute(2, 0, 3, 1, 4)
    q, k, v = qkv.unbind(0)
    q, k = module.q_norm(q), module.k_norm(k)

    for tensor, quantizer in (
        (q, module.q_quantizer),
        (k, module.k_quantizer),
        (v, module.v_quantizer),
    ):
        if quantizer is not None:
            quantizer_zero_points = 2 ** max(
                quantizer.num_bits - 1, 0
            )
            _initialize_uniform_penultimate(
                tensor,
                quantizer,
                config.eq_n,
                max_zero_points=quantizer_zero_points,
            )

    raw_scores = q @ k.transpose(-2, -1)
    for _ in range(config.search_rounds):
        if module.q_quantizer is not None:
            scales, zero_points = _uniform_candidates(
                q,
                module.q_quantizer,
                config.eq_n,
                max_zero_points=2 ** max(
                    module.q_quantizer.num_bits - 1, 0
                ),
            )
            best_scale, best_zero_point = _fpcs_search(
                scales,
                zero_points,
                _qk_evaluator(
                    q,
                    k,
                    raw_scores,
                    q,
                    module.q_quantizer,
                    module.k_quantizer,
                    True,
                    config,
                ),
                config,
            )
            _set_uniform_params(
                module.q_quantizer,
                best_scale,
                best_zero_point,
            )
        if module.k_quantizer is not None:
            scales, zero_points = _uniform_candidates(
                k,
                module.k_quantizer,
                config.eq_n,
                max_zero_points=2 ** max(
                    module.k_quantizer.num_bits - 1, 0
                ),
            )
            best_scale, best_zero_point = _fpcs_search(
                scales,
                zero_points,
                _qk_evaluator(
                    q,
                    k,
                    raw_scores,
                    k,
                    module.k_quantizer,
                    module.q_quantizer,
                    False,
                    config,
                ),
                config,
            )
            _set_uniform_params(
                module.k_quantizer,
                best_scale,
                best_zero_point,
            )

    raw_attention = torch.softmax(raw_scores * module.scale, dim=-1)
    raw_output = raw_attention @ v
    softmax_quantizer = module.softmax_quantizer
    if softmax_quantizer is not None:
        if not _is_adalog_quantizer(softmax_quantizer):
            raise TypeError(
                "Official AdaLog Attention output search expects an AdaLog "
                "post-Softmax quantizer."
            )
        _set_adalog_params(
            softmax_quantizer,
            torch.ones_like(softmax_quantizer.scale),
            softmax_quantizer.default_q,
        )
        for _ in range(config.search_rounds):
            q_end = min(
                softmax_quantizer.q_max,
                softmax_quantizer.q_min + config.eq_n - 1,
            )
            q_candidates = torch.arange(
                softmax_quantizer.q_min,
                q_end + 1,
                device=device,
                dtype=raw_attention.dtype,
            )
            scales = torch.ones_like(q_candidates)
            losses = _attention_adalog_evaluator(
                raw_attention,
                v,
                raw_output,
                softmax_quantizer,
                module.v_quantizer,
                config,
            )(scales, q_candidates)
            best_index = losses.argmin()
            _set_adalog_params(
                softmax_quantizer,
                torch.ones_like(softmax_quantizer.scale),
                q_candidates[best_index],
            )

            if module.v_quantizer is not None:
                v_scales, v_zero_points = _uniform_candidates(
                    v,
                    module.v_quantizer,
                    config.eq_n,
                    max_zero_points=2 ** max(
                        module.v_quantizer.num_bits - 1, 0
                    ),
                )
                best_scale, best_zero_point = _fpcs_search(
                    v_scales,
                    v_zero_points,
                    _attention_v_evaluator(
                        raw_attention,
                        v,
                        raw_output,
                        softmax_quantizer,
                        module.v_quantizer,
                        config,
                    ),
                    config,
                )
                _set_uniform_params(
                    module.v_quantizer,
                    best_scale,
                    best_zero_point,
                )

    logger.info(
        "Output-aware calibrated QAttention: heads=%d qkv=%s softmax=%s",
        module.num_heads,
        module.attention_qkv_qmode,
        (
            module.softmax_quantizer.__class__.__name__
            if module.softmax_quantizer is not None
            else "None"
        ),
    )
