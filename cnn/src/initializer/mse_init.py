import logging
logger = logging.getLogger('I2LP.mse_init')
import torch
import torch.nn.functional as F

from . import INITIALISER_REGISTRY


def sample_1d_tensor(x, ddp, sample_size=5000000):
    n = x.numel()
    if n < sample_size:
        return x, None

    def sampling_indices(n, sample_size, device, threshold=500000000, sampling="randperm_and_randint_unique"):

        if sampling == "only_randperm":
            idx = torch.randperm(n, device=device)[:sample_size]
        elif sampling == "randperm_and_randint_unique":
             if n >= threshold:
                idx = torch.randint(0, n, (sample_size,), device=device)
                # Remove duplicate indices.
                idx = torch.unique(idx)
                # Draw more indices until the sample contains enough distinct values.
                while idx.numel() < sample_size:
                    extra = torch.randint(0, n, (sample_size - idx.numel(),), device=device)
                    idx = torch.unique(torch.cat([idx, extra]))
             else:
                idx = torch.randperm(n, device=device)[:sample_size]
        elif sampling == "randperm_and_randint_duplicate":
            if n >= threshold:
                idx = torch.randint(0, n, (sample_size,), device=device)
            else:
                idx = torch.randperm(n, device=device)[:sample_size]
        elif sampling == "split_randperm":
            if n >= threshold:
                # Allocate an empty index tensor.
                idx = torch.empty(0, dtype=torch.long, device=device)

                for i in range(5):
                    extra = torch.randperm(n//5, device=device)[:sample_size//5] + i*(n//5)
                    idx = torch.cat([idx, extra])
            else:
                idx = torch.randperm(n, device=device)[:sample_size]
        return idx
    device = x.device
    if ddp and torch.distributed.is_available() and torch.distributed.is_initialized():
        rank = torch.distributed.get_rank()
        if rank == 0:
            idx = sampling_indices(n, sample_size, device)
        else:
            idx = torch.empty(sample_size, dtype=torch.long, device=device)
        torch.distributed.broadcast(idx, src=0)
    else:
        idx = sampling_indices(n, sample_size, device)

    return x.index_select(0, idx), idx

def torch_quantile(x: torch.Tensor, q: float, dims, keepdim=False, ignore_nan=False):
     # Use nanquantile to exclude NaNs and quantile otherwise.
     if ignore_nan:
          out = torch.nanquantile(x, q, dim=-1, keepdim=False)
     else:
          out = torch.quantile(x, q, dim=-1, keepdim=False)
     if keepdim:
          for d in dims:
                out = out.unsqueeze(d)
     return out

def flatten_tensor_over_dims(x: torch.Tensor, dim_list):
    if not isinstance(dim_list, (list, tuple)):
        dim_list = [dim_list]
    # Convert negative dimension indices to nonnegative indices.
    dims = sorted((d if d >= 0 else x.dim() + d) for d in dim_list)
    keep_axes = [i for i in range(x.dim()) if i not in dims]

    # Move the retained axes to the front and flatten the remaining axes together.
    x_perm = x.permute(keep_axes + dims)
    x_flat = x_perm.flatten(start_dim=len(keep_axes))  # [..., N]
    return x_flat, dims


def _uniform_ranges(x, quantizer, ddp, dim_list, pct_list):
    """Keep the usual percentile search whenever a usable candidate exists."""
    flat, dims = flatten_tensor_over_dims(x.clone().contiguous(), dim_list)
    if flat.dim() == 1:
        flat, _ = sample_1d_tensor(flat, ddp, sample_size=5000000)
    levels = x.new_tensor([quantizer.Qp + quantizer.Qn], dtype=torch.float)
    have_candidate = quantizer.init_scale is not None
    collapsed = []
    for pct in pct_list:
        high = torch_quantile(flat, pct, dims=dims)
        low = torch_quantile(flat, 1 - pct, dims=dims)
        scale = (high - low) / levels
        if torch.min(scale) > 0:
            have_candidate = True
            yield pct, low, high, scale
        elif not have_candidate:
            collapsed.append((pct, low, high, scale))

    if have_candidate:
        return

    # No percentile worked for every channel. Only replace collapsed ranges.
    lower = x.amin(dim=dim_list)
    upper = x.amax(dim=dim_list)
    if not torch.isfinite(lower).all() or not torch.isfinite(upper).all():
        raise ValueError("Uniform MSE calibration requires finite inputs.")
    full_scale = (upper - lower) / levels
    # A nonzero constant fits in one step. Zero is exact at unit scale.
    constant_scale = torch.where(lower == 0, torch.ones_like(lower), lower.abs())
    fallback = torch.where(full_scale > 0, full_scale, constant_scale)
    for pct, low, high, scale in collapsed:
        valid = scale > 0
        yield (pct, torch.where(valid, low, lower), torch.where(valid, high, upper),
               torch.where(valid, scale, fallback))


def _stored_qparam(value, quantizer):
    # Preserve the vector shape required by a single-channel quantizer.
    return value.reshape(-1) if quantizer.qmode == "channel_wise" else value.squeeze()


def _select_pct_list_for_quantizer(quantizer):
    default_pct_list = [0.999, 0.9999, 0.99999]
    return default_pct_list


def _prepare_uniMSE_tensor(xorg, quantizer, bias, activation):
    shape = xorg.size()
    dim_list = quantizer.set_dim(shape)
    if not bias and quantizer.Qtype == "Asymmetric":
        if activation == "relu6":
            x = torch.clamp(xorg, min=0.0, max=6.0)
        elif activation == "relu":
            x = torch.clamp(xorg, min=0.0)
        elif activation == "gelu":
            x = F.gelu(xorg)
        elif activation == "straight_through":
            x = xorg
        else:
            raise ValueError("activation should be relu or relu6")
    else:
        x = xorg
    return x, shape, dim_list


def _build_uniMSE_candidate_lists(x, quantizer, ddp, bias, dim_list):
    scale_list = []
    Qb_list = []
    pct_list = _select_pct_list_for_quantizer(quantizer)

    if quantizer.init_scale is not None:
        if quantizer.Qtype in ["Symmetric", "PerfectSymmetric", "SignMagnitude"]:
            scale_list.append(quantizer.init_scale)
            Qb_list.append(quantizer.init_Qbias)
        elif quantizer.Qtype == "Asymmetric":
            scale_list.append(quantizer.init_scale)
            Qb_list.append(quantizer.init_Qbias)

    for pct, new_min, new_max, scale in _uniform_ranges(x, quantizer, ddp, dim_list, pct_list):
        logger.info(f"pct: {pct}, scale max: {scale.max()}, scale min: {scale.min()}, new_max: {new_max.max()}, new_min: {new_min.min()}")
        if quantizer.Qtype in ["Symmetric", "PerfectSymmetric", "SignMagnitude"]:
            if quantizer.bias:
                Qb = ((new_max + new_min) / 2 / scale).round() * scale
            else:
                Qb = torch.zeros(quantizer.num_Qparms, device=x.device)
            Qb_list.append(Qb)
            scale_list.append(scale)
        elif quantizer.Qtype == "Asymmetric":
            if quantizer.bias:
                Qb = (new_min / scale).round() * scale
            else:
                Qb = torch.zeros(quantizer.num_Qparms, device=x.device)
            Qb_list.append(Qb)
            scale_list.append(scale)
        else:
            raise ValueError("Unknown quantization type")

    return scale_list, Qb_list


def _fake_quantize_dequantize(x, value_s, value_Qb, Qn, Qp, Qtype):
    if Qtype in ["Symmetric", "Asymmetric", "SignMagnitude"]:
        xQ = torch.clamp(torch.round(x / value_s) - value_Qb / value_s, min=-Qn, max=Qp)
        return value_s * xQ + value_Qb
    elif Qtype == "PerfectSymmetric":
        Qn_on_device = torch.tensor([Qn], dtype=torch.float).to(x.device)
        Qp_on_device = torch.tensor([Qp], dtype=torch.float).to(x.device)
        zero_on_device = torch.tensor([0], dtype=torch.float).to(x.device)
        alpha = value_s * (Qp_on_device + Qn_on_device + 1) * 0.5
        xQ = (x + alpha) / value_s
        xQ = torch.min(torch.max(xQ, zero_on_device), Qp_on_device + Qn_on_device + 1)
        xQ = torch.round(xQ) - alpha / value_s
        return value_s * xQ
    else:
        raise ValueError


def _select_best_input_mse_candidate(x, quantizer, scale_list, Qb_list, shape, dim_list):
    best_loss_each = None
    best_scale = None
    best_Qb = None
    for s, q in zip(scale_list, Qb_list):
        scale = quantizer.reshape_Qparams(s, shape)
        Qb = quantizer.reshape_Qparams(q, shape)
        loss, loss_each = evaluate_MSE_loss(
            x, scale, Qb, quantizer.Qn, quantizer.Qp, quantizer.Qtype, dim_list
        )
        if best_loss_each is None:
            best_loss_each = loss_each.clone()
            best_scale = scale.clone()
            best_Qb = Qb.clone()
        else:
            mask = loss_each < best_loss_each
            best_loss_each = torch.where(mask, loss_each, best_loss_each)
            best_scale = torch.where(mask, scale, best_scale)
            best_Qb = torch.where(mask, Qb, best_Qb)
    best_loss = torch.mean(best_loss_each)
    return best_scale, best_Qb, best_loss_each, best_loss


def evaluate_linear_output_MSE_loss(
    x,
    weight,
    bias_tensor,
    x_scale,
    x_Qb,
    x_quantizer,
    w_scale,
    w_Qb,
    w_quantizer,
):
    x_q = _fake_quantize_dequantize(x, x_scale, x_Qb, x_quantizer.Qn, x_quantizer.Qp, x_quantizer.Qtype)
    w_q = _fake_quantize_dequantize(weight, w_scale, w_Qb, w_quantizer.Qn, w_quantizer.Qp, w_quantizer.Qtype)
    y_fp = F.linear(x, weight, bias_tensor)
    y_q = F.linear(x_q, w_q, bias_tensor)
    return torch.mean((y_q - y_fp) ** 2)


def evaluate_linear_fp_output_MSE_loss(
    fp_input,
    fp_output,
    weight,
    bias_tensor,
    x_scale,
    x_Qb,
    x_quantizer,
):
    x_q = _fake_quantize_dequantize(fp_input, x_scale, x_Qb, x_quantizer.Qn, x_quantizer.Qp, x_quantizer.Qtype)
    y_q = F.linear(x_q, weight, bias_tensor)
    return torch.mean((y_q - fp_output) ** 2)


def _get_effective_qparams_for_joint(quantizer, tensor_shape, use_runtime_params=False):
    if use_runtime_params:
        scale_src = quantizer.scale.detach()
        qbias_src = quantizer.Qbias.detach()
    else:
        if quantizer.init_scale is None or quantizer.init_Qbias is None:
            return None, None
        scale_src = quantizer.init_scale.detach()
        qbias_src = quantizer.init_Qbias.detach()
    scale = quantizer.reshape_Qparams(scale_src, tensor_shape)
    qbias = quantizer.reshape_Qparams(qbias_src, tensor_shape)
    return scale, qbias

@INITIALISER_REGISTRY.register()
@torch.no_grad()
def uniMSE_initializer(xorg, quantizer, ddp, bias, activation=None, mode='rough', **kwargs):
    x, shape, dim_list = _prepare_uniMSE_tensor(xorg, quantizer, bias, activation)
    scale_list, Qb_list = _build_uniMSE_candidate_lists(x, quantizer, ddp, bias, dim_list)
    candidate_selection = kwargs.get("candidate_selection", "input_mse")
    paired_tensor = kwargs.get("paired_tensor", None)
    paired_quantizer = kwargs.get("paired_quantizer", None)
    paired_bias = kwargs.get("paired_bias", False)
    paired_init_state = kwargs.get("paired_init_state", False)
    linear_bias = kwargs.get("linear_bias", None)
    linear_weight = kwargs.get("linear_weight", None)
    fp_input_cache = kwargs.get("fp_input_cache", None)
    fp_output_cache = kwargs.get("fp_output_cache", None)

    if (
        candidate_selection == "fp_output_mse"
        and linear_weight is not None
        and fp_input_cache is not None
        and fp_output_cache is not None
        and quantizer.is_weight is False
        and quantizer.layer_type == "Linear"
    ):
        fp_input = fp_input_cache.to(x.device)
        fp_output = fp_output_cache.to(x.device)
        weight = linear_weight.detach()

        best_x_scale, best_x_Qb, _, _ = _select_best_input_mse_candidate(
            x, quantizer, scale_list, Qb_list, shape, dim_list
        )
        x_candidate_labels = ["best_x"]
        x_candidate_scales = [best_x_scale.clone()]
        x_candidate_Qbs = [best_x_Qb.clone()]
        pct_count = len(_select_pct_list_for_quantizer(quantizer))
        pct_list = _select_pct_list_for_quantizer(quantizer)
        for pct, s_x, q_x in zip(pct_list, scale_list[-pct_count:], Qb_list[-pct_count:]):
            x_candidate_labels.append(f"x_pct={pct}")
            x_candidate_scales.append(quantizer.reshape_Qparams(s_x, shape))
            x_candidate_Qbs.append(quantizer.reshape_Qparams(q_x, shape))

        best_output_loss = None
        best_x_scale = None
        best_x_Qb = None
        best_x_label = None
        for x_label, x_scale, x_Qb in zip(x_candidate_labels, x_candidate_scales, x_candidate_Qbs):
            output_loss = evaluate_linear_fp_output_MSE_loss(
                fp_input,
                fp_output,
                weight,
                linear_bias,
                x_scale,
                x_Qb,
                quantizer,
            )
            if best_output_loss is None or output_loss < best_output_loss:
                best_output_loss = output_loss
                best_x_scale = x_scale.clone()
                best_x_Qb = x_Qb.clone()
                best_x_label = x_label

        best_x_scale_s = _stored_qparam(best_x_scale, quantizer)
        best_x_Qb_s = _stored_qparam(best_x_Qb, quantizer)
        prev_x_scale, prev_x_Qb = _get_effective_qparams_for_joint(quantizer, shape, use_runtime_params=False)
        if prev_x_scale is not None:
            prev_output_loss = evaluate_linear_fp_output_MSE_loss(
                fp_input,
                fp_output,
                weight,
                linear_bias,
                prev_x_scale,
                prev_x_Qb,
                quantizer,
            )
        else:
            prev_output_loss = None

        if prev_output_loss is None:
            quantizer.set_init_scale(best_x_scale_s)
            quantizer.set_init_Qbias(best_x_Qb_s)
        elif best_output_loss < prev_output_loss:
            new_x_scale = 0.9 * quantizer.init_scale + 0.1 * best_x_scale_s
            new_x_Qb = 0.9 * quantizer.init_Qbias + 0.1 * best_x_Qb_s
            quantizer.set_init_scale(new_x_scale)
            quantizer.set_init_Qbias(new_x_Qb)

        logger.info(
            f"fp_output_mse selected for {getattr(quantizer, 'module_path', 'unknown')}: "
            f"x_choice={best_x_label}, loss={best_output_loss.item():.6g}, "
            f"prev_loss={(prev_output_loss.item() if prev_output_loss is not None else 'None')}"
        )
        quantizer.last_initializer_choice = {
            "selection_mode": candidate_selection,
            "module_path": getattr(quantizer, "module_path", "unknown"),
            "x_choice": best_x_label,
            "w_choice": "w_fp_fixed",
            "w_fixed": True,
            "loss": float(best_output_loss.item()),
            "prev_loss": None if prev_output_loss is None else float(prev_output_loss.item()),
        }
        if mode == "fine":
            logger.info("fp_output_mse currently uses rough candidate selection only; skipping fine refinement")
        return

    if (
        candidate_selection == "joint_output_mse"
        and paired_tensor is not None
        and paired_quantizer is not None
        and quantizer.is_weight is False
        and paired_quantizer.is_weight is True
        and quantizer.layer_type == "Linear"
        and paired_quantizer.layer_type == "Linear"
    ):
        weight = paired_tensor.detach()
        if paired_init_state:
            w_best_scale = paired_quantizer.reshape_Qparams(
                paired_quantizer.scale.detach().clone(), weight.size()
            )
            w_best_Qb = paired_quantizer.reshape_Qparams(
                paired_quantizer.Qbias.detach().clone(), weight.size()
            )
            w_best_scale_s = paired_quantizer.scale.detach().clone()
            w_best_Qb_s = paired_quantizer.Qbias.detach().clone()
        else:
            weight_dim_list = paired_quantizer.set_dim(weight.size())
            w_scale_list, w_Qb_list = _build_uniMSE_candidate_lists(weight, paired_quantizer, ddp, paired_bias, weight_dim_list)
            w_best_scale, w_best_Qb, _, _ = _select_best_input_mse_candidate(
                weight, paired_quantizer, w_scale_list, w_Qb_list, weight.size(), weight_dim_list
            )
            w_best_scale_s = w_best_scale.squeeze().clone()
            w_best_Qb_s = w_best_Qb.squeeze().clone()

        x_best_scale, x_best_Qb, _, _ = _select_best_input_mse_candidate(
            x, quantizer, scale_list, Qb_list, shape, dim_list
        )
        x_candidate_labels = ["best_x"]
        x_candidate_scales = [x_best_scale.clone()]
        x_candidate_Qbs = [x_best_Qb.clone()]
        pct_count = len(_select_pct_list_for_quantizer(quantizer))
        pct_list = _select_pct_list_for_quantizer(quantizer)
        for pct, s_x, q_x in zip(pct_list, scale_list[-pct_count:], Qb_list[-pct_count:]):
            x_candidate_labels.append(f"x_pct={pct}")
            x_candidate_scales.append(quantizer.reshape_Qparams(s_x, shape))
            x_candidate_Qbs.append(quantizer.reshape_Qparams(q_x, shape))

        best_joint_loss = None
        best_x_scale = None
        best_x_Qb = None
        best_x_label = None
        best_w_scale = None
        best_w_Qb = None
        best_w_label = None

        if paired_init_state:
            w_candidate_labels = ["w_fixed"]
            w_candidate_scales = [w_best_scale]
            w_candidate_Qbs = [w_best_Qb]
        else:
            w_candidate_labels = ["best_w"]
            w_candidate_scales = [w_best_scale.clone()]
            w_candidate_Qbs = [w_best_Qb.clone()]
            for pct, s_w, q_w in zip(pct_list, w_scale_list[-pct_count:], w_Qb_list[-pct_count:]):
                w_candidate_labels.append(f"w_pct={pct}")
                w_candidate_scales.append(paired_quantizer.reshape_Qparams(s_w, weight.size()))
                w_candidate_Qbs.append(paired_quantizer.reshape_Qparams(q_w, weight.size()))

        for x_label, x_scale, x_Qb in zip(x_candidate_labels, x_candidate_scales, x_candidate_Qbs):
            for w_label, w_scale, w_Qb in zip(w_candidate_labels, w_candidate_scales, w_candidate_Qbs):
                joint_loss = evaluate_linear_output_MSE_loss(
                    x,
                    weight,
                    linear_bias,
                    x_scale,
                    x_Qb,
                    quantizer,
                    w_scale,
                    w_Qb,
                    paired_quantizer,
                )
                if best_joint_loss is None or joint_loss < best_joint_loss:
                    best_joint_loss = joint_loss
                    best_x_scale = x_scale.clone()
                    best_x_Qb = x_Qb.clone()
                    best_x_label = x_label
                    best_w_scale = w_scale.clone()
                    best_w_Qb = w_Qb.clone()
                    best_w_label = w_label

        if best_x_scale is None:
            raise RuntimeError("joint_output_mse failed to find any valid x candidate")

        best_x_scale_s = _stored_qparam(best_x_scale, quantizer)
        best_x_Qb_s = _stored_qparam(best_x_Qb, quantizer)
        best_w_scale_s = _stored_qparam(best_w_scale, paired_quantizer)
        best_w_Qb_s = _stored_qparam(best_w_Qb, paired_quantizer)

        prev_x_scale, prev_x_Qb = _get_effective_qparams_for_joint(quantizer, shape, use_runtime_params=False)
        prev_w_scale, prev_w_Qb = _get_effective_qparams_for_joint(
            paired_quantizer,
            weight.size(),
            use_runtime_params=paired_init_state,
        )

        if prev_x_scale is not None and prev_w_scale is not None:
            prev_joint_loss = evaluate_linear_output_MSE_loss(
                x,
                weight,
                linear_bias,
                prev_x_scale,
                prev_x_Qb,
                quantizer,
                prev_w_scale,
                prev_w_Qb,
                paired_quantizer,
            )
        else:
            prev_joint_loss = None

        if prev_joint_loss is None:
            quantizer.set_init_scale(best_x_scale_s)
            quantizer.set_init_Qbias(best_x_Qb_s)
            if not paired_init_state:
                paired_quantizer.set_init_scale(best_w_scale_s)
                paired_quantizer.set_init_Qbias(best_w_Qb_s)
        elif best_joint_loss < prev_joint_loss:
            new_x_scale = 0.9 * quantizer.init_scale + 0.1 * best_x_scale_s
            new_x_Qb = 0.9 * quantizer.init_Qbias + 0.1 * best_x_Qb_s
            quantizer.set_init_scale(new_x_scale)
            quantizer.set_init_Qbias(new_x_Qb)
            if not paired_init_state:
                new_w_scale = 0.9 * paired_quantizer.init_scale + 0.1 * best_w_scale_s
                new_w_Qb = 0.9 * paired_quantizer.init_Qbias + 0.1 * best_w_Qb_s
                paired_quantizer.set_init_scale(new_w_scale)
                paired_quantizer.set_init_Qbias(new_w_Qb)
        logger.info(
            f"joint_output_mse selected for {getattr(quantizer, 'module_path', 'unknown')}: "
            f"x_choice={best_x_label}, w_choice={best_w_label}, "
            f"loss={best_joint_loss.item():.6g}, "
            f"prev_loss={(prev_joint_loss.item() if prev_joint_loss is not None else 'None')}, "
            f"w_fixed={paired_init_state}"
        )
        quantizer.last_initializer_choice = {
            "selection_mode": candidate_selection,
            "module_path": getattr(quantizer, "module_path", "unknown"),
            "x_choice": best_x_label,
            "w_choice": best_w_label,
            "w_fixed": bool(paired_init_state),
            "loss": float(best_joint_loss.item()),
            "prev_loss": None if prev_joint_loss is None else float(prev_joint_loss.item()),
        }
        paired_quantizer.last_initializer_choice = {
            "selection_mode": candidate_selection,
            "module_path": getattr(paired_quantizer, "module_path", "unknown"),
            "paired_from": getattr(quantizer, "module_path", "unknown"),
            "role": "weight",
            "w_choice": best_w_label,
            "w_fixed": bool(paired_init_state),
            "loss": float(best_joint_loss.item()),
        }
        if mode == "fine":
            logger.info("joint_output_mse currently uses rough candidate selection only; skipping fine refinement")
        return {
            "paired_quantizer_initialized": True,
            "paired_quantizer_updated": not paired_init_state,
        }

    best_scale, best_Qb, best_loss_each, best_loss = _select_best_input_mse_candidate(
        x, quantizer, scale_list, Qb_list, shape, dim_list
    )
    rough_loss = best_loss
    rough_loss_each = best_loss_each


    scale = best_scale
    Qb = best_Qb
    if mode == "fine":
        loss_list = []
        for i in range(2000):
            scale_tmp, Qb_tmp =  update_Qparms_uniform_I(x, scale, Qb, quantizer.Qn, quantizer.Qp, quantizer.Qtype, quantizer.qmode, quantizer.layer_type, quantizer.is_weight, bias, ddp, dim_list)
            scale_tmp = scale_tmp.view_as(scale)
            Qb_tmp = Qb_tmp.view_as(Qb)
            loss1, loss_each1 = evaluate_MSE_loss(x, scale_tmp, Qb_tmp, quantizer.Qn, quantizer.Qp, quantizer.Qtype, dim_list)


            if quantizer.bias:
                Qb_tmp2 = (Qb_tmp/scale_tmp + 1.0)*scale_tmp
                Qb_tmp3 = (Qb_tmp/scale_tmp - 1.0)*scale_tmp
                loss2, loss_each2 = evaluate_MSE_loss(x, scale_tmp, Qb_tmp2, quantizer.Qn, quantizer.Qp, quantizer.Qtype, dim_list)
                loss3, loss_each3 = evaluate_MSE_loss(x, scale_tmp, Qb_tmp3, quantizer.Qn, quantizer.Qp, quantizer.Qtype, dim_list)
                mask = (loss_each1 < loss_each2)
                Qb_tmp = torch.where(mask, Qb_tmp, Qb_tmp2)
                loss_tmp = torch.where(mask, loss_each1, loss_each2)
                mask = (loss_tmp < loss_each3)
                Qb_tmp = torch.where(mask, Qb_tmp, Qb_tmp3)


            delta_scale = (scale_tmp - scale).abs()/scale.abs()
            if quantizer.bias:
                delta_Qb = (Qb_tmp - Qb).abs()/(Qb.abs() + 1e-8)
            else:
                delta_Qb = torch.tensor([0.0], device=x.device)
            delta_scale_max = torch.max(delta_scale)
            delta_Qb_max = torch.max(delta_Qb)
            delta = max(delta_scale_max, delta_Qb_max)

            scale = scale_tmp.clone()
            Qb = Qb_tmp.clone()

            if delta < 1e-6:
                break
        loss, loss_each = evaluate_MSE_loss(x, scale, Qb, quantizer.Qn, quantizer.Qp, quantizer.Qtype, dim_list)

        fine_loss = loss
        if fine_loss > rough_loss:
            scale = best_scale
            Qb = best_Qb

    if quantizer.init_scale is None:
        quantizer.set_init_scale(_stored_qparam(scale, quantizer))
        quantizer.set_init_Qbias(_stored_qparam(Qb, quantizer))
    else:
        init_scale = quantizer.init_scale.view_as(scale)
        init_Qb = quantizer.init_Qbias.view_as(Qb)
        loss_prev, _ = evaluate_MSE_loss(x, init_scale, init_Qb, quantizer.Qn, quantizer.Qp, quantizer.Qtype, dim_list)
        current_loss, _ = evaluate_MSE_loss(x, scale, Qb, quantizer.Qn, quantizer.Qp, quantizer.Qtype, dim_list)

        if current_loss < loss_prev:
            # moving average
            new_init_scale = 0.9 * quantizer.init_scale + 0.1 * scale.squeeze()
            new_init_Qb = 0.9 * quantizer.init_Qbias + 0.1 * Qb.squeeze()
            quantizer.set_init_scale(new_init_scale)
            quantizer.set_init_Qbias(new_init_Qb)

def evaluate_MSE_loss(x,  value_s, value_Qb, Qn, Qp, Qtype,  dim_list):
    x_dq = _fake_quantize_dequantize(x, value_s, value_Qb, Qn, Qp, Qtype)
    loss = torch.mean((x - x_dq)**2)
    loss_each = torch.mean((x - x_dq)**2, dim=dim_list, keepdim=True)
    return loss, loss_each

@torch.no_grad()
def update_Qparms_uniform_I(x, scale, Qbias, Qn, Qp, Qtype="Symmetric",
                          qmode="layer_wise", layer_type="Linear",
                          is_weight=False, bias=False, ddp=False, dim_list=None):
    value_s  = scale.to(dtype=x.dtype, device=x.device)
    value_Qb = Qbias.to(dtype=x.dtype, device=x.device)

    # Reuse a single buffer for quantization.
    buf = torch.empty_like(x)
    if Qtype in ["Symmetric", "Asymmetric", "SignMagnitude"]:
        buf.copy_(x).add_(-value_Qb).div_(value_s)
        torch.round_(buf)
        torch.clamp_(buf, min=-Qn, max=Qp)           # buf ~= xQ
    elif Qtype == "PerfectSymmetric":
        alpha = value_s * (Qp + Qn + 1) * 0.5
        buf.copy_(x).add_(alpha).div_(value_s)
        torch.clamp_(buf, min=0.0, max=(Qp + Qn + 1))
        torch.round_(buf).add_(-alpha / value_s)     # buf ~= xQ
    else:
        raise ValueError

    xQ = buf  # Read the quantized values through this alias without copying the buffer.

    # Accumulate the statistics for the scale update.
    XXQ  = (xQ * x).sum(dim=dim_list)
    XQXQ = (xQ * xQ).sum(dim=dim_list)

    if ddp:
        torch.distributed.all_reduce(XXQ)
        torch.distributed.all_reduce(XQXQ)

    if not bias:
        # Guard the denominator in s_new = XXQ / XQXQ against division by zero.
        s_new = XXQ / torch.where(XQXQ.abs() < 1e-6, XQXQ.new_tensor(1.0), XQXQ)
        # An all-zero code has no scale information. Keep the previous step.
        s_new = torch.where(s_new > 0, s_new, scale.view_as(s_new))
        Qb_new = Qbias.view_as(s_new)
    else:
        # Compute the reduction size without allocating a tensor of ones.
        # Only the dimensions being reduced contribute to N.
        reduce_size = 1
        for d in (dim_list or []):
            reduce_size *= x.size(d)

        Xbig  = x.sum(dim=dim_list)
        XQbig = xQ.sum(dim=dim_list)
        N     = Xbig.new_full(Xbig.shape, reduce_size)

        if ddp:
            torch.distributed.all_reduce(Xbig)
            torch.distributed.all_reduce(XQbig)
            torch.distributed.all_reduce(N)

        det   = XQXQ * N - XQbig * XQbig
        safe  = det.abs() >= 1e-6
        # Use unit scale and zero bias where the determinant is too small.
        s_tmp = (XXQ * N - Xbig * XQbig) / torch.where(safe, det, det.new_ones(()))
        Qb_tmp = (XQXQ * Xbig - XXQ * XQbig) / torch.where(safe, det, det.new_ones(()))
        s_new  = torch.where(safe, s_tmp, s_tmp.new_full(s_tmp.shape, 1.0))
        Qb_new = torch.where(safe, Qb_tmp, Qb_tmp.new_zeros(Qb_tmp.shape))
        Qb_new = (Qb_new/s_new).floor()*s_new  # Round the bias down to a multiple of the scale.

    return s_new, Qb_new
