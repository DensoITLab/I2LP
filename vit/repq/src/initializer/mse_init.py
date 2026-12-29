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


@INITIALISER_REGISTRY.register()
@torch.no_grad()
def uniMSE_initializer(xorg, quantizer, ddp, bias, activation=None, mode='rough'):
    shape = xorg.size()
    scale_list = []
    Qb_list = []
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
    pct_list = [0.999, 0.9999, 0.99999]
    if quantizer.init_scale is not None:
        scale_list.append(quantizer.init_scale)
        Qb_list.append(quantizer.init_Qbias)

    if quantizer.init_scale is None or quantizer.Qtype == "Asymmetric":
        for pct, new_min, new_max, scale in _uniform_ranges(x, quantizer, ddp, dim_list, pct_list):
            if quantizer.Qtype in ["Symmetric", "PerfectSymmetric", "SignMagnitude"]:
                offset = (new_max + new_min) / 2
            elif quantizer.Qtype == "Asymmetric":
                offset = new_min
            else:
                raise ValueError("Unknown quantization type")
            if quantizer.bias:
                Qb = (offset / scale).round() * scale
            else:
                Qb = torch.zeros(quantizer.num_Qparms, device=x.device)
            Qb_list.append(Qb)
            scale_list.append(scale)

    best_loss = float('inf')
    best_loss_each = None
    for s, q in zip(scale_list, Qb_list):
        scale = quantizer.reshape_Qparams(s, shape)
        Qb = quantizer.reshape_Qparams(q, shape)
        i = 0
        loss, loss_each = evaluate_MSE_loss(x, scale, Qb, quantizer.Qn, quantizer.Qp, quantizer.Qtype, dim_list)
        if best_loss_each is None:
            best_loss_each = loss_each.clone()
            best_scale = scale.clone()
            best_Qb = Qb.clone()
        else:
            mask = (loss_each < best_loss_each)                # [384,1,1,1]
            best_loss_each = torch.where(mask, loss_each, best_loss_each)
            best_scale = torch.where(mask, scale, best_scale)
            best_Qb    = torch.where(mask, Qb, best_Qb)

    best_loss = torch.mean(best_loss_each)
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
        # Keep a one-channel parameter as a vector.
        quantizer.set_init_scale(scale.reshape(-1) if quantizer.qmode == "channel_wise" else scale.squeeze())
        quantizer.set_init_Qbias(Qb.reshape(-1) if quantizer.qmode == "channel_wise" else Qb.squeeze())
    else:
        init_scale = quantizer.init_scale.view_as(scale)
        init_Qb = quantizer.init_Qbias.view_as(Qb)
        loss_prev, _ = evaluate_MSE_loss(x, init_scale, init_Qb, quantizer.Qn, quantizer.Qp, quantizer.Qtype, dim_list)

        if loss < loss_prev:
            # moving average
            new_init_scale = 0.9 * quantizer.init_scale + 0.1 * scale.squeeze()
            new_init_Qb = 0.9 * quantizer.init_Qbias + 0.1 * Qb.squeeze()
            quantizer.set_init_scale(new_init_scale)
            quantizer.set_init_Qbias(new_init_Qb)

def evaluate_MSE_loss(x,  value_s, value_Qb, Qn, Qp, Qtype,  dim_list):
    if Qtype in ["Symmetric", "Asymmetric", "SignMagnitude"]:
        xQ =  torch.clamp(torch.round( x/value_s) - value_Qb/value_s, min=-Qn, max=Qp)
    elif Qtype == "PerfectSymmetric":
        Qn_on_device = torch.tensor([Qn], dtype=torch.float).to(x.device)
        Qp_on_device = torch.tensor([Qp], dtype=torch.float).to(x.device)
        zero_on_device = torch.tensor([0], dtype=torch.float).to(x.device)
        alpha = value_s * (Qp_on_device + Qn_on_device + 1) * 0.5
        xQ  = (x + alpha) / value_s
        xQ = torch.min(torch.max(xQ, zero_on_device), Qp_on_device + Qn_on_device + 1)
        xQ = torch.round(xQ) - alpha / value_s
    else:
        raise ValueError
    loss = torch.mean((x -  value_s *xQ - value_Qb)**2)
    loss_each = torch.mean((x -  value_s *xQ - value_Qb)**2, dim=dim_list, keepdim=True)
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


# nonuniform MSE loss only applicable for non-uniform quantizers
@INITIALISER_REGISTRY.register()
def nuMSE_initializer(xorg, quantizer, ddp, bias, activation=None, mode='rough'):
    shape = xorg.size()
    symmetric_qtypes = {"Symmetric", "PerfectSymmetric", "SignMagnitude"}
    qtype = quantizer.Qtype
    Qp_on_device = torch.tensor([quantizer.Qp], dtype=torch.float, device=xorg.device)
    Qn_on_device = torch.tensor([quantizer.Qn], dtype=torch.float, device=xorg.device)
    dim_list = quantizer.set_dim(shape)
    if not bias and qtype == "Asymmetric":
        if activation == "relu6":
            x = torch.clamp(xorg, min=0.0, max=6.0)
        elif activation == "relu":
            x = torch.clamp(xorg, min=0.0)
        elif activation == "straight_through":
            x = xorg
        else:
            raise ValueError("activation should be relu or relu6")
    else:
        x = xorg

    if quantizer.init_scale is not None:
        scale = quantizer.init_scale
        Qb = quantizer.init_Qbias
    else:
        x_std = x.clone().contiguous()
        if quantizer.bias:
            Qb = x_std.mean(dim=dim_list)
        else:
            Qb = torch.zeros(quantizer.num_Qparms, device=x.device)

        if qtype in symmetric_qtypes:
            x_z = x - Qb
            x_pos = x_z[x_z > 0]
            x_neg = x_z[x_z < 0]
            xpos_sorted, _ = torch.sort(x_pos)
            xneg_sorted, _ = torch.sort(x_neg.abs())
            pos_percentiles = torch.linspace(0, 0.99, quantizer.Qp + 1, device=x.device)
            neg_percentiles = torch.linspace(0, 0.99, quantizer.Qn + 1, device=x.device)
            pos_thre = []
            neg_thre = []
            for i in range(quantizer.Qp):
                upper_p = pos_percentiles[i + 1]
                q = torch.quantile(xpos_sorted, upper_p)
                pos_thre.append(q)
            pos_thre = torch.stack(pos_thre)
            scale_pos = torch.diff(pos_thre, prepend=torch.tensor([0.0], device=x.device))
            for i in range(quantizer.Qn):
                upper_p = neg_percentiles[i + 1]
                q = torch.quantile(xneg_sorted, upper_p)
                neg_thre.append(q)
            neg_thre = torch.stack(neg_thre)
            scale_neg = torch.diff(neg_thre, prepend=torch.tensor([0.0], device=x.device))
            scale = torch.cat([scale_neg, scale_pos], dim=0)
            logger.info(f"Qb: {Qb}")
            logger.info(f"scale: {scale}, pos_thre: {pos_thre}, neg_thre: {neg_thre}")

        elif qtype == "Asymmetric":
            x_std = (2 * (x_std.square().mean(dim=dim_list))).sqrt()
            scale = x_std / Qp_on_device
            scale = scale.expand(*scale.shape, quantizer.Qp + quantizer.Qn).squeeze()
        else:
            raise ValueError


        if ddp:
            torch.distributed.barrier()
            torch.distributed.all_reduce(scale)
            torch.distributed.all_reduce(Qb)
            torch.distributed.barrier()
            world_size = torch.distributed.get_world_size()
            scale /= world_size
            Qb /= world_size
        scale = scale.clamp(min=1e-6)
    scale = quantizer.reshape_Qparams(scale, shape)
    Qb = quantizer.reshape_Qparams(Qb, shape)
    for i in range(2000):
        scale_tmp, Qb_tmp = update_Qparms_nonuniform(x, scale, Qb, quantizer.Qn, quantizer.Qp, qtype, quantizer.qmode, quantizer.layer_type, quantizer.is_weight, bias,  ddp, dim_list)
        scale_tmp = scale_tmp.view_as(scale)
        Qb_tmp = Qb_tmp.view_as(Qb)

        delta = (((scale_tmp - scale).square().sum(-1) +(Qb_tmp - Qb).square())/(scale.square().sum(-1)+Qb.square())).sum()
        scale = scale_tmp
        Qb = Qb_tmp
        if delta < 1e-5:
            break
    loss, _ = evaluate_nuMSE_loss(x, scale, Qb, quantizer.Qn, quantizer.Qp, quantizer.Qtype, dim_list)
    if quantizer.init_scale is None:
        quantizer.set_init_scale(scale.squeeze())
        quantizer.set_init_Qbias(Qb.squeeze())
    else:
        init_scale = quantizer.init_scale.view_as(scale)
        init_Qb = quantizer.init_Qbias.view_as(Qb)
        loss_prev, _ = evaluate_nuMSE_loss(x, init_scale, init_Qb, quantizer.Qn, quantizer.Qp, quantizer.Qtype, dim_list)

        if loss < loss_prev:
            # moving average
            new_init_scale = 0.9 * quantizer.init_scale + 0.1 * scale.squeeze()
            new_init_Qb = 0.9 * quantizer.init_Qbias + 0.1 * Qb.squeeze()
            quantizer.set_init_scale(new_init_scale)
            quantizer.set_init_Qbias(new_init_Qb)

def flatten_except_dims(x, dim_list):
    """Keep the axes in dim_list and flatten the remaining axes together.

    If dim_list covers every axis, flatten the entire tensor instead.

    Returns:
        y: The reshaped tensor.
        info: Metadata used by restore_shape to reconstruct the original shape.
    """
    dim_list = sorted(set(dim_list))

    if len(dim_list) == x.dim():
        # Flatten all dimensions.
        y = x.reshape(-1)
        info = {
            'flattened': True,
            'original_shape': x.shape
        }
        return y, info

    flatten_dims = [i for i in range(x.dim()) if i not in dim_list]
    permute_order = dim_list + flatten_dims
    x_perm = x.permute(permute_order)

    keep_sizes = [x.shape[d] for d in dim_list]
    flatten_sizes = [x.shape[d] for d in flatten_dims]
    flatten_size = 1
    for s in flatten_sizes:
        flatten_size *= s

    y = x_perm.reshape(*keep_sizes, flatten_size)
    info = {
        'flattened': False,
        'permute_order': permute_order,
        'inv_permute_order': [permute_order.index(i) for i in range(x.dim())],
        'flatten_sizes': flatten_sizes
    }
    return y, info

def restore_shape(y, info):
    if info.get('flattened'):
        return y.reshape(info['original_shape'])

    # Restore the dimensions that were flattened.
    keep_shape = y.shape[:-1]
    flatten_sizes = info['flatten_sizes']
    restored_shape = (*keep_shape, *flatten_sizes)

    y_reshaped = y.reshape(restored_shape)

    # permute back to original
    y_orig = y_reshaped.permute(info['inv_permute_order'])
    return y_orig


def evaluate_nuMSE_loss(xorg, scale, Qbias, Qn, Qp, Qtype,  dim_list):
    if Qtype == "Symmetric":

        x, info = flatten_except_dims(xorg, dim_list)

        neg_scale = scale[..., :Qn]
        pos_scale = scale[..., Qn:]

        y = torch.zeros_like(x)

        cumsum_pos_scale = torch.cumsum(pos_scale, dim=-1)
        cumsum_neg_scale = torch.cumsum(neg_scale, dim=-1)

        zeros_pos = torch.zeros_like(cumsum_pos_scale[..., :1])
        zeros_neg = torch.zeros_like(cumsum_neg_scale[..., :1])

        half_pos = cumsum_pos_scale - pos_scale / 2
        half_neg = cumsum_neg_scale - neg_scale / 2

        idx1_pos = torch.searchsorted(half_pos, x-Qbias, right=False)
        idx1_neg = torch.searchsorted(half_neg, -(x-Qbias), right=False)

        # Prepend zero to the cumulative sums to include the zero level.
        cumsum_pos_with_zero = torch.cat([zeros_pos, cumsum_pos_scale], dim=-1)
        cumsum_neg_with_zero = torch.cat([zeros_neg, cumsum_neg_scale], dim=-1)

        y = torch.gather(cumsum_pos_with_zero, dim=-1, index=idx1_pos)
        y = y + torch.gather(-cumsum_neg_with_zero, dim=-1, index=idx1_neg) + Qbias
    else:
        x, info = flatten_except_dims(xorg, dim_list)

        pos_scale = scale[..., Qn:]

        y = torch.zeros_like(x)

        cumsum_pos_scale = torch.cumsum(pos_scale, dim=-1)

        zeros_pos = torch.zeros_like(cumsum_pos_scale[..., :1])

        half_pos = cumsum_pos_scale - pos_scale / 2

        idx1_pos = torch.searchsorted(half_pos, x-Qbias, right=False)

        # Prepend zero to the cumulative sums to include the zero level.
        cumsum_pos_with_zero = torch.cat([zeros_pos, cumsum_pos_scale], dim=-1)

        y = torch.gather(cumsum_pos_with_zero, dim=-1, index=idx1_pos) + Qbias
    loss = torch.mean((x -  y)**2)
    yorg = restore_shape(y, info)
    loss_each = torch.mean((xorg -  yorg)**2, dim=dim_list)
    return loss, loss_each


def update_Qparms_nonuniform(x, scales, Qbias, Qn, Qp, Qtype="Symmetric", qmode="layer_wise" ,layer_type="Linear", is_weight=False, bias=False,  ddp=False, dim_list=None):
    if Qtype in ["Symmetric", "SignMagnitude"]:
        scales_new, Qbias_new= update_nonuniform_sym_LSQ(x, scales, Qbias, Qn, Qp, qmode, layer_type, is_weight, bias, ddp, dim_list)
    elif Qtype == "PerfectSymmetric":
        scales_new, Qbias_new, loss = MSE_nonuniform_sym_UniQ(x, scales, Qbias, Qn, Qp, bias)
    elif Qtype == "Asymmetric":
        scales_new, Qbias_new= update_nonuniform_asym(x, scales, Qbias, Qn, Qp, qmode, layer_type, is_weight, bias, ddp, dim_list)
    else:
        raise ValueError
    return scales_new, Qbias_new



def update_nonuniform_sym_LSQ(x, scales, Qbias, Qn, Qp, qmode, layer_type, is_weight, bias, ddp, dim_list):
   device = x.device
   x_1dim, info = flatten_except_dims(x, dim_list)
   neg_scale = scales[..., :Qn]
   pos_scale = scales[..., Qn:]

   cumsum_scale = torch.cumsum(pos_scale, dim=-1)
   trans_pt = cumsum_scale - pos_scale / 2

   Sigma_pp = torch.zeros(pos_scale.size()[0], pos_scale.size()[0], device=device)
   v_p = torch.zeros_like(pos_scale, device=device)
   for i in range(Qp):
         sigma = ((x_1dim  - Qbias) > trans_pt[i])
         Sigma_pp[i, i] = torch.mean(sigma.float())
         v_p[i] = torch.mean(sigma.float() * x_1dim)

   for i in range(Qp):
      for j in range(Qp):
            if i > j:
               Sigma_pp[i, j] = Sigma_pp[i, i]
            if i < j:
               Sigma_pp[i, j] = Sigma_pp[j, j]

   cumsum_scale = torch.cumsum(neg_scale, dim=-1)
   trans_pt = cumsum_scale - neg_scale / 2

   Sigma_nn = torch.zeros(neg_scale.size()[0], neg_scale.size()[0], device=device)
   v_n = torch.zeros_like(neg_scale, device=device)
   for i in range(Qn):
         sigma = (-(x_1dim  - Qbias)  > trans_pt[i])
         Sigma_nn[i, i] = torch.mean(sigma.float())
         v_n[i] = -torch.mean(sigma.float() * x_1dim)

   for i in range(Qn):
      for j in range(Qn):
            if i > j:
               Sigma_nn[i, j] = Sigma_nn[i, i]
            if i < j:
               Sigma_nn[i, j] = Sigma_nn[j, j]

   if bias:
        Sigma_pz = torch.zeros(Qp, 1, device=device)
        Sigma_nz = torch.zeros(Qn, 1, device=device)
        Sigma_zz = torch.zeros(1, 1, device=device)
        for i in range(Qp):
            Sigma_pz[i] = Sigma_pp[i, i]
        for i in range(Qn):
            Sigma_nz[i] = - Sigma_nn[i, i]
        Sigma_zz = torch.ones_like(x_1dim).mean()
        v_tot = torch.cat([v_n, v_p, torch.mean(x_1dim).unsqueeze(-1)], dim=-1)
        Sigma_tot = torch.zeros(Qn + Qp + 1, Qn + Qp + 1, device=device)
        Sigma_tot[:Qn, :Qn] = Sigma_nn
        Sigma_tot[:Qn, Qn+Qp:] = Sigma_nz
        Sigma_tot[Qn:Qn+Qp, Qn:Qn+Qp] = Sigma_pp
        Sigma_tot[Qn:Qn+Qp, Qn+Qp:] = Sigma_pz
        Sigma_tot[Qn+Qp:, :Qn] = Sigma_nz.t()
        Sigma_tot[Qn+Qp:, Qn:Qn+Qp] = Sigma_pz.t()
        Sigma_tot[Qn+Qp:, Qn+Qp:] = Sigma_zz
        diag = Sigma_tot.diagonal()
        if (diag == 0).any():
            logger.info(f"Sigma_tot diag contains zero: {diag}")
        try:
            Qparm_new = torch.mv(torch.inverse(Sigma_tot), v_tot)
        except RuntimeError as e:
            logger.info(f"[is_weight={is_weight}] torch.inverse() failed, fallback to pinv:{e}")
            # Fall back to the pseudoinverse.
            Qparm_new = torch.mv(torch.linalg.pinv(Sigma_tot), v_tot)
        scales_new = Qparm_new[:Qn + Qp]
        scales_new = torch.where(scales_new < 1e-7, torch.tensor(1e-7).to(device), scales_new)
        Qbias_new = Qparm_new[Qn + Qp:]

   else:
        if ddp:
            torch.distributed.barrier()
            torch.distributed.all_reduce(Sigma_pp)
            torch.distributed.all_reduce(Sigma_nn)
            torch.distributed.all_reduce(v_p)
            torch.distributed.all_reduce(v_n)
            torch.distributed.barrier()

        det_pp = torch.linalg.det(Sigma_pp)
        det_nn = torch.linalg.det(Sigma_nn)
        logger.info(f"Sigma_pp det: {det_pp}, Sigma_nn det: {det_nn}")

        try:
            # Try the matrix inverse first.
            pos_scales_new = torch.mv(torch.inverse(Sigma_pp), v_p)
        except RuntimeError as e:
            logger.info(f"[is_weight={is_weight}] torch.inverse() failed, fallback to pinv:{e}")
            # Fall back to the pseudoinverse.
            pos_scales_new = torch.mv(torch.linalg.pinv(Sigma_pp), v_p)
        try:
            neg_scales_new = torch.mv(torch.inverse(Sigma_nn), v_n)
        except RuntimeError as e:
            logger.info(f"[is_weight={is_weight}] torch.inverse() failed, fallback to pinv:{e}")
            # Fall back to the pseudoinverse.
            neg_scales_new = torch.mv(torch.linalg.pinv(Sigma_nn), v_n)

        scales_new = torch.cat([neg_scales_new, pos_scales_new])
        scales_new = torch.where(scales_new < 1e-7, torch.tensor(1e-7).to(device), scales_new)
        Qbias_new = Qbias

   return scales_new, Qbias_new

def update_nonuniform_asym(x, scales, Qbias, Qn, Qp, qmode, layer_type, is_weight, bias, ddp, dim_list):
    device = x.device
    x_1dim, info = flatten_except_dims(x, dim_list)
    pos_scale = scales[..., :]

    cumsum_scale = torch.cumsum(pos_scale, dim=-1)
    trans_pt = cumsum_scale - pos_scale / 2

    y = (x_1dim - Qbias)                             # [N]
    N = y.numel()

    # Sort x and y using the same permutation, ordered by y.
    sort_idx = torch.argsort(y)                      # [N]
    y_sorted  = y[sort_idx]                          # [N]
    x_sorted  = x_1dim[sort_idx]                     # [N]

    # prefix[k] is the sum of x_sorted[:k].
    prefix = torch.cat([x_sorted.new_zeros(1), x_sorted.cumsum(dim=0)])  # [N+1]
    sum_x  = x_sorted.sum()

    # Find the first value strictly above each threshold.
    # k[i] is the first index where y_sorted exceeds trans_pt[i].
    k = torch.searchsorted(y_sorted, trans_pt, right=True)               # [Qp], int64

    # The fraction of samples above threshold i is (N - k[i]) / N.
    diag = (N - k).to(x_1dim.dtype) / float(N)

    # Sum x above each threshold and divide by the total sample count.
    #                    = (sum_x - prefix[k_i]) / N
    v_p = (sum_x - prefix[k]).to(x_1dim.dtype) / float(N)

    # Each pair of thresholds uses the fraction above the larger threshold.
    Qp = trans_pt.size(0)
    idx = torch.arange(Qp, device=trans_pt.device)
    I, J = torch.meshgrid(idx, idx, indexing='ij')
    Sigma_pp = diag[torch.maximum(I, J)]


    if bias:
        Sigma_pz = torch.zeros(Qp, 1, device=device)
        Sigma_zz = torch.zeros(1, 1, device=device)
        Sigma_pz = diag
        Sigma_zz = torch.ones_like(x_1dim).mean()
        v_tot = torch.cat([v_p, torch.mean(x_1dim).unsqueeze(-1)], dim=-1)
        Sigma_tot = torch.zeros(Qp + 1, Qp + 1, device=device)
        Sigma_tot[:Qp, :Qp] = Sigma_pp
        Sigma_tot[:Qp, Qp:] = Sigma_pz
        Sigma_tot[Qp:, Qp:] = Sigma_zz
        diag = Sigma_tot.diagonal()
        if (diag == 0).any():
            logger.info(f"Sigma_tot diag contains zero: {diag}")
        try:
            Qparm_new = torch.mv(torch.inverse(Sigma_tot), v_tot)
        except RuntimeError as e:
            logger.info(f"[is_weight={is_weight}] torch.inverse() failed, fallback to pinv:{e}")
            # Fall back to the pseudoinverse.
            Qparm_new = torch.mv(torch.linalg.pinv(Sigma_tot), v_tot)
        scales_new = Qparm_new[:Qn + Qp]
        scales_new = torch.where(scales_new < 1e-7, torch.tensor(1e-7).to(device), scales_new)
        Qbias_new = Qparm_new[Qn + Qp:]

    else:
        if ddp:
            torch.distributed.barrier()
            torch.distributed.all_reduce(Sigma_pp)
            torch.distributed.all_reduce(v_p)
            torch.distributed.barrier()

        det_pp = torch.linalg.det(Sigma_pp)

        try:
            # Try the matrix inverse first.
            pos_scales_new = torch.mv(torch.inverse(Sigma_pp), v_p)
        except RuntimeError as e:
            logger.info(f"[is_weight={is_weight}] torch.inverse() failed, fallback to pinv:{e}")
            # Fall back to the pseudoinverse.
            pos_scales_new = torch.mv(torch.linalg.pinv(Sigma_pp), v_p)

        scales_new = pos_scales_new
        scales_new = torch.where(scales_new < 1e-7, torch.tensor(1e-7).to(device), scales_new)
        Qbias_new = Qbias

    return scales_new, Qbias_new

def MSE_nonuniform_sym_UniQ(x, scales, Qbias, Qn, Qp, bias):
   device = x.device
   shape = x.shape
   x_1dim = x.view(-1)
   neg_scale = scales[:Qn]
   zero_scale = scales[Qn].unsqueeze(0)
   pos_scale = scales[Qn+1:]

   Sigma_tot = torch.zeros(Qn + Qp + 1, Qn + Qp + 1, device=device)
   v_tot = torch.zeros(Qn + Qp + 1, device=device)

   # negative
   cumsum_scale = torch.cumsum(neg_scale, dim=0) + zero_scale / 2
   trans_pt = cumsum_scale - neg_scale / 2
   for i in range(Qn):
         sigma = (-x_1dim > trans_pt[i])
         Sigma_tot[i, i] = torch.sum(sigma)
         Sigma_tot[i, Qn] = Sigma_tot[i, i] * 0.5
         Sigma_tot[Qn, i] = Sigma_tot[i, Qn]
         v_tot[i] = -torch.sum(sigma * x_1dim)
   for i in range(Qn):
      for j in range(Qn):
            if i > j:
               Sigma_tot[i, j] = Sigma_tot[i, i]
            if i < j:
               Sigma_tot[i, j] = Sigma_tot[j, j]

   # zero comonents
   v_tot[Qn] = 0.5 * torch.sum(x_1dim * torch.sign(x_1dim))
   Sigma_tot[Qn,Qn] = 0.25 * torch.sum(torch.sign(x_1dim)**2)

   # positive components
   cumsum_scale = torch.cumsum(pos_scale, dim=0) + zero_scale / 2
   trans_pt = cumsum_scale - pos_scale / 2

   for i in range(Qp):
         sigma = (x_1dim > trans_pt[i])
         Sigma_tot[Qn+1+i, Qn+1+i] = torch.sum(sigma)
         Sigma_tot[Qn+1+i, Qn] = Sigma_tot[Qn+1+i, Qn+1+i] * 0.5
         Sigma_tot[Qn, Qn+1+i] = Sigma_tot[Qn+1+i, Qn]
         v_tot[Qn+1+i] = torch.sum(sigma * x_1dim)

   for i in range(Qp):
      for j in range(Qp):
            if i > j:
               Sigma_tot[Qn+1+i, Qn+1+j] = Sigma_tot[Qn+1+i, Qn+1+i]
            if i < j:
               Sigma_tot[Qn+1+i, Qn+1+j] = Sigma_tot[Qn+1+j, Qn+1+j]


   scales_new = torch.mv(torch.inverse(Sigma_tot), v_tot)
   neg_scale_new = scales_new[:Qn]
   zero_scale_new = scales_new[Qn].unsqueeze(0)
   pos_scale_new = scales_new[Qn + 1:]

   cumsum_pos_zero_scale = torch.cumsum(pos_scale_new, dim=0) + zero_scale_new / 2
   cumsum_neg_zero_scale = torch.cumsum(neg_scale_new, dim=0) + zero_scale_new / 2
   scale_all = torch.cat([-neg_scale_new.flip(dims=(0,)),torch.tensor([0], device=device), pos_scale_new])
   cumsum_all_1 = torch.cat([(-cumsum_neg_zero_scale).flip(dims=(0,)), torch.tensor([0], device=device), cumsum_pos_zero_scale])
   cumsum_all_2 = torch.cat([(-cumsum_neg_zero_scale).flip(dims=(0,)), -zero_scale_new / 2, zero_scale_new / 2, cumsum_pos_zero_scale])
   idx1 = torch.searchsorted(cumsum_all_1 - scale_all/2, x_1dim)

   y = cumsum_all_2[idx1]
   loss = torch.mean((x_1dim - y)**2)
   Qbias_new = Qbias

   return scales_new, Qbias_new, loss
