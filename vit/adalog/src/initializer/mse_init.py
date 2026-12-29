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
