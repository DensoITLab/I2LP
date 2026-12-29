import torch
import torch.nn as nn
import timm
from timm.layers import BatchNormAct2d
import logging
logger = logging.getLogger('I2LP.PTQ_utils')

# BN foldings are taken from BRECQ repository
# https://github.com/yhhhli/BRECQ
class StraightThrough(nn.Module):
    def forward(self, input):
        return input


def _fold_bn(conv_module, bn_module):
    w = conv_module.weight.data
    y_mean = bn_module.running_mean
    y_var = bn_module.running_var
    safe_std = torch.sqrt(y_var + bn_module.eps)
    w_view = (conv_module.out_channels, 1, 1, 1)
    if bn_module.affine:
        weight = w * (bn_module.weight / safe_std).view(w_view)
        beta = bn_module.bias - bn_module.weight * y_mean / safe_std
        if conv_module.bias is not None:
            bias = bn_module.weight * conv_module.bias / safe_std + beta
        else:
            bias = beta
    else:
        weight = w / safe_std.view(w_view)
        beta = -y_mean / safe_std
        if conv_module.bias is not None:
            bias = conv_module.bias / safe_std + beta
        else:
            bias = beta
    return weight, bias


def fold_bn_into_conv(conv_module, bn_module):
    w, b = _fold_bn(conv_module, bn_module)
    if conv_module.bias is None:
        conv_module.bias = nn.Parameter(b)
    else:
        conv_module.bias.data = b
    conv_module.weight.data = w
    # set bn running stats
    bn_module.running_mean = bn_module.bias.data
    bn_module.running_var = bn_module.weight.data ** 2


def is_timm_bn_act(m):
    return isinstance(m, BatchNormAct2d)

def is_bn(m):
    return isinstance(m, nn.BatchNorm2d) or isinstance(m, nn.BatchNorm1d)


def is_absorbing(m):
    return (isinstance(m, nn.Conv2d)) or isinstance(m, nn.Linear)


def search_fold_and_remove_bn(model):
    model.eval()
    prev = None
    for n, m in model.named_children():
        if is_timm_bn_act(m):
            fold_bn_into_conv(prev, m)
            setattr(model, n, m.act)
            logger.info(f"folding BNAct2d into conv: {n}")
        elif is_bn(m) and is_absorbing(prev):
            logger.info(f"folding BN into conv: {n}")
            fold_bn_into_conv(prev, m)
            # set the bn module to straight through
            setattr(model, n, StraightThrough())
        elif is_absorbing(m):
            prev = m
        else:
            prev = search_fold_and_remove_bn(m)
    return prev

# fold layer normalization into post linear
def is_ln(m):
    return isinstance(m, nn.LayerNorm)

@torch.no_grad()
def _fold_ln_affine_linear(linear: nn.Linear, ln: nn.LayerNorm):
    """Fold the preceding LayerNorm affine transform into a linear layer.

    The normalized shape must be (linear.in_features,). Treat a missing
    linear bias as zero and compute both updates from the original weights.
        W_new = W_old @ diag(gamma)
        b_new = b_old + W_old @ beta
    """
    assert is_absorbing(linear) and is_ln(ln), "types must be (Linear, LayerNorm)"
    assert ln.normalized_shape == (linear.in_features,), \
        f"shape mismatch: LN {ln.normalized_shape} vs Linear.in_features {linear.in_features}"

    # Use the identity transform if LayerNorm has no affine parameters.
    if ln.elementwise_affine and ln.weight is not None and ln.bias is not None:
        gamma = ln.weight.detach()              # [in]
        beta  = ln.bias.detach()                # [in]
    else:
        gamma = torch.ones(linear.in_features, device=linear.weight.device, dtype=linear.weight.dtype)
        beta  = torch.zeros_like(gamma)

    W_old = linear.weight.detach()              # [out, in]
    b_old = (linear.bias.detach()
             if linear.bias is not None else
             torch.zeros(W_old.size(0), device=W_old.device, dtype=W_old.dtype))

    W_new = W_old * gamma.unsqueeze(0)          # Scale each column.
    b_new = b_old + (W_old @ beta)              # Use the original weights for the bias update.

    return W_new, b_new

@torch.no_grad()
def _apply_fold_into_linear(linear: nn.Linear, ln: nn.LayerNorm,
                            disable_affine: bool = True, freeze_affine: bool = True):
    W_new, b_new = _fold_ln_affine_linear(linear, ln)
    linear.weight.copy_(W_new)
    if linear.bias is None:
        linear.bias = nn.Parameter(b_new)
    else:
        linear.bias.copy_(b_new)

    # Reset the LayerNorm affine parameters and optionally freeze them.
    if disable_affine:
        ln.elementwise_affine = False
    if ln.weight is not None:
        ln.weight.data.fill_(1.0)
        ln.weight.requires_grad_(not freeze_affine)
    if ln.bias is not None:
        ln.bias.data.fill_(0.0)
        ln.bias.requires_grad_(not freeze_affine)

# Use the same traversal as search_fold_and_remove_bn.
def search_fold_and_disable_ln_affine(model: nn.Module):
    """Fold each pending LayerNorm transform into the next linear layer.

    Return any unpaired LayerNorm to the parent so the traversal can
    match it with a linear layer in a later subtree.
    """
    model.eval()

    @torch.no_grad()
    def _recurse(mod: nn.Module, pending_ln: nn.LayerNorm = None):
        for name, child in mod.named_children():
            if is_ln(child) and child.elementwise_affine and (child.weight is not None) and (child.bias is not None):
                pending_ln = child
                pending_ln = _recurse(child, pending_ln)

            elif is_absorbing(child):
                if pending_ln is not None:
                    try:
                        _apply_fold_into_linear(child, pending_ln, disable_affine=True, freeze_affine=True)
                        pending_ln = None
                    except AssertionError as e:
                        logger.info(f"[shape-skip] {name}: {e}")
                pending_ln = _recurse(child, pending_ln)

            else:
                pending_ln = _recurse(child, pending_ln)

        return pending_ln

    leftover = _recurse(model, None)
    if leftover is not None:
        logger.info("[warn] pending LayerNorm left without absorber")
    return leftover


# ---Set channel wise after ln ---
def set_channel_wise_after_ln(
    model: nn.Module,
    return_pairs: bool = False,
    absorber_modules=None,
):
    model.eval()
    reparam_pairs = []
    absorber_modules = (
        None if absorber_modules is None else set(absorber_modules)
    )

    @torch.no_grad()
    def _recurse(mod: nn.Module, found_ln: nn.LayerNorm = None):
        for name, child in mod.named_children():
            if is_ln(child):
                found_ln = child

            elif is_absorbing(child):
                if found_ln is not None:
                    if (
                        absorber_modules is not None
                        and child not in absorber_modules
                    ):
                        # The official AdaLog path only reparameterizes
                        # qkv/fc1/reduction. Do not carry an excluded LN into a
                        # later, unrelated Linear such as the classifier head.
                        found_ln = None
                        continue
                    if not hasattr(child, 'x_quantizer') or child.x_quantizer is None:
                        raise RuntimeError(
                            "RepQ reparameterization requires an activation "
                            f"quantizer, but {child.__class__.__name__} has none."
                        )
                    ln_xq = child.x_quantizer
                    ln_xq.qmode = 'channel_wise'
                    child.x_init_state.fill_(False)
                    if ln_xq.init_scale is not None:
                        ln_xq.init_scale = None
                    if ln_xq.init_Qbias is not None:
                        ln_xq.init_Qbias = None
                    ln_xq.layer_type = child.layer_type
                    ln_xq.params_set(ln_xq.num_bits,
                                     mode=ln_xq.mode,
                                     is_first_layer=ln_xq.is_first_layer,
                                     bias=ln_xq.bias,
                                     qmode=ln_xq.qmode,
                                     num_features=child.in_features if hasattr(child, 'in_features') else child.in_channels,
                                     layer_type=ln_xq.layer_type)
                    # params_set() reconstructs scale/Qbias with torch.tensor,
                    # whose default device is CPU.  At this point the wrapped
                    # model may already be on CUDA, so restore the quantizer to
                    # the absorber's device/dtype before calibration.
                    ln_xq.to(
                        device=child.weight.device,
                        dtype=child.weight.dtype,
                    )

                    reparam_pairs.append((child, found_ln))
                    found_ln = None

            else:
                found_ln = _recurse(child, found_ln)

        return found_ln

    leftover = _recurse(model, None)
    if leftover is not None:
        logger.info("[warn] finding LayerNorm left without absorber")
    if return_pairs:
        return leftover, reparam_pairs
    return leftover

@torch.no_grad()
def _RepQreparams_set(linear: nn.Linear, ln: nn.LayerNorm):

    act_scale = linear.x_quantizer.scale
    act_Qbias = linear.x_quantizer.Qbias

    layerwise_scale = torch.mean(act_scale).view(1)
    layerwise_Qbias = (
        torch.mean(act_Qbias / act_scale) * layerwise_scale
    ).view(1)

    r = act_scale / layerwise_scale
    b = - layerwise_Qbias + act_Qbias / r

    ln.weight.data = ln.weight.data / r
    ln.bias.data = ln.bias.data / r - b

    linear.weight.data = linear.weight.data * r
    if linear.bias is not None:
        linear.bias.data = linear.bias.data + torch.mm(linear.weight.data, b.reshape(-1,1)).reshape(-1)
    else:
        linear.bias = nn.Parameter(torch.Tensor(linear.out_features))
        linear.bias.data = torch.mm(linear.weight.data, b.reshape(-1,1)).reshape(-1)
    linear.x_quantizer.qmode = 'layer_wise'
    linear.x_quantizer.scale = nn.Parameter(layerwise_scale.detach().clone())
    linear.x_quantizer.init_scale = layerwise_scale.detach().clone()
    linear.x_quantizer.Qbias = nn.Parameter(layerwise_Qbias.detach().clone())
    linear.x_quantizer.init_Qbias = layerwise_Qbias.detach().clone()
    linear.w_init_state.fill_(False)
    if linear.w_quantizer is not None:
        linear.w_quantizer.init_scale = None
        linear.w_quantizer.init_Qbias = None
    return r.detach(), b.detach()

# ---Set channel wise after ln ---
def resolve_timm_attention():
    """Return the Attention class for timm 1.x.

    Try timm.layers first, then timm.models.vision_transformer.
    Raise ImportError if neither module exposes Attention.
    """
    try:
        from timm.layers import Attention as _Attention  # Some timm versions expose Attention here.
        return _Attention
    except ImportError:
        pass

    try:
        from timm.models.vision_transformer import Attention as _Attention  # Fall back to the Vision Transformer implementation.
        return _Attention
    except ImportError as e:
        try:
            import timm
            ver = getattr(timm, "__version__", "?")
        except Exception:
            ver = "?"
        raise ImportError(
            f"Could not find Attention in timm {ver}."
            " Use a version that provides timm.layers.Attention or timm.models.vision_transformer.Attention."
        ) from e
