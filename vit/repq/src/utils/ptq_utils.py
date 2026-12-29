import torch
import torch.nn as nn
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

def set_channel_wise_after_ln(model: nn.Module):
    model.eval()

    @torch.no_grad()
    def _recurse(mod: nn.Module, found_ln: nn.LayerNorm = None):
        for name, child in mod.named_children():
            if is_ln(child):
                found_ln = child

            elif is_absorbing(child):
                if found_ln is not None:
                    ln_xq = child.x_quantizer
                    ln_xq.qmode = 'channel_wise'
                    child.x_init_state = torch.tensor(False)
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

                    found_ln = None

            else:
                found_ln = _recurse(child, found_ln)

        return found_ln

    leftover = _recurse(model, None)
    if leftover is not None:
        logger.info("[warn] finding LayerNorm left without absorber")
    return leftover

@torch.no_grad()
def _RepQreparams_set(linear: nn.Linear, ln: nn.LayerNorm):

    act_scale = linear.x_quantizer.scale
    act_Qbias = linear.x_quantizer.Qbias

    layerwise_scale = torch.mean(act_scale)
    layerwise_Qbias = torch.mean(act_Qbias/act_scale) * layerwise_scale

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
    linear.x_quantizer.scale = nn.Parameter(layerwise_scale)
    linear.x_quantizer.init_scale = torch.tensor([layerwise_scale], device=linear.x_quantizer.scale.device)
    linear.x_quantizer.Qbias = nn.Parameter(layerwise_Qbias)
    linear.x_quantizer.init_Qbias = torch.tensor([layerwise_Qbias], device=linear.x_quantizer.Qbias.device)
    linear.w_init_state = torch.tensor(False)
    linear.w_quantizer.init_scale = None

# ---Set channel wise after ln ---
def set_repQreparam(model: nn.Module):
    model.eval()

    @torch.no_grad()
    def _recurse(mod: nn.Module, found_ln: nn.LayerNorm = None):
        for name, child in mod.named_children():
            if is_ln(child):
                found_ln = child

            elif is_absorbing(child):
                if found_ln is not None:
                    _RepQreparams_set(child, found_ln)
                    found_ln = None

            else:
                found_ln = _recurse(child, found_ln)

        return found_ln

    leftover = _recurse(model, None)
    if leftover is not None:
        logger.info("[warn] finding LayerNorm left without absorber")
    return leftover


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
