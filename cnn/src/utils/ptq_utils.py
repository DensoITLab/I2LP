import torch
import torch.nn as nn
from ..quantizer import module_quantization as Q
import timm
# resolve_class looks up class names from the experiment configuration in globals().
from timm.models.resnet import BasicBlock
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

# i/o hook are taken and modified from BRECQ repository
# https://github.com/yhhhli/BRECQ
def save_inp_oup_data(fpmodel, qmodel, fpmodule, qmodule, cali_data,
                      keep_gpu: bool = True):

    device = next(fpmodel.parameters()).device
    get_inp_out_fp = GetLayerInpOut(fpmodel, fpmodule, device=device)
    get_inp_out_q = GetLayerInpOut(qmodel, qmodule, device=device)
    cached_batches = []
    torch.cuda.empty_cache()

    for i, (inputs, labels) in enumerate(cali_data):
        inputs, labels = inputs.to(device), labels.to(device)
        cur_inp_FP, cur_out = get_inp_out_fp(inputs)
        cur_inp, cur_out_q = get_inp_out_q(inputs)
        cached_batches.append((cur_inp.cpu(), cur_out.cpu(), cur_inp_FP.cpu()))

    cached_inps = torch.cat([x[0] for x in cached_batches])
    cached_outs = torch.cat([x[1] for x in cached_batches])
    cached_inps_FP = torch.cat([x[2] for x in cached_batches])
    torch.cuda.empty_cache()
    if keep_gpu:
        cached_inps = cached_inps.to(device)
        cached_outs = cached_outs.to(device)
    return cached_inps, cached_outs, cached_inps_FP


class GetLayerInpOut:
    def __init__(self, model, layer,
                 device: torch.device):
        self.model = model
        self.layer = layer
        self.device = device
        self.data_saver = DataSaverHook(store_input=True, store_output=True, stop_forward=True)

    def __call__(self, model_input):
        self.model.eval()

        handle = self.layer.register_forward_hook(self.data_saver)
        with torch.no_grad():
            try:
                _ = self.model(model_input.to(self.device))
            except StopForwardException:
                pass

        handle.remove()

        return self.data_saver.input_store[0].detach(), self.data_saver.output_store.detach()


class DataSaverHook:
    """
    Forward hook that stores the input and output of a block
    """
    def __init__(self, store_input=False, store_output=False, stop_forward=False):
        self.store_input = store_input
        self.store_output = store_output
        self.stop_forward = stop_forward

        self.input_store = None
        self.output_store = None

    def __call__(self, module, input_batch, output_batch):
        if self.store_input:
            self.input_store = input_batch
        if self.store_output:
            self.output_store = output_batch
        if self.stop_forward:
            raise StopForwardException


class StopForwardException(Exception):
    """
    Used to throw and catch an exception to stop traversing the graph
    """
    pass

def resolve_class(name: str, model_name=None):
    if hasattr(Q, name):
        return getattr(Q, name)
    if name in globals():
        return globals()[name]

    # Look up the class by name in a timm model.
    model = timm.create_model(model_name, pretrained=False)
    for m in model.modules():
        if type(m).__name__ == name:
            return type(m)
    raise ValueError(f"{name} is not a valid class name in Q or globals()")
