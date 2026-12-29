from typing import Tuple, Dict, Any, Union
import torch
import torch.nn as nn
from ..quantizer import module_quantization as Q
import logging
from ..utils import ptq_utils
logger = logging.getLogger('I2LP.module_utils')
Attention = ptq_utils.resolve_timm_attention()


def replace_target_module(model: nn.Module,
                          module_names: Union[Tuple[str], str],
                          new_module: nn.Module,
                          i: int=0):
    """Helper function to convert target module"""
    if isinstance(module_names, str):
        model.add_module(module_names, new_module(getattr(model, module_names)))
        return model
    m_out = model
    target_module = getattr(m_out, module_names[i])
    if i == len(module_names) - 1:
        m_out.add_module(module_names[i], new_module(target_module))
    else:
        m_out.add_module(module_names[i], replace_target_module(target_module, module_names, new_module, i + 1))
    return m_out


def convert_module(module: nn.Module, replacement_dict: Dict[Any, nn.Module]):
    """Helper function to convert all Conv2d and Linear modules to QModule"""
    module_output = module
    if isinstance(module, Attention):
        module_output = replacement_dict[type(module)](module)
    if isinstance(module, (nn.Conv2d, nn.Linear)):
        module_output = replacement_dict[type(module)](module)
    for name, child in module.named_children():
        module_output.add_module(name, convert_module(child, replacement_dict))
    del module
    return module_output


def replace_module(model: nn.Module,
                   replacement_dict: Dict[nn.Module, nn.Module],
                   exception_dict: Dict[Union[Tuple[str], str], nn.Module]=None):
    """
    Replace all layers in the original model with new layers corresponding to `replacement_dict`.
    """
    model = convert_module(model, replacement_dict)
    if exception_dict is not None and len(exception_dict) > 0:
        for k, v in exception_dict.items():
            replace_target_module(model, k, v)
    return model


def stepsize_init(net, dataloader, device, max_epochs, num_batches=1, initialization = True):
    net.train()
    torch.set_grad_enabled(False)

    with torch.no_grad():
        if initialization:
            for epoch in range(max_epochs):
                for i, (inputs, labels) in enumerate(dataloader):
                    inputs, labels = inputs.to(device), labels.to(device)
                    outputs = net(inputs)
                    if i == 0 and epoch == 0:
                        logger.info('Set w_init_state to True')
                        for idx, (name, m) in enumerate(net.named_modules()):
                            if type(m) in (Q.QLinear, Q.QConv2d, Q.QAttention):
                                m.w_init_state.data = torch.tensor(True).to(device)
                    if i + 1 == num_batches:
                        break

        logger.info('Set x_init_state to True')
        for idx, (name, m) in enumerate(net.named_modules()):
            if type(m) in (Q.QLinear, Q.QConv2d, Q.QAttention):
                m.x_init_state.data = torch.tensor(True).to(device)
