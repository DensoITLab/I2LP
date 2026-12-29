from typing import Tuple, Dict, Any, Union
import torch
import torch.nn as nn
from ..utils import ptq_utils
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


def load_from_FP32_model(checkpoint_fpath, init_format, model):
    """Require a complete checkpoint before replacing any initialized weights."""
    if init_format == "safetensors":
        from safetensors.torch import load_file
        state = load_file(str(checkpoint_fpath), device="cpu")
    elif init_format == "pth":
        checkpoint = torch.load(checkpoint_fpath, map_location="cpu", weights_only=True)
        if not isinstance(checkpoint, dict):
            raise ValueError(f"Expected a state dictionary in {checkpoint_fpath}")
        state = checkpoint.get("state_dict", checkpoint)
    else:
        raise ValueError(f"Unsupported checkpoint format: {init_format!r}")

    if not isinstance(state, dict) or not state:
        raise ValueError(f"Missing or empty state dictionary in {checkpoint_fpath}")

    expected = model.state_dict()
    weights = {}
    for name, tensor in state.items():
        if not isinstance(name, str) or not isinstance(tensor, torch.Tensor):
            raise ValueError(f"Invalid state dictionary entry in {checkpoint_fpath}: {name!r}")
        key = name.removeprefix("module.")
        if key in weights:
            raise ValueError(f"Duplicate checkpoint key: {key}")
        if key not in expected:
            raise ValueError(f"Unexpected checkpoint key: {key}")
        if tensor.shape != expected[key].shape:
            raise ValueError(f"Shape mismatch for {key}: expected {tuple(expected[key].shape)}, "
                             f"got {tuple(tensor.shape)}")
        weights[key] = tensor
    missing = sorted(expected.keys() - weights.keys())
    if missing:
        raise ValueError(f"Incomplete checkpoint {checkpoint_fpath}: missing {len(missing)} "
                         f"keys including {', '.join(missing[:5])}")

    model.load_state_dict(weights, strict=True)
    return model
