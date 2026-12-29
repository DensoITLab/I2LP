from typing import Tuple, Dict, Any, Union
import torch
import torch.nn as nn
from ..quantizer import module_quantization as Q
from timm.models.eva import EvaAttention
import logging
logger = logging.getLogger('I2LP.module_utils')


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
    if isinstance(module, EvaAttention):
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
        if key not in expected and f"backbone.{key}" in expected:
            key = f"backbone.{key}"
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


def _make_batch_size_override_loader(dataloader, batch_size_override):
    if batch_size_override is None or batch_size_override <= 0:
        return dataloader
    if not hasattr(dataloader, "dataset") or not hasattr(dataloader, "sampler"):
        return dataloader
    if getattr(dataloader, "batch_size", None) == batch_size_override:
        return dataloader

    loader_kwargs = {
        "dataset": dataloader.dataset,
        "batch_size": batch_size_override,
        "sampler": dataloader.sampler,
        "num_workers": dataloader.num_workers,
        "pin_memory": dataloader.pin_memory,
        "drop_last": dataloader.drop_last,
        "collate_fn": dataloader.collate_fn,
        "worker_init_fn": dataloader.worker_init_fn,
        "generator": dataloader.generator,
    }
    if hasattr(dataloader, "persistent_workers"):
        loader_kwargs["persistent_workers"] = dataloader.persistent_workers
    if hasattr(dataloader, "prefetch_factor") and dataloader.num_workers > 0:
        loader_kwargs["prefetch_factor"] = dataloader.prefetch_factor

    return torch.utils.data.DataLoader(**loader_kwargs)


def stepsize_init(net, dataloader, device, max_epochs, num_batches=1, initialization = True, batch_size_override=None):
    net.train()
    torch.set_grad_enabled(False)
    dataloader = _make_batch_size_override_loader(dataloader, batch_size_override)

    with torch.no_grad():
        if initialization:
            for epoch in range(max_epochs):
                for i, (inputs, labels) in enumerate(dataloader):
                    inputs, labels = inputs.to(device), labels.to(device)
                    outputs = net(inputs)
                    if i == 0 and epoch == 0:
                        logger.info('Set w_init_state to True')
                        for idx, (name, m) in enumerate(net.named_modules()):
                            if type(m) in (Q.QLinear, Q.QConv2d, Q.QEvaAttention):
                                m.w_init_state.data = torch.tensor(True).to(device)
                    if i + 1 == num_batches:
                        break

        logger.info('Set x_init_state to True')
        for idx, (name, m) in enumerate(net.named_modules()):
            if type(m) in (Q.QLinear, Q.QConv2d, Q.QEvaAttention):
                m.x_init_state.data = torch.tensor(True).to(device)
