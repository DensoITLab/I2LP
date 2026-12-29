from typing import Tuple, Dict, Any, Union
import torch
import torch.nn as nn
from ..quantizer import module_quantization as Q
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
        # Legacy training checkpoints also store an argparse.Namespace.
        from argparse import Namespace
        with torch.serialization.safe_globals([Namespace]):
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


def change_bitsets_from_bit_list(modules, bit_list, mode):
    target_class = (Q.QLinear, Q.QConv2d)
    j = 0
    for i, (name, m) in enumerate(modules.named_modules()):
        if isinstance(m, target_class):
            num_bits = bit_list[j]
            j += 1
            if mode == 'activation':
                    m.x_num_bits = num_bits
                    m.x_quantizer.num_bits = num_bits
                    if m.first_layer:
                        m.x_quantizer.Qn = 2**(m.x_num_bits-1)
                        m.x_quantizer.Qp = 2**(m.x_num_bits-1) - 1
                    else:
                        m.x_quantizer.Qn = 0
                        m.x_quantizer.Qp = 2**m.x_num_bits - 1
            elif mode == 'weight':
                m.w_num_bits = num_bits
                m.w_quantizer.num_bits = num_bits
                m.w_quantizer.Qn = 2**(m.w_num_bits-1)
                m.w_quantizer.Qp = 2**(m.w_num_bits-1) - 1
            else:
                raise ValueError(f"Unsupported mode: {mode}. Use 'activation' or 'weight'.")


def _unwrap_ddp(module):
    return module.module if hasattr(module, "module") else module


def _prepare_fp_output_init_cache(net, teacher_net, inputs):
    teacher_root = _unwrap_ddp(teacher_net)
    targets = []
    for name, module in net.named_modules():
        if not isinstance(module, Q.QLinear):
            continue
        if getattr(module, "x_initializer_candidate_selection", "input_mse") != "fp_output_mse":
            continue
        if getattr(module, "act_quant_place", None) != "front":
            continue
        if module.x_quantizer is None or module.x_initializer is None:
            continue
        if getattr(module.x_initializer, "__name__", "") != "uniMSE_initializer":
            continue
        try:
            teacher_layer = teacher_root.get_submodule(name)
        except Exception:
            continue
        targets.append((name, module, teacher_layer))

    if not targets:
        return

    cached = {}
    handles = []

    def _make_hook(module_name):
        def _hook(_, input_batch, output_batch):
            cached[module_name] = (
                input_batch[0].detach().cpu(),
                output_batch.detach().cpu(),
            )
        return _hook

    for name, _, teacher_layer in targets:
        handles.append(teacher_layer.register_forward_hook(_make_hook(name)))

    try:
        teacher_net.eval()
        with torch.no_grad():
            _ = teacher_net(inputs)
    finally:
        for handle in handles:
            handle.remove()

    for name, module, _ in targets:
        fp_pair = cached.get(name, None)
        if fp_pair is None:
            module.fp_init_input_cache = None
            module.fp_init_output_cache = None
            continue
        module.fp_init_input_cache = fp_pair[0]
        module.fp_init_output_cache = fp_pair[1]


def stepsize_init(net, dataloader, device, max_epochs, num_batches=1, initialization = True, teacher_net=None):
    net.train()
    torch.set_grad_enabled(False)

    with torch.no_grad():
        if initialization:
            for epoch in range(max_epochs):
                for i, (inputs, labels) in enumerate(dataloader):
                    inputs, labels = inputs.to(device), labels.to(device)
                    if teacher_net is not None:
                        _prepare_fp_output_init_cache(net, teacher_net, inputs)
                    outputs = net(inputs)
                    if i == 0 and epoch == 0:
                        logger.info('Set w_init_state to True')
                        for idx, (name, m) in enumerate(net.named_modules()):
                            if type(m) in (Q.QLinear, Q.QConv2d):
                                m.w_init_state.data = torch.tensor(True).to(device)
                    if i + 1 == num_batches:
                        break

        logger.info('Set x_init_state to True')
        for idx, (name, m) in enumerate(net.named_modules()):
            if type(m) in (Q.QLinear, Q.QConv2d):
                m.x_init_state.data = torch.tensor(True).to(device)
