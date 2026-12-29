import logging
logger = logging.getLogger('I2LP.bit_opt')

from ..quantizer import module_quantization as Q
import copy
import numpy as np
import torch

def get_alllayers_resource(net, dataloader):
    device = next(net.parameters()).device
    model = copy.deepcopy(net)
    layers_name = []
    layers_macs = []  # Multiply-accumulate count
    layers_params = []  # Parameter count

    inputs, _ = next(iter(dataloader))
    inputs = inputs.to(device)

    def _count_weight_params(module):
        if hasattr(module, "weight"):
            return module.weight.numel()
        else:
            total = 0
            for child in module.children():
                total += _count_weight_params(child)
            return total

    def forward_hook(module, inputs, output):
        if isinstance(module, Q.QConv2d):
            out_channels = module.out_channels
            in_channels = module.in_channels
            kernel_size = module.kernel_size[0] * module.kernel_size[1]
            output_height, output_width = output.shape[2], output.shape[3]
            input_height, input_width = inputs[0].shape[2], inputs[0].shape[3]

            # Count multiply-accumulate operations.
            if module.groups == in_channels and in_channels == out_channels:
                # depthwise conv
                macs = in_channels * kernel_size * output_height * output_width
            elif module.groups == 1:
                # standard conv
                macs = out_channels * in_channels * kernel_size * output_height * output_width
            else:
                # Each output channel uses the input channels in its group.
                macs = (in_channels // module.groups) * out_channels * kernel_size * output_height * output_width

            layers_macs.append(macs)

            # Count weight parameters.
            params = _count_weight_params(module)
            layers_params.append(params)
        elif isinstance(module, Q.QLinear):
            in_features = module.in_features
            out_features = module.out_features
            if inputs[0].dim() == 3:
                batch_size, num_tokens, _ = inputs[0].shape
                in_features = in_features * num_tokens  # Include all tokens in the MAC count.
            elif inputs[0].dim() == 2:
                logger.info(f"inputs[0].dim() == 2 Last Linear layer in MLP head")
                pass
            else:
                raise NotImplementedError(f"inputs[0].dim() == {inputs[0].dim()} is not supported.")

            # Count multiply-accumulate operations.
            macs = in_features * out_features
            layers_macs.append(macs)

            # Count weight parameters.
            params = _count_weight_params(module)
            layers_params.append(params)

    # Register forward hooks.
    hooks = []
    for name, module in model.named_modules():
        if isinstance(module, (Q.QConv2d, Q.QLinear)):
            layers_name.append(name)
            hooks.append(module.register_forward_hook(forward_hook))

    # Run a single forward pass in evaluation mode.
    model.eval()
    with torch.no_grad():
        model(inputs)

    # Remove the hooks.
    for hook in hooks:
        hook.remove()

    logger.info(f"layers_macs: {layers_macs}")
    logger.info(f"layers_params: {layers_params}")

    return {
        layer: {
            "macs": macs,
            "params": params
        }
        for layer, macs, params in zip(layers_name, layers_macs, layers_params)
    }


def make_search_params_list(original_num_bits, original_bit_candidates, search, radius=None):
    if search == 'local':
        p_list = original_bit_candidates
        j = p_list.index(original_num_bits)

        # Center the search window on the current bit width.
        start = max(0, j - radius)
        end = min(len(p_list), j + radius + 1)
        bit_candidates = p_list[start:end]

        # Extend the opposite end when the window reaches a boundary.
        while len(bit_candidates) < 2 * radius + 1:
            if start > 0:
                bit_candidates.insert(0, p_list[start - 1])
                start -= 1
            elif end < len(p_list):
                bit_candidates.append(p_list[end])
                end += 1
            else:
                break
            bit_candidates = p_list[start:end]
    elif search == 'global':
        bit_candidates = original_bit_candidates
    elif search == 'random':
        avaliable_candidates = [p for p in original_bit_candidates if p != original_num_bits]
        bit_candidates = np.random.choice(avaliable_candidates, radius*2, replace=False).tolist()
        bit_candidates.append(original_num_bits)
        bit_candidates = sorted(bit_candidates)
    elif search == 'bit_expansion':
        bit_candidates = [p for p in original_bit_candidates if p >= original_num_bits]
    return bit_candidates

def make_bit_candidates_list(cfg, blocks, search_method, epoch):
    bit_candidates_list =[]
    update_blocks = list(range(len(blocks)))
    if search_method == 'global':
        search_mode = "global"
        radius = None
    elif search_method == 'local':
        search_mode = "local"
        radius = cfg.bitselection.local_size_radius
    elif search_method == 'gradation':
        search_mode = "local"
        radius =  max((min(len(cfg.bitselection.bit_list_for_last_layer), len(cfg.bitselection.bit_list)) // 2) - epoch, cfg.bitselection.local_size_radius)
    elif search_method == 'random':
        search_mode = "random"
        radius = cfg.bitselection.local_size_radius
    elif search_method == 'random_block':
        num_total = len(blocks)
        num_update_blocks = min(cfg.bitselection.num_update_blocks,num_total)
        search_mode = "global"
        radius = None
        update_blocks = np.random.choice(num_total, num_update_blocks, replace=False).tolist() if epoch > 0 else update_blocks
    elif search_method == 'random_block_v2':
        num_total = len(blocks)
        num_update_blocks = min(cfg.bitselection.num_update_blocks,num_total)
        search_mode = "global"
        radius = None
        update_blocks = np.random.choice(num_total, num_update_blocks, replace=False).tolist()
    elif search_method == 'schedule_random_block':
        start = 0
        stage = 0
        interval = 2
        while epoch >= start + interval:
            start += interval
            interval += 1
            stage += 1
        num_total = len(blocks)
        num_update_blocks = cfg.bitselection.num_update_blocks - stage
        cfg.defrost()
        cfg.bitselection.early_stopping = False if num_update_blocks >= 1 else True
        cfg.freeze()
        num_update_blocks = max(min(num_update_blocks,num_total),1)
        logger.info(f"[TEST]num_update_blocks={num_update_blocks}")
        search_mode = "global"
        radius = None
        update_blocks = np.random.choice(num_total, num_update_blocks, replace=False).tolist() if epoch > 0 else update_blocks
    elif search_method == 'bit_expansion':
        search_mode = "bit_expansion"
        radius = None

    for i, (block_name, block_module) in enumerate(blocks.items()):
        original_num_bits = get_original_num_bit_in_block(block_module, cfg)
        if i == len(blocks) - 1:
            original_candidates = cfg.bitselection.bit_list_for_last_layer
        else:
            original_candidates = cfg.bitselection.bit_list
        if i in update_blocks:
            bit_candidates = make_search_params_list(original_num_bits, original_candidates, search_mode, radius)
        else:
            bit_candidates = [original_num_bits]
        bit_candidates_list.append(bit_candidates)
    return bit_candidates_list

def change_bitsets_in_target_modules(modules, num_bits, cfg):
    target_class = (Q.QLinear, Q.QConv2d)
    if isinstance(modules, target_class):
        if cfg.bitselection.var_x:
            modules.x_num_bits = num_bits
            modules.x_quantizer.num_bits = num_bits
            if modules.first_layer:
                modules.x_quantizer.Qn = 2**(modules.x_num_bits-1)
                modules.x_quantizer.Qp = 2**(modules.x_num_bits-1) - 1
            else:
                modules.x_quantizer.Qn = 0
                modules.x_quantizer.Qp = 2**modules.x_num_bits - 1

        if cfg.bitselection.var_w:
            modules.w_num_bits = num_bits
            modules.w_quantizer.num_bits = num_bits
            modules.w_quantizer.Qn = 2**(modules.w_num_bits-1)
            modules.w_quantizer.Qp = 2**(modules.w_num_bits-1) - 1
    else:
        for name, m in modules.named_modules():
            if isinstance(m, target_class):
                if cfg.bitselection.var_x:
                    m.x_num_bits = num_bits
                    m.x_quantizer.num_bits = num_bits
                    if m.first_layer:
                        m.x_quantizer.Qn = 2**(m.x_num_bits-1)
                        m.x_quantizer.Qp = 2**(m.x_num_bits-1) - 1
                    else:
                        m.x_quantizer.Qn = 0
                        m.x_quantizer.Qp = 2**m.x_num_bits - 1

                if cfg.bitselection.var_w:
                    m.w_num_bits = num_bits
                    m.w_quantizer.num_bits = num_bits
                    m.w_quantizer.Qn = 2**(m.w_num_bits-1)
                    m.w_quantizer.Qp = 2**(m.w_num_bits-1) - 1

def change_bitsets_in_target_blocks(blocks, num_bits_list, cfg):
    for i, (block_name, block_module) in enumerate(blocks.items()):
        num_bits = num_bits_list[i]
        change_bitsets_in_target_modules(block_module, num_bits, cfg)

def rescale_stepsize_in_target_modules(block_name, block_module, scale_bias_dict, cfg):
    def _apply_linear_or_conv(layer_name: str, m):
        # When one bit width is fixed, index the scale and bias by the other bit width.
        if cfg.bitselection.var_x:
           x_num_bits = m.x_num_bits
        else:
           x_num_bits = m.w_num_bits
        if cfg.bitselection.var_w:
           w_num_bits = m.w_num_bits
        else:
           w_num_bits = m.x_num_bits

        with torch.no_grad():
            m.x_quantizer.scale.copy_(scale_bias_dict[x_num_bits][layer_name]["x_scale"])
            m.x_quantizer.Qbias.copy_(scale_bias_dict[x_num_bits][layer_name]["x_bias"])
            m.w_quantizer.scale.copy_(scale_bias_dict[w_num_bits][layer_name]["w_scale"])
            m.w_quantizer.Qbias.copy_(scale_bias_dict[w_num_bits][layer_name]["w_bias"])

    if isinstance(block_module, (Q.QLinear, Q.QConv2d)):
        _apply_linear_or_conv(block_name, block_module)
        return

    prefix = (block_name + ".") if block_name else ""

    for rel_name, m in block_module.named_modules():
        # Skip the module itself, which named_modules() yields first with an empty name.
        if rel_name == "":
            continue

        name = prefix + rel_name

        if isinstance(m, (Q.QLinear, Q.QConv2d)):
            _apply_linear_or_conv(name, m)

    return

def rescale_stepsize_in_target_blocks(target_blocks, scale_bias_dict, cfg):
    for i, (block_name, block_module) in enumerate(target_blocks.items()):
        rescale_stepsize_in_target_modules(block_name, block_module, scale_bias_dict, cfg)

def replace_scale_bias_dict(scale_bias_dict, name, module, cfg):
    def _replace_linear_or_conv(layer_name: str, m):
        # When one bit width is fixed, index the scale and bias by the other bit width.
        if cfg.bitselection.var_x:
           x_num_bits = m.x_num_bits
        else:
           x_num_bits = m.w_num_bits
        if cfg.bitselection.var_w:
           w_num_bits = m.w_num_bits
        else:
           w_num_bits = m.x_num_bits
        scale_bias_dict[x_num_bits][layer_name]["x_scale"] = m.x_quantizer.scale.detach().clone()
        scale_bias_dict[x_num_bits][layer_name]["x_bias"]  = m.x_quantizer.Qbias.detach().clone()
        scale_bias_dict[w_num_bits][layer_name]["w_scale"] = m.w_quantizer.scale.detach().clone()
        scale_bias_dict[w_num_bits][layer_name]["w_bias"]  = m.w_quantizer.Qbias.detach().clone()

    if isinstance(module, (Q.QConv2d, Q.QLinear)):
        _replace_linear_or_conv(name, module)
        return

    prefix = (name + ".") if name else ""

    for rel_child_name, m in module.named_modules():
        # Skip the module itself, which named_modules() yields first with an empty name.
        if rel_child_name == "":
            continue

        child_name = prefix + rel_child_name
        if isinstance(m, (Q.QConv2d, Q.QLinear)):
            _replace_linear_or_conv(child_name, m)

    return

def replace_scale_bias_dict_in_target_blocks(scale_bias_dict, target_blocks, cfg):
    for i, (block_name, block_module) in enumerate(target_blocks.items()):
        replace_scale_bias_dict(scale_bias_dict, block_name, block_module, cfg)

def set_v_dict_all(v_dict: dict, net, name=None):
    for mod_name, m in net.named_modules():
        if isinstance(m, Q._BaseQuantizer) and hasattr(m, "v"):
            v_dict[f"{m.num_bits}|{mod_name}"] = m.v.detach().clone()

def set_v_from_v_dict(name, module, v_dict):
    if isinstance(module, Q._BaseQuantizer):
        if hasattr(module, "v"):
            key = f"{module.num_bits}|{name}"
            with torch.no_grad():
                module.v.copy_(v_dict[key])
    else:
        prefix = name + "."
        for later_name, m in module.named_modules():
            if isinstance(m, Q._BaseQuantizer) and hasattr(m, "v"):
                name = prefix + later_name
                key = f"{m.num_bits}|{name}"
                with torch.no_grad():
                    m.v.copy_(v_dict[key])

def set_v_from_v_dict_pre_sub(name, net, v_dict,
                      scope="subsequence",      # "subsequence" | "prefix"
                      include_start=True,       # Include the starting block.
                      missing="raise",           # "raise" | "skip"
                      target_classes=None):
    """Copy quantizer v values before or after the block containing name.

    Use "prefix" to copy earlier modules and "subsequence" to copy later
    modules in traversal order. With include_start=True, both scopes also
    copy the entire starting block. The block is the first matching
    instance of target_classes that contains the named module.

    For example, if name identifies a convolution in a basic block,
    include_start=False skips all quantizers in that block, regardless
    of which convolution was named.

    Set missing to "raise" to raise KeyError for an absent v_dict entry
    or to "skip" to log a warning and continue.
    """
    assert scope in ("subsequence", "prefix")

    found = False
    name_block = None
    in_block = False

    def _copy_v(mod_name, mod):
        key = f"{mod.num_bits}|{mod_name}"
        try:
            mod.v.copy_(v_dict[key])
        except KeyError:
            if missing == "raise":
                raise KeyError(f"Missing key in v_dict: {key}")
            logger.warning(f"Missing key in v_dict (skipped): {key}")

    if target_classes is not None:
        for parent_name, m in net.named_modules():
            if not isinstance(m, target_classes):
                continue

            for child_name, _child_module in m.named_modules():
                if child_name == "":
                    full_name = parent_name
                else:
                    full_name = f"{parent_name}.{child_name}" if parent_name else child_name
                if full_name == name:
                    name_block = parent_name
                    break

            if name_block is not None:  # Stop the outer search as well.
                break

        if name_block is None:
            logger.info(f"Did not find name_block (target_classes) for: {name}")
            # No matching block was found for this module name.


        for mod_name, m in net.named_modules():
            is_target_quant = isinstance(m, Q._BaseQuantizer) and hasattr(m, "v")

            if scope == "subsequence":
                # Skip modules until we reach the starting block.
                if not found and mod_name == name_block:
                    found = True
                    in_block = True
                    if include_start:
                        for child_name, child_module in m.named_modules():
                            if child_name == "":  # Skip the block itself.
                                continue
                            full_name = f"{mod_name}.{child_name}" if mod_name else child_name
                            is_target_quant_child = isinstance(child_module, Q._BaseQuantizer) and hasattr(child_module, "v")
                            if not is_target_quant_child:
                                continue
                            _copy_v(full_name, child_module)
                            # The outer traversal also visits these descendants.
                            # The in_block flag prevents a second copy.
                    continue  # Resume traversal after handling the starting block.

                # Skip the starting block's descendants in the outer loop.
                if in_block:
                    if mod_name.startswith(name_block + "."):
                        continue
                    else:
                        # Resume copying once we leave the starting block.
                        in_block = False

                if found and is_target_quant:
                    _copy_v(mod_name, m)

            else:  # scope == "prefix"
                # Copy up to the starting block, optionally include it, then stop.
                if mod_name == name_block:
                    found = True
                    if include_start:
                        for child_name, child_module in m.named_modules():
                            if child_name == "":  # Skip the block itself.
                                continue
                            full_name = f"{mod_name}.{child_name}" if mod_name else child_name
                            is_target_quant_child = isinstance(child_module, Q._BaseQuantizer) and hasattr(child_module, "v")
                            if not is_target_quant_child:
                                continue
                            _copy_v(full_name, child_module)
                    break


                if is_target_quant:
                    _copy_v(mod_name, m)

    if not found:
        logger.info(f"Did not find target module in set_v_from_v_dict: {name}")

def set_v_from_v_dict_exclude_subtree(exclude_names, net, v_dict, missing="raise"):
    """Restore quantizer v values outside the excluded module subtrees.

    Args:
        exclude_names: A module name or list of names to skip with their descendants.
        net: Model whose quantizers to update.
        v_dict: Values keyed by f"{num_bits}|{mod_name}".
        missing: Use "raise" for a missing key or "skip" to log a warning and continue.
    """
    if isinstance(exclude_names, str):
        exclude_names = [exclude_names]

    def _is_excluded(mod_name: str) -> bool:
        for base in exclude_names:
            if mod_name == base or mod_name.startswith(base + "."):
                return True
        return False

    applied, skipped = 0, 0
    with torch.no_grad():
        for mod_name, m in net.named_modules():
            if _is_excluded(mod_name):
                skipped += 1
                continue

            if isinstance(m, Q._BaseQuantizer) and hasattr(m, "v"):
                key = f"{m.num_bits}|{mod_name}"
                try:
                    m.v.copy_(v_dict[key])
                    applied += 1
                except KeyError:
                    if missing == "raise":
                        raise KeyError(f"Missing key in v_dict: {key}")
                    else:
                        logger.warning(f"Missing key in v_dict (skipped): {key}")

    logger.info(f"set_v_from_v_dict_exclude_subtree: applied={applied}, excluded={skipped}")


def change_init_state(block, flag, device):
    target_class = (Q.QLinear, Q.QConv2d)
    if isinstance(block, target_class):
        block.x_init_state.data = torch.tensor(flag).to(device)
        block.w_init_state.data = torch.tensor(flag).to(device)
    else:
        for name, m in block.named_modules():
            if isinstance(m, (Q.QLinear, Q.QConv2d)):
                m.x_init_state.data = torch.tensor(flag).to(device)
                m.w_init_state.data = torch.tensor(flag).to(device)

def change_init_state_sequence(key_module, net, flag, device):
    found = False
    for mod_name, m in net.named_modules():
        if not found:
            if m is key_module:
                change_init_state(m, flag, device)
                found = True
                continue
            else:
                continue
            # Stop at the first non-quantizer module
        if isinstance(m, (Q.QLinear, Q.QConv2d)):
            change_init_state(m, flag, device)

def change_init_state_in_target_blocks(target_blocks, flag, device):
    for i, (block_name, block_module) in enumerate(target_blocks.items()):
        change_init_state(block_module, flag, device)

def get_original_num_bit_in_block(m, cfg):
    if isinstance(m, (Q.QLinear, Q.QConv2d)):
        if cfg.bitselection.var_x:
            return m.x_num_bits
        elif cfg.bitselection.var_w:
            return m.w_num_bits
        else:
            raise ValueError("Please set var_x or var_w to True")
    else:
        for name, module in m.named_modules():
            if isinstance(module, (Q.QLinear, Q.QConv2d)):
                if cfg.bitselection.var_x:
                    return module.x_num_bits
                elif cfg.bitselection.var_w:
                    return module.w_num_bits
                else:
                    raise ValueError("Please set var_x or var_w to True")
        raise TypeError(f"Unsupported module type: {type(m)}")

def cache_input_batches(dataloader, device, keep_gpu: bool = True):
    """"""
    cached = []
    # save for the same inputs in dataloader with augmentation
    with torch.no_grad():
        for inputs, labels in dataloader:
            if keep_gpu:
                inputs, labels = inputs.to(device), labels.to(device)
            else:
                inputs, labels = inputs.cpu(), labels.cpu()

            cached.append((inputs, labels))
    return cached

def calculate_delta_q(cfg, net, cached_data, criterion,  original_total_loss):
    """
    Calculate the delta_q value for the given network and cached data.
    """
    delta_q = 0.0
    labels = None
    num_batches = len(cached_data)

    for i, (inputs, _) in enumerate(cached_data):
        outputs = net(inputs)
        new_loss, _ = criterion(outputs, labels, inputs)
        delta_q += new_loss
        if i == 0:
            for idx, (name, m) in enumerate(net.named_modules()):
                if type(m) in (Q.QLinear, Q.QConv2d):
                    m.w_init_state.data = torch.tensor(True).to(cfg.device)
    return ((delta_q - original_total_loss)/num_batches).item()

def calculate_resource(cfg, block_name, block_module, layers_info_dict, bits):
    if block_name in layers_info_dict:
        if cfg.bitselection.resource_method == "BOPs":
                if cfg.bitselection.var_x and cfg.bitselection.var_w:
                    resource = layers_info_dict[block_name]['macs']  * (bits**2)
                elif not cfg.bitselection.var_x:
                    resource = layers_info_dict[block_name]['macs'] * bits * cfg.quant.x_num_bits
                elif not cfg.bitselection.var_w:
                    resource = layers_info_dict[block_name]['macs'] * bits * cfg.quant.w_num_bits
        elif cfg.bitselection.resource_method == "memory":
            resource = layers_info_dict[block_name]['params'] * bits
    else:
        resource = 0
        for later_n, m in block_module.named_modules():
            if isinstance(m, (Q.QLinear, Q.QConv2d)):
                name = block_name + "." + later_n
                if cfg.bitselection.resource_method == "BOPs":
                    if cfg.bitselection.var_x and cfg.bitselection.var_w:
                        resource += layers_info_dict[name]['macs'] * (bits**2)
                    elif not cfg.bitselection.var_x:
                        resource += layers_info_dict[name]['macs'] * bits * cfg.quant.x_num_bits
                    elif not cfg.bitselection.var_w:
                        resource += layers_info_dict[name]['macs'] * bits * cfg.quant.w_num_bits
                elif cfg.bitselection.resource_method == "memory":
                    resource += layers_info_dict[name]['params'] * bits
    return resource


def set_bits_and_rescale(cfg, block_module, block_name, bits, scale_bias_dict):
    change_bitsets_in_target_modules(block_module, bits, cfg)
    rescale_stepsize_in_target_modules(block_name, block_module, scale_bias_dict, cfg)

def set_bits_and_rescale_sequence(cfg, net, module_name, bits, scale_bias_dict):
    found = False
    for n, m in net.named_modules():
        if not found:
            if n == module_name:
                found = True
                logger.info(f"Found {n} in set_bits_and_rescale_sequence and set bits: {bits}")
                set_bits_and_rescale(cfg, m, n, bits, scale_bias_dict)
                continue
            else:
                continue

        if isinstance(m, (Q.QLinear, Q.QConv2d)):
            if cfg.bitselection.var_x:
                x_num_bits = m.x_num_bits
            else:
                x_num_bits = m.w_num_bits
            if cfg.bitselection.var_w:
                w_num_bits = m.w_num_bits
            else:
                w_num_bits = m.x_num_bits

            with torch.no_grad():
                m.x_quantizer.scale.copy_(scale_bias_dict[x_num_bits][n]["x_scale"])
                m.x_quantizer.Qbias.copy_(scale_bias_dict[x_num_bits][n]["x_bias"])
                m.w_quantizer.scale.copy_(scale_bias_dict[w_num_bits][n]["w_scale"])
                m.w_quantizer.Qbias.copy_(scale_bias_dict[w_num_bits][n]["w_bias"])

def reset_init_Qparams(block, mode="from_current"):
    target_class = (Q.QLinear, Q.QConv2d)
    if isinstance(block, target_class):
        with torch.no_grad():
            if mode == "from_current":
                block.x_quantizer.init_scale.copy_(block.x_quantizer.scale)
                block.x_quantizer.init_Qbias.copy_(block.x_quantizer.Qbias)
                block.w_quantizer.init_scale.copy_(block.w_quantizer.scale)
                block.w_quantizer.init_Qbias.copy_(block.w_quantizer.Qbias)
            elif mode == "full_reset":
                block.x_quantizer.init_scale = None
                block.x_quantizer.init_Qbias = None
                block.w_quantizer.init_scale = None
                block.w_quantizer.init_Qbias = None
            else:
                raise ValueError(f"Unsupported mode: {mode}")
    else:
        for name, m in block.named_modules():
            if isinstance(m, target_class):
                with torch.no_grad():
                    if mode == "from_current":
                        m.x_quantizer.init_scale.copy_(m.x_quantizer.scale)
                        m.x_quantizer.init_Qbias.copy_(m.x_quantizer.Qbias)
                        m.w_quantizer.init_scale.copy_(m.w_quantizer.scale)
                        m.w_quantizer.init_Qbias.copy_(m.w_quantizer.Qbias)
                    elif mode == "full_reset":
                        m.x_quantizer.init_scale = None
                        m.x_quantizer.init_Qbias = None
                        m.w_quantizer.init_scale = None
                        m.w_quantizer.init_Qbias = None
                    else:
                        raise ValueError(f"Unsupported mode: {mode}")

def reset_init_Qparams_in_target_blocks(target_blocks):
    for i, (block_name, block_module) in enumerate(target_blocks.items()):
        reset_init_Qparams(block_module)


def reset_init_Qparams_sequence(key_module, net, mode="from_current"):
    found = False
    for mod_name, m in net.named_modules():
        if not found:
            if m is key_module:
                reset_init_Qparams(m, mode=mode)
                found = True
                continue
            else:
                continue
            # Stop at the first non-quantizer module
        if isinstance(m, (Q.QLinear, Q.QConv2d)):
            reset_init_Qparams(m, mode=mode)

def matches_block(global_name, block_name, block_module):
    if global_name == block_name:
        return True
    # Prefix the relative module name with the block name before comparing full paths.
    for rel, m in block_module.named_modules():
        if isinstance(m, (Q.QLinear, Q.QConv2d)):
            full = "{}.{}".format(block_name, rel)
            if global_name == full:
                return True
    return False
