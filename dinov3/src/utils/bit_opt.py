import logging
logger = logging.getLogger('I2LP.bit_opt')
from ..quantizer import module_quantization as Q
import copy
import numpy as np
import torch
import torch.nn as nn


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

            '''
            # Count multiply-accumulate operations.
            macs = (
                out_channels
                * in_channels
                * kernel_size
                * output_height
                * output_width
            )
            layers_macs.append(macs)
            '''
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
                # Q, K and V projections take inputs of shape (batch_size, num_tokens, in_features).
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
        elif isinstance(module, Q.QEvaAttention):
            # Count multiply-accumulate operations.
            batch_size, num_tokens, embed_dim = inputs[0].shape

            proj_macs = num_tokens * (4 * embed_dim * embed_dim)  # QKV + proj
            attn_macs = 2 * (num_tokens * num_tokens * embed_dim) # QK^T + AttnV
            macs = proj_macs + attn_macs
            layers_macs.append(macs)

            """
            # Count MACs separately for Q, K, V and the output projection.
            QKV_macs = 3 * (num_tokens * embed_dim * embed_dim)  # Q, K, V
            proj_macs = num_tokens * embed_dim * embed_dim  # proj
            QK_macs = num_tokens * num_tokens * embed_dim  # QK^T
            V_macs = num_tokens * num_tokens * embed_dim  # AttnV
            layers_macs.append({
                "QKV": QKV_macs,
                "proj": proj_macs,
                "QK": QK_macs,
                "V": V_macs
            })
            """

            # Count weight parameters.
            params = _count_weight_params(module)
            layers_params.append(params)

    # Register forward hooks.
    hooks = []
    for name, module in model.named_modules():
        if isinstance(module, Q.QEvaAttention):
            layers_name.append(name)
            hooks.append(module.register_forward_hook(forward_hook))
            continue


        if isinstance(module, Q.QConv2d):
            layers_name.append(name)
            hooks.append(module.register_forward_hook(forward_hook))
            continue

        if isinstance(module, Q.QLinear):
            lowered = name.lower()
            if ('attn' in lowered) and (('qkv' in lowered) or ('proj' in lowered)):
                continue  # Skip linear layers inside attention modules.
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

    fix_last_in_bit_selection = cfg.bitselection.fix_last_layer_in_bit_selection
    if cfg.bitselection.x_fix_first_last_layer and cfg.bitselection.w_fix_first_last_layer:
        fix_last_in_bit_selection = True

    for i, (block_name, block_module) in enumerate(blocks.items()):
        original_num_bits = get_original_num_bit_in_block(block_module, cfg)
        if (not fix_last_in_bit_selection) and i == len(blocks) - 1:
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
    target_class = (Q.QLinear, Q.QConv2d, Q.QEvaAttention)
    if isinstance(modules, target_class):
        if isinstance(modules, Q.QEvaAttention):
            if cfg.bitselection.var_x:
                modules.q_quantizer.num_bits = num_bits
                modules.k_quantizer.num_bits = num_bits
                modules.v_quantizer.num_bits = num_bits
                modules.softmax_quantizer.num_bits = num_bits
                modules.q_quantizer.Qn = 0
                modules.q_quantizer.Qp = 2**modules.q_quantizer.num_bits - 1
                modules.k_quantizer.Qn = 0
                modules.k_quantizer.Qp = 2**modules.k_quantizer.num_bits - 1
                modules.v_quantizer.Qn = 0
                modules.v_quantizer.Qp = 2**modules.v_quantizer.num_bits - 1
                modules.softmax_quantizer.Qn = 0
                modules.softmax_quantizer.Qp = 2**modules.softmax_quantizer.num_bits - 1

                modules.qkv.x_quantizer.num_bits = num_bits
                modules.proj.x_quantizer.num_bits = num_bits
                modules.qkv.x_quantizer.Qn = 0
                modules.qkv.x_quantizer.Qp = 2**modules.qkv.x_quantizer.num_bits - 1
                modules.proj.x_quantizer.Qn = 0
                modules.proj.x_quantizer.Qp = 2**modules.proj.x_quantizer.num_bits - 1

            if cfg.bitselection.var_w:
                modules.qkv.w_quantizer.num_bits = num_bits
                modules.proj.w_quantizer.num_bits = num_bits

                modules.qkv.w_quantizer.Qn = 2**(modules.qkv.w_quantizer.num_bits-1)
                modules.qkv.w_quantizer.Qp = 2**(modules.qkv.w_quantizer.num_bits-1) - 1
                modules.proj.w_quantizer.Qn = 2**(modules.proj.w_quantizer.num_bits-1)
                modules.proj.w_quantizer.Qp = 2**(modules.proj.w_quantizer.num_bits-1) - 1
        elif isinstance(modules, (Q.QLinear, Q.QConv2d)):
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
                if isinstance(m, Q.QEvaAttention):
                    if cfg.bitselection.var_x:
                        m.q_quantizer.num_bits = num_bits
                        m.k_quantizer.num_bits = num_bits
                        m.v_quantizer.num_bits = num_bits
                        m.softmax_quantizer.num_bits = num_bits

                        m.qkv.x_quantizer.num_bits = num_bits
                        m.proj.x_quantizer.num_bits = num_bits

                        m.q_quantizer.Qn = 0
                        m.q_quantizer.Qp = 2**m.q_quantizer.num_bits - 1
                        m.k_quantizer.Qn = 0
                        m.k_quantizer.Qp = 2**m.k_quantizer.num_bits - 1
                        m.v_quantizer.Qn = 0
                        m.v_quantizer.Qp = 2**m.v_quantizer.num_bits - 1
                        m.softmax_quantizer.Qn = 0
                        m.softmax_quantizer.Qp = 2**m.softmax_quantizer.num_bits - 1

                        m.qkv.x_quantizer.Qn = 0
                        m.qkv.x_quantizer.Qp = 2**m.qkv.x_quantizer.num_bits - 1
                        m.proj.x_quantizer.Qn = 0
                        m.proj.x_quantizer.Qp = 2**m.proj.x_quantizer.num_bits - 1

                    if cfg.bitselection.var_w:
                        m.proj.w_quantizer.num_bits = num_bits
                        m.qkv.w_quantizer.num_bits = num_bits
                        m.qkv.w_quantizer.Qn = 2**(m.qkv.w_quantizer.num_bits-1)
                        m.qkv.w_quantizer.Qp = 2**(m.qkv.w_quantizer.num_bits-1) - 1

                        m.proj.w_quantizer.Qn = 2**(m.proj.w_quantizer.num_bits-1)
                        m.proj.w_quantizer.Qp = 2**(m.proj.w_quantizer.num_bits-1) - 1
                elif isinstance(m, (Q.QLinear, Q.QConv2d)):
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
    target_class = (Q.QLinear, Q.QConv2d, Q.QEvaAttention)

    # --- helpers ---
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

    def _apply_attention(layer_name: str, m: Q.QEvaAttention):
        # When one bit width is fixed, index the scale and bias by the other bit width.
        if cfg.bitselection.var_x:
           x_num_bits = m.qkv.x_quantizer.num_bits
        else:
           x_num_bits = m.qkv.w_quantizer.num_bits
        if cfg.bitselection.var_w:
           w_num_bits = m.qkv.w_quantizer.num_bits
        else:
           w_num_bits = m.qkv.x_quantizer.num_bits

        with torch.no_grad():
            m.q_quantizer.scale.copy_(scale_bias_dict[x_num_bits][layer_name]["q_scale"])
            m.q_quantizer.Qbias.copy_(scale_bias_dict[x_num_bits][layer_name]["q_bias"])
            m.k_quantizer.scale.copy_(scale_bias_dict[x_num_bits][layer_name]["k_scale"])
            m.k_quantizer.Qbias.copy_(scale_bias_dict[x_num_bits][layer_name]["k_bias"])
            m.v_quantizer.scale.copy_(scale_bias_dict[x_num_bits][layer_name]["v_scale"])
            m.v_quantizer.Qbias.copy_(scale_bias_dict[x_num_bits][layer_name]["v_bias"])
            q = m.softmax_quantizer
            src_scale = scale_bias_dict[x_num_bits][layer_name]["softmax_scale"]
            src_bias  = scale_bias_dict[x_num_bits][layer_name]["softmax_bias"]
            if q.scale.shape == src_scale.shape:
                q.scale.copy_(src_scale)
            else:
                q.scale = nn.Parameter(src_scale.detach().clone(), requires_grad=q.scale.requires_grad)
            if q.Qbias.shape == src_bias.shape:
                q.Qbias.copy_(src_bias)
            else:
                q.Qbias = nn.Parameter(src_bias.detach().clone(), requires_grad=q.Qbias.requires_grad)
            m.qkv.x_quantizer.scale.copy_(scale_bias_dict[x_num_bits][layer_name]["qkv_x_scale"])
            m.qkv.x_quantizer.Qbias.copy_(scale_bias_dict[x_num_bits][layer_name]["qkv_x_bias"])
            m.proj.x_quantizer.scale.copy_(scale_bias_dict[x_num_bits][layer_name]["proj_x_scale"])
            m.proj.x_quantizer.Qbias.copy_(scale_bias_dict[x_num_bits][layer_name]["proj_x_bias"])
            m.qkv.w_quantizer.scale.copy_(scale_bias_dict[w_num_bits][layer_name]["qkv_w_scale"])
            m.qkv.w_quantizer.Qbias.copy_(scale_bias_dict[w_num_bits][layer_name]["qkv_w_bias"])
            m.proj.w_quantizer.scale.copy_(scale_bias_dict[w_num_bits][layer_name]["proj_w_scale"])
            m.proj.w_quantizer.Qbias.copy_(scale_bias_dict[w_num_bits][layer_name]["proj_w_bias"])

    # --- main ---
    # Handle the block directly if it is itself a target.
    if isinstance(block_module, Q.QEvaAttention):
        _apply_attention(block_name, block_module)
        return
    elif isinstance(block_module, (Q.QLinear, Q.QConv2d)):
        _apply_linear_or_conv(block_name, block_module)
        return

    # Visit descendants, skipping layers inside QEvaAttention.
    skip_under = set()
    prefix = (block_name + ".") if block_name else ""

    for rel_name, m in block_module.named_modules():
        # Skip the module itself, which named_modules() yields first with an empty name.
        if rel_name == "":
            continue

        name = prefix + rel_name

        # Skip descendants of QEvaAttention modules already handled.
        if any(name.startswith(p + ".") for p in skip_under):
            continue

        if isinstance(m, Q.QEvaAttention):
            _apply_attention(name, m)
            skip_under.add(name)  # Skip this module's descendants.
            continue

        if isinstance(m, (Q.QLinear, Q.QConv2d)):
            _apply_linear_or_conv(name, m)

    return

def rescale_stepsize_in_target_blocks(target_blocks, scale_bias_dict, cfg):
    for i, (block_name, block_module) in enumerate(target_blocks.items()):
        rescale_stepsize_in_target_modules(block_name, block_module, scale_bias_dict, cfg)

def replace_scale_bias_dict(scale_bias_dict, name, module, cfg):
    target_class = (Q.QConv2d, Q.QLinear, Q.QEvaAttention)

    def _replace_attention(layer_name: str, m: Q.QEvaAttention):
        # When one bit width is fixed, index the scale and bias by the other bit width.
        if cfg.bitselection.var_x:
           x_num_bits = m.qkv.x_quantizer.num_bits
        else:
           x_num_bits = m.qkv.w_quantizer.num_bits
        if cfg.bitselection.var_w:
           w_num_bits = m.qkv.w_quantizer.num_bits
        else:
           w_num_bits = m.qkv.x_quantizer.num_bits
        # q/k/v/softmax
        scale_bias_dict[x_num_bits][layer_name]["q_scale"] = m.q_quantizer.scale.detach().clone()
        scale_bias_dict[x_num_bits][layer_name]["q_bias"]  = m.q_quantizer.Qbias.detach().clone()
        scale_bias_dict[x_num_bits][layer_name]["k_scale"] = m.k_quantizer.scale.detach().clone()
        scale_bias_dict[x_num_bits][layer_name]["k_bias"]  = m.k_quantizer.Qbias.detach().clone()
        scale_bias_dict[x_num_bits][layer_name]["v_scale"] = m.v_quantizer.scale.detach().clone()
        scale_bias_dict[x_num_bits][layer_name]["v_bias"]  = m.v_quantizer.Qbias.detach().clone()
        scale_bias_dict[x_num_bits][layer_name]["softmax_scale"] = m.softmax_quantizer.scale.detach().clone()
        scale_bias_dict[x_num_bits][layer_name]["softmax_bias"]  = m.softmax_quantizer.Qbias.detach().clone()
        # qkv/proj
        scale_bias_dict[x_num_bits][layer_name]["qkv_x_scale"] = m.qkv.x_quantizer.scale.detach().clone()
        scale_bias_dict[x_num_bits][layer_name]["qkv_x_bias"]  = m.qkv.x_quantizer.Qbias.detach().clone()
        scale_bias_dict[w_num_bits][layer_name]["qkv_w_scale"] = m.qkv.w_quantizer.scale.detach().clone()
        scale_bias_dict[w_num_bits][layer_name]["qkv_w_bias"]  = m.qkv.w_quantizer.Qbias.detach().clone()
        scale_bias_dict[x_num_bits][layer_name]["proj_x_scale"] = m.proj.x_quantizer.scale.detach().clone()
        scale_bias_dict[x_num_bits][layer_name]["proj_x_bias"]  = m.proj.x_quantizer.Qbias.detach().clone()
        scale_bias_dict[w_num_bits][layer_name]["proj_w_scale"] = m.proj.w_quantizer.scale.detach().clone()
        scale_bias_dict[w_num_bits][layer_name]["proj_w_bias"]  = m.proj.w_quantizer.Qbias.detach().clone()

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

    if isinstance(module, Q.QEvaAttention):
        _replace_attention(name, module)
        return
    elif isinstance(module, (Q.QConv2d, Q.QLinear)):
        _replace_linear_or_conv(name, module)
        return

    skip_under = set()
    prefix = (name + ".") if name else ""

    for rel_child_name, m in module.named_modules():
        # Skip the module itself, which named_modules() yields first with an empty name.
        if rel_child_name == "":
            continue

        child_name = prefix + rel_child_name
        # Skip descendants of QEvaAttention modules already handled.
        if any(child_name.startswith(p + ".") for p in skip_under):
            continue
        if isinstance(m, Q.QEvaAttention):
            _replace_attention(child_name, m)
            # Skip this attention module's descendants.
            skip_under.add(child_name)
            continue

        if isinstance(m, (Q.QConv2d, Q.QLinear)):
            _replace_linear_or_conv(child_name, m)

    return

def replace_scale_bias_dict_in_target_blocks(scale_bias_dict, target_blocks, cfg):
    for i, (block_name, block_module) in enumerate(target_blocks.items()):
        replace_scale_bias_dict(scale_bias_dict, block_name, block_module, cfg)


def change_init_state(block, flag, device):
    target_class = (Q.QLinear, Q.QConv2d, Q.QEvaAttention)
    if isinstance(block, target_class):
        if isinstance(block, (Q.QLinear, Q.QConv2d, Q.QEvaAttention)):
            block.x_init_state.data = torch.tensor(flag).to(device)
            block.w_init_state.data = torch.tensor(flag).to(device)
    else:
        for name, m in block.named_modules():
            if isinstance(m, (Q.QLinear, Q.QConv2d, Q.QEvaAttention)):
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
        if isinstance(m, (Q.QLinear, Q.QConv2d, Q.QEvaAttention)):
            change_init_state(m, flag, device)

def change_init_state_in_target_blocks(target_blocks, flag, device):
    for i, (block_name, block_module) in enumerate(target_blocks.items()):
        change_init_state(block_module, flag, device)

def get_original_num_bit_in_block(m, cfg):
    if isinstance(m, (Q.QLinear, Q.QConv2d, Q.QEvaAttention)):
        if isinstance(m, (Q.QLinear, Q.QConv2d)):
            if cfg.bitselection.var_x:
                return m.x_num_bits
            elif cfg.bitselection.var_w:
                return m.w_num_bits
            else:
                raise ValueError("Please set var_x or var_w to True")
        elif isinstance(m, Q.QEvaAttention):
            if cfg.bitselection.var_x:
                return m.qkv.x_quantizer.num_bits
            elif cfg.bitselection.var_w:
                return m.qkv.w_quantizer.num_bits
            else:
                raise ValueError("Please set var_x or var_w to True")
    else:
        for name, module in m.named_modules():
            if isinstance(module, (Q.QLinear, Q.QConv2d, Q.QEvaAttention)):
                if isinstance(module, (Q.QLinear, Q.QConv2d)):
                    if cfg.bitselection.var_x:
                        return module.x_num_bits
                    elif cfg.bitselection.var_w:
                        return module.w_num_bits
                    else:
                        raise ValueError("Please set var_x or var_w to True")
                elif isinstance(module, Q.QEvaAttention):
                    if cfg.bitselection.var_x:
                        return module.qkv.x_quantizer.num_bits
                    elif cfg.bitselection.var_w:
                        return module.qkv.w_quantizer.num_bits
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
                if type(m) in (Q.QLinear, Q.QConv2d, Q.QEvaAttention):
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
        skip_prefixes = []
        for later_n, m in block_module.named_modules():
            if any(later_n != p and later_n.startswith(p + ".") for p in skip_prefixes):
                continue
            if isinstance(m, (Q.QLinear, Q.QConv2d, Q.QEvaAttention)):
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
                if isinstance(m, Q.QEvaAttention):
                    skip_prefixes.append(later_n)
    return resource


def set_bits_and_rescale(cfg, block_module, block_name, bits, scale_bias_dict):
    change_bitsets_in_target_modules(block_module, bits, cfg)
    rescale_stepsize_in_target_modules(block_name, block_module, scale_bias_dict, cfg)

def set_bits_and_rescale_sequence(cfg, net, module_name, bits, scale_bias_dict):
    found = False
    target_class = (Q.QLinear, Q.QConv2d, Q.QEvaAttention)
    for n, m in net.named_modules():
        if not found:
            if n == module_name:
                found = True
                logger.info(f"Found {n} in set_bits_and_rescale_sequence and set bits: {bits}")
                set_bits_and_rescale(cfg, m, n, bits, scale_bias_dict)
                continue
            else:
                continue

        if isinstance(m, Q.QEvaAttention):
            if cfg.bitselection.var_x:
                x_num_bits = m.qkv.x_quantizer.num_bits
            else:
                x_num_bits = m.qkv.w_quantizer.num_bits
            if cfg.bitselection.var_w:
                w_num_bits = m.qkv.w_quantizer.num_bits
            else:
                w_num_bits = m.qkv.x_quantizer.num_bits
            with torch.no_grad():
                m.q_quantizer.scale.copy_(scale_bias_dict[x_num_bits][n]["q_scale"])
                m.q_quantizer.Qbias.copy_(scale_bias_dict[x_num_bits][n]["q_bias"])
                m.k_quantizer.scale.copy_(scale_bias_dict[x_num_bits][n]["k_scale"])
                m.k_quantizer.Qbias.copy_(scale_bias_dict[x_num_bits][n]["k_bias"])
                m.v_quantizer.scale.copy_(scale_bias_dict[x_num_bits][n]["v_scale"])
                m.v_quantizer.Qbias.copy_(scale_bias_dict[x_num_bits][n]["v_bias"])
                q = m.softmax_quantizer
                src_scale = scale_bias_dict[x_num_bits][n]["softmax_scale"]
                src_bias  = scale_bias_dict[x_num_bits][n]["softmax_bias"]
                if q.scale.shape == src_scale.shape:
                    q.scale.copy_(src_scale)
                else:
                    q.scale = nn.Parameter(src_scale.detach().clone(), requires_grad=q.scale.requires_grad)
                if q.Qbias.shape == src_bias.shape:
                    q.Qbias.copy_(src_bias)
                else:
                    q.Qbias = nn.Parameter(src_bias.detach().clone(), requires_grad=q.Qbias.requires_grad)
                m.qkv.x_quantizer.scale.copy_(scale_bias_dict[x_num_bits][n]["qkv_x_scale"])
                m.qkv.x_quantizer.Qbias.copy_(scale_bias_dict[x_num_bits][n]["qkv_x_bias"])
                m.qkv.w_quantizer.scale.copy_(scale_bias_dict[w_num_bits][n]["qkv_w_scale"])
                m.qkv.w_quantizer.Qbias.copy_(scale_bias_dict[w_num_bits][n]["qkv_w_bias"])
                m.proj.x_quantizer.scale.copy_(scale_bias_dict[x_num_bits][n]["proj_x_scale"])
                m.proj.x_quantizer.Qbias.copy_(scale_bias_dict[x_num_bits][n]["proj_x_bias"])
                m.proj.w_quantizer.scale.copy_(scale_bias_dict[w_num_bits][n]["proj_w_scale"])
                m.proj.w_quantizer.Qbias.copy_(scale_bias_dict[w_num_bits][n]["proj_w_bias"])

        if isinstance(m, (Q.QLinear, Q.QConv2d, Q.QEvaAttention)):
            lowered = n.lower()
            if ('attn' in lowered) and (('qkv' in lowered) or ('proj' in lowered)):
                continue  # Skip linear layers inside attention modules.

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
    target_class = (Q.QLinear, Q.QConv2d, Q.QEvaAttention)
    if isinstance(block, target_class):
        if isinstance(block, (Q.QLinear, Q.QConv2d)):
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
        elif isinstance(block, Q.QEvaAttention):
            with torch.no_grad():
                block.q_quantizer.init_scale.copy_(block.q_quantizer.scale)
                block.q_quantizer.init_Qbias.copy_(block.q_quantizer.Qbias)
                block.k_quantizer.init_scale.copy_(block.k_quantizer.scale)
                block.k_quantizer.init_Qbias.copy_(block.k_quantizer.Qbias)
                block.v_quantizer.init_scale.copy_(block.v_quantizer.scale)
                block.v_quantizer.init_Qbias.copy_(block.v_quantizer.Qbias)
                '''
                q = block.softmax_quantizer
                if q.init_scale.shape == q.scale.shape:
                    q.init_scale.copy_(q.scale)
                else:
                    q.init_scale = q.scale.clone().detach()
                if q.init_Qbias.shape == q.Qbias.shape:
                    q.init_Qbias.copy_(q.Qbias)
                else:
                    q.init_Qbias = q.Qbias.clone().detach()
                '''
                block.softmax_quantizer.init_scale = None
                block.softmax_quantizer.init_Qbias = None
                block.qkv.w_quantizer.init_scale.copy_(block.qkv.w_quantizer.scale)
                block.qkv.w_quantizer.init_Qbias.copy_(block.qkv.w_quantizer.Qbias)
                block.qkv.x_quantizer.init_scale.copy_(block.qkv.x_quantizer.scale)
                block.qkv.x_quantizer.init_Qbias.copy_(block.qkv.x_quantizer.Qbias)
                block.proj.w_quantizer.init_scale.copy_(block.proj.w_quantizer.scale)
                block.proj.w_quantizer.init_Qbias.copy_(block.proj.w_quantizer.Qbias)
                block.proj.x_quantizer.init_scale.copy_(block.proj.x_quantizer.scale)
                block.proj.x_quantizer.init_Qbias.copy_(block.proj.x_quantizer.Qbias)
    else:
        for name, m in block.named_modules():
            if isinstance(m, target_class):
                if isinstance(m, (Q.QLinear, Q.QConv2d)):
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
                elif isinstance(m, Q.QEvaAttention):
                    with torch.no_grad():
                        m.q_quantizer.init_scale.copy_(m.q_quantizer.scale)
                        m.q_quantizer.init_Qbias.copy_(m.q_quantizer.Qbias)
                        m.k_quantizer.init_scale.copy_(m.k_quantizer.scale)
                        m.k_quantizer.init_Qbias.copy_(m.k_quantizer.Qbias)
                        m.v_quantizer.init_scale.copy_(m.v_quantizer.scale)
                        m.v_quantizer.init_Qbias.copy_(m.v_quantizer.Qbias)
                        m.softmax_quantizer.init_scale = None
                        m.softmax_quantizer.init_Qbias = None
                        m.qkv.w_quantizer.init_scale.copy_(m.qkv.w_quantizer.scale)
                        m.qkv.w_quantizer.init_Qbias.copy_(m.qkv.w_quantizer.Qbias)
                        m.qkv.x_quantizer.init_scale.copy_(m.qkv.x_quantizer.scale)
                        m.qkv.x_quantizer.init_Qbias.copy_(m.qkv.x_quantizer.Qbias)
                        m.proj.w_quantizer.init_scale.copy_(m.proj.w_quantizer.scale)
                        m.proj.w_quantizer.init_Qbias.copy_(m.proj.w_quantizer.Qbias)
                        m.proj.x_quantizer.init_scale.copy_(m.proj.x_quantizer.scale)
                        m.proj.x_quantizer.init_Qbias.copy_(m.proj.x_quantizer.Qbias)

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
        if isinstance(m, (Q.QLinear, Q.QConv2d, Q.QEvaAttention)):
            reset_init_Qparams(m, mode=mode)

def matches_block(global_name, block_name, block_module):
    if global_name == block_name:
        return True
    # Prefix the relative module name with the block name before comparing full paths.
    for rel, m in block_module.named_modules():
        if isinstance(m, (Q.QLinear, Q.QConv2d, Q.QEvaAttention)):
            full = "{}.{}".format(block_name, rel)
            if global_name == full:
                return True
    return False
