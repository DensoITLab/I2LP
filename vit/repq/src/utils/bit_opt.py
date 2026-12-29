import logging
logger = logging.getLogger('I2LP.bit_opt')

from ..quantizer import module_quantization as Q
import copy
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
        elif isinstance(module, Q.QAttention):
            # Count multiply-accumulate operations.
            batch_size, num_tokens, embed_dim = inputs[0].shape

            proj_macs = num_tokens * (4 * embed_dim * embed_dim)  # QKV + proj
            attn_macs = 2 * (num_tokens * num_tokens * embed_dim) # QK^T + AttnV
            macs = proj_macs + attn_macs
            layers_macs.append(macs)

            # Count weight parameters.
            params = _count_weight_params(module)
            layers_params.append(params)

    # Register forward hooks.
    hooks = []
    for name, module in model.named_modules():
        if isinstance(module, Q.QAttention):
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


def make_bit_candidates_list(cfg, blocks, search_method, epoch):
    if search_method != "global":
        raise ValueError("Expected global candidate search.")
    bs = cfg.bitselection
    return [bs.bit_list_for_last_layer if i == len(blocks) - 1 else bs.bit_list
            for i in range(len(blocks))]


def change_bitsets_in_target_modules(modules, num_bits, cfg):
    target_class = (Q.QLinear, Q.QConv2d, Q.QAttention)
    if not isinstance(modules, target_class):
        raise TypeError(f"Unsupported quantization target: {type(modules).__name__}")
    if isinstance(modules, Q.QAttention):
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


def change_bitsets_in_target_blocks(blocks, num_bits_list, cfg):
    for i, (block_name, block_module) in enumerate(blocks.items()):
        num_bits = num_bits_list[i]
        change_bitsets_in_target_modules(block_module, num_bits, cfg)

def rescale_stepsize_in_target_modules(block_name, block_module, scale_bias_dict, cfg):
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

    def _apply_attention(layer_name: str, m: Q.QAttention):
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
    if isinstance(block_module, Q.QAttention):
        _apply_attention(block_name, block_module)
        return
    elif isinstance(block_module, (Q.QLinear, Q.QConv2d)):
        _apply_linear_or_conv(block_name, block_module)
        return

    raise TypeError(f"Unsupported quantization target: {type(block_module).__name__}")


def rescale_stepsize_in_target_blocks(target_blocks, scale_bias_dict, cfg):
    for i, (block_name, block_module) in enumerate(target_blocks.items()):
        rescale_stepsize_in_target_modules(block_name, block_module, scale_bias_dict, cfg)

def replace_scale_bias_dict(scale_bias_dict, name, module, cfg):

    def _replace_attention(layer_name: str, m: Q.QAttention):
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

    if isinstance(module, Q.QAttention):
        _replace_attention(name, module)
        return
    elif isinstance(module, (Q.QConv2d, Q.QLinear)):
        _replace_linear_or_conv(name, module)
        return

    raise TypeError(f"Unsupported quantization target: {type(module).__name__}")


def replace_scale_bias_dict_in_target_blocks(scale_bias_dict, target_blocks, cfg):
    for i, (block_name, block_module) in enumerate(target_blocks.items()):
        replace_scale_bias_dict(scale_bias_dict, block_name, block_module, cfg)

def change_init_state(block, flag, device):
    block.x_init_state.data = torch.tensor(flag).to(device)
    block.w_init_state.data = torch.tensor(flag).to(device)


def change_init_state_in_target_blocks(target_blocks, flag, device):
    for i, (block_name, block_module) in enumerate(target_blocks.items()):
        change_init_state(block_module, flag, device)

def get_original_num_bit_in_block(m, cfg):
    if isinstance(m, (Q.QLinear, Q.QConv2d)):
        return m.x_num_bits
    if isinstance(m, Q.QAttention):
        return m.qkv.x_quantizer.num_bits
    raise TypeError(f"Unsupported quantization target: {type(m).__name__}")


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
                if type(m) in (Q.QLinear, Q.QConv2d, Q.QAttention):
                    m.w_init_state.data = torch.tensor(True).to(cfg.device)
    return ((delta_q - original_total_loss)/num_batches).item()

def calculate_resource(cfg, block_name, block_module, layers_info_dict, bits):
    # Each transformer attention is one target, including both linear projections.
    return layers_info_dict[block_name]["macs"] * bits ** 2


def set_bits_and_rescale(cfg, block_module, block_name, bits, scale_bias_dict):
    change_bitsets_in_target_modules(block_module, bits, cfg)
    rescale_stepsize_in_target_modules(block_name, block_module, scale_bias_dict, cfg)

def reset_init_Qparams(block, mode="from_current"):
    target_class = (Q.QLinear, Q.QConv2d, Q.QAttention)
    if not isinstance(block, target_class):
        raise TypeError(f"Unsupported quantization target: {type(block).__name__}")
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
    elif isinstance(block, Q.QAttention):
        with torch.no_grad():
            block.q_quantizer.init_scale.copy_(block.q_quantizer.scale)
            block.q_quantizer.init_Qbias.copy_(block.q_quantizer.Qbias)
            block.k_quantizer.init_scale.copy_(block.k_quantizer.scale)
            block.k_quantizer.init_Qbias.copy_(block.k_quantizer.Qbias)
            block.v_quantizer.init_scale.copy_(block.v_quantizer.scale)
            block.v_quantizer.init_Qbias.copy_(block.v_quantizer.Qbias)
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


def reset_init_Qparams_in_target_blocks(target_blocks):
    for i, (block_name, block_module) in enumerate(target_blocks.items()):
        reset_init_Qparams(block_module)
