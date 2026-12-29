import logging
logger = logging.getLogger('I2LP.load_model_state')

from ..quantizer import module_quantization as Q
import os
import pickle

def make_scale_bias(model):
    scale_bias_dict = {}
    skip_under = set()

    for name, module in model.named_modules():
        if isinstance(module, Q.QEvaAttention):
            logger.info(f"Found quantized attention layer: {name}, bits: q={module.q_quantizer.num_bits}, k={module.k_quantizer.num_bits}, v={module.v_quantizer.num_bits}, softmax={module.softmax_quantizer.num_bits}")
            q_scale = module.q_quantizer.scale.data
            q_bias = module.q_quantizer.Qbias
            k_scale = module.k_quantizer.scale.data
            k_bias = module.k_quantizer.Qbias
            v_scale = module.v_quantizer.scale.data
            v_bias = module.v_quantizer.Qbias
            softmax_scale = module.softmax_quantizer.scale.data
            softmax_bias = module.softmax_quantizer.Qbias
            qkv_x_scale = module.qkv.x_quantizer.scale.data
            qkv_x_bias = module.qkv.x_quantizer.Qbias
            qkv_w_scale = module.qkv.w_quantizer.scale.data
            qkv_w_bias = module.qkv.w_quantizer.Qbias
            proj_x_scale = module.proj.x_quantizer.scale.data
            proj_x_bias = module.proj.x_quantizer.Qbias
            proj_w_scale = module.proj.w_quantizer.scale.data
            proj_w_bias = module.proj.w_quantizer.Qbias

            scale_bias_dict[name] = {
                "q_scale": q_scale,
                "q_bias": q_bias,
                "k_scale": k_scale,
                "k_bias": k_bias,
                "v_scale": v_scale,
                "v_bias": v_bias,
                "softmax_scale": softmax_scale,
                "softmax_bias": softmax_bias,
                "qkv_x_scale": qkv_x_scale,
                "qkv_x_bias": qkv_x_bias,
                "qkv_w_scale": qkv_w_scale,
                "qkv_w_bias": qkv_w_bias,
                "proj_x_scale": proj_x_scale,
                "proj_x_bias": proj_x_bias,
                "proj_w_scale": proj_w_scale,
                "proj_w_bias": proj_w_bias
            }
            skip_under.add(name)
            continue

        if any(name.startswith(p + ".") for p in skip_under):
            continue

        if isinstance(module, (Q.QLinear, Q.QConv2d)):
            if hasattr(module.x_quantizer, 'scale') and hasattr(module.w_quantizer, 'scale'):
                logger.info(f"Found quantized layer: {name}, bits: x={module.x_quantizer.num_bits}, w={module.w_quantizer.num_bits}")
                x_scale = module.x_quantizer.scale.data
                x_bias = module.x_quantizer.Qbias
                w_scale = module.w_quantizer.scale.data
                w_bias = module.w_quantizer.Qbias
                scale_bias_dict[name] = {
                    "x_scale": x_scale,
                    "x_bias": x_bias,
                    "w_scale": w_scale,
                    "w_bias": w_bias
                }

    return scale_bias_dict

def save_scale_bias(scale_bias_dict, bit, cfg):
    """Save the scale and bias dictionary as a pickle file."""
    filename = make_file_name(bit, cfg)

    dirpath = os.path.dirname(filename)

    if dirpath and not os.path.exists(dirpath):
        os.makedirs(dirpath, exist_ok=True)

    with open(filename, "wb") as f:
        pickle.dump(scale_bias_dict, f)
    print(f"Saved scale and bias to {filename}")

def make_file_name(bit, cfg):
    """Build the path to the scale and bias pickle file."""
    directory = cfg.bitselection.scale_bias_save_path + '/'  + cfg.bitselection.model_name + '/' + f"softmax_quantizer_{cfg.quant.softmax_quantizer}"
    if cfg.bitselection.var_x and cfg.bitselection.var_w:
        directory += '/var_wx'
    elif cfg.bitselection.var_x:
        directory += f'/var_x_fix_w_{cfg.quant.w_num_bits}bit'
    elif cfg.bitselection.var_w:
        directory += f'/var_w_fix_x_{cfg.quant.x_num_bits}bit'

    if cfg.bitselection.w_fix_first_last_layer and cfg.bitselection.x_fix_first_last_layer:
        directory += '/fix_wx_fl_layer'
    elif cfg.bitselection.x_fix_first_last_layer:
        directory += '/fix_x_fl_layer'
    elif cfg.bitselection.w_fix_first_last_layer:
        directory += '/fix_w_fl_layer'
    else:
        directory += '/wo_fix_layer'
    fine_or_rough = (
        'x_initializer_' + cfg.quant.x_initializer_search_mode
        + '_w_initializer_' + cfg.quant.w_initializer_search_mode
        + '_xcand_' + cfg.quant.x_initializer_candidate_selection
        + '_wcand_' + cfg.quant.w_initializer_candidate_selection
    )
    directory += f'/calib{cfg.dataset.calib_size}_batch{cfg.dataset.batch_size}_init{cfg.model.init_num}_augmentation_{cfg.bitselection.dataset_augmentation}_{fine_or_rough}'
    filename = os.path.join(directory, f"scale_bias_{bit}bit_seed{cfg.seed}.pkl")
    return filename

def load_scale_bias(bit, cfg):
    filename = make_file_name(bit, cfg)

    with open(filename, "rb") as f:
        scale_bias_dict = pickle.load(f)

    return scale_bias_dict
