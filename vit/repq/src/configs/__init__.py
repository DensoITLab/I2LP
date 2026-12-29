from typing import List

from fvcore.common.config import CfgNode as CN

from .bitselection_config import _bitselection_cfg
from .criterion_config import _criterion_cfg
from .dataset_config import _dataset_cfg
from .model_config import _model_cfg
from .quantization_config import _quant_cfg

_C = CN()
_C.ddp = True
_C.seed = 1
_C.deterministic = False
_C.device = 'cuda'
_C.verbose = False

# These flags identify the experiment in the archived configuration dumps.
_C.pre_experiment = False
_C.bit_selection = True
_C.reconstruction = False

_C.path = CN()
_C.path.save_path = None
_C.dataset = _dataset_cfg
_C.quant = _quant_cfg
_C.model = _model_cfg
_C.criterion = _criterion_cfg
_C.bitselection = _bitselection_cfg


def get_config():
    return _C.clone()


def parse_yaml(cfg: CN, yaml_paths: List[str]):
    for fname in yaml_paths:
        cfg.merge_from_file(fname)


def validate_experiment(cfg):
    bs = cfg.bitselection
    if not cfg.bit_selection or cfg.reconstruction or cfg.pre_experiment:
        raise ValueError("The Table 1(c) presets require I2LP bit selection.")
    if cfg.criterion.task_loss != "KDLoss" or bs.recloss_opt or bs.recloss_opt_first_epoch:
        raise ValueError("RepQViT+ uses KD loss without reconstruction.")
    if not (bs.RepQ_opt and bs.update_scale) or cfg.quant.reparametrization != "RepQtrick":
        raise ValueError("RepQViT+ requires RepQ reparameterization and scale updates.")
    if bs.subsequent_update or bs.dataset_augmentation:
        raise ValueError("Expected single-target updates and unaugmented calibration data.")
    if bs.resource_method != "BOPs" or not (bs.var_w and bs.var_x):
        raise ValueError("The Table 1(c) budget requires shared weight and activation bits.")
    if bs.w_fix_first_last_layer or bs.x_fix_first_last_layer:
        raise ValueError("The patch projection and classifier must both be searchable.")
    if bs.search_method_first_epoch != "global" or bs.search_method != "global":
        raise ValueError("Only the global candidate search is supported.")
    if bs.target_class_bit_selection != ("QModule",) or bs.model_name != cfg.model.name:
        raise ValueError("Check the model name and quantization targets.")
    bits = bs.bit_list
    if (not bits or bits != sorted(set(bits)) or any(type(b) is not int or not 2 <= b <= 8 for b in bits)
            or bits != bs.bit_list_for_last_layer or bs.init_bit not in bits):
        raise ValueError("Use a single ordered list of candidate bits from 2 to 8, including init_bit.")
    if bs.max_epochs_for_bit_selection < 1:
        raise ValueError("At least one bit selection epoch is required.")
    q = cfg.quant
    if (q.w_num_bits, q.first_w_bits, q.last_w_bits) != (
            bs.resource_bit, bs.first_layer_resource_bit, bs.last_layer_resource_bit) or (
            q.x_num_bits, q.first_x_bits, q.last_x_bits) != (q.w_num_bits, q.first_w_bits, q.last_w_bits):
        raise ValueError("Weight, activation and budget bit widths must agree.")
    if q.act_quant_place != "front" or q.softmax_quantizer != "Positive_nuLSQ_quantizer" or q.softmax_initializer != "nuMSE_initializer":
        raise ValueError("RepQViT+ requires front activation quantization and nonuniform softmax quantization.")
    for prefix in ("w", "x", "w_first_last", "x_first_last"):
        if q[prefix + "_quantizer"] != "LSQ_quantizer" or q[prefix + "_initializer"] != "uniMSE_initializer":
            raise ValueError("Use LSQ with uniform MSE initialization for the linear and convolution layers.")
