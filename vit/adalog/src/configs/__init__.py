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
    return _C


def parse_yaml(cfg: CN, yaml_paths: List[str]):
    for fname in yaml_paths:
        cfg.merge_from_file(fname)


def validate_experiment(cfg: CN):
    bs = cfg.bitselection
    if cfg.pre_experiment or cfg.reconstruction or not cfg.bit_selection:
        raise ValueError("The DeiT AdaLog presets only support bit selection.")
    if bs.strategy != "adalog_global" or bs.update_scale:
        raise ValueError("Expected adalog_global with update_scale=False.")
    if not (bs.var_x and bs.var_w and bs.w_fix_first_last_layer and bs.x_fix_first_last_layer):
        raise ValueError("AdaLog requires shared W/A bits and fixed patch and head bits.")
    if bs.model_name != cfg.model.name:
        raise ValueError("Candidate banks must use the selected model name.")
    if cfg.quant.reparametrization != "RepQtrick":
        raise ValueError("The AdaLog candidate banks require RepQtrick.")
