from typing import List
from fvcore.common.config import CfgNode as CN

from .model_config import _model_cfg
from .optim_config import _optim_cfg
from .quantization_config import _quant_cfg
from .dataset_config import _dataset_cfg
from .scheduler_config import _scheduler_cfg
from .criterion_config import _criterion_cfg
from .reconst_config import _reconst_cfg
from .bitselection_config import _bitselection_cfg
from .eval_config import _eval_cfg
from .fp32_head_config import _fp32_head_cfg

_C = CN()
# Misc
_C.ddp: bool = False # distributed data parallel
_C.seed: int = 1
_C.deterministic: bool = True
_C.device: str = 'cuda' # device for training
_C.resume: str = None # resume latest saved run
_C.verbose: bool = True
_C.analysis: bool = False # Delta L analysis
_C.write_log: bool = False # set the flag to write log and save model for trianing
_C.only_eval_FP32: bool = False # only perform evaluation
_C.only_reestimate_BN: bool = False # perform BN restimation particularly used in mobilenet after QAT
_C.pre_experiment: bool = False # perform pre-experiment for bit selection
_C.bit_selection: bool = True # perform bit selection
_C.reconstruction: bool = False # perform  modern PTQ such as Adaround/BRECQ/QDrop
_C.checkpoint_freq: int = 1
# Path settings
_C.path = CN()
_C.path.train_id: str = None # training id, is used for collect experiment results
_C.path.ex_name: str = None # training id, is used for collect experiment results
_C.path.data_dir: str = None # The path saving train.json and val.json files
_C.path.save_path: str = None # directory to save output
###
_C.dataset = _dataset_cfg
_C.quant = _quant_cfg
_C.model = _model_cfg
_C.optim = _optim_cfg
_C.scheduler = _scheduler_cfg
_C.criterion = _criterion_cfg
_C.eval = _eval_cfg
_C.reconst = _reconst_cfg
_C.bitselection = _bitselection_cfg
_C.fp32_head = _fp32_head_cfg

def get_config():
    return _C


def parse_yaml(cfg: CN, yaml_paths: List[str]):
    for fname in yaml_paths:
        cfg.merge_from_file(fname)
