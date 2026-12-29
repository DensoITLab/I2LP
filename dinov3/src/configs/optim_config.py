from typing import Tuple
from fvcore.common.config import CfgNode as CN

_optim_cfg = CN()
_optim_cfg.optimizer: str = 'SGD'
_optim_cfg.lr: float = 0.1
_optim_cfg.weight_decay: float = 1e-5
_optim_cfg.weight_decay_for_shift: float = 1e-5
_optim_cfg.x_Qparam_lr: float = 1e-5
_optim_cfg.w_Qparam_lr: float = 1e-5
_optim_cfg.x_Qparam_wd: float = 0.0
_optim_cfg.w_Qparam_wd: float = 0.0
_optim_cfg.reparam_mode_lr: float = 4e-5
_optim_cfg.reparam_mode_wd: float = 0.0
_optim_cfg.nepochs: int = 300
_optim_cfg.Qparam_w_optimizer: str = 'Adam'
_optim_cfg.Qparam_x_optimizer: str = 'Adam'
_optim_cfg.different_optimizer_mode: bool = True
_optim_cfg.precise_bn_update: bool = False
## SGD params
_optim_cfg.SGD = CN()
_optim_cfg.SGD.momentum: float = 0.9
_optim_cfg.SGD.nesterov: bool = False
## Adam params
_optim_cfg.Adam = CN()
_optim_cfg.Adam.betas: Tuple[float, float] = (0.9, 0.999)
_optim_cfg.Adam.eps: float = 1e-8
## AdamW params
_optim_cfg.AdamW = CN()
_optim_cfg.AdamW.betas: Tuple[float, float] = (0.9, 0.999)
_optim_cfg.AdamW.eps: float = 1e-8
