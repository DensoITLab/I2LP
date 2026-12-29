from typing import Tuple
from fvcore.common.config import CfgNode as CN

_scheduler_cfg = CN()
_scheduler_cfg.lr_scheduler: str = 'MultiStepLR' # StepLR or CosineAnnealing
_scheduler_cfg.warmup_lr_scheduler: str = None
_scheduler_cfg.xlr_scheduler: str = 'MultiStepLR' # StepLR or CosineAnnealing for x_Qparam
_scheduler_cfg.warmup_xlr_scheduler: str = None
_scheduler_cfg.wlr_scheduler: str = 'MultiStepLR' # StepLR or CosineAnnealing for w_Qparam
_scheduler_cfg.warmup_wlr_scheduler: str = None
_scheduler_cfg.l1_reg_scheduler: str = None # l1 reg scheduler
_scheduler_cfg.soft_to_hard_scheduler: str = None # soft to hard scheduler
_scheduler_cfg.weighting_soft_to_hard_scheduler: str = None # soft to hard scheduler
_scheduler_cfg.progressive_bits: int = 8 # bit number in loaded model on progressive quantization
_scheduler_cfg.warmup_epochs: int = 5 # number of epochs for warm-up
_scheduler_cfg.Qparm_annealing_coeff: float = 1.0
## MultiStepLR params
_scheduler_cfg.MultiStepLR = CN()
_scheduler_cfg.MultiStepLR.milestones: Tuple[int] = (150, 225) # milestones for step-size learning rate scheduler
_scheduler_cfg.MultiStepLR.gamma: float = 0.1 # gamma for step-size learning rate scheduler
## Constant_LR params
_scheduler_cfg.ConstantLR = CN()
_scheduler_cfg.ConstantLR.factor: float = 1e-3
## LinearLR params
_scheduler_cfg.LinearLR = CN()
_scheduler_cfg.LinearLR.start_factor: float = 1e-3
## CosineAnnealingLR params
_scheduler_cfg.CosineAnnealingLR = CN()
_scheduler_cfg.CosineAnnealingLR.eta_min: float = 0.0
