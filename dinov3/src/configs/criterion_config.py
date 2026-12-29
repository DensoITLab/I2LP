from fvcore.common.config import CfgNode as CN

_criterion_cfg = CN()
_criterion_cfg.task_loss: str = 'CrossEntropyLoss' # Task loss function: CrossEntropyLoss/LpLoss/KDLoss
_criterion_cfg.topk_similarity_k: int = 8
_criterion_cfg.label_smoothing: float = 0.0 # Label smoothing for cross entropy loss
_criterion_cfg.l1_reg: bool = False # Enable l1 regularization for scale
_criterion_cfg.l1_weighting: float = 1e-5
_criterion_cfg.kd_reg: bool = False # Enable knowledge distillation
_criterion_cfg.kd_weighting: float = 1
_criterion_cfg.soft_to_hard_reg: bool = False # Enable soft to hard sigmoid_loss
_criterion_cfg.soft_to_hard_weighting: float = 1.0
_criterion_cfg.soft_to_hard_init_beta: float = 20.0
_criterion_cfg.soft_to_hard_last_beta: float = 2.0
_criterion_cfg.soft_to_hard_init_weighting: float = 0.01
_criterion_cfg.soft_to_hard_last_weighting: float = 0.1
