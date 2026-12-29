from typing import Tuple
from fvcore.common.config import CfgNode as CN

_reconst_cfg = CN()
_reconst_cfg.reconst_loss: str = 'LpLoss' # Task loss function: CrossEntropyLoss/LpLoss/KDLoss
_reconst_cfg.topk_similarity_k: int = 8
_reconst_cfg.LpLoss_last_act: str = None
_reconst_cfg.nepochs: int = 1
_reconst_cfg.l1_reg: bool = False # Enable l1 regularization for scale
_reconst_cfg.l1_weighting: float = 1e-5
_reconst_cfg.kd_reg: bool = False # Enable knowledge distillation
_reconst_cfg.kd_weighting: float = 1
_reconst_cfg.soft_to_hard_reg: bool = False # Enable soft to hard sigmoid_loss
_reconst_cfg.soft_to_hard_weighting: float = 1.0
_reconst_cfg.soft_to_hard_init_beta: float = 20.0
_reconst_cfg.soft_to_hard_last_beta: float = 2.0
_reconst_cfg.soft_to_hard_init_weighting: float = 0.01
_reconst_cfg.soft_to_hard_last_weighting: float = 0.1
_reconst_cfg.target_class: Tuple[str] = ('QModule',)
_reconst_cfg.target_class_for_comb_opt: Tuple[str] = ('QModule',)
_reconst_cfg.niter: int = 1000
_reconst_cfg.specific_layer: Tuple[str] = ()
_reconst_cfg.specific_reconst_loss: str = None
_reconst_cfg.LpLoss_specific_last_act: str = None
_reconst_cfg.seq_hard_mode: bool = False
_reconst_cfg.Qdrop_prob: float = 1.0
_reconst_cfg.niter_for_only_stepsize_mode: int = 500
_reconst_cfg.batch_size_comb_opt: int = 1024
_reconst_cfg.comb_opt_class: str = 'hill_climb' # hill_climb/simulated_annealing
