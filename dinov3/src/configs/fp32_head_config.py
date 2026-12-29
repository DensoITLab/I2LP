from fvcore.common.config import CfgNode as CN

_fp32_head_cfg = CN()
_fp32_head_cfg.enabled: bool = False
_fp32_head_cfg.freeze_backbone: bool = True
_fp32_head_cfg.train_split: str = "train"
_fp32_head_cfg.eval_split: str = "auto"
_fp32_head_cfg.save_prefix: str = "fp32_head"
