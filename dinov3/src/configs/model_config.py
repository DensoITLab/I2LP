from typing import Tuple
from fvcore.common.config import CfgNode as CN

_timm_dino_linear_probe = CN()
_timm_dino_linear_probe.first_layer: Tuple[str] = ('backbone', 'patch_embed', 'proj')
_timm_dino_linear_probe.second_layer: str = None
_timm_dino_linear_probe.third_layer: str = None
_timm_dino_linear_probe.last_layer: Tuple[str] = ('head',)
_timm_dino_linear_probe.first_module: str = 'QConv2d'
_timm_dino_linear_probe.last_module: str = 'QLinear'


_model_cfg = CN()
_model_cfg.name: str = ''
_model_cfg.pre_trained: bool = False # set the flag to true for loading the pre-trained model
_model_cfg.init_from: str = None # init weights from from checkpoint
_model_cfg.stepsize_initialization: bool = True
_model_cfg.bn_foldings: bool = False
_model_cfg.ln_foldings: bool = False
_model_cfg.feature_extraction: bool = False
_model_cfg.init_format: str = None # init format pth/safetensors
_model_cfg.channels_in: int = 3
_model_cfg.weight_init: str = 'normal' # normal, xavier, kaiming, orhtogonal weights initialisation
_model_cfg.init_num: int = 100 # initialization loop for step size
_model_cfg.vit_small_patch16_dinov3_lvd1689m_linear_probe = _timm_dino_linear_probe
_model_cfg.vit_base_patch16_dinov3_lvd1689m_linear_probe = _timm_dino_linear_probe
_model_cfg.vit_large_patch16_dinov3_lvd1689m_linear_probe = _timm_dino_linear_probe
_model_cfg.vit_hugeplus_patch16_dinov3_lvd1689m_linear_probe = _timm_dino_linear_probe
_model_cfg.vit_huge_plus_patch16_dinov3_lvd1689m_linear_probe = _timm_dino_linear_probe

_model_cfg.specific_layer: str = None
_model_cfg.specific_module: str = None #Qlinear/QConv2d
_model_cfg.specific_layer_second: str = None
_model_cfg.specific_module_second: str = None #Qlinear/QConv2d
