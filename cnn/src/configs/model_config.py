from fvcore.common.config import CfgNode as CN

_timm_resnet_tv = CN()
_timm_resnet_tv.first_layer: str = 'conv1'
_timm_resnet_tv.second_layer: str = None
_timm_resnet_tv.third_layer: str = None
_timm_resnet_tv.last_layer: str = 'fc'
_timm_resnet_tv.first_module: str = 'QConv2d'
_timm_resnet_tv.last_module: str = 'QLinear'

_timm_mobilenetv2_ra = CN()
_timm_mobilenetv2_ra.first_layer: str = 'conv_stem'
_timm_mobilenetv2_ra.second_layer: str = None
_timm_mobilenetv2_ra.third_layer: str = None
_timm_mobilenetv2_ra.last_layer: str = 'classifier'
_timm_mobilenetv2_ra.first_module: str = 'QConv2d'
_timm_mobilenetv2_ra.last_module: str = 'QLinear'

_model_cfg = CN()
_model_cfg.name: str = 'resnet18.tv_in1k'
_model_cfg.pre_trained: bool = False # set the flag to true for loading the pre-trained model
_model_cfg.init_from: str = None # init weights from from checkpoint
_model_cfg.stepsize_initialization: bool = True
_model_cfg.bn_foldings: bool = False
_model_cfg.init_format: str = None # init format pth/safetensors
_model_cfg.channels_in: int = 3
_model_cfg.weight_init: str = 'normal' # normal, xavier, kaiming, orhtogonal weights initialisation
_model_cfg.init_num: int = 100 # initialization loop for step size
_model_cfg.resnet18_tv_in1k = _timm_resnet_tv
_model_cfg.mobilenetv2_100_ra_in1k = _timm_mobilenetv2_ra
_model_cfg.specific_layer: str = None
_model_cfg.specific_module: str = None #Qlinear/QConv2d
_model_cfg.specific_layer_second: str = None
_model_cfg.specific_module_second: str = None #Qlinear/QConv2d
