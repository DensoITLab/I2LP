from fvcore.common.config import CfgNode as CN

_model_cfg = CN()
_model_cfg.name = "deit_tiny_patch16_224.fb_in1k"
_model_cfg.pre_trained = False
_model_cfg.init_from = None
_model_cfg.init_format = None
_model_cfg.init_num = 1
_model_cfg.bn_foldings = False
_model_cfg.ln_foldings = False
_model_cfg.specific_layer = None
_model_cfg.specific_module = None

for size in ("tiny", "small", "base"):
    layers = CN()
    layers.first_layer = ("patch_embed", "proj")
    layers.first_module = "QConv2d"
    layers.last_layer = ("head",)
    layers.last_module = "QLinear"
    _model_cfg[f"deit_{size}_patch16_224_fb_in1k"] = layers
