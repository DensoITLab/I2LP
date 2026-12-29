import logging

import timm

from .linear_probe import DINOv3LinearProbeModel

logger = logging.getLogger("I2LP.model")


def create_model(model_name, dataset_name, pretrained, feature_extraction=False):
    model_name = {
        "vit_hugeplus_patch16_dinov3.lvd1689m_linear_probe":
            "vit_huge_plus_patch16_dinov3.lvd1689m_linear_probe",
    }.get(model_name, model_name)
    if dataset_name != "imagenet" or model_name not in (
        "vit_small_patch16_dinov3.lvd1689m_linear_probe",
        "vit_base_patch16_dinov3.lvd1689m_linear_probe",
        "vit_large_patch16_dinov3.lvd1689m_linear_probe",
        "vit_huge_plus_patch16_dinov3.lvd1689m_linear_probe",
    ):
        raise ValueError(f"Unsupported Table 4 model or dataset: {model_name}, {dataset_name}")
    backbone = timm.create_model(
        model_name.removesuffix("_linear_probe"),
        pretrained=pretrained,
        num_classes=0,
    )
    model = DINOv3LinearProbeModel(backbone=backbone, num_classes=1000, use_avgpool=True)
    logger.info("Created %s for %s, pretrained=%s", model_name, dataset_name, pretrained)
    return model
