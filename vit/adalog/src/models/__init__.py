import logging

import timm

logger = logging.getLogger('I2LP.model')
DEIT_MODELS = {f"deit_{size}_patch16_224.fb_in1k" for size in ("tiny", "small", "base")}


def create_model(model_name, dataset_name, pretrained):
    if dataset_name != "imagenet" or model_name not in DEIT_MODELS:
        raise ValueError(f"Unsupported model or dataset: {model_name}, {dataset_name}")
    model = timm.create_model(model_name, pretrained=pretrained)
    msg = 'Created `%s` model for `%s` dataset' % (model_name, dataset_name)
    msg += '\n          Use pre-trained model = %s' % pretrained
    logger.info(msg)

    return model
