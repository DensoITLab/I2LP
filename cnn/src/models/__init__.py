import logging
logger = logging.getLogger('I2LP.model')

import timm

SUPPORTED_MODELS = ('resnet18.tv_in1k', 'mobilenetv2_100.ra_in1k')


def create_model(model_name, dataset_name, pretrained):
    if dataset_name != 'imagenet' or model_name not in SUPPORTED_MODELS:
        raise ValueError(f'Expected an ImageNet model in {SUPPORTED_MODELS}, got {dataset_name}/{model_name}')

    model = timm.create_model(model_name, pretrained=pretrained)
    msg = 'Created `%s` model for `%s` dataset' % (model_name, dataset_name)
    msg += '\n          Use pre-trained model = %s' % pretrained
    logger.info(msg)

    return model
