import logging
logger = logging.getLogger('I2LP.src')

from .quantizer import QUANTIZER_REGISTRY, module_quantization as Q, uniform
from .initializer import INITIALISER_REGISTRY, mse_init

from .models import create_model
from .utils.module_utils import (stepsize_init,
                                 replace_module,
                                 load_from_FP32_model)
from .utils.train_utils import load_ckp
from .datasets import setup_dataloader


def get_quantizer(name: str, registry = QUANTIZER_REGISTRY):
    if name is None:
        return None
    return registry.get(name)


def get_initializer(name: str, registry = INITIALISER_REGISTRY):
    if name is None:
        return None
    return registry.get(name)
