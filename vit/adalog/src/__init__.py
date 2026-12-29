from .quantizer import (QUANTIZER_REGISTRY,
                        module_quantization as Q,
                        uniform,
                        nonuniform)
from .initializer import (INITIALISER_REGISTRY,
                          mse_init,
                          adalog_init)

from .models import create_model
from .datasets import setup_dataloader


def get_quantizer(name: str, registry = QUANTIZER_REGISTRY):
    if name is None:
        return None
    return registry.get(name)


def get_initializer(name: str, registry = INITIALISER_REGISTRY):
    if name is None:
        return None
    return registry.get(name)
