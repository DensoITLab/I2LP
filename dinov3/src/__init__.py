"""Register the Table 4 quantizer and initializer before loading the trainer."""
from .quantizer import QUANTIZER_REGISTRY, uniform
from .initializer import INITIALISER_REGISTRY, mse_init

__all__ = ["QUANTIZER_REGISTRY", "INITIALISER_REGISTRY"]
