from typing import Tuple
from fvcore.common.config import CfgNode as CN

_dataset_cfg = CN()
_dataset_cfg.name: str = None # the dataset name to be used in saving model names
_dataset_cfg.root: str = './data'
_dataset_cfg.batch_size: int = 128
_dataset_cfg.calib_size: int = 1024 # the size of calibration dataset. If 0, use the whole training dataset
_dataset_cfg.nworkers: int = 8 # num of threads
## normalization
_dataset_cfg.normalize = CN()
_dataset_cfg.normalize.mean: Tuple[float] = (0.485, 0.456, 0.406)
_dataset_cfg.normalize.std: Tuple[float] = (0.229, 0.224, 0.225)
## interpolation
_dataset_cfg.interpolation: str = 'bilinear'
# Evaluation transforms for both calibration and validation
_dataset_cfg.augmentation = CN()
_dataset_cfg.augmentation.val_crop_size: int = 224 # the central crop size used for validation
_dataset_cfg.augmentation.val_resize_size: int = 256 # the resize size used for validation
_dataset_cfg.augmentation.use_v2: bool = False # Use V2 transforms
