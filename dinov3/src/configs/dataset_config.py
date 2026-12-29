from typing import Tuple
from fvcore.common.config import CfgNode as CN

_dataset_cfg = CN()
_dataset_cfg.name: str = None # the dataset name to be used in saving model names
_dataset_cfg.root: str = './data'
_dataset_cfg.batch_size: int = 128
_dataset_cfg.eval_batch_size: int = 128
_dataset_cfg.calib_size: int = 1024 # the size of calibration dataset. If 0, use the whole training dataset
_dataset_cfg.nworkers: int = 8 # num of threads
_dataset_cfg.val_ratio: float = 0.0
## normalization
_dataset_cfg.normalize = CN()
_dataset_cfg.normalize.mean: Tuple[float] = (0.4914, 0.4822, 0.4465)
_dataset_cfg.normalize.std: Tuple[float] = (0.2023, 0.1994, 0.2010)
## interpolation
_dataset_cfg.interpolation: str = 'bilinear'
## Data Augmentation
_dataset_cfg.augmentation = CN()
_dataset_cfg.augmentation.train_crop_size: int = 224 # the random crop size used for training
_dataset_cfg.augmentation.val_crop_size: int = 224 # the central crop size used for validation
_dataset_cfg.augmentation.val_resize_size: int = 256 # the resize size used for validation
_dataset_cfg.augmentation.auto_augment_policy: str = None # auto augment policy
_dataset_cfg.augmentation.random_erase_prob: float = 0.0 # random erasing probability
_dataset_cfg.augmentation.ra_magnitude: int = 9 # magnitude of auto augment policy
_dataset_cfg.augmentation.augmix_severity: int = None # severity of augmix policy
_dataset_cfg.augmentation.use_v2: bool = False # Use V2 transforms
_dataset_cfg.augmentation.mixup_alpha: float = 0.0
_dataset_cfg.augmentation.cutmix_alpha: float = 0.0
