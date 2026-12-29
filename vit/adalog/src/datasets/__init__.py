"""Fixed ImageNet calibration samples and validation images for Table 2."""
import logging
import os

import numpy as np
from torch.utils.data import DataLoader, Subset
from torch.utils.data.distributed import DistributedSampler
from torchvision.datasets import ImageFolder

from .transform_utils import ClassificationPresetEval

logger = logging.getLogger('I2LP.dataset')


def setup_dataloader(cfg, ddp=False):
    if cfg.name != "imagenet":
        raise ValueError(f"Expected ImageNet, got {cfg.name}")
    transform = ClassificationPresetEval(
        mean=cfg.normalize.mean,
        std=cfg.normalize.std,
        crop_size=cfg.augmentation.val_crop_size,
        resize_size=cfg.augmentation.val_resize_size,
        interpolation=cfg.interpolation,
        use_v2=cfg.augmentation.use_v2,
    )
    calibration = ImageFolder(os.path.join(cfg.root, "train"), transform)
    test = ImageFolder(os.path.join(cfg.root, "val"), transform)
    if cfg.calib_size > 0:
        indices = np.random.permutation(len(calibration))[:cfg.calib_size]
        calibration = Subset(calibration, indices)

    def loader(dataset):
        sampler = DistributedSampler(dataset, shuffle=False) if ddp else None
        return DataLoader(
            dataset, batch_size=cfg.batch_size, shuffle=False,
            num_workers=cfg.nworkers, pin_memory=True, sampler=sampler,
        )

    logger.info("#training data: %d", len(calibration))
    logger.info("#test data: %d", len(test))
    return {"train_noaug": loader(calibration), "test": loader(test)}
