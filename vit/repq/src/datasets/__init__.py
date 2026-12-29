import os
import random
import logging
logger = logging.getLogger('I2LP.dataset')

import numpy as np
import torch

from torchvision.datasets import ImageFolder
from torch.utils.data.distributed import DistributedSampler
from torch.utils.data.dataloader import default_collate


from .transform_utils import (ClassificationPresetTrain,
                              ClassificationPresetEval)


def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def get_imagenet_transforms(cfg, mean, std, interpolation):
    train_transform = ClassificationPresetTrain(mean=mean,
                                                std=std,
                                                crop_size=cfg.train_crop_size,
                                                auto_augment_policy=cfg.auto_augment_policy,
                                                random_erase_prob=cfg.random_erase_prob,
                                                ra_magnitude=cfg.ra_magnitude,
                                                interpolation=interpolation,
                                                augmix_severity=cfg.augmix_severity,
                                                use_v2=cfg.use_v2)
    val_transform = ClassificationPresetEval(mean=mean,
                                             std=std,
                                             crop_size=cfg.val_crop_size,
                                             resize_size=cfg.val_resize_size,
                                             interpolation=interpolation,
                                             use_v2=cfg.use_v2)
    return train_transform, val_transform


#========================================================================
# create dataloaders
#========================================================================
def setup_dataloader(cfg, ddp=False):
    if cfg.name != "imagenet":
        raise ValueError(f"Expected ImageNet, got {cfg.name}")
    traindir = os.path.join(cfg.root, 'train')
    valdir = os.path.join(cfg.root, 'val')

    train_transform, val_transform = get_imagenet_transforms(cfg.augmentation,
                                                             cfg.normalize.mean,
                                                             cfg.normalize.std,
                                                             cfg.interpolation)

    trainset = ImageFolder(traindir, train_transform)
    train_check_set = ImageFolder(traindir, val_transform)
    testset = ImageFolder(valdir, val_transform)
    if cfg.calib_size > 0:
        calib_indices = np.random.permutation(len(trainset))[:cfg.calib_size]
        trainset = torch.utils.data.Subset(trainset, calib_indices)
        train_check_set = torch.utils.data.Subset(train_check_set, calib_indices)

    # Preserve the independent generator used for the augmented training pass.
    g = torch.Generator()
    g.manual_seed(0)
    train_sampler = DistributedSampler(trainset, shuffle=True) if ddp else None
    train_check_sampler = DistributedSampler(train_check_set, shuffle=False) if ddp else None
    test_sampler = DistributedSampler(testset, shuffle=False) if ddp else None
    common = dict(batch_size=cfg.batch_size, num_workers=cfg.nworkers, pin_memory=True)
    train = torch.utils.data.DataLoader(
        trainset, shuffle=train_sampler is None, drop_last=True, sampler=train_sampler,
        worker_init_fn=seed_worker, generator=g, **common,
    )
    train_noaug = torch.utils.data.DataLoader(train_check_set, shuffle=False, sampler=train_check_sampler, **common)
    test = torch.utils.data.DataLoader(testset, shuffle=False, sampler=test_sampler, **common)
    logger.info("#training data: %d", len(trainset))
    logger.info("#test data: %d", len(testset))
    return {"train": train, "train_noaug": train_noaug, "test": test}
