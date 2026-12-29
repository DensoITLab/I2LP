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
from .transforms import get_mixup_cutmix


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
def imagenet_dataloaders(cfg, ddp=False, deterministic=True, val_ratio=0.0):
    traindir = os.path.join(cfg.root, 'train')
    valdir = os.path.join(cfg.root, 'val')
    eval_batch_size = getattr(cfg, "eval_batch_size", cfg.batch_size)

    train_transform, val_transform = get_imagenet_transforms(cfg.augmentation,
                                                             cfg.normalize.mean,
                                                             cfg.normalize.std,
                                                             cfg.interpolation)

    trainset = ImageFolder(traindir, train_transform)
    train_check_set = ImageFolder(traindir, val_transform)
    train_check_set_full = ImageFolder(traindir, val_transform)
    testset = ImageFolder(valdir, val_transform)
    valset = None

    if val_ratio > 0:
        all_indices = np.random.permutation(len(trainset))
        num_val = int(np.round(len(trainset) * val_ratio))
        val_indices = all_indices[-num_val:]
        train_indices = all_indices[:-num_val]
        valset = torch.utils.data.Subset(trainset, val_indices)
        trainset = torch.utils.data.Subset(trainset, train_indices)
        train_check_set = torch.utils.data.Subset(train_check_set, train_indices)
        train_check_set_full = torch.utils.data.Subset(train_check_set_full, train_indices)


    if cfg.calib_size > 0:
        calib_indices = np.random.permutation(len(trainset))[:cfg.calib_size]
        trainset = torch.utils.data.Subset(trainset, calib_indices)
        train_check_set = torch.utils.data.Subset(train_check_set, calib_indices)

    mixup_cutmix = get_mixup_cutmix(mixup_alpha=cfg.augmentation.mixup_alpha,
                                    cutmix_alpha=cfg.augmentation.cutmix_alpha,
                                    num_categories=1000,
                                    use_v2=cfg.augmentation.use_v2)
    if mixup_cutmix is not None:
        def collate_fn(batch):
            return mixup_cutmix(*default_collate(batch))
    else:
        collate_fn = default_collate

    if deterministic:
        g = torch.Generator()
        g.manual_seed(0)
        seed_worker_fn = seed_worker
    else:
        g = seed_worker_fn = None

    dataloaders = {}
    if ddp == True:
        train_sampler = DistributedSampler(trainset, shuffle=True)
        test_sampler = DistributedSampler(testset, shuffle=False)
        train_check_sampler = DistributedSampler(train_check_set, shuffle=False)
        train_check_full_sampler = DistributedSampler(train_check_set_full, shuffle=False)
        val_sampler = DistributedSampler(valset, shuffle=False) if valset is not None else None
    else:
        train_sampler = None
        train_check_sampler = None
        train_check_full_sampler = None
        test_sampler = None
        val_sampler = None
    dataloaders["train"] = torch.utils.data.DataLoader(trainset,
                                                       batch_size=cfg.batch_size,
                                                       shuffle=(train_sampler is None),
                                                       num_workers=cfg.nworkers,
                                                       drop_last=True,
                                                       pin_memory=True,
                                                       sampler=train_sampler,
                                                       worker_init_fn=seed_worker_fn,
                                                       generator=g,
                                                       collate_fn=collate_fn)
    dataloaders["train_noaug"] = torch.utils.data.DataLoader(train_check_set,
                                                       batch_size=cfg.batch_size,
                                                       shuffle=False,
                                                       num_workers=cfg.nworkers,
                                                       pin_memory=True,
                                                       sampler=train_check_sampler)
    dataloaders["train_noaug_full"] = torch.utils.data.DataLoader(train_check_set_full,
                                                        batch_size=eval_batch_size,
                                                        shuffle=False,
                                                        num_workers=cfg.nworkers,
                                                        pin_memory=True,
                                                        sampler=train_check_full_sampler)
    dataloaders["test"] = torch.utils.data.DataLoader(testset,
                                                      batch_size=eval_batch_size,
                                                      shuffle=False,
                                                      num_workers=cfg.nworkers,
                                                      pin_memory=True,
                                                      sampler=test_sampler)
    if valset is not None:
        dataloaders["val"] = torch.utils.data.DataLoader(valset,
                                                         batch_size=eval_batch_size,
                                                         shuffle=False,
                                                         num_workers=cfg.nworkers,
                                                         pin_memory=True,
                                                         sampler=val_sampler)
    else:
        dataloaders["val"] = None
    return dataloaders


def setup_dataloader(dataset_cfg, ddp=False, deterministic=True, val_ratio=0.0, verbose=True):
    if dataset_cfg.name != "imagenet":
        raise ValueError("The Table 4 presets require ImageNet.")
    dataloader = imagenet_dataloaders(dataset_cfg, ddp, deterministic, val_ratio)
    if verbose:
        logger.info('number of data:')
        logger.info(f'#training data: {len(dataloader["train"].dataset)}')
        if dataloader['val'] is not None:
            logger.info(f'#validation data: {len(dataloader["val"].dataset)}')
        logger.info(f'#test data: {len(dataloader["test"].dataset)}')
    return dataloader
