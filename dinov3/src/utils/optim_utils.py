import logging
logger = logging.getLogger('I2LP.optim_utils')
import torch.optim as optim


def get_optimizer(params, optimizer_name, optim_cfg):
    #specify the optimizer
    optim_alg = getattr(optim, optimizer_name, None)
    if optim_alg is None:
        raise NotImplementedError(f'{optimizer_name} is an unknown optimizer.')
    optim_params = getattr(optim_cfg, optimizer_name, dict())
    optimizer = optim_alg(params, lr=optim_cfg.lr, weight_decay=optim_cfg.weight_decay, **optim_params)
    return optimizer


def get_scheduler(optimizer, nepochs, lr_scheduler, warmup_lr_scheduler, scheduler_cfg):
    schedulers = []
    if warmup_lr_scheduler is not None:
        warmup_scheduler_name = warmup_lr_scheduler
        warmup_scheduler = getattr(optim.lr_scheduler, warmup_scheduler_name)
        warmup_scheduler_params = getattr(scheduler_cfg, warmup_scheduler_name)
        schedulers.append(warmup_scheduler(optimizer, total_iters=scheduler_cfg.warmup_epochs, **warmup_scheduler_params))
        nepochs = nepochs - scheduler_cfg.warmup_epochs
    if lr_scheduler is not None:
        scheduler_name = lr_scheduler
        scheduler = getattr(optim.lr_scheduler, scheduler_name)
        scheduler_params = getattr(scheduler_cfg, scheduler_name)
        if scheduler_name == 'CosineAnnealingLR':
            schedulers.append(scheduler(optimizer, T_max=nepochs, **scheduler_params))
        else:
            schedulers.append(scheduler(optimizer, **scheduler_params))
    if len(schedulers) == 0:
        scheduler = None
    elif len(schedulers) == 1:
        scheduler = schedulers[0]
    else:
        scheduler = optim.lr_scheduler.SequentialLR(optimizer, schedulers=schedulers, milestones=[scheduler_cfg.warmup_epochs])

    return scheduler
