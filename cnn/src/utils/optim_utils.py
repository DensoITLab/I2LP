import logging
logger = logging.getLogger('I2LP.optim_utils')
import torch.optim as optim


class Multiple_optimizer_scheduler:
    def __init__(self, opt_or_sche_dict):
        self.opt_or_sche_dict = opt_or_sche_dict

    def add(self, name, module):
        self.opt_or_sche_dict[name] = module

    def step(self):
        for opt_or_sche_name in set(self.opt_or_sche_dict):
            self.opt_or_sche_dict[opt_or_sche_name].step()

    def zero_grad(self):
        for opt_or_sche_name in set(self.opt_or_sche_dict):
            self.opt_or_sche_dict[opt_or_sche_name].zero_grad()

    def state_dict(self):
        return {k: v.state_dict() for k, v in self.opt_or_sche_dict.items()}

    def load_state_dict(self, state_dict):
        for k, v in state_dict.items():
            self.opt_or_sche_dict[k].load_state_dict(v)


def split_params(model, weight_decay, lr, x_lr, w_lr, x_wd, w_wd, layer_name=None):
    x_Qparms_list, w_Qparms_list, others_list = [], [], []
    for name, param in model.named_parameters():
        if layer_name is None:
            if 'w_quantizer' in name:
                w_Qparms_list.append(param)
            elif 'x_quantizer' in name:
                x_Qparms_list.append(param)
            else:
                others_list.append(param)
        elif layer_name in name:
            logger.info(f"layer_name: {layer_name}, name: {name}")
            if 'w_quantizer' in name:
                w_Qparms_list.append(param)
            elif 'x_quantizer' in name:
                x_Qparms_list.append(param)
            else:
                others_list.append(param)

    return ([{'group_name': "x_Qparms", 'params': x_Qparms_list, 'lr': x_lr, 'after_lr': x_lr, 'weight_decay': x_wd}],
            [{'group_name': "w_Qparms", 'params': w_Qparms_list, 'lr': w_lr, 'after_lr': w_lr, 'weight_decay': w_wd}],
            [{'group_name': "others", 'params': others_list, 'weight_decay': weight_decay, 'lr': lr, 'after_lr': lr}])

def split_params_only_reparam(model,  lr,  wd, key_list):
    Qparms_list = []
    for name, param in model.named_parameters():
        if any(k in name for k in key_list):
            logger.info(f"name: {name}")
            Qparms_list.append(param)
    key_name = key_list[0] if len(key_list) == 1 else '_'.join(key_list)

    return [{'group_name': key_name, 'params': Qparms_list, 'lr': lr, 'after_lr': lr, 'weight_decay': wd}]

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
