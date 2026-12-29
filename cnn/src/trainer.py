from functools import partial
import os
import json
import logging
import random
import gc

from . import datasets
logger = logging.getLogger('I2LP.trainer')
import warnings

import torch
import torch.nn as nn
import numpy as np
from tqdm import tqdm
from torch.utils.tensorboard import SummaryWriter
from torch.nn.parallel import DistributedDataParallel as DDP
from timm.layers import convert_sync_batchnorm
from .models import create_model
from .scheduler import Lossparm_scheduler as Lossparm_scheduler
from .quantizer import QUANTIZER_REGISTRY, module_quantization as Q
from .quantizer.uniform import Adaround_quantizer
from .initializer import INITIALISER_REGISTRY
from .utils import (train_utils,
                    module_utils,
                    loss_utils,
                    optim_utils,
                    ddp_utils,
                    ptq_utils,
                    bit_opt,
                    load_model_state,
                    solver)
from collections import OrderedDict
from copy import deepcopy


def _loss_change_ratio(predicted, measured):
    # The relative error is undefined when the allocation leaves the loss unchanged.
    return None if measured == 0 else (predicted - measured) / measured


class Trainer:
    def __init__(self,
                 cfg,
                 local_rank,
                 global_rank,
                 quantizer_registry=QUANTIZER_REGISTRY,
                 initializer_registry=INITIALISER_REGISTRY):
        self.cfg = cfg
        self.local_rank = local_rank
        self.global_rank = global_rank
        self.quantizer_registry = quantizer_registry
        self.initializer_registry = initializer_registry
        self.start_epoch = 1



    def setup_optimizer_and_scheduler(self, module=None, parm_update=True, mode='normal', xlr_factor=1.0, niter=None):
        cfg = self.cfg
        module = module or self.net
        # split parameters for different optimizers
        if cfg.optim.different_optimizer_mode:
            if mode == 'normal':
                sparams_x, sparams_w, params = optim_utils.split_params(module,
                                                        weight_decay=cfg.optim.weight_decay,
                                                        lr=cfg.optim.lr,
                                                        x_lr=cfg.optim.x_Qparam_lr * xlr_factor,
                                                        w_lr=cfg.optim.w_Qparam_lr,
                                                        x_wd=cfg.optim.x_Qparam_wd,
                                                        w_wd=cfg.optim.w_Qparam_wd)
            elif mode == 'only_stepsize':
                sparams_x = optim_utils.split_params_only_stepsize(module,
                                                        lr=cfg.optim.only_stepsize_mode_lr * xlr_factor,
                                                        wd=cfg.optim.only_stepsize_mode_wd,
                                                        key_list=['scale', 'Qbias'])
            elif mode == 'flextrick':
                sparams_x = optim_utils.split_params_only_reparam(module,
                                                        lr=cfg.optim.reparam_mode_lr * xlr_factor,
                                                        wd=cfg.optim.reparam_mode_wd,
                                                        key_list=['alpha_reparam', 'beta_reparam'])
            else:
                NotImplementedError(f"Unknown mode: {mode}")

            params = module.parameters()
        optimizer_dict = {}
        scheduler_dict = {}
        # setup optimizer & scheduler
        if parm_update and mode == 'normal':
            optimizer = optim_utils.get_optimizer(params, cfg.optim.optimizer, cfg.optim)
            scheduler = optim_utils.get_scheduler(optimizer, niter, cfg.scheduler.lr_scheduler, cfg.scheduler.warmup_lr_scheduler, cfg.scheduler)
            optimizer_dict["optimizer"] = optimizer
            if scheduler is not None:
                scheduler_dict = {"scheduler": scheduler}
        if cfg.optim.different_optimizer_mode:
            if mode == 'normal':
                x_optimizer_name = cfg.optim.Qparam_x_optimizer
            elif mode == 'only_stepsize':
                x_optimizer_name = cfg.optim.only_stepsize_mode_optimizer
            elif mode == 'flextrick':
                x_optimizer_name = cfg.optim.Qparam_x_optimizer
            soptimizer_x = optim_utils.get_optimizer(sparams_x, x_optimizer_name, cfg.optim)
            sscheduler_x = optim_utils.get_scheduler(soptimizer_x, niter, cfg.scheduler.xlr_scheduler, cfg.scheduler.warmup_xlr_scheduler, cfg.scheduler)
            optimizer_dict["Qparam_x_optimizer"] = soptimizer_x
            if sscheduler_x is not None:
                scheduler_dict["Qparam_x_scheduler"] = sscheduler_x
            if 'sparams_w' in locals() and sparams_w:
                soptimizer_w = optim_utils.get_optimizer(sparams_w, cfg.optim.Qparam_w_optimizer, cfg.optim)
                sscheduler_w = optim_utils.get_scheduler(soptimizer_w, niter, cfg.scheduler.wlr_scheduler, cfg.scheduler.warmup_wlr_scheduler, cfg.scheduler)
                optimizer_dict["Qparam_w_optimizer"] = soptimizer_w
                if sscheduler_w is not None:
                    scheduler_dict["Qparam_w_scheduler"] = sscheduler_w
        self.optimizers = optim_utils.Multiple_optimizer_scheduler(optimizer_dict)
        self.schedulers = optim_utils.Multiple_optimizer_scheduler(scheduler_dict)

    def setup_criterion(self):
        cfg = self.cfg
        if cfg.criterion.task_loss == 'CrossEntropyLoss':
            task_loss_fn = nn.CrossEntropyLoss()
        elif cfg.criterion.task_loss == "LpLoss":
            task_loss_fn = loss_utils.LpLoss(self.net, weighting=1.0, p=2.0)
        elif cfg.criterion.task_loss == "KDLoss":
            task_loss_fn = loss_utils.KDLoss(self.teacher_net, weighting=1.0)
        loss_dict = {"task_loss": task_loss_fn}
        # add additional regularization losses
        if cfg.criterion.l1_reg:
            loss_dict["L1_reg_loss"] = loss_utils.L1Loss(self.net, weighting=cfg.criterion.l1_weighting)
            if cfg.scheduler.l1_reg_scheduler is not None:
                self.schedulers.add("l1_reg_weighting_scheduler", Lossparm_scheduler.scheduler_class(cfg.scheduler.l1_reg_scheduler,
                                                                                    loss_dict["L1_reg_loss"],
                                                                                    "weighting",
                                                                                    cfg.criterion.l1_weighting, cfg.optim.nepochs))
        if cfg.criterion.soft_to_hard_reg:
            loss_dict["Soft_to_Hard_loss"] = loss_utils.SofttoHardLoss(self.net,
                                                                   weighting=cfg.criterion.soft_to_hard_weighting,
                                                                   device=cfg.device)
            if cfg.scheduler.soft_to_hard_scheduler is not None:
                self.schedulers.add("StH_beta_scheduler", Lossparm_scheduler.scheduler_class(cfg.scheduler.soft_to_hard_scheduler,
                                                                                        loss_dict["Soft_to_Hard_loss"],
                                                                                        "beta",
                                                                                        cfg.criterion.soft_to_hard_init_beta,
                                                                                        cfg.optim.nepochs,
                                                                                        last_val = cfg.criterion.soft_to_hard_last_beta))
            if cfg.scheduler.weighting_soft_to_hard_scheduler is not None:
                logger.info(f"cfg.scheduler.weighting_soft_to_hard_scheduler: {cfg.scheduler.weighting_soft_to_hard_scheduler}")
                self.schedulers.add("StH_weighting_scheduler", Lossparm_scheduler.scheduler_class(cfg.scheduler.weighting_soft_to_hard_scheduler,
                                                                                        loss_dict["Soft_to_Hard_loss"],
                                                                                        "weighting",
                                                                                        cfg.criterion.soft_to_hard_init_weighting,
                                                                                        cfg.optim.nepochs,
                                                                                        last_val = cfg.criterion.soft_to_hard_last_weighting))


        if cfg.criterion.kd_reg:
            self.setup_teacher_model()
            loss_dict["KD_loss"] = loss_utils.KDLoss(self.teacher_net,
                                                     weighting=cfg.criterion.kd_weighting)

        self.criterion = loss_utils.Multiple_Loss(loss_dict)

    def setup_reconstruction(self, module, loss_name, last_act, mode=None, niter=None):
        cfg = self.cfg
        xlr_factor = 1.0
        bits = getattr(module, 'x_num_bits', None)
        if bits is None:
            for name, m in module.named_modules():
                if isinstance(m, (Q.QConv2d, Q.QLinear)):
                    bits = m.x_num_bits
                    break

        if bits is not None and bits >= 8:
            xlr_factor = 0.1

        self.setup_optimizer_and_scheduler(module=module, parm_update=self.cfg.quant.parm_update, mode=mode, xlr_factor=xlr_factor, niter=niter)
        if loss_name == 'CrossEntropyLoss':
            reconst_loss_fn = nn.CrossEntropyLoss()
        elif loss_name == "LpLoss":
            reconst_loss_fn = loss_utils.LpLoss(module, weighting=1.0, p=2.0, last_act=last_act)
        elif loss_name  == "KDLoss":
            reconst_loss_fn = loss_utils.KDLoss(module, weighting=1.0)

        rec_loss_dict = {"rec_loss": reconst_loss_fn}
        # add additional regularization losses
        if cfg.reconst.l1_reg and mode == 'normal':
            rec_loss_dict["L1_reg_rec_loss"] = loss_utils.L1Loss(module, weighting=cfg.reconst.l1_weighting)
            if cfg.scheduler.l1_reg_scheduler is not None:
                self.schedulers.add("l1_reg_rec_weighting_scheduler", Lossparm_scheduler.scheduler_class(cfg.scheduler.l1_reg_scheduler,
                                                                                    rec_loss_dict["L1_reg_rec_loss"],
                                                                                    "weighting",
                                                                                    cfg.reconst.l1_weighting, niter))
        if cfg.reconst.soft_to_hard_reg and mode == 'normal':
            rec_loss_dict["Soft_to_Hard_rec_loss"] = loss_utils.SofttoHardLoss(module,
                                                                weighting=cfg.reconst.soft_to_hard_weighting,
                                                                device=cfg.device)
            if cfg.scheduler.soft_to_hard_scheduler is not None:
                self.schedulers.add("StH_rec_beta_scheduler", Lossparm_scheduler.scheduler_class(cfg.scheduler.soft_to_hard_scheduler,
                                                                                        rec_loss_dict["Soft_to_Hard_rec_loss"],
                                                                                        "beta",
                                                                                        cfg.reconst.soft_to_hard_init_beta,
                                                                                        niter,
                                                                                        last_val = cfg.reconst.soft_to_hard_last_beta))
            if cfg.scheduler.weighting_soft_to_hard_scheduler is not None:
                self.schedulers.add("StH_rec_weighting_scheduler", Lossparm_scheduler.scheduler_class(cfg.scheduler.weighting_soft_to_hard_scheduler,
                                                                                        rec_loss_dict["Soft_to_Hard_rec_loss"],
                                                                                        "weighting",
                                                                                        cfg.reconst.soft_to_hard_init_weighting,
                                                                                        niter,
                                                                                        last_val = cfg.reconst.soft_to_hard_last_weighting))

            if cfg.reconst.kd_reg:
                rec_loss_dict["KD_rec_loss"] = loss_utils.KDLoss(self.teacher_net,
                                                        weighting=cfg.reconst.kd_weighting)
            self.rec_loss = loss_utils.Multiple_Loss(rec_loss_dict)


    def setup_dataloader(self):
        self.dataloader = datasets.setup_dataloader(self.cfg.dataset, ddp=self.cfg.ddp, val_ratio=self.cfg.dataset.val_ratio)

    def setup_ddp(self):
        logger.info(f"Let's use {torch.cuda.device_count()}GPUs per node!")
        # Convert BatchNorm to SyncBatchNorm.
        self.net = convert_sync_batchnorm(self.net)
        self.net = DDP(self.net, device_ids=[self.local_rank])

    def set_bit_selection_target_module_dict(self, module, target_classes, path_so_far=()):
        """
        Set the target module dict for bit selection.
        """
        cfg = self.cfg
        for (name, module) in module.named_children():
            current_path = f"{path_so_far}.{name}" if path_so_far else name
            has_target = any(isinstance(m, target_classes) for _, m in module.named_modules())
            if not has_target:
                continue
            if isinstance(module, target_classes):
                self.target_blocks_in_bit_selection[current_path] = module
            else:
                self.set_bit_selection_target_module_dict(module, target_classes, path_so_far=current_path)


    def make_total_resource_constraint(self):
        cfg = self.cfg
        self.resource_constraint = 0
        model_cfg = cfg.model
        model_name = model_cfg.name
        layer_config = getattr(model_cfg, model_name.replace('.', '_'))
        first_layer = layer_config.first_layer
        last_layer = layer_config.last_layer
        def normalize_layer_name(name: str) -> str:
            return name.removeprefix("module.")
        def layer_spec_to_str(layer):
            """
            ('patch_embed','proj') -> 'patch_embed.proj'
            'patch_embed.proj'     -> 'patch_embed.proj'
            """
            if layer is None:
                return None
            if isinstance(layer, (tuple, list)):
                return ".".join(layer)
            if isinstance(layer, str):
                return layer
            raise TypeError(f"Unsupported layer spec type: {type(layer)}")
        first_layer = layer_spec_to_str(first_layer)
        last_layer = layer_spec_to_str(last_layer)
        logger.info(f"First layer: {first_layer}, Last layer: {last_layer}")
        if cfg.bitselection.custom_resource is None:
            if cfg.bitselection.resource_constraint is None:
                if cfg.bitselection.resource_method == 'BOPs':
                    element = 'macs'
                    factor = cfg.bitselection.resource_bit**2
                    factor_first = cfg.bitselection.first_layer_resource_bit**2
                    factor_last = cfg.bitselection.last_layer_resource_bit**2
                elif cfg.bitselection.resource_method == 'memory':
                    element = 'params'
                    factor = cfg.bitselection.resource_bit
                    factor_first = cfg.bitselection.first_layer_resource_bit
                    factor_last = cfg.bitselection.last_layer_resource_bit
                else:
                    raise ValueError(f"Unknown resource method: {cfg.bitselection.resource_method}")
                for module_name in self.target_blocks_in_bit_selection:
                    if module_name in self.layers_info_dict:
                        norm_name = normalize_layer_name(module_name)
                        logger.info(f"Calculating resource for module {module_name} with norm_name {norm_name}")
                        if norm_name == first_layer:
                            self.resource_constraint += self.layers_info_dict[module_name][element] * factor_first
                        elif norm_name == last_layer:
                            self.resource_constraint += self.layers_info_dict[module_name][element] * factor_last
                        else:
                            self.resource_constraint += self.layers_info_dict[module_name][element] * factor
                    else:
                        prefix = module_name + "."
                        for layer_name, module in self.target_blocks_in_bit_selection[module_name].named_modules():
                            if isinstance(module, (Q.QConv2d, Q.QLinear)):
                                name = prefix + layer_name
                                norm_name = normalize_layer_name(name)
                                logger.info(f"Calculating resource for module {name} with norm_name {norm_name}")
                                logger.info(f'first_layer: {first_layer}, last_layer: {last_layer}')
                                if norm_name == first_layer:
                                    self.resource_constraint += self.layers_info_dict[name][element] * factor_first
                                elif norm_name == last_layer:
                                    self.resource_constraint += self.layers_info_dict[name][element] * factor_last
                                else:
                                    self.resource_constraint += self.layers_info_dict[name][element] * factor
            else:
                self.resource_constraint = cfg.bitselection.resource_constraint
        else:
            if cfg.bitselection.resource_method == 'BOPs':
                    element = 'macs'
                    factor = 2
            elif cfg.bitselection.resource_method == 'memory':
                    element = 'params'
                    factor = 1
            else:
                    raise ValueError(f"Unknown resource method: {cfg.bitselection.resource_method}")
            for i, module_name in enumerate(self.target_blocks_in_bit_selection):
                if module_name in self.layers_info_dict:
                    self.resource_constraint += self.layers_info_dict[module_name][element] * (cfg.bitselection.custom_resource[i] ** factor)
                    logger.info(f"Module {module_name} resource: {self.layers_info_dict[module_name][element]} with bits {cfg.bitselection.custom_resource[i]}")
                else:
                    prefix = module_name + "."
                    for layer_name, module in self.target_blocks_in_bit_selection[module_name].named_modules():
                        if isinstance(module, (Q.QConv2d, Q.QLinear)):
                            name = prefix + layer_name
                            self.resource_constraint += self.layers_info_dict[name][element] * (cfg.bitselection.custom_resource[i] ** factor)
                            logger.info(f"Module {name} resource: {self.layers_info_dict[name][element]} with bits {cfg.bitselection.custom_resource[i]}")

    def make_remnant_resource_constraint(self):
        cfg = self.cfg
        resource_constraint = self.resource_constraint
        for name, module in self.net.named_modules():
            if isinstance(module, (Q.QConv2d, Q.QLinear)):
                is_in_any_block = any(
                    bit_opt.matches_block(name, bn, bmod)
                    for bn, bmod in self.target_blocks_in_bit_selection.items()
                )
                if not is_in_any_block:
                    logger.info(f"Module {name} not in target_blocks_in_bit_selection {self.target_blocks_in_bit_selection} ")
                    if cfg.bitselection.resource_method == 'BOPs':
                        resource_constraint -= self.layers_info_dict[name]['macs'] * (module.w_num_bits * module.x_num_bits)
                    elif cfg.bitselection.resource_method == 'memory':
                        resource_constraint -= self.layers_info_dict[name]['params'] * module.w_num_bits
        return resource_constraint

    def build_target_blocks_in_bit_selection(self):
        self.target_blocks_in_bit_selection = OrderedDict()
        target_class_bs = tuple(ptq_utils.resolve_class(name, model_name=self.cfg.model.name) for name in self.cfg.bitselection.target_class_bit_selection)
        self.set_bit_selection_target_module_dict(self.net, target_class_bs)
        if self.cfg.bitselection.x_fix_first_last_layer and self.cfg.bitselection.w_fix_first_last_layer:
            [self.target_blocks_in_bit_selection.popitem(last=False), self.target_blocks_in_bit_selection.popitem(last=True)] if len(self.target_blocks_in_bit_selection) > 2 else None
        logger.info(f"Current target_blocks_in_bit_selection: {list(self.target_blocks_in_bit_selection.keys())}")


    def initialize(self, make_scale_bias=False):
        logger.info(f'==> Preparing  {self.cfg.dataset.name}..')
        self.setup_model()
        self.setup_teacher_model()
        self.setup_criterion()
        if self.cfg.resume is not None:
            self.load_resume_weight(self.cfg.resume)
        if self.cfg.ddp:
            self.setup_ddp()
        if self.cfg.bit_selection and not make_scale_bias:
            self.build_target_blocks_in_bit_selection()
            self.layers_info_dict = bit_opt.get_alllayers_resource(self.net, self.dataloader['train'])
            self.make_total_resource_constraint()
            logger.info(f"Target blocks for bit selection: {self.target_blocks_in_bit_selection}")
            logger.info(f"total resource constraint: {self.resource_constraint}")
        if not self.cfg.reconstruction:
            evaluation_mode = 'test' if self.dataloader['val'] is None else 'val'
            self.evaluate_both_modes('train_noaug', "after initialization")
            self.evaluate_both_modes(evaluation_mode, "after initialization")

    def annotate_quantizer_module_paths(self, net):
        quantizer_attrs = ("x_quantizer", "w_quantizer")
        for name, module in net.named_modules():
            for quantizer_attr in quantizer_attrs:
                if not hasattr(module, quantizer_attr):
                    continue
                quantizer = getattr(module, quantizer_attr)
                if quantizer is None:
                    continue
                quantizer.module_path = name
                quantizer.quantizer_attr = quantizer_attr

    def annotate_initializer_candidate_selection(self, net):
        target_classes = (Q.QLinear, Q.QConv2d)
        for _, module in net.named_modules():
            if isinstance(module, target_classes):
                module.x_initializer_candidate_selection = self.cfg.quant.x_initializer_candidate_selection
                module.w_initializer_candidate_selection = self.cfg.quant.w_initializer_candidate_selection

    def load_resume_weight(self, checkpoint_file):
        if  os.path.isfile(checkpoint_file):
            logger.info(f'load checkpoint from {checkpoint_file}')
            self.start_epoch, self.net, self.optimizer, self.scheduler = train_utils.load_ckp(checkpoint_file,
                                                                                              self.net,
                                                                                              self.optimizers,
                                                                                              self.schedulers)
        else:
            warnings.warn("No checkpoint file is provided !!!")

    def _get_quantizer(self, name: str):
        if name is None:
            return None
        return self.quantizer_registry.get(name)

    def _get_initializer(self, name: str):
        if name is None:
            return None
        return self.initializer_registry.get(name)

    def _make_replacement_dict(self):
        quant_cfg = self.cfg.quant
        if self.cfg.bit_selection:
            if self.cfg.bitselection.var_x:
                x_num_bits = self.cfg.bitselection.init_bit
            else:
                x_num_bits = quant_cfg.x_num_bits
            if self.cfg.bitselection.var_w:
                w_num_bits = self.cfg.bitselection.init_bit
            else:
                w_num_bits = quant_cfg.w_num_bits
        else:
            w_num_bits = quant_cfg.w_num_bits
            x_num_bits = quant_cfg.x_num_bits
        replacement_dict = {nn.Conv2d : partial(Q.QConv2d,
                                                w_num_bits=w_num_bits,
                                                x_num_bits=x_num_bits,
                                                w_grad_scale_mode=quant_cfg.w_grad_scale_mode,
                                                x_grad_scale_mode=quant_cfg.x_grad_scale_mode,
                                                weight_norm=quant_cfg.weight_norm,
                                                w_quantizer=self._get_quantizer(quant_cfg.w_quantizer),
                                                x_quantizer=self._get_quantizer(quant_cfg.x_quantizer),
                                                w_initializer=self._get_initializer(quant_cfg.w_initializer),
                                                x_initializer=self._get_initializer(quant_cfg.x_initializer),
                                                x_initializer_act=quant_cfg.x_initializer_act,
                                                w_initializer_search_mode=quant_cfg.w_initializer_search_mode,
                                                x_initializer_search_mode=quant_cfg.x_initializer_search_mode,
                                                w_bias = quant_cfg.w_bias,
                                                x_bias = quant_cfg.x_bias,
                                                w_qmode=quant_cfg.w_qmode,
                                                x_qmode=quant_cfg.x_qmode,
                                                act_quant_place=quant_cfg.act_quant_place,
                                                reparm_trick=None),
                            nn.Linear: partial(Q.QLinear,
                                               w_num_bits=w_num_bits,
                                               x_num_bits=x_num_bits,
                                               w_grad_scale_mode=quant_cfg.w_grad_scale_mode,
                                               x_grad_scale_mode=quant_cfg.x_grad_scale_mode,
                                               weight_norm=quant_cfg.weight_norm,
                                               w_quantizer=self._get_quantizer(quant_cfg.w_quantizer),
                                               x_quantizer=self._get_quantizer(quant_cfg.x_quantizer),
                                               w_initializer=self._get_initializer(quant_cfg.w_initializer),
                                               x_initializer=self._get_initializer(quant_cfg.x_initializer),
                                                x_initializer_act=quant_cfg.x_initializer_act,
                                                w_initializer_search_mode=quant_cfg.w_initializer_search_mode,
                                                x_initializer_search_mode=quant_cfg.x_initializer_search_mode,
                                                w_bias = quant_cfg.w_bias,
                                                x_bias = quant_cfg.x_bias,
                                                w_qmode=quant_cfg.w_qmode,
                                                x_qmode=quant_cfg.x_qmode,
                                                act_quant_place=quant_cfg.act_quant_place,
                                                reparm_trick=quant_cfg.reparametrization),
                            }
        return replacement_dict

    def _make_exception_dict(self):
        quant_cfg = self.cfg.quant
        model_cfg = self.cfg.model
        model_name = model_cfg.name
        if self.cfg.bit_selection:
            if self.cfg.bitselection.var_x:
                x_first_bits = self.cfg.bitselection.init_bit
                x_last_bits = self.cfg.bitselection.init_bit
            else:
                x_first_bits = quant_cfg.first_x_bits
                x_last_bits = quant_cfg.last_x_bits
            if self.cfg.bitselection.var_w:
                w_first_bits = self.cfg.bitselection.init_bit
                w_last_bits =  self.cfg.bitselection.init_bit
            else:
                w_first_bits = quant_cfg.first_w_bits
                w_last_bits = quant_cfg.last_w_bits

        else:
            x_first_bits = quant_cfg.first_x_bits
            x_last_bits = quant_cfg.last_x_bits
            w_first_bits = quant_cfg.first_w_bits
            w_last_bits = quant_cfg.last_w_bits
        if quant_cfg.act_quant_place == 'back':
            first_layer=False
        elif quant_cfg.act_quant_place == 'front':
            first_layer=True
        layer_config = getattr(model_cfg, model_name.replace('.', '_'))
        exception_dict = {}
        if layer_config.first_layer is not None:
            exception_dict[layer_config.first_layer] = partial(getattr(Q, layer_config.first_module),
                                                               w_num_bits=w_first_bits,
                                                               x_num_bits=x_first_bits,
                                                               w_quantizer=self._get_quantizer(quant_cfg.w_first_last_quantizer),
                                                               x_quantizer=self._get_quantizer(quant_cfg.x_first_last_quantizer),
                                                               w_initializer=self._get_initializer(quant_cfg.w_first_last_initializer),
                                                               x_initializer=self._get_initializer(quant_cfg.x_first_last_initializer),
                                                               x_initializer_act=quant_cfg.x_initializer_act,
                                                               w_initializer_search_mode=quant_cfg.w_initializer_search_mode,
                                                               x_initializer_search_mode=quant_cfg.x_initializer_search_mode,
                                                               w_grad_scale_mode=quant_cfg.w_first_last_grad_scale_mode,
                                                               x_grad_scale_mode=quant_cfg.x_first_last_grad_scale_mode,
                                                               w_bias=quant_cfg.w_first_bias,
                                                               x_bias=quant_cfg.x_first_bias,
                                                               w_qmode=quant_cfg.w_first_last_qmode,
                                                               x_qmode=quant_cfg.x_first_last_qmode,
                                                               act_quant_place=quant_cfg.act_quant_place,
                                                               first_layer=first_layer)
        if layer_config.second_layer is not None:
            exception_dict[layer_config.second_layer] = partial(getattr(Q, layer_config.second_module),
                                                              w_num_bits=w_first_bits,
                                                              x_num_bits=x_first_bits,
                                                              w_quantizer=self._get_quantizer(quant_cfg.w_first_last_quantizer),
                                                              x_quantizer=self._get_quantizer(quant_cfg.x_first_last_quantizer),
                                                              w_initializer=self._get_initializer(quant_cfg.w_first_last_initializer),
                                                              x_initializer=self._get_initializer(quant_cfg.x_first_last_initializer),
                                                              x_initializer_act=quant_cfg.x_initializer_act,
                                                              w_initializer_search_mode=quant_cfg.w_initializer_search_mode,
                                                              x_initializer_search_mode=quant_cfg.x_initializer_search_mode,
                                                              w_grad_scale_mode=quant_cfg.w_first_last_grad_scale_mode,
                                                              x_grad_scale_mode=quant_cfg.x_first_last_grad_scale_mode,
                                                              w_qmode=quant_cfg.w_first_last_qmode,
                                                              x_qmode=quant_cfg.x_first_last_qmode,
                                                              act_quant_place=quant_cfg.act_quant_place,
                                                              first_layer=False)
        if layer_config.third_layer is not None:
            exception_dict[layer_config.third_layer] = partial(getattr(Q, layer_config.third_module),
                                                              w_num_bits=w_first_bits,
                                                              x_num_bits=x_first_bits,
                                                              w_quantizer=self._get_quantizer(quant_cfg.w_first_last_quantizer),
                                                              x_quantizer=self._get_quantizer(quant_cfg.x_first_last_quantizer),
                                                              w_initializer=self._get_initializer(quant_cfg.w_first_last_initializer),
                                                              x_initializer=self._get_initializer(quant_cfg.x_first_last_initializer),
                                                              x_initializer_act=quant_cfg.x_initializer_act,
                                                              w_initializer_search_mode=quant_cfg.w_initializer_search_mode,
                                                              x_initializer_search_mode=quant_cfg.x_initializer_search_mode,
                                                              w_grad_scale_mode=quant_cfg.w_first_last_grad_scale_mode,
                                                              x_grad_scale_mode=quant_cfg.x_first_last_grad_scale_mode,
                                                              w_qmode=quant_cfg.w_first_last_qmode,
                                                              x_qmode=quant_cfg.x_first_last_qmode,
                                                              act_quant_place=quant_cfg.act_quant_place,
                                                              first_layer=False)
        if layer_config.last_layer is not None:
            exception_dict[layer_config.last_layer] = partial(getattr(Q, layer_config.last_module),
                                                              w_num_bits=w_last_bits,
                                                              x_num_bits=x_last_bits,
                                                              w_quantizer=self._get_quantizer(quant_cfg.w_first_last_quantizer),
                                                              x_quantizer=self._get_quantizer(quant_cfg.x_first_last_quantizer),
                                                              w_initializer=self._get_initializer(quant_cfg.w_first_last_initializer),
                                                              x_initializer=self._get_initializer(quant_cfg.x_first_last_initializer),
                                                              x_initializer_act=quant_cfg.x_initializer_act,
                                                              w_initializer_search_mode=quant_cfg.w_initializer_search_mode,
                                                              x_initializer_search_mode=quant_cfg.x_initializer_search_mode,
                                                              w_grad_scale_mode=quant_cfg.w_first_last_grad_scale_mode,
                                                              x_grad_scale_mode=quant_cfg.x_first_last_grad_scale_mode,
                                                              w_bias=quant_cfg.w_last_bias,
                                                              x_bias=quant_cfg.x_last_bias,
                                                              w_qmode=quant_cfg.w_first_last_qmode,
                                                              x_qmode=quant_cfg.x_first_last_qmode,
                                                              act_quant_place=quant_cfg.act_quant_place,
                                                              first_layer=False)

        if model_cfg.specific_layer is not None:
            if self.cfg.bit_selection:
                if self.cfg.bitselection.var_x:
                    specific_x_num_bits = self.cfg.bitselection.init_bit
                else:
                    specific_x_num_bits = quant_cfg.specific_x_num_bits
                if self.cfg.bitselection.var_w:
                    specific_w_num_bits = self.cfg.bitselection.init_bit
                else:
                    specific_w_num_bits = quant_cfg.specific_w_num_bits
            else:
                specific_w_num_bits = quant_cfg.specific_w_num_bits
                specific_x_num_bits = quant_cfg.specific_x_num_bits
            for layer in model_cfg.specific_layer:
                exception_dict[layer] = partial(getattr(Q, model_cfg.specific_module),
                                                                w_num_bits=specific_w_num_bits,
                                                                x_num_bits=specific_x_num_bits,
                                                                w_quantizer=self._get_quantizer(quant_cfg.specific_w_quantizer),
                                                                x_quantizer=self._get_quantizer(quant_cfg.specific_x_quantizer),
                                                                w_initializer=self._get_initializer(quant_cfg.specific_w_initializer),
                                                                x_initializer=self._get_initializer(quant_cfg.specific_x_initializer),
                                                                x_initializer_act=quant_cfg.x_initializer_act,
                                                                w_initializer_search_mode=quant_cfg.w_initializer_search_mode,
                                                                x_initializer_search_mode=quant_cfg.x_initializer_search_mode,
                                                                w_grad_scale_mode=quant_cfg.specific_w_grad_scale_mode,
                                                                x_grad_scale_mode=quant_cfg.specific_x_grad_scale_mode,
                                                                w_bias=quant_cfg.specific_w_bias,
                                                                x_bias=quant_cfg.specific_x_bias,
                                                                w_qmode=quant_cfg.specific_w_qmode,
                                                                x_qmode=quant_cfg.specific_x_qmode,
                                                                act_quant_place=quant_cfg.act_quant_place,
                                                                first_layer=False)
        if model_cfg.specific_layer_second is not None:
            if self.cfg.bit_selection:
                specific_second_bits = self.cfg.bitselection.init_bit
            else:
                specific_second_bits = quant_cfg.specific_second_bits

            for layer in model_cfg.specific_layer_second:
                exception_dict[layer] = partial(getattr(Q, model_cfg.specific_module_second),
                                                                w_num_bits=specific_second_bits,
                                                                x_num_bits=specific_second_bits,
                                                                w_quantizer=self._get_quantizer(quant_cfg.specific_second_w_quantizer),
                                                                x_quantizer=self._get_quantizer(quant_cfg.specific_second_x_quantizer),
                                                                w_initializer=self._get_initializer(quant_cfg.specific_second_w_initializer),
                                                                x_initializer=self._get_initializer(quant_cfg.specific_second_x_initializer),
                                                                x_initializer_act=quant_cfg.x_initializer_act,
                                                                w_initializer_search_mode=quant_cfg.w_initializer_search_mode,
                                                                x_initializer_search_mode=quant_cfg.x_initializer_search_mode,
                                                                w_grad_scale_mode=quant_cfg.specific_second_w_grad_scale_mode,
                                                                x_grad_scale_mode=quant_cfg.specific_second_x_grad_scale_mode,
                                                                w_bias=quant_cfg.specific_second_w_bias,
                                                                x_bias=quant_cfg.specific_second_x_bias,
                                                                w_qmode=quant_cfg.specific_second_w_qmode,
                                                                x_qmode=quant_cfg.specific_second_x_qmode,
                                                                act_quant_place=quant_cfg.act_quant_place,
                                                                first_layer=False)

        return exception_dict

    def setup_model(self):
        dataset_cfg = self.cfg.dataset
        model_cfg = self.cfg.model
        device = self.cfg.device

        net = create_model(model_cfg.name, dataset_cfg.name, model_cfg.pre_trained)

        if model_cfg.init_from is not None:
            if os.path.isfile(model_cfg.init_from):
                logger.info(f'==> Initializing from checkpoint: {model_cfg.init_from}')
                net = module_utils.load_from_FP32_model(model_cfg.init_from, model_cfg.init_format,net)
            else:
                raise FileNotFoundError(f"Checkpoint file {model_cfg.init_from} not found.")

        if model_cfg.bn_foldings:
            logger.info("==> Folding Batch normalization ..")
            ptq_utils.search_fold_and_remove_bn(net)

        logger.info(net)

        logger.info("==> Replacing model parameters ..")
        replacement_dict = self._make_replacement_dict()
        exception_dict = self._make_exception_dict()

        net = module_utils.replace_module(net, replacement_dict=replacement_dict, exception_dict=exception_dict)
        self.annotate_quantizer_module_paths(net)
        self.annotate_initializer_candidate_selection(net)
        net = net.to(device)
        if self.cfg.quant.set_bit_list_x is not None and self.cfg.bit_selection is False:
            combination_list = self.cfg.quant.set_bit_list_x
            module_utils.change_bitsets_from_bit_list(net, combination_list, 'activation')
        if self.cfg.quant.set_bit_list_w is not None and self.cfg.bit_selection is False:
            combination_list = self.cfg.quant.set_bit_list_w
            module_utils.change_bitsets_from_bit_list(net, combination_list, 'weight')

        if self.cfg.bitselection.dataset_augmentation:
            train_mode = 'train'
        else:
            train_mode = 'train_noaug'
        dataset_bit_selection = self.dataloader[train_mode]
        module_utils.stepsize_init(
            net,
            dataset_bit_selection,
            device,
            max_epochs=1,
            num_batches=model_cfg.init_num,
            initialization=model_cfg.stepsize_initialization,
            teacher_net=getattr(self, "teacher_net", None),
        )

        self.net = net.to(device)
        logger.info(self.net)
        logger.info(f"Number of learnable parameters: {sum(p.numel() for p in self.net.parameters() if p.requires_grad) / 1e6}M")


    def setup_teacher_model(self):
        dataset_cfg = self.cfg.dataset
        model_cfg = self.cfg.model
        device = self.cfg.device

        teacher_net = create_model(model_cfg.name, dataset_cfg.name, model_cfg.pre_trained)
        teacher_net = teacher_net.to(device)

        if model_cfg.init_from is not None and os.path.isfile(model_cfg.init_from):
            logger.info(f'==> Initializing from checkpoint: {model_cfg.init_from}')
            teacher_net = module_utils.load_from_FP32_model(model_cfg.init_from, model_cfg.init_format,teacher_net)

        logger.info("==> Prepare teacher model ..")

        if model_cfg.bn_foldings:
            logger.info("==> Folding Batch normalization of teacher model ..")
            ptq_utils.search_fold_and_remove_bn(teacher_net)

        teacher_net = teacher_net.to(device)
        if self.cfg.ddp:
            teacher_net = DDP(teacher_net, device_ids=[self.local_rank])

        for p in teacher_net.parameters():
            p.requires_grad = False
        teacher_net.eval()
        self.teacher_net = teacher_net

    def run_evaluation(self,
                      net,
                      dataloader,
                      criterion,
                      mode,
                      invisible_pgb=False,
                      device='cuda',
                      ddp=False,
                      track_loss=False):
        meter = train_utils.AvgMeter()
        if mode == 'train':
            net.train()
        else:
            net.eval()
        torch.set_grad_enabled(False)
        total_num_correct = 0
        total_num_correct5 = 0
        total_num_sample = 0

        # setup progress bar
        with tqdm(total=len(dataloader[mode]), disable=invisible_pgb) as pbar:
            pbar.set_description(f"Evaluation on {mode} set")
            # loop for each epoch
            for i, (inputs, labels) in enumerate(dataloader[mode]):
                inputs, labels = inputs.to(device), labels.to(device)

                outputs = net(inputs)
                loss, loss_dict = criterion(outputs, labels, inputs)
                if labels.ndim == 2: # when using mixup and cutmix
                    labels = labels.argmax(1)

                if ddp:
                    world_size = int(os.environ['WORLD_SIZE'])
                    outputs = ddp_utils.all_gather(outputs)
                    labels = ddp_utils.all_gather(labels)
                    loss = ddp_utils.parallel_reduce(loss)/world_size
                    loss_dict = ddp_utils.parallel_reduce_for_dict(loss_dict)
                    loss_dict = {k: loss_dict.get(k, 0) / world_size for k in set(loss_dict) }

                top1_corr, top5_corr = train_utils.correct(outputs, labels, (1, 5))
                total_num_correct += top1_corr
                total_num_correct5 += top5_corr
                total_num_sample += labels.shape[0]
                loss_dict['total_loss'] = loss.item()
                meter.add(loss_dict, num_batch=outputs.shape[0])

                # update progress bar
                pbar.update(1)
        top1_acc = total_num_correct/total_num_sample*100
        top5_acc = total_num_correct5/total_num_sample*100
        meter.add(dict(top1_acc=top1_acc, top5_acc=top5_acc), num_batch=1)

        return meter

    @torch.inference_mode()
    def run_test_fp32(self):
        cfg = self.cfg
        logger.info(f'==> Preparing testing for {cfg.dataset.name}..')
        dataloader = datasets.setup_dataloader(cfg.dataset, ddp=cfg.ddp)
        net = create_model(cfg.model.name, cfg.dataset.name, cfg.model.pre_trained)

        net = net.to(cfg.device)
        logger.info(net)

        if cfg.model.init_from is not None and os.path.isfile(cfg.model.init_from):
            logger.info(f'==> Initializing from checkpoint: {cfg.model.init_from}')
            net = module_utils.load_from_FP32_model(cfg.model.init_from, cfg.model.init_format, net)

        if cfg.model.bn_foldings:
            logger.info("==> Folding Batch normalization ..")
            ptq_utils.search_fold_and_remove_bn(net)

        logger.info(net)

        task_loss_fn = nn.CrossEntropyLoss()
        criterion_val = loss_utils.Multiple_Loss({"task_loss": task_loss_fn})

        avg_meter = self.run_evaluation(net, dataloader, criterion_val, "test", not cfg.verbose, cfg.device, cfg.ddp)
        avg_state_txt = avg_meter.avg_state_txt('[FP32 model] val: ', reset_state=False)
        logger.info(avg_state_txt)
        state_dict = avg_meter.avg_state()
        with open(os.path.join(cfg.path.save_path, f'inference.json'), 'w') as f:
            json.dump(state_dict, f)

    @torch.inference_mode()
    def run_reestimate_BN(self, init_eval=False):
        logger.info('reestimate bn stats')
        cfg = self.cfg
        evaluation_mode = 'test' if self.dataloader['val'] is None else 'val'
        if init_eval:
            avg_meter = self.run_evaluation(self.net,
                                            self.dataloader,
                                            self.criterion,
                                            evaluation_mode,
                                            not (cfg.verbose and self.global_rank == 0),
                                            cfg.device,
                                            cfg.ddp)
            torch.cuda.synchronize()
            state_txt = avg_meter.avg_state_txt(f"{evaluation_mode} loaded model after QAT: ")
            logger.info(state_txt)
        train_utils.set_bn_reestimate_mode(self.net)
        if cfg.optim.precise_bn_update:
            self.net.train()
            train_utils.update_bn_stats(self.net, self.dataloader['train'], len(self.dataloader['train']))
        else:
            train_utils.reset_BN_statistics(self.net)
            avg_meter = self.run_evaluation(self.net,
                                            self.dataloader,
                                            self.criterion,
                                            'train',
                                            not (cfg.verbose and self.global_rank == 0),
                                            cfg.device,
                                            cfg.ddp)

        if self.global_rank == 0:
            self.save_checkpoint(os.path.join(cfg.path.save_path, f'ckpt_BN_reestimate.pth'), cfg.optim.nepochs)

        avg_meter = self.run_evaluation(self.net,
                                        self.dataloader,
                                        self.criterion,
                                        evaluation_mode,
                                        not (cfg.verbose and self.global_rank == 0),
                                        cfg.device,
                                        cfg.ddp)

        state_txt = avg_meter.avg_state_txt(f"{evaluation_mode} after BN reestimation: ")
        logger.info(state_txt)

        # Run data for estimation
        if evaluation_mode != 'test':
            avg_meter = self.run_evaluation(self.net,
                                            self.dataloader,
                                            self.criterion,
                                            'test',
                                            not (cfg.verbose and self.global_rank ==0),
                                            cfg.device,
                                            cfg.ddp)
            torch.cuda.synchronize()
            state_txt = avg_meter.avg_state_txt(f"test after BN reestimation: ")
            logger.info(state_txt)

    def save_checkpoint(self, fname, epoch):
        train_utils.save_ckp(self.net, self.schedulers, self.optimizers, epoch, self.cfg.ddp, filename=fname)

    def evaluate_both_modes(self, evaluation_mode, stage_label, track_loss=False, mode=['soft', 'hard']):
        cfg = self.cfg
        for soft_mode, mode_name in zip([True, False], ['soft', 'hard']):
            if cfg.bitselection.recloss_opt == False and mode_name == 'soft':
                continue
            self.switching_soft_mode(soft_mode)
            avg_meter = self.run_evaluation(self.net, self.dataloader, self.criterion,
                                            evaluation_mode,
                                            not (cfg.verbose and self.global_rank == 0),
                                            cfg.device, cfg.ddp, track_loss=track_loss)
            torch.cuda.synchronize()
            state_txt = avg_meter.avg_state_txt(f"{evaluation_mode} {stage_label} @ {mode_name} mode: ")
            logger.info(state_txt)
            if track_loss:
                self.track_loss =  avg_meter.state_dict["total_loss"]
                self.track_acc = avg_meter.state_dict["top1_acc"]
                logger.info(f'info track loss{self.track_loss}')

    def create_problem_for_block(self, module_name, module, bit_candidates, original_num_bits, original_total_loss, loss_name, data, last_act, v_dict, epoch, layers_info_dict, scale_bias_dict, epsilon, recloss_opt):
        resources = []
        values = []
        parameters = []
        cfg = self.cfg
        device = cfg.device
        if recloss_opt:
            niter = cfg.bitselection.niter_in_recloss_opt if epoch != 0 else cfg.bitselection.niter_in_recloss_opt_first_epoch
        subsequent_update=cfg.bitselection.subsequent_update
        subsequent_update_for_rec = cfg.bitselection.subsequent_update_for_rec
        for bit in bit_candidates:
            if bit == original_num_bits:
                delta_q = 0.0
            else:
                with torch.no_grad():
                    bit_opt.set_bits_and_rescale(cfg, module, module_name, bit, scale_bias_dict)
                    logger.info(f"block: {module_name}, bits: {bit}, original_bit: {original_num_bits}, epsilon: {epsilon}")

                    if cfg.bitselection.update_scale:
                        if recloss_opt:
                            self.switching_bitselection_mode(True) ##To initialize the scale for module under no recondstrucion,  all v are initialized in adaround.
                        if not subsequent_update:
                            bit_opt.change_init_state(module, False, device)
                            bit_opt.reset_init_Qparams(module) # Check whether this reset also applies when subsequent_update=True.
                        else:
                            bit_opt.change_init_state_sequence(module, self.net, False, device)
                            bit_opt.reset_init_Qparams_sequence(module, self.net)
                        module_utils.stepsize_init(self.net, data, device, max_epochs=1, num_batches=cfg.dataset.calib_size, teacher_net=self.teacher_net)
                    if not recloss_opt:
                        delta_q = bit_opt.calculate_delta_q(cfg, self.net, data, self.criterion, original_total_loss)
                        if bit > original_num_bits and delta_q > 0:
                            logger.info(f"Found positive delta_q = {delta_q} for {bit} bits > original {original_num_bits} bits.")
                            logger.info(f"Full Reset init Qparams and Recalculate delta_q subsequent_update={subsequent_update}.")

                    else:
                        if subsequent_update_for_rec:
                            # after setting scales at corresponding bit, we reconstruct subsequent modules but fix the prefix modules.
                            target_classes = tuple(ptq_utils.resolve_class(name, model_name=cfg.model.name) for name in self.cfg.reconst.target_class)
                            bit_opt.set_v_from_v_dict_pre_sub(module_name, self.net, v_dict, scope="prefix", include_start=False, target_classes=target_classes)
                        else:
                            bit_opt.set_v_from_v_dict_exclude_subtree(module_name, self.net, v_dict)
                        self.switching_bitselection_mode(False)
                        delta_q = self.eval_delta_q_in_module_reconstruction_each_bit(
                            module=module,
                            original_total_loss=original_total_loss,
                            loss_name=loss_name,
                            data=data,
                            niter=niter,
                            last_act=last_act,
                            subsequent_update=subsequent_update_for_rec
                        )

            resource = bit_opt.calculate_resource(cfg, module_name, module, layers_info_dict, bit)

            values.append(delta_q)
            resources.append(resource)
            parameters.append(bit)
        torch.set_grad_enabled(False)

        return resources, values, parameters

    def create_problem_from_cached_data(self, cfg, net, cached_data, bit_candidates_list, target_blocks, layers_info_dict,  scale_bias_dict, recloss_opt, epoch):
        problem = []
        v_dict = {}
        device = cfg.device
        labels = None
        original_total_loss = 0.0

        for inputs, _ in cached_data:
            outputs = net(inputs)
            original_loss, _ = self.criterion(outputs, labels, inputs)
            original_total_loss += original_loss
        self.original_total_loss = original_total_loss/len(cached_data)
        logger.info(f"length of cached_data: {len(cached_data)}")

        if recloss_opt:
            bit_opt.set_v_dict_all(v_dict, self.net)

        epsilon = cfg.bitselection.epsilon
        epsilon *= len(target_blocks)  # Scale epsilon by the number of target blocks.
        logger.info(f"Start creating problem ...")
        for i, (block_name, block_module) in enumerate(target_blocks.items()):
            logger.info(f"Creating problem for {block_name} ")
            original_num_bits = bit_opt.get_original_num_bit_in_block(block_module, cfg)
            resources, values, parameters = self.create_problem_for_block(
                                            module_name=block_name,
                                            module=block_module,
                                            bit_candidates=bit_candidates_list[i],
                                            original_num_bits=original_num_bits,
                                            original_total_loss=original_total_loss,
                                            loss_name=cfg.reconst.reconst_loss,
                                            data=cached_data,
                                            last_act=cfg.reconst.LpLoss_last_act,
                                            v_dict=v_dict,
                                            epoch=epoch,
                                            layers_info_dict=layers_info_dict,
                                            scale_bias_dict=scale_bias_dict,
                                            epsilon=epsilon,
                                            recloss_opt=recloss_opt
                                            )

            if cfg.bitselection.subsequent_update:
                bit_opt.set_bits_and_rescale_sequence(cfg, self.net, block_name, original_num_bits, self.scale_bias_dict)
            else:
                bit_opt.set_bits_and_rescale(cfg, block_module, block_name, original_num_bits, self.scale_bias_dict)
            if recloss_opt:
                target_classes = tuple(ptq_utils.resolve_class(name, model_name=cfg.model.name) for name in self.cfg.reconst.target_class)
                if cfg.bitselection.subsequent_update_for_rec:
                    bit_opt.set_v_from_v_dict_pre_sub(block_name, self.net, v_dict, scope="subsequence", include_start=True, target_classes=target_classes)
                else:
                    bit_opt.set_v_from_v_dict(block_name, block_module, v_dict)

            problem.append({
                "name": f"{block_name}",
                "original_num_bits": original_num_bits,
                "param":    parameters,
                "resource": resources,
                "value":    np.array(values)
            })
        v_dict = {}
        return problem

    def run_pre_experiment_for_bit_selection(self):
        self.check_accuracy_degradation()
        self.check_rate_true_ILP()


    def check_accuracy_degradation(self):
        torch.set_grad_enabled(False)
        cfg = self.cfg
        device = cfg.device

        self.scale_bias_dict = {}
        original_total_loss = 0.0
        total_loss_dict = {}
        acc_dict = {}

        for bit in cfg.bitselection.bit_list:
            self.scale_bias_dict[bit] = load_model_state.load_scale_bias(bit, cfg)
            logger.info(f"scale_bias for {bit} bits loaded. keys: {list(self.scale_bias_dict[bit].keys())}")
        bit_opt.replace_scale_bias_dict_in_target_blocks(self.scale_bias_dict, self.target_blocks_in_bit_selection, cfg)
        train_mode = 'train_noaug'
        dataset_bit_selection = self.dataloader[train_mode]
        cached_data_batches = bit_opt.cache_input_batches(dataset_bit_selection, device, keep_gpu=True)
        labels = None
        for inputs, _ in cached_data_batches:
            outputs = self.net(inputs)
            original_loss, _ = self.criterion(outputs, labels, inputs)
            original_total_loss += original_loss
        self.original_total_loss = original_total_loss/len(cached_data_batches)
        self.evaluate_both_modes('test', f"original accuracy before bit degradation: ")

        num_total_blocks = len(self.target_blocks_in_bit_selection)
        for itrial in range(num_total_blocks):
            degradation_blocks = [itrial]
            combination_list = [0]*num_total_blocks
            original_list = [0]*num_total_blocks
            new_bit = 3
            total_loss = 0.0

            for i, (block_name, block_module) in enumerate(self.target_blocks_in_bit_selection.items()):
                original_num_bits = bit_opt.get_original_num_bit_in_block(block_module, cfg)
                original_list[i] = original_num_bits
                if i not in degradation_blocks:
                    combination_list[i] = original_num_bits
                    continue
                logger.info(f"Creating problem for {block_name} ")
                combination_list[i] = new_bit
                deg_name = block_name
                deg_module = block_module
            bit_opt.change_bitsets_in_target_blocks(self.target_blocks_in_bit_selection, combination_list, cfg)
            bit_opt.rescale_stepsize_in_target_blocks(self.target_blocks_in_bit_selection, self.scale_bias_dict, cfg)
            if cfg.bitselection.update_scale:
                bit_opt.change_init_state_sequence(deg_module, self.net, False, device)
                bit_opt.reset_init_Qparams(deg_module) # Check whether this reset also applies when subsequent_update=True.
                module_utils.stepsize_init(self.net, dataset_bit_selection, device, max_epochs=1, num_batches=cfg.dataset.calib_size, teacher_net=self.teacher_net)

            logger.info(f"combination_list: {combination_list}")
            self.evaluate_both_modes('test', f"pre-experiment {itrial}-trial",track_loss=True)

            for inputs, _ in cached_data_batches:
                outputs = self.net(inputs)
                loss, _ = self.criterion(outputs, labels, inputs)
                total_loss += loss
            total_loss = total_loss/len(cached_data_batches)
            total_loss_dict[deg_name] = total_loss.item()
            acc_dict[deg_name] = self.track_acc

            bit_opt.change_bitsets_in_target_blocks(self.target_blocks_in_bit_selection, original_list, cfg)
            bit_opt.rescale_stepsize_in_target_blocks(self.target_blocks_in_bit_selection, self.scale_bias_dict, cfg)

        logger.info(f"original_total_loss: {self.original_total_loss}")
        for block_name, loss in total_loss_dict.items():
            degradation = loss - self.original_total_loss.item()
            logger.info(f"block: {block_name},  memory (MB): {self.layers_info_dict[block_name]['params'] * 4 / (1024**2)}, macs (GMACs): {self.layers_info_dict[block_name]['macs'] / (1000**3)}, total_loss: {loss}, degradation: {degradation}, acc: {acc_dict[block_name]}")

    def check_rate_true_ILP(self):
        torch.set_grad_enabled(False)
        cfg = self.cfg
        device = cfg.device

        self.scale_bias_dict = {}
        original_total_loss = 0.0

        for bit in cfg.bitselection.bit_list:
            self.scale_bias_dict[bit] = load_model_state.load_scale_bias(bit, cfg)
            logger.info(f"scale_bias for {bit} bits loaded. keys: {list(self.scale_bias_dict[bit].keys())}")
        bit_opt.replace_scale_bias_dict_in_target_blocks(self.scale_bias_dict, self.target_blocks_in_bit_selection, cfg)
        train_mode = 'train_noaug'
        dataset_bit_selection = self.dataloader[train_mode]
        cached_data_batches = bit_opt.cache_input_batches(dataset_bit_selection, device, keep_gpu=True)
        labels = None
        for inputs, _ in cached_data_batches:
            outputs = self.net(inputs)
            original_loss, _ = self.criterion(outputs, labels, inputs)
            original_total_loss += original_loss
        self.original_total_loss = original_total_loss/len(cached_data_batches)

        num_total_blocks = len(self.target_blocks_in_bit_selection)
        num_update_blocks = min(cfg.bitselection.num_update_blocks,num_total_blocks)
        rate_list = []
        for itrial in range(50):
            Delta_ILP = 0.0
            update_blocks = torch.randperm(num_total_blocks)[:num_update_blocks]
            combination_list = [0]*num_total_blocks
            original_list = [0]*num_total_blocks

            for i, (block_name, block_module) in enumerate(self.target_blocks_in_bit_selection.items()):
                original_num_bits = bit_opt.get_original_num_bit_in_block(block_module, cfg)
                original_list[i] = original_num_bits
                if i not in update_blocks:
                    combination_list[i] = original_num_bits
                    continue
                logger.info(f"Creating problem for {block_name} ")
                new_bit = original_num_bits
                while new_bit == original_num_bits:
                    new_bit = random.choice(cfg.bitselection.bit_list)
                combination_list[i] = new_bit
                bit_opt.set_bits_and_rescale(cfg, block_module, block_name, new_bit, self.scale_bias_dict)
                Delta_ILP += bit_opt.calculate_delta_q(cfg, self.net, cached_data_batches, self.criterion, original_total_loss)
                bit_opt.set_bits_and_rescale(cfg, block_module, block_name, original_num_bits, self.scale_bias_dict)


            bit_opt.change_bitsets_in_target_blocks(self.target_blocks_in_bit_selection, combination_list, cfg)
            bit_opt.rescale_stepsize_in_target_blocks(self.target_blocks_in_bit_selection, self.scale_bias_dict, cfg)
            Delta_Loss = bit_opt.calculate_delta_q(cfg, self.net, cached_data_batches, self.criterion, original_total_loss)
            logger.info(f"combination_list: {combination_list}")
            rate = abs(((Delta_Loss-Delta_ILP)/(Delta_Loss+1e-8)))
            logger.info(f"{itrial}-trial: Pre-experiment finished. Delta_ILP: {Delta_ILP}, Delta_Loss: {Delta_Loss},rate: {rate}")
            rate_list.append(rate)
            self.evaluate_both_modes('test', f"pre-experiment {itrial}-trial")

            bit_opt.change_bitsets_in_target_blocks(self.target_blocks_in_bit_selection, original_list, cfg)
            bit_opt.rescale_stepsize_in_target_blocks(self.target_blocks_in_bit_selection, self.scale_bias_dict, cfg)
        avg_rate = sum(rate_list)/len(rate_list)
        std_rate = (sum((r - avg_rate) **2 for r in rate_list)/len(rate_list))**0.5
        logger.info(f"Pre-experiment for bit selection finished. avg_rate: {avg_rate}, std_rate: {std_rate}")

    def run_bit_selection(self, bit_selection_target_module_list=None, first_time=False):
        if not self.target_blocks_in_bit_selection:
            logger.info("target_blocks_in_bit_selection is empty. Skipping bit selection.")
            return

        torch.set_grad_enabled(False)
        cfg = self.cfg
        device = cfg.device
        layers_info_dict = self.layers_info_dict

        self.scale_bias_dict = {}
        for bit in cfg.bitselection.bit_list:
            self.scale_bias_dict[bit] = load_model_state.load_scale_bias(bit, cfg)
            logger.info(f"scale_bias for {bit} bits loaded. keys: {list(self.scale_bias_dict[bit].keys())}")
        bit_opt.replace_scale_bias_dict_in_target_blocks(self.scale_bias_dict, self.target_blocks_in_bit_selection, cfg)
        if cfg.bitselection.dataset_augmentation:
            train_mode = 'train'
        else:
            train_mode = 'train_noaug'
        dataset_bit_selection = self.dataloader[train_mode]

        eps = cfg.bitselection.eps

        resource_constraint = self.make_remnant_resource_constraint()
        logger.info(f'resource_constraint={resource_constraint}')

        num_total_blocks = len(self.target_blocks_in_bit_selection)
        original_list = [0]*num_total_blocks

        best_epoch = -1
        eval_during_search = cfg.bitselection.eval_during_search
        timer = train_utils.BitSelectionTimer(cfg.device)
        for epoch in range(cfg.bitselection.max_epochs_for_bit_selection):
            for i, (block_name, block_module) in enumerate(self.target_blocks_in_bit_selection.items()):
                original_num_bits = bit_opt.get_original_num_bit_in_block(block_module, cfg)
                original_list[i] = original_num_bits
            logger.info(f'Start bit selection for epoch {epoch}')
            total_problem = None

            search_method = cfg.bitselection.search_method if epoch != 0 else cfg.bitselection.search_method_first_epoch
            recloss_opt = cfg.bitselection.recloss_opt if epoch != 0 else cfg.bitselection.recloss_opt_first_epoch
            sweep_list = list(cfg.bitselection.sweep_list) if epoch != 0 else list(cfg.bitselection.sweep_list_first_epoch)
            # Try the largest update size first.
            sweep_list.insert(0, len(self.target_blocks_in_bit_selection))
            logger.info(f"epoch={epoch}, search_method={search_method}, recloss_opt={recloss_opt}, sweep_list={sweep_list}")
            ## initialize best settings in sweep list
            best_net = deepcopy(self.net)

            bit_candidates_list = bit_opt.make_bit_candidates_list(
                cfg, self.target_blocks_in_bit_selection, search_method, epoch
            )

            cached_data_batches = bit_opt.cache_input_batches(dataset_bit_selection, device, keep_gpu=True)
            total_problem = self.create_problem_from_cached_data(
                                                cfg,
                                                self.net,
                                                cached_data_batches,
                                                bit_candidates_list,
                                                self.target_blocks_in_bit_selection,
                                                layers_info_dict,
                                                self.scale_bias_dict,
                                                recloss_opt=recloss_opt,
                                                epoch=epoch)

            logger.info(f'problem={total_problem}')
            # best loss is setted after create_problem_from_cached_data to use self.original_total_loss
            best_loss = float('inf') if epoch ==0 else self.original_total_loss
            best_update_size = 0
            best_combination_list = original_list

            for update_size in sweep_list:
                ILP_loss, resource, combination_list = solver.mip_update_blocks(total_problem, resource_constraint, original_list, update_size)

                combination = {}
                for i, block in enumerate(self.target_blocks_in_bit_selection):
                    combination[block] = combination_list[i]

                bit_opt.change_bitsets_in_target_blocks(self.target_blocks_in_bit_selection, combination_list, cfg)
                bit_opt.rescale_stepsize_in_target_blocks(self.target_blocks_in_bit_selection, self.scale_bias_dict, cfg)

                if cfg.bitselection.update_scale:
                    bit_opt.change_init_state_in_target_blocks(self.target_blocks_in_bit_selection, False, device)
                    bit_opt.reset_init_Qparams_in_target_blocks(self.target_blocks_in_bit_selection)
                    module_utils.stepsize_init(self.net, dataset_bit_selection, device, max_epochs=1, num_batches=cfg.model.init_num, teacher_net=self.teacher_net)
                    bit_opt.replace_scale_bias_dict_in_target_blocks(self.scale_bias_dict, self.target_blocks_in_bit_selection, cfg)

                if cfg.bitselection.recloss_opt:
                    logger.info(f'run reconstruction after {epoch}-th bit selection')
                    self.evaluate_both_modes(train_mode, f"before reconstruction after {epoch}-th bit selection")
                    if eval_during_search:
                        evaluation_mode = 'test' if self.dataloader['val'] is None else 'val'
                        with timer.exclude_evaluation():
                            self.evaluate_both_modes(evaluation_mode, f"before reconstruction after {epoch}-th bit selection")

                    found_all, found_stopped = self.recon_model_in_bit_selection(
                    key_module=None,
                    model=self.net,
                    fpmodel=self.teacher_net,
                    loss_name=cfg.reconst.reconst_loss,
                    last_act=cfg.reconst.LpLoss_last_act,
                    niter=cfg.bitselection.niter_in_recloss_opt, mode='normal',
                    Qdrop_prob= cfg.bitselection.Qdrop_prob_in_recloss_opt,
                    data=cached_data_batches,
                    subsequent_update=True
                    )
                    self.evaluate_both_modes(train_mode, f"after reconstruction after {epoch}-th bit selection")

                    self.switching_soft_mode(False)
                    # LSQ updaetes scale in x quantizer, so we need to replace scale_bias_dict again
                    bit_opt.replace_scale_bias_dict_in_target_blocks(self.scale_bias_dict, self.target_blocks_in_bit_selection, cfg)
                    torch.cuda.empty_cache()

                total_val_loss = 0
                for val_inputs, val_labels in cached_data_batches:
                    val_outputs = self.net(val_inputs)
                    val_loss, _ = self.criterion(val_outputs, val_labels, val_inputs)
                    total_val_loss += val_loss
                total_val_loss = total_val_loss / len(cached_data_batches)


                ratio = _loss_change_ratio(ILP_loss, total_val_loss - self.original_total_loss)
                logger.info(f'update_size={update_size}, ILP_loss:{ILP_loss}, new_total_loss(total_val_loss): {total_val_loss},  original_total_loss:{self.original_total_loss},ratio={ratio}, best_loss={best_loss}')
                logger.info(f'combination={combination}, resource={resource}, resource_constraint={resource_constraint}')
                if eval_during_search and not cfg.bitselection.skip_eval_test_each_sweep:
                    with timer.exclude_evaluation():
                        self.evaluate_both_modes("test", "after bit selection", track_loss=False)

                if total_val_loss < best_loss - eps:
                    if best_combination_list != combination_list:
                        logger.info(f'Update best model at epoch {epoch}')
                        logger.info(f'best_combination change \n {best_combination_list} \n -> \n {combination_list}')
                        best_epoch = epoch
                        best_update_size = update_size
                        best_ILP_loss = ILP_loss
                        best_loss = total_val_loss
                        best_combination = combination
                        best_combination_list = combination_list
                        best_resource = resource
                        best_ratio = ratio
                        best_net = deepcopy(self.net)

                if original_list == combination_list and update_size == len(self.target_blocks_in_bit_selection) and len(sweep_list) >1:
                    logger.info(f'No update in bit selection at maximum update size={update_size}, stop bit selection.')
                    break

            self.net = deepcopy(best_net)
            self.build_target_blocks_in_bit_selection()
            del best_net
            gc.collect()

            if epoch == 0 and best_update_size == 0:
                # No candidate replaced the initial model. Report its measured loss and cost.
                best_loss = self.original_total_loss
                best_ILP_loss = 0.0
                best_ratio = None
                best_combination = dict(zip(self.target_blocks_in_bit_selection, original_list))
                best_resource = sum(
                    item["resource"][item["param"].index(best_combination[item["name"]])]
                    for item in total_problem
                )
                if best_resource > resource_constraint:
                    raise RuntimeError("No feasible allocation was accepted in the first iteration.")

            logger.info(f'epoch={epoch}, best_update_size={best_update_size}, best_ILP_loss={best_ILP_loss}, best_loss={best_loss}, original_loss={self.original_total_loss}, best_combination={best_combination}, best_ratio={best_ratio}, best_resource={best_resource}')
            if best_update_size ==0:
                logger.info(f'No update in bit selection at epoch {epoch}, stop bit selection.')
                if train_mode == 'train_noaug':
                    logger.info(f'bit selection already done in train_noaug mode, break.')
                    break

            self.evaluate_both_modes(train_mode, f"after {epoch}-th bit selection", track_loss=True)
            logger.info(f'ILP_loss:{best_ILP_loss}, new_total_loss: {self.track_loss},  original_total_loss:{self.original_total_loss}')
            logger.info(f'ratio of loss increase after bit selection: {_loss_change_ratio(best_ILP_loss, self.track_loss - self.original_total_loss)}')
            if eval_during_search:
                with timer.exclude_evaluation():
                    self.evaluate_both_modes("test", "after bit selection", track_loss=False)

        search_s = timer.log(logger)
        logger.info(f'best_epoch={best_epoch}, best_loss={best_loss}')
        logger.info(f'resource_constraint={resource_constraint}, selected_resource={best_resource}')
        logger.info(f'selected_bitset = {best_combination.values()}, selected_combination={best_combination}')
        logger.info(f'best_combination_list: {best_combination_list}')
        combination_list = best_combination_list

        bit_opt.change_bitsets_in_target_blocks(self.target_blocks_in_bit_selection, combination_list, cfg)
        bit_opt.rescale_stepsize_in_target_blocks(self.target_blocks_in_bit_selection, self.scale_bias_dict, cfg)
        logger.info(f'Reset init_state and init_Qparams in target blocks')
        self.evaluate_both_modes(train_mode, "after bit selection", track_loss=True)
        logger.info(f'ILP_loss:{ILP_loss}, new_total_loss: {self.track_loss},  original_total_loss:{self.original_total_loss}')
        logger.info(f'ratio of loss increase after bit selection: {_loss_change_ratio(ILP_loss, self.track_loss - self.original_total_loss)}')
        self.evaluate_both_modes("test", "after bit selection", track_loss=False)

        bit_opt.change_init_state_in_target_blocks(self.target_blocks_in_bit_selection, False, device)
        bit_opt.reset_init_Qparams_in_target_blocks(self.target_blocks_in_bit_selection)
        module_utils.stepsize_init(self.net, dataset_bit_selection, device, max_epochs=1, num_batches=cfg.model.init_num, teacher_net=self.teacher_net)

        logger.info(f'net after bit selection: {self.net}')
        self.evaluate_both_modes(train_mode, "after scale init")
        self.evaluate_both_modes("test", "after scale init")

        logger.info('implemented bit selection')
        return search_s

    def run_PTQ(self, mode='normal', niter=100, Qdrop_prob=1.0):
        cfg = self.cfg
        if cfg.write_log:
            writer = SummaryWriter(os.path.join(cfg.path.save_path, 'tf_log'))

        logger.info({name: (module.x_num_bits, module.w_num_bits) for name, module in self.net.named_modules() if type(module) in [Q.QConv2d, Q.QLinear]})
        evaluation_mode = 'test' if self.dataloader['val'] is None else 'val'
        self.evaluate_both_modes("train", "before PTQ")
        self.evaluate_both_modes(evaluation_mode, "before PTQ")


        self.switching_soft_mode(True)
        target_classes = tuple(ptq_utils.resolve_class(name, model_name=cfg.model.name) for name in self.cfg.reconst.target_class)
        logger.info(f'target_classes={target_classes}')

        device = torch.device(cfg.device)
        started = train_utils.synchronized_time(device)
        self.recon_model(self.net, self.teacher_net, target_classes, niter, mode=mode, Qdrop_prob=Qdrop_prob)
        logger.info("Final QDrop timing: final_qdrop_s=%.6f", train_utils.synchronized_time(device) - started)

        self.evaluate_both_modes("train", "after PTQ")
        self.evaluate_both_modes(evaluation_mode, "after PTQ")

    def multi_run_PTQ(self, mode):
        cfg = self.cfg
        device = cfg.device
        self.ptq_mode = 'normal'
        for epoch in range(cfg.reconst.nepochs):
            if epoch > 0:
                logger.info(f'Set soft_mode')
                self.switching_soft_mode(True)
                logger.info(f'Set init_state=False')
                self.evaluate_both_modes("train", "after step size init and before run PTQ")

            self.run_PTQ(mode=mode, niter = cfg.reconst.niter, Qdrop_prob=cfg.reconst.Qdrop_prob)
            self.switching_soft_mode(True)

            if epoch % cfg.checkpoint_freq == 0:
                fname = os.path.join(cfg.path.save_path, 'ckpt_{}_{}epoch.pth'.format(mode, epoch))
                self.save_checkpoint(fname, epoch)

        self.save_checkpoint(os.path.join(cfg.path.save_path, f'ckpt.pth'), epoch)
        logger.info('Finished PTQ')

    def recon_model(self, model: nn.Module, fpmodel: nn.Module, target_classes, niter, path_so_far=(),  mode=None, Qdrop_prob=1.0):
            """
            Block reconstruction. For the first and last layers, we can only apply layer reconstruction.
            """
            cfg = self.cfg
            torch.set_grad_enabled(True)
            for (name, module), (fpname, fpmodule) in zip(model.named_children(), fpmodel.named_children()):
                current_path = path_so_far + (name,)
                if current_path in cfg.reconst.specific_layer:
                    logger.info(f'Specific layer: Reconstruction for name in Qmodule/BasicBlock: {name}, loss_name= { cfg.reconst.specific_reconst_loss}, last_act={cfg.reconst.LpLoss_specific_last_act}')
                    self.set_module_reconstruction(module=module, fpmodule=fpmodule, loss_name=cfg.reconst.specific_reconst_loss, last_act=cfg.reconst.LpLoss_specific_last_act, niter=niter, path=current_path, mode=mode, Qdrop_prob=Qdrop_prob)
                    continue
                has_target = any(isinstance(m, target_classes) for _, m in module.named_modules())
                if not has_target:
                    continue
                if isinstance(module, target_classes):
                    logger.info(f'Reconstruction for name in Qmodule/BasicBlock: {name}, loss_name= { cfg.reconst.reconst_loss}, last_act={cfg.reconst.LpLoss_last_act}')
                    self.set_module_reconstruction(module=module, fpmodule=fpmodule, loss_name=cfg.reconst.reconst_loss, last_act=cfg.reconst.LpLoss_last_act, niter=niter, path=current_path,  mode = mode, Qdrop_prob=Qdrop_prob)
                else:
                    self.recon_model(module, fpmodule, target_classes,  niter, path_so_far=current_path, mode=mode, Qdrop_prob=Qdrop_prob)

    def set_module_reconstruction(self,
                            module,
                            fpmodule,
                            loss_name,
                            last_act: bool = False,
                            niter= 200,
                            weight: float = 0.001, opt_mode: str = 'mse',
                            include_act_func: bool = True, b_range: tuple = (20, 2),
                            warmup: float = 0.0, lr: float = 4e-5, p: float = 2.0,
                            multi_gpu: bool = False,
                            mode: str = 'normal',
                            Qdrop_prob: float = 1.0,
                            path =()):

        cfg = self.cfg
        ## switching soft mode
        if mode == 'normal':
            self.switching_soft_mode(True, module=module)
        else:
            self.switching_soft_mode(False, module=module)
        self.switching_bitselection_mode(False, module=module)
        if mode == 'flextrick':
            self.switching_init_state_mode("weight", False, module=module)
            self.switching_init_state_mode("act", False, module=module)
        self.module_reconstruction(
            module=module, fpmodule=fpmodule, loss_name=loss_name, last_act=last_act,
            iters=niter, mode=mode,
            Qdrop_prob=Qdrop_prob,
            data=self.dataloader["train"]
        )
        if cfg.reconst.seq_hard_mode:
            # fixed hard mode for the current module
            self.switching_soft_mode(False, module=module)
        if mode == 'flextrick':
            self.switching_init_state_mode("weight", True, module=module)
            self.switching_init_state_mode("act", True, module=module)

    def module_reconstruction(self,
                            module,
                            fpmodule,
                            loss_name,
                            last_act: bool = False,
                            iters: int = 20000, weight: float = 0.001, opt_mode: str = 'mse',
                            include_act_func: bool = True, b_range: tuple = (20, 2),
                            warmup: float = 0.0, lr: float = 4e-5, p: float = 2.0,
                            multi_gpu: bool = False,
                            mode: str = 'normal',
                            Qdrop_prob: float = 1.0,
                            data=None):

        batch_size = self.cfg.dataset.batch_size

        logger.info(f'==> Start reconstruction for module/layer {module}')
        self.setup_reconstruction(module, loss_name=loss_name, last_act=last_act, mode=mode, niter=iters)

        # Save data before optimizing the rounding
        cached_inps, cached_outs, cached_inps_FP = ptq_utils.save_inp_oup_data(self.teacher_net, self.net, fpmodule, module, data)
        if self.cfg.reconst.Qdrop_prob < 1.0:
            cached_inps_FP = cached_inps_FP.to(self.cfg.device)
        cached_grads = None

        for i in range(iters):
            if mode == 'normal' or mode == 'flextrick':
                 loss, loss_dict = self.one_iter_module_reconstruction(cached_inps, cached_outs, cached_grads, module, opt_mode, i, batch_size, cached_inps_FP=cached_inps_FP, Qdrop_prob=Qdrop_prob)
            elif mode == 'only_stepsize':
                 loss, loss_dict = self.one_iter_module_reconstruction_only_stepsize(cached_inps, cached_outs, cached_grads, module, opt_mode, i, batch_size)

        torch.cuda.empty_cache()
        logger.info(f'==> Iteration {i}, loss={loss.item()}, loss_dict={loss_dict}')

    def recon_model_in_bit_selection(self,
                                     key_module,
                                     model,
                                     fpmodel,
                                     loss_name,
                                     last_act,
                                     niter,
                                     mode,
                                     Qdrop_prob,
                                     data,
                                     subsequent_update=False,
                                     found = False,
                                     path_so_far=()
                                     ):
            """
            Block reconstruction. For the first and last layers, we can only apply layer reconstruction.
            """
            cfg = self.cfg
            torch.set_grad_enabled(True)
            target_classes = tuple(ptq_utils.resolve_class(name, model_name=cfg.model.name) for name in self.cfg.reconst.target_class)
            found_local = found
            for (name, module), (fpname, fpmodule) in zip(model.named_children(), fpmodel.named_children()):
                current_path = path_so_far + (name,)
                is_root_wrapper = (current_path == ('module',))
                has_target = any(isinstance(m, target_classes) for _, m in module.named_modules())
                has_found = any(m is key_module for _, m in module.named_modules())
                if not has_target:
                    continue
                if not found_local and not is_root_wrapper:
                    if has_found or key_module is None:
                        found_local = True
                    else:
                        if not has_found:
                            continue

                is_specific = current_path in cfg.reconst.specific_layer
                if is_specific or isinstance(module, target_classes):
                    ln = cfg.reconst.specific_reconst_loss if is_specific else loss_name
                    la = cfg.reconst.LpLoss_specific_last_act if is_specific else last_act
                    msg = "Reconstruction in bit selection for Specific layer" if is_specific else "Reconstruction in bit selection"
                    logger.info(f'{msg}: name in Qmodule/BasicBlock: {name}, loss_name={ln}, last_act={la}')

                    self.switching_soft_mode(True, module=module)

                    self.module_reconstruction(
                        module=module, fpmodule=fpmodule, loss_name=ln, last_act=la,
                        iters=niter, mode=mode, Qdrop_prob=Qdrop_prob, data=data
                    )
                    if cfg.reconst.seq_hard_mode:
                        self.switching_soft_mode(False, module=module)

                    if not subsequent_update:
                        return True, True

                    continue

                else:
                    child_found, child_stopped = self.recon_model_in_bit_selection(key_module, module, fpmodule, loss_name, last_act, niter, mode=mode, Qdrop_prob=Qdrop_prob, data=data, subsequent_update=subsequent_update, found=found_local, path_so_far=current_path)
                    found_local = found_local or child_found
                    if child_stopped:
                        return found_local, True
            return found_local, False

    def eval_delta_q_in_module_reconstruction_each_bit(self,
                            module,
                            original_total_loss,
                            loss_name,
                            data,
                            niter,
                            last_act: bool = False,
                            subsequent_update=False):
        cfg = self.cfg
        torch.set_grad_enabled(True)

        found_all, found_stopped = self.recon_model_in_bit_selection(
            key_module=module,
            model=self.net,
            fpmodel=self.teacher_net,
            loss_name=loss_name,
            last_act=last_act,
            niter=niter, mode='normal',
            Qdrop_prob= cfg.bitselection.Qdrop_prob_in_recloss_opt,
            data=data,
            subsequent_update=subsequent_update
            )
        logger.info(f"recon_model_in_bit_selection found_all={found_all}, found_stopped={found_stopped}")
        # fixed hard mode
        self.switching_soft_mode(False, module=module, subsequent_mode=subsequent_update)
        with torch.no_grad():
            delta_q = bit_opt.calculate_delta_q(cfg, self.net, data, self.criterion, original_total_loss)

        return delta_q

    def one_iter_module_reconstruction(self, cached_inps, cached_outs, cached_grads, module, opt_mode, i, batch_size, cached_inps_FP=None, Qdrop_prob=1.0):
        idx = torch.randperm(cached_inps.size(0))[:batch_size]
        if Qdrop_prob < 1.0:
            cur_quant_inp = cached_inps[idx]
            cur_fp_inp = cached_inps_FP[idx]
            cur_inp = torch.where(torch.rand_like(cur_quant_inp) < Qdrop_prob, cur_quant_inp, cur_fp_inp)
        else:
            cur_inp = cached_inps[idx]
        cur_out = cached_outs[idx]
        cur_grad = cached_grads[idx] if opt_mode != 'mse' else None

        self.optimizers.zero_grad()
        out_quant = module(cur_inp)
        loss, loss_dict = self.rec_loss(out_quant, cur_out, cur_inp, layer=module)

        if i  == 0:
            logger.info(f'==> Iteration {i}, loss={loss.item()}, loss_dict={loss_dict}')

        loss.backward()
        self.optimizers.step()
        self.schedulers.step()

        return loss, loss_dict


    def one_iter_module_reconstruction_only_stepsize(self, cached_inps, cached_outs, cached_grads, module, opt_mode, i, batch_size):
        idx = torch.randperm(cached_inps.size(0))[:batch_size]
        cur_inp = cached_inps[idx]
        cur_out = cached_outs[idx]
        cur_grad = cached_grads[idx] if opt_mode != 'mse' else None

        self.optimizers.zero_grad()
        if True:
            out_quant = module(cur_inp)
            loss, loss_dict = self.rec_loss(out_quant, cur_out, layer=module)

            if i  % 100 == 0 and self.update_only_stepsize_mode:
                logger.info(f'==> Iteration {i}, loss={loss.item()}, loss_dict={loss_dict}')

            if self.cfg.optim.only_stepsize_mode_optimizer != "Newton":
                loss.backward()
                self.optimizers.step()
            else:
                self.optimizers.step(loss)
        self.schedulers.step()

        return loss, loss_dict

    def switching_soft_mode(self, mode: bool, module=None, subsequent_mode=False):
        module = module or self.net
        if subsequent_mode is False:
            for n, m in module.named_modules():
                if isinstance(m, Adaround_quantizer):
                    m.soft_mode = mode
        else:
            found = False
            for mod_name, m in self.net.named_modules():
                if not found:
                    if m is module:
                        found = True
                    else:
                        continue
                # Include this module and all subsequent modules.
                if isinstance(m, Adaround_quantizer):
                    m.soft_mode = mode
                for n, sub_m in m.named_modules():
                    if isinstance(sub_m, Adaround_quantizer):
                        sub_m.soft_mode = mode

    def switching_bitselection_mode(self, mode: bool, module=None, subsequent_mode=False):
        module = module or self.net
        if subsequent_mode is False:
            if hasattr(module, 'bitselection_mode'):
                module.bitselection_mode = mode
            for m in module.modules():
                if hasattr(m, 'bitselection_mode'):
                    m.bitselection_mode = mode
        elif subsequent_mode:
            found = False
            for mod_name, m in self.net.named_modules():
                if not found:
                    if m is module:
                        found = True
                        logger.info(f"switching_bitselection_mode.Found {mod_name}")
                    else:
                        continue
                if hasattr(module, 'bitselection_mode'):
                    # Include this module and all subsequent modules.
                    module.bitselection_mode = mode
                for m in module.modules():
                    if hasattr(m, 'bitselection_mode'):
                        # Include this module and all subsequent modules.
                        m.bitselection_mode = mode
        else:
            raise ValueError("subsequent_mode should be True or False")

    def switching_init_state_mode(self, weight_or_act: str, flag: bool, module=None):
        module = module or self.net
        if type(module) in (Q.QLinear, Q.QConv2d):
            if weight_or_act == "weight":
                module.w_init_state.data = torch.tensor(flag).to(self.cfg.device)
            elif weight_or_act == "act":
                module.x_init_state.data = torch.tensor(flag).to(self.cfg.device)
            elif weight_or_act == "both":
                module.w_init_state.data = torch.tensor(flag).to(self.cfg.device)
                module.x_init_state.data = torch.tensor(flag).to(self.cfg.device)
        for name, m in module.named_modules():
                if type(m) in (Q.QLinear, Q.QConv2d):
                    if weight_or_act == "weight":
                        m.w_init_state.data = torch.tensor(flag).to(self.cfg.device)
                    elif weight_or_act == "act":
                        m.x_init_state.data = torch.tensor(flag).to(self.cfg.device)
                    elif weight_or_act == "both":
                        m.w_init_state.data = torch.tensor(flag).to(self.cfg.device)
                        m.x_init_state.data = torch.tensor(flag).to(self.cfg.device)

    def setup_scale_bias_dict(self):
        cfg = self.cfg
        default_cfg = deepcopy(cfg)
        cfg.defrost()
        for bit in cfg.bitselection.bit_list:
            file_name = load_model_state.make_file_name(bit, cfg)

            if os.path.exists(file_name):
                logger.info(f'==> {bit}bit file already exists')
                continue

            logger.info(f'==> {bit}bit file does not exist')
            # Update the quantization settings for this bit width.
            cfg.bitselection.init_bit = bit
            self.setup_model()  # Initialize the model.
            if self.cfg.ddp:
                self.setup_ddp()
            scale_bias_dict = load_model_state.make_scale_bias(self.net)
            load_model_state.save_scale_bias(scale_bias_dict, bit, cfg)
            self.net = None  # Release the model.

        # Restore and freeze the original configuration.
        cfg.merge_from_other_cfg(default_cfg)
        cfg.freeze()
