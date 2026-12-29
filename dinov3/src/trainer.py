from functools import partial
import os
import json
import logging
import gc

from . import datasets
logger = logging.getLogger('I2LP.trainer')
import torch
import torch.nn as nn
import numpy as np
from tqdm import tqdm
from torch.nn.parallel import DistributedDataParallel as DDP
from timm.layers import convert_sync_batchnorm
from .models import create_model
from .quantizer import QUANTIZER_REGISTRY, module_quantization as Q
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
from timm.models.eva import EvaAttention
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


    def setup_criterion(self):
        if self.cfg.criterion.task_loss != "KDLoss":
            raise ValueError("Table 4 quantization expects KDLoss.")
        task_loss = loss_utils.KDLoss(self.teacher_net, weighting=1.0)
        self.criterion = loss_utils.Multiple_Loss({"task_loss": task_loss})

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
                        skip_prefixes = []
                        for layer_name, module in self.target_blocks_in_bit_selection[module_name].named_modules():
                            if any(layer_name != p and layer_name.startswith(p + ".") for p in skip_prefixes):
                                logger.info(f"Skipping {layer_name} as it is not in the current block")
                                continue
                            if isinstance(module, (Q.QConv2d, Q.QLinear, Q.QEvaAttention)):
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
                                if isinstance(module, Q.QEvaAttention):
                                    skip_prefixes.append(layer_name)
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
                    skip_prefixes = []
                    for layer_name, module in self.target_blocks_in_bit_selection[module_name].named_modules():
                        if any(layer_name != p and layer_name.startswith(p + ".") for p in skip_prefixes):
                            logger.info(f"Skipping {layer_name} as it is not in the current block")
                            continue
                        if isinstance(module, (Q.QConv2d, Q.QLinear, Q.QEvaAttention)):
                            name = prefix + layer_name
                            self.resource_constraint += self.layers_info_dict[name][element] * (cfg.bitselection.custom_resource[i] ** factor)
                            logger.info(f"Module {name} resource: {self.layers_info_dict[name][element]} with bits {cfg.bitselection.custom_resource[i]}")
                            if isinstance(module, Q.QEvaAttention):
                                skip_prefixes.append(layer_name)

    def make_remnant_resource_constraint(self):
        cfg = self.cfg
        resource_constraint = self.resource_constraint
        for name, module in self.net.named_modules():
            if isinstance(module, (Q.QConv2d, Q.QLinear, Q.QEvaAttention)):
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
        fix_first = self.cfg.bitselection.fix_first_layer_in_bit_selection
        fix_last = self.cfg.bitselection.fix_last_layer_in_bit_selection
        if self.cfg.bitselection.x_fix_first_last_layer and self.cfg.bitselection.w_fix_first_last_layer:
            fix_first = True
            fix_last = True
        if fix_first and len(self.target_blocks_in_bit_selection) > 0:
            self.target_blocks_in_bit_selection.popitem(last=False)
        if fix_last and len(self.target_blocks_in_bit_selection) > 0:
            self.target_blocks_in_bit_selection.popitem(last=True)
        logger.info(f"Current target_blocks_in_bit_selection: {list(self.target_blocks_in_bit_selection.keys())}")


    def initialize(self, make_scale_bias=False):
        logger.info(f'==> Preparing  {self.cfg.dataset.name}..')
        self.setup_model()
        # The original run initialized a second model and iterated one test
        # batch before creating the teacher. Both calls advance the RNG.
        if any(isinstance(layer, Q.QEvaAttention) for layer in self.net.modules()):
            create_model(self.cfg.model.name, self.cfg.dataset.name, self.cfg.model.pre_trained,
                         feature_extraction=self.cfg.model.feature_extraction)
            next(iter(self.dataloader[self.cfg.eval.test_split]))
        self.setup_teacher_model()
        self.setup_criterion()

        if self.cfg.ddp:
            self.setup_ddp()
        if self.cfg.bit_selection and not make_scale_bias:
            self.build_target_blocks_in_bit_selection()
            self.layers_info_dict = bit_opt.get_alllayers_resource(self.net, self.dataloader['train'])
            self.make_total_resource_constraint()
            logger.info(f"Target blocks for bit selection: {self.target_blocks_in_bit_selection}")
            logger.info(f"total resource constraint: {self.resource_constraint}")
        evaluation_mode = 'test' if self.dataloader['val'] is None else 'val'
        self.evaluate_both_modes('train_noaug', "after initialization")
        self.evaluate_both_modes(evaluation_mode, "after initialization")
        return False

    def _get_quantizer(self, name: str):
        if name is None:
            return None
        return self.quantizer_registry.get(name)

    def _get_initializer(self, name: str):
        if name is None:
            return None
        return self.initializer_registry.get(name)

    def annotate_initializer_candidate_selection(self, net):
        target_classes = (Q.QLinear, Q.QConv2d, Q.QEvaAttention)
        for _, module in net.named_modules():
            if isinstance(module, target_classes):
                module.x_initializer_candidate_selection = self.cfg.quant.x_initializer_candidate_selection
                module.w_initializer_candidate_selection = self.cfg.quant.w_initializer_candidate_selection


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
                            EvaAttention: partial(Q.QEvaAttention,
                                               w_num_bits=w_num_bits,
                                               x_num_bits=x_num_bits,
                                               w_grad_scale_mode=quant_cfg.w_grad_scale_mode,
                                               x_grad_scale_mode=quant_cfg.x_grad_scale_mode,
                                               weight_norm=quant_cfg.weight_norm,
                                               w_quantizer=self._get_quantizer(quant_cfg.w_quantizer),
                                               x_quantizer=self._get_quantizer(quant_cfg.x_quantizer),
                                               softmax_quantizer=self._get_quantizer(quant_cfg.softmax_quantizer),
                                               w_initializer=self._get_initializer(quant_cfg.w_initializer),
                                               x_initializer=self._get_initializer(quant_cfg.x_initializer),
                                               softmax_initializer=self._get_initializer(quant_cfg.softmax_initializer),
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
        quant_cfg = self.cfg.quant
        device = self.cfg.device

        net = create_model(model_cfg.name, dataset_cfg.name, model_cfg.pre_trained, feature_extraction=model_cfg.feature_extraction,)

        if model_cfg.init_from is not None:
            if os.path.isfile(model_cfg.init_from):
                logger.info(f'==> Initializing from checkpoint: {model_cfg.init_from}')
                net = module_utils.load_from_FP32_model(model_cfg.init_from, model_cfg.init_format,net)
            else:
                raise FileNotFoundError(f"Checkpoint file {model_cfg.init_from} not found.")


        logger.info(net)

        logger.info("==> Replacing model parameters ..")
        replacement_dict = self._make_replacement_dict()
        exception_dict = self._make_exception_dict()

        net = module_utils.replace_module(net, replacement_dict=replacement_dict, exception_dict=exception_dict)
        self.annotate_initializer_candidate_selection(net)
        net = net.to(device)

        if self.cfg.bitselection.dataset_augmentation:
            train_mode = 'train'
        else:
            train_mode = 'train_noaug'
        dataset_bit_selection = self.dataloader[train_mode]
        module_utils.stepsize_init(net, dataset_bit_selection, device, max_epochs=1, num_batches=model_cfg.init_num, initialization=model_cfg.stepsize_initialization)

        self.net = net.to(device)
        logger.info(self.net)
        net_for_log = self.net.backbone if hasattr(self.net, "backbone") else self.net
        logger.info(f"patch_embed.proj class: {net_for_log.patch_embed.proj.__class__.__name__}")
        logger.info(f"blocks.0.attn class: {net_for_log.blocks[0].attn.__class__.__name__}")
        logger.info(f"blocks.0.attn.qkv class: {net_for_log.blocks[0].attn.qkv.__class__.__name__}")
        mlp0 = net_for_log.blocks[0].mlp
        logger.info(f"blocks.0.mlp class: {mlp0.__class__.__name__}")
        if hasattr(mlp0, "fc1"):
            logger.info(f"blocks.0.mlp.fc1 class: {mlp0.fc1.__class__.__name__}")
        if hasattr(mlp0, "fc1_g"):
            logger.info(f"blocks.0.mlp.fc1_g class: {mlp0.fc1_g.__class__.__name__}")
        if hasattr(mlp0, "fc1_x"):
            logger.info(f"blocks.0.mlp.fc1_x class: {mlp0.fc1_x.__class__.__name__}")
        if hasattr(mlp0, "fc2"):
            logger.info(f"blocks.0.mlp.fc2 class: {mlp0.fc2.__class__.__name__}")
        logger.info(f"Number of learnable parameters: {sum(p.numel() for p in self.net.parameters() if p.requires_grad) / 1e6}M")


    def setup_teacher_model(self):
        dataset_cfg = self.cfg.dataset
        model_cfg = self.cfg.model
        device = self.cfg.device

        teacher_net = create_model(model_cfg.name, dataset_cfg.name, model_cfg.pre_trained, feature_extraction=model_cfg.feature_extraction,)
        teacher_net = teacher_net.to(device)

        if model_cfg.init_from is not None and os.path.isfile(model_cfg.init_from):
            logger.info(f'==> Initializing from checkpoint: {model_cfg.init_from}')
            teacher_net = module_utils.load_from_FP32_model(model_cfg.init_from, model_cfg.init_format,teacher_net)

        logger.info("==> Prepare teacher model ..")


        teacher_net = teacher_net.to(device)
        if self.cfg.ddp:
            teacher_net = DDP(teacher_net, device_ids=[self.local_rank])

        for p in teacher_net.parameters():
            p.requires_grad = False
        teacher_net.eval()
        self.teacher_net = teacher_net

    def build_fp32_model(self, feature_extraction=None):
        dataset_cfg = self.cfg.dataset
        model_cfg = self.cfg.model
        device = self.cfg.device

        if feature_extraction is None:
            feature_extraction = model_cfg.feature_extraction

        net = create_model(
            model_cfg.name,
            dataset_cfg.name,
            model_cfg.pre_trained,
            feature_extraction=feature_extraction,
        )

        if model_cfg.init_from is not None:
            if os.path.isfile(model_cfg.init_from):
                logger.info(f'==> Initializing from checkpoint: {model_cfg.init_from}')
                net = module_utils.load_from_FP32_model(model_cfg.init_from, model_cfg.init_format, net)
            else:
                raise FileNotFoundError(f"Checkpoint file {model_cfg.init_from} not found.")


        return net.to(device)

    def _resolve_classifier_module(self, model):
        base_model = model.module if hasattr(model, "module") else model
        classifier = base_model.get_classifier() if hasattr(base_model, "get_classifier") else None
        if isinstance(classifier, str):
            classifier = getattr(base_model, classifier, None)
        if isinstance(classifier, nn.Module) and any(True for _ in classifier.parameters(recurse=True)):
            return classifier, "classifier"

        for attr_name in ("head", "fc", "classifier"):
            module = getattr(base_model, attr_name, None)
            if isinstance(module, nn.Module) and any(True for _ in module.parameters(recurse=True)):
                return module, attr_name

        raise ValueError(f"Could not resolve classifier module for model {base_model.__class__.__name__}.")

    def configure_fp32_head_training(self, model):
        base_model = model.module if hasattr(model, "module") else model
        for param in base_model.parameters():
            param.requires_grad = not self.cfg.fp32_head.freeze_backbone

        head_module, head_name = self._resolve_classifier_module(base_model)
        if self.cfg.fp32_head.freeze_backbone:
            for param in head_module.parameters():
                param.requires_grad = True

        trainable_names = [name for name, param in base_model.named_parameters() if param.requires_grad]
        if not trainable_names:
            raise ValueError("No trainable parameters found for FP32 head training.")

        total_params = sum(p.numel() for p in base_model.parameters())
        trainable_params = sum(p.numel() for p in base_model.parameters() if p.requires_grad)
        logger.info(
            "FP32 head training setup: freeze_backbone=%s, classifier=%s, trainable_params=%.4fM / total_params=%.4fM",
            self.cfg.fp32_head.freeze_backbone,
            head_name,
            trainable_params / 1e6,
            total_params / 1e6,
        )
        logger.info("Trainable parameter names: %s", trainable_names)
        return head_name

    def run_training_epoch(self,
                           net,
                           dataloader,
                           criterion,
                           optimizer,
                           epoch,
                           invisible_pgb=False,
                           device='cuda',
                           ddp=False,
                           use_amp=False):
        meter = train_utils.AvgMeter()
        net.train()
        torch.set_grad_enabled(True)
        total_num_correct = 0
        total_num_correct5 = 0
        total_num_sample = 0
        amp_enabled = use_amp and torch.cuda.is_available()
        scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

        with tqdm(total=len(dataloader), disable=invisible_pgb) as pbar:
            pbar.set_description(f"Training epoch {epoch + 1}")
            for inputs, labels in dataloader:
                inputs, labels = inputs.to(device), labels.to(device)
                optimizer.zero_grad()

                with torch.amp.autocast("cuda", enabled=amp_enabled, dtype=torch.float16, cache_enabled=True):
                    outputs = net(inputs)
                    loss, loss_dict = criterion(outputs, labels, inputs)

                labels_for_acc = labels.argmax(1) if labels.ndim == 2 else labels
                if amp_enabled:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()

                outputs_for_metrics = outputs.detach()
                loss_for_metrics = loss.detach()
                loss_dict_for_metrics = {
                    k: (v.detach() if isinstance(v, torch.Tensor) else torch.tensor(v, device=device))
                    for k, v in loss_dict.items()
                }

                if ddp:
                    world_size = int(os.environ['WORLD_SIZE'])
                    outputs_for_metrics = ddp_utils.all_gather(outputs_for_metrics)
                    labels_for_acc = ddp_utils.all_gather(labels_for_acc)
                    loss_for_metrics = ddp_utils.parallel_reduce(loss_for_metrics) / world_size
                    loss_dict_for_metrics = ddp_utils.parallel_reduce_for_dict(loss_dict_for_metrics)
                    loss_dict_for_metrics = {
                        k: loss_dict_for_metrics.get(k, 0) / world_size for k in set(loss_dict_for_metrics)
                    }

                top1_corr, top5_corr = train_utils.correct(outputs_for_metrics, labels_for_acc, (1, 5))
                total_num_correct += top1_corr
                total_num_correct5 += top5_corr
                total_num_sample += labels_for_acc.shape[0]
                loss_dict_for_metrics['total_loss'] = loss_for_metrics.item()
                meter.add(loss_dict_for_metrics, num_batch=outputs_for_metrics.shape[0])
                pbar.update(1)

        top1_acc = total_num_correct / total_num_sample * 100
        top5_acc = total_num_correct5 / total_num_sample * 100
        meter.add(dict(top1_acc=top1_acc, top5_acc=top5_acc), num_batch=1)
        return meter

    def run_train_fp32_head_only(self):
        cfg = self.cfg
        logger.info('==> Preparing FP32 head-only training ..')
        train_split = cfg.fp32_head.train_split
        if train_split not in self.dataloader or self.dataloader[train_split] is None:
            raise ValueError(f"FP32 head training split `{train_split}` is not available.")

        eval_split = cfg.fp32_head.eval_split
        if eval_split == "auto":
            eval_split = "val" if self.dataloader.get("val") is not None else "test"
        if eval_split not in self.dataloader or self.dataloader[eval_split] is None:
            raise ValueError(f"FP32 head evaluation split `{eval_split}` is not available.")

        net = self.build_fp32_model(feature_extraction=False)
        self.configure_fp32_head_training(net)

        if cfg.ddp:
            self.net = net
            self.setup_ddp()
            net = self.net

        criterion = loss_utils.Multiple_Loss({"task_loss": nn.CrossEntropyLoss()})
        trainable_params = [p for p in net.parameters() if p.requires_grad]
        if not trainable_params:
            raise ValueError("No trainable parameters are left after freezing the backbone.")
        optimizer = optim_utils.get_optimizer(trainable_params, cfg.optim.optimizer, cfg.optim)
        scheduler = optim_utils.get_scheduler(
            optimizer,
            cfg.optim.nepochs,
            cfg.scheduler.lr_scheduler,
            cfg.scheduler.warmup_lr_scheduler,
            cfg.scheduler,
        )

        best_top1 = float('-inf')
        best_epoch = -1
        best_state = None
        best_path = os.path.join(cfg.path.save_path, f'{cfg.fp32_head.save_prefix}_best.pth')
        last_path = os.path.join(cfg.path.save_path, f'{cfg.fp32_head.save_prefix}_last.pth')

        for epoch in range(cfg.optim.nepochs):
            sampler = getattr(self.dataloader[train_split], "sampler", None)
            if cfg.ddp and sampler is not None and hasattr(sampler, "set_epoch"):
                sampler.set_epoch(epoch)

            train_meter = self.run_training_epoch(
                net,
                self.dataloader[train_split],
                criterion,
                optimizer,
                epoch,
                invisible_pgb=not (cfg.verbose and self.global_rank == 0),
                device=cfg.device,
                ddp=cfg.ddp,
                use_amp=cfg.eval.use_amp,
            )
            if scheduler is not None:
                scheduler.step()

            logger.info(
                train_meter.avg_state_txt(
                    f"[FP32 head] {train_split} epoch {epoch + 1}: ",
                    reset_state=False,
                )
            )

            eval_meter = self.run_evaluation(
                net,
                self.dataloader,
                criterion,
                eval_split,
                not (cfg.verbose and self.global_rank == 0),
                cfg.device,
                cfg.ddp,
            )
            logger.info(
                eval_meter.avg_state_txt(
                    f"[FP32 head] {eval_split} epoch {epoch + 1}: ",
                    reset_state=False,
                )
            )

            current_top1 = eval_meter.avg_state()["top1_acc"]
            if current_top1 > best_top1:
                best_top1 = current_top1
                best_epoch = epoch + 1
                best_state = eval_meter.avg_state()
                if self.global_rank == 0:
                    train_utils.save_ckp(net, scheduler, optimizer, epoch, cfg.ddp, filename=best_path)

            if self.global_rank == 0 and epoch % cfg.checkpoint_freq == 0:
                epoch_path = os.path.join(cfg.path.save_path, f'{cfg.fp32_head.save_prefix}_epoch{epoch + 1}.pth')
                train_utils.save_ckp(net, scheduler, optimizer, epoch, cfg.ddp, filename=epoch_path)

        if self.global_rank == 0:
            train_utils.save_ckp(net, scheduler, optimizer, cfg.optim.nepochs - 1, cfg.ddp, filename=last_path)
            summary = {
                "best_epoch": best_epoch,
                "best_eval_top1": best_top1,
                "best_eval_state": best_state,
                "train_split": train_split,
                "eval_split": eval_split,
                "best_checkpoint": best_path,
                "last_checkpoint": last_path,
            }
            with open(os.path.join(cfg.path.save_path, f'{cfg.fp32_head.save_prefix}_summary.json'), 'w') as f:
                json.dump(summary, f, indent=2)
            logger.info("Saved FP32 head checkpoints: best=%s last=%s", best_path, last_path)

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


    def evaluate_both_modes(self, evaluation_mode, stage_label, track_loss=False):
        cfg = self.cfg
        # LSQ rounds identically in both passes. Keep the per-preset loader order.
        modes = ("soft", "hard") if cfg.eval.run_soft_pass else ("hard",)
        for mode_name in modes:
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
        # The last pass always uses hard rounding.
        return avg_meter.state_dict["top1_acc"]

    def _init_search_scales(self, data, *, per_candidate=False):
        """Initialize scales for a single bit candidate or a proposed allocation."""
        cfg = self.cfg
        search = cfg.bitselection
        if per_candidate and search.use_calib_size_for_candidates:
            # Small and Large use the sample count as a cap, exhausting the cached batches.
            batches = cfg.dataset.calib_size
        else:
            batches = cfg.model.init_num
            mode = search.stepsize_init_num_batches_mode
            if mode == "half":
                batches = max(1, batches // 2)
            elif mode == "quarter":
                batches = max(1, batches // 4)
            elif mode != "same":
                raise ValueError(f"Unknown bitselection.stepsize_init_num_batches_mode: {mode}")
        batch_size = search.stepsize_init_batch_size
        module_utils.stepsize_init(
            self.net, data, cfg.device, max_epochs=1, num_batches=batches,
            batch_size_override=batch_size if batch_size > 0 else None,
        )

    def create_problem_for_block(self, module_name, module, bit_candidates, original_num_bits, original_total_loss, data, epoch, layers_info_dict, scale_bias_dict, epsilon):
        resources = []
        values = []
        parameters = []
        cfg = self.cfg
        device = cfg.device
        subsequent_update=cfg.bitselection.subsequent_update
        for bit in bit_candidates:
            if bit == original_num_bits:
                delta_q = 0.0
            else:
                with torch.no_grad():
                    bit_opt.set_bits_and_rescale(cfg, module, module_name, bit, scale_bias_dict)
                    logger.info(f"block: {module_name}, bits: {bit}, original_bit: {original_num_bits}, epsilon: {epsilon}")

                    if cfg.bitselection.update_scale:
                        if not subsequent_update:
                            bit_opt.change_init_state(module, False, device)
                            bit_opt.reset_init_Qparams(module) # Check whether this reset also applies when subsequent_update=True.
                        else:
                            bit_opt.change_init_state_sequence(module, self.net, False, device)
                            bit_opt.reset_init_Qparams_sequence(module, self.net)
                        self._init_search_scales(data, per_candidate=True)
                    delta_q = bit_opt.calculate_delta_q(cfg, self.net, data, self.criterion, original_total_loss)
                    if bit > original_num_bits and delta_q > 0:
                        logger.info(f"Found positive delta_q = {delta_q} for {bit} bits > original {original_num_bits} bits.")
                        logger.info(f"Full Reset init Qparams and Recalculate delta_q subsequent_update={subsequent_update}.")

            resource = bit_opt.calculate_resource(cfg, module_name, module, layers_info_dict, bit)

            values.append(delta_q)
            resources.append(resource)
            parameters.append(bit)
        torch.set_grad_enabled(False)

        return resources, values, parameters

    def create_problem_from_cached_data(self, cfg, net, cached_data, bit_candidates_list, target_blocks, layers_info_dict,  scale_bias_dict, epoch):
        problem = []
        device = cfg.device
        labels = None
        original_total_loss = 0.0

        for inputs, _ in cached_data:
            outputs = net(inputs)
            original_loss, _ = self.criterion(outputs, labels, inputs)
            original_total_loss += original_loss
        self.original_total_loss = original_total_loss/len(cached_data)
        logger.info(f"length of cached_data: {len(cached_data)}")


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
                                            data=cached_data,
                                            epoch=epoch,
                                            layers_info_dict=layers_info_dict,
                                            scale_bias_dict=scale_bias_dict,
                                            epsilon=epsilon,
                                            )

            if cfg.bitselection.subsequent_update:
                bit_opt.set_bits_and_rescale_sequence(cfg, self.net, block_name, original_num_bits, self.scale_bias_dict)
            else:
                bit_opt.set_bits_and_rescale(cfg, block_module, block_name, original_num_bits, self.scale_bias_dict)

            problem.append({
                "name": f"{block_name}",
                "original_num_bits": original_num_bits,
                "param":    parameters,
                "resource": resources,
                "value":    np.array(values)
            })
        return problem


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
        best_ILP_loss = 0.0
        best_combination = {}
        best_ratio = None

        eval_during_search = cfg.bitselection.eval_during_search
        selected_top1 = None
        timer = train_utils.BitSelectionTimer(cfg.device)
        for epoch in range(cfg.bitselection.max_epochs_for_bit_selection):
            for i, (block_name, block_module) in enumerate(self.target_blocks_in_bit_selection.items()):
                original_num_bits = bit_opt.get_original_num_bit_in_block(block_module, cfg)
                original_list[i] = original_num_bits
            best_ILP_loss = 0.0
            best_combination = {
                block_name: original_list[i]
                for i, block_name in enumerate(self.target_blocks_in_bit_selection)
            }
            best_ratio = None
            logger.info(f'Start bit selection for epoch {epoch}')
            total_problem = None

            search_method = cfg.bitselection.search_method if epoch != 0 else cfg.bitselection.search_method_first_epoch
            sweep_list = list(cfg.bitselection.sweep_list) if epoch != 0 else list(cfg.bitselection.sweep_list_first_epoch)
            # Try the largest update size first.
            sweep_list.insert(0, len(self.target_blocks_in_bit_selection))
            logger.info(f"epoch={epoch}, search_method={search_method}, recloss_opt=False, sweep_list={sweep_list}")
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
                                                epoch=epoch)

            logger.info(f'problem={total_problem}')
            selection_value_label = "val_loss"
            best_loss = float('inf') if epoch == 0 else self.original_total_loss
            best_selection_value = best_loss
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
                    self._init_search_scales(dataset_bit_selection)
                    bit_opt.replace_scale_bias_dict_in_target_blocks(self.scale_bias_dict, self.target_blocks_in_bit_selection, cfg)


                total_val_loss = 0
                for val_inputs, val_labels in cached_data_batches:
                    val_outputs = self.net(val_inputs)
                    val_loss, _ = self.criterion(val_outputs, val_labels, val_inputs)
                    total_val_loss += val_loss
                total_val_loss = total_val_loss / len(cached_data_batches)
                ratio = _loss_change_ratio(ILP_loss, total_val_loss - self.original_total_loss)
                logger.info(
                    f'update_size={update_size}, ILP_loss:{ILP_loss}, '
                    f'new_total_loss(total_val_loss): {total_val_loss}, '
                    f'original_total_loss:{self.original_total_loss}, '
                    f'ratio={ratio}, best_{selection_value_label}={best_selection_value}'
                )
                logger.info(f'combination={combination}, resource={resource}, resource_constraint={resource_constraint}')
                if eval_during_search and not cfg.bitselection.skip_test_eval_after_bit_selection:
                    with timer.exclude_evaluation():
                        self.evaluate_both_modes("test", "after bit selection", track_loss=False)

                should_update_best = total_val_loss < best_selection_value - eps

                if should_update_best:
                    if best_combination_list != combination_list:
                        logger.info(f'Update best model at epoch {epoch}')
                        logger.info(f'best_combination change \n {best_combination_list} \n -> \n {combination_list}')
                        best_epoch = epoch
                        best_update_size = update_size
                        best_ILP_loss = ILP_loss
                        best_loss = total_val_loss
                        best_selection_value = total_val_loss
                        best_combination = combination
                        best_combination_list = combination_list
                        best_ratio = ratio
                        best_net = deepcopy(self.net)

                if original_list == combination_list and update_size == len(self.target_blocks_in_bit_selection) and len(sweep_list) >1:
                    logger.info(f'No update in bit selection at maximum update size={update_size}, stop bit selection.')
                    break

            self.net = deepcopy(best_net)
            self.build_target_blocks_in_bit_selection()
            del best_net
            gc.collect()

            # On rejection the current assignment survives, including its cost.
            best_resource = sum(
                item["resource"][item["param"].index(best_combination[item["name"]])]
                for item in total_problem
            )
            if epoch == 0 and best_update_size == 0:
                best_selection_value = self.original_total_loss
                if best_resource > resource_constraint:
                    raise RuntimeError("No feasible allocation was accepted in the first iteration.")
            logger.info(
                f'epoch={epoch}, best_update_size={best_update_size}, best_ILP_loss={best_ILP_loss}, '
                f'best_{selection_value_label}={best_selection_value}, '
                f'original_loss={self.original_total_loss}, best_combination={best_combination}, '
                f'best_ratio={best_ratio}, best_resource={best_resource}'
            )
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
                    selected_top1 = self.evaluate_both_modes("test", "after bit selection", track_loss=False)

        search_s = timer.log(logger)
        final_selection_value_label = 'val_loss'
        logger.info(f'best_epoch={best_epoch}, best_{final_selection_value_label}={best_selection_value}')
        logger.info(f'resource_constraint={resource_constraint}, selected_resource={best_resource}')
        logger.info(f'selected_bitset = {best_combination.values()}, selected_combination={best_combination}')
        logger.info(f'best_combination_list: {best_combination_list}')
        combination_list = best_combination_list

        # Table 4 uses the retained model before cached scales are reapplied.
        # Reuse the last accepted update's score if it was already measured.
        if selected_top1 is None:
            selected_top1 = self.evaluate_both_modes("test", "after bit selection", track_loss=False)
        logger.info("Selected allocation: test_top1=%.6f", selected_top1)

        bit_opt.change_bitsets_in_target_blocks(self.target_blocks_in_bit_selection, combination_list, cfg)
        bit_opt.rescale_stepsize_in_target_blocks(self.target_blocks_in_bit_selection, self.scale_bias_dict, cfg)
        logger.info(f'Reset init_state and init_Qparams in target blocks')
        self.evaluate_both_modes(train_mode, "after bit selection", track_loss=True)
        logger.info(f'ILP_loss:{ILP_loss}, new_total_loss: {self.track_loss},  original_total_loss:{self.original_total_loss}')
        logger.info(f'ratio of loss increase after bit selection: {_loss_change_ratio(ILP_loss, self.track_loss - self.original_total_loss)}')
        if not cfg.bitselection.skip_test_eval_after_bit_selection:
            self.evaluate_both_modes("test", "after bit selection", track_loss=False)

        bit_opt.change_init_state_in_target_blocks(self.target_blocks_in_bit_selection, False, device)
        bit_opt.reset_init_Qparams_in_target_blocks(self.target_blocks_in_bit_selection)
        module_utils.stepsize_init(self.net, dataset_bit_selection, device, max_epochs=1, num_batches=cfg.model.init_num)

        logger.info(f'net after bit selection: {self.net}')
        self.evaluate_both_modes(train_mode, "after scale init")
        self.evaluate_both_modes("test", "after scale init")

        logger.info('implemented bit selection')
        return search_s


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
