from functools import partial
import os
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
                    ddp_utils,
                    ptq_utils,
                    bit_opt,
                    load_model_state,
                    solver)
from collections import OrderedDict
from copy import deepcopy

Attention = ptq_utils.resolve_timm_attention()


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


    def setup_criterion(self):
        task_loss = loss_utils.KDLoss(self.teacher_net, weighting=1.0)
        self.criterion = loss_utils.Multiple_Loss({"task_loss": task_loss})

    def setup_dataloader(self):
        self.dataloader = datasets.setup_dataloader(self.cfg.dataset, ddp=self.cfg.ddp)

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
        # The endpoint bit widths determine their budget contribution only.
        bs = self.cfg.bitselection
        layers = getattr(self.cfg.model, self.cfg.model.name.replace(".", "_"))
        endpoints = {
            ".".join(layers.first_layer): bs.first_layer_resource_bit,
            ".".join(layers.last_layer): bs.last_layer_resource_bit,
        }
        self.resource_constraint = sum(
            self.layers_info_dict[name]["macs"] * endpoints.get(name.removeprefix("module."), bs.resource_bit) ** 2
            for name in self.target_blocks_in_bit_selection
        )

    def build_target_blocks_in_bit_selection(self):
        self.target_blocks_in_bit_selection = OrderedDict()
        self.set_bit_selection_target_module_dict(self.net, (Q.QModule,))
        logger.info(f"Current target_blocks_in_bit_selection: {list(self.target_blocks_in_bit_selection.keys())}")

    def initialize(self):
        logger.info(f'==> Preparing  {self.cfg.dataset.name}..')
        self.setup_model()
        self.setup_teacher_model()
        self.setup_criterion()
        if self.cfg.quant.reparametrization == 'RepQtrick':
            self.set_RepQreparam(self.net, self.dataloader['train_noaug'])

        if self.cfg.ddp:
            self.setup_ddp()
        if self.cfg.bit_selection:
            self.build_target_blocks_in_bit_selection()
            self.layers_info_dict = bit_opt.get_alllayers_resource(self.net, self.dataloader['train'])
            self.make_total_resource_constraint()
            logger.info(f"Target blocks for bit selection: {self.target_blocks_in_bit_selection}")
            logger.info(f"total resource constraint: {self.resource_constraint}")
        if not self.cfg.reconstruction:
            self.evaluate_both_modes('train_noaug', "after initialization")
            self.evaluate_both_modes("test", "after initialization")

    def set_RepQreparam(self, net, dataloader, make_scale_bias=False):
        model_cfg = self.cfg.model
        device = self.cfg.device
        leftover = ptq_utils.set_channel_wise_after_ln(net)
        logger.info(f"Leftover modules for RepQreparam: {leftover}")
        logger.info(f"after channel wise {net}")
        module_utils.stepsize_init(net, dataloader, device, max_epochs=1, num_batches=model_cfg.init_num, initialization=model_cfg.stepsize_initialization)
        if not make_scale_bias:
            self.evaluate_both_modes("train", "channel wise after layer norm")
            self.evaluate_both_modes("test", "channel wise after layer norm")
        if not self.cfg.bit_selection or self.cfg.bitselection.RepQ_opt:
            ptq_utils.set_repQreparam(net)
            logger.info(f"after repQreparam {net}")
            module_utils.stepsize_init(net, dataloader, device, max_epochs=1, num_batches=model_cfg.init_num, initialization=model_cfg.stepsize_initialization)
            self.evaluate_both_modes("train", "after recalibrated RepQreparam")
            self.evaluate_both_modes("test", "after recalibrated RepQreparam")

    def _get_quantizer(self, name: str):
        if name is None:
            return None
        return self.quantizer_registry.get(name)

    def _get_initializer(self, name: str):
        if name is None:
            return None
        return self.initializer_registry.get(name)

    def _make_replacement_dict(self):
        q = self.cfg.quant
        bits = self.cfg.bitselection.init_bit
        common = dict(
            w_num_bits=bits, x_num_bits=bits,
            w_grad_scale_mode=q.w_grad_scale_mode, x_grad_scale_mode=q.x_grad_scale_mode,
            weight_norm=q.weight_norm,
            w_quantizer=self._get_quantizer(q.w_quantizer), x_quantizer=self._get_quantizer(q.x_quantizer),
            w_initializer=self._get_initializer(q.w_initializer), x_initializer=self._get_initializer(q.x_initializer),
            x_initializer_act=q.x_initializer_act,
            w_initializer_search_mode=q.w_initializer_search_mode,
            x_initializer_search_mode=q.x_initializer_search_mode,
            w_bias=q.w_bias, x_bias=q.x_bias, w_qmode=q.w_qmode, x_qmode=q.x_qmode,
            act_quant_place=q.act_quant_place,
        )
        return {
            nn.Conv2d: partial(Q.QConv2d, **common, reparm_trick=None),
            nn.Linear: partial(Q.QLinear, **common, reparm_trick=q.reparametrization),
            Attention: partial(
                Q.QAttention, **common, reparm_trick=q.reparametrization,
                softmax_quantizer=self._get_quantizer(q.softmax_quantizer),
                softmax_initializer=self._get_initializer(q.softmax_initializer),
            ),
        }

    def _make_exception_dict(self):
        # FL8 changes the budget, while both endpoints still start at init_bit.
        q = self.cfg.quant
        bits = self.cfg.bitselection.init_bit
        layers = getattr(self.cfg.model, self.cfg.model.name.replace(".", "_"))
        common = dict(
            w_num_bits=bits, x_num_bits=bits,
            w_quantizer=self._get_quantizer(q.w_first_last_quantizer),
            x_quantizer=self._get_quantizer(q.x_first_last_quantizer),
            w_initializer=self._get_initializer(q.w_first_last_initializer),
            x_initializer=self._get_initializer(q.x_first_last_initializer),
            x_initializer_act=q.x_initializer_act,
            w_initializer_search_mode=q.w_initializer_search_mode,
            x_initializer_search_mode=q.x_initializer_search_mode,
            w_grad_scale_mode=q.w_first_last_grad_scale_mode, x_grad_scale_mode=q.x_first_last_grad_scale_mode,
            w_qmode=q.w_first_last_qmode, x_qmode=q.x_first_last_qmode,
            act_quant_place=q.act_quant_place,
        )
        return {
            layers.first_layer: partial(Q.QConv2d, **common, first_layer=True,
                                        w_bias=q.w_first_bias, x_bias=q.x_first_bias),
            layers.last_layer: partial(Q.QLinear, **common, first_layer=False,
                                       w_bias=q.w_last_bias, x_bias=q.x_last_bias),
        }

    def setup_model(self):
        dataset_cfg = self.cfg.dataset
        model_cfg = self.cfg.model
        device = self.cfg.device

        net = create_model(model_cfg.name, dataset_cfg.name, model_cfg.pre_trained)

        if model_cfg.bn_foldings:
            logger.info("==> Folding Batch normalization ..")
            ptq_utils.search_fold_and_remove_bn(net)

        logger.info(net)

        logger.info("==> Replacing model parameters ..")
        replacement_dict = self._make_replacement_dict()
        exception_dict = self._make_exception_dict()

        net = module_utils.replace_module(net, replacement_dict=replacement_dict, exception_dict=exception_dict)
        self.net = net.to(device)
        logger.info(self.net)
        logger.info(f"Number of learnable parameters: {sum(p.numel() for p in self.net.parameters() if p.requires_grad) / 1e6}M")

    def setup_teacher_model(self):
        dataset_cfg = self.cfg.dataset
        model_cfg = self.cfg.model
        device = self.cfg.device

        teacher_net = create_model(model_cfg.name, dataset_cfg.name, model_cfg.pre_trained)
        teacher_net = teacher_net.to(device)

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

    def evaluate_both_modes(self, evaluation_mode, stage_label, track_loss=False):
        cfg = self.cfg
        # Both quantizers round identically in the two historical evaluation passes.
        for mode_name in ('soft', 'hard'):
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

    def create_problem_for_block(self, module_name, module, bit_candidates, original_num_bits,
                                 original_total_loss, data, layers_info_dict, scale_bias_dict, epsilon):
        resources = []
        values = []
        parameters = []
        cfg = self.cfg
        device = cfg.device
        for bit in bit_candidates:
            if bit == original_num_bits:
                delta_q = 0.0
            else:
                with torch.no_grad():
                    bit_opt.set_bits_and_rescale(cfg, module, module_name, bit, scale_bias_dict)
                    logger.info(f"block: {module_name}, bits: {bit}, original_bit: {original_num_bits}, epsilon: {epsilon}")

                    if cfg.bitselection.update_scale:
                        bit_opt.change_init_state(module, False, device)
                        bit_opt.reset_init_Qparams(module)
                        if cfg.bitselection.RepQ_opt:
                            leftover = ptq_utils.set_channel_wise_after_ln(self.net)
                            module_utils.stepsize_init(self.net, data, device, max_epochs=1, num_batches=cfg.dataset.calib_size)
                            ptq_utils.set_repQreparam(self.net)

                        module_utils.stepsize_init(self.net, data, device, max_epochs=1, num_batches=cfg.dataset.calib_size)
                    delta_q = bit_opt.calculate_delta_q(cfg, self.net, data, self.criterion, original_total_loss)
            resource = bit_opt.calculate_resource(cfg, module_name, module, layers_info_dict, bit)

            values.append(delta_q)
            resources.append(resource)
            parameters.append(bit)
        torch.set_grad_enabled(False)

        return resources, values, parameters

    def create_problem_from_cached_data(self, cfg, net, cached_data, bit_candidates_list,
                                        target_blocks, layers_info_dict, scale_bias_dict):
        problem = []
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
                block_name, block_module, bit_candidates_list[i], original_num_bits,
                original_total_loss, cached_data, layers_info_dict, scale_bias_dict, epsilon,
            )
            bit_opt.set_bits_and_rescale(cfg, block_module, block_name, original_num_bits, self.scale_bias_dict)
            problem.append({
                "name": f"{block_name}",
                "original_num_bits": original_num_bits,
                "param":    parameters,
                "resource": resources,
                "value":    np.array(values)
            })
        return problem

    def run_bit_selection(self):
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

        resource_constraint = self.resource_constraint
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

            search_method = cfg.bitselection.search_method if epoch != 0 else cfg.bitselection.search_method_first_epoch
            sweep_list = list(cfg.bitselection.sweep_list) if epoch != 0 else list(cfg.bitselection.sweep_list_first_epoch)
            # Try all targets before bounding the number of updates.
            sweep_list.insert(0, len(self.target_blocks_in_bit_selection))
            logger.info(f"epoch={epoch}, search_method={search_method}, recloss_opt=False, sweep_list={sweep_list}")
            best_net = deepcopy(self.net)

            bit_candidates_list = bit_opt.make_bit_candidates_list(
                cfg, self.target_blocks_in_bit_selection, search_method, epoch
            )

            step_resource = resource_constraint

            cached_data_batches = bit_opt.cache_input_batches(dataset_bit_selection, device, keep_gpu=True)
            total_problem = self.create_problem_from_cached_data(
                cfg, self.net, cached_data_batches, bit_candidates_list,
                self.target_blocks_in_bit_selection, layers_info_dict, self.scale_bias_dict,
            )
            logger.info(f'problem={total_problem}')
            # Compare later epochs against the measured loss of the current allocation.
            best_loss = float('inf') if epoch ==0 else self.original_total_loss
            best_update_size = 0
            best_combination_list = original_list

            for update_size in sweep_list:
                ILP_loss, resource, combination_list = solver.mip_update_blocks(total_problem, step_resource, original_list, update_size)

                combination = {}
                for i, block in enumerate(self.target_blocks_in_bit_selection):
                    combination[block] = combination_list[i]

                bit_opt.change_bitsets_in_target_blocks(self.target_blocks_in_bit_selection, combination_list, cfg)
                bit_opt.rescale_stepsize_in_target_blocks(self.target_blocks_in_bit_selection, self.scale_bias_dict, cfg)

                if cfg.bitselection.update_scale:
                    bit_opt.change_init_state_in_target_blocks(self.target_blocks_in_bit_selection, False, device)
                    bit_opt.reset_init_Qparams_in_target_blocks(self.target_blocks_in_bit_selection)
                    if cfg.bitselection.RepQ_opt:
                        # set channel_wise after layer norm for RepQ optimization
                        leftover = ptq_utils.set_channel_wise_after_ln(self.net)
                        module_utils.stepsize_init(self.net, dataset_bit_selection, device, max_epochs=1, num_batches=cfg.dataset.calib_size)
                        ptq_utils.set_repQreparam(self.net)
                    module_utils.stepsize_init(self.net, dataset_bit_selection, device, max_epochs=1, num_batches=cfg.model.init_num)
                    bit_opt.replace_scale_bias_dict_in_target_blocks(self.scale_bias_dict, self.target_blocks_in_bit_selection, cfg)

                total_val_loss = 0
                for val_inputs, val_labels in cached_data_batches:
                    val_outputs = self.net(val_inputs)
                    val_loss, _ = self.criterion(val_outputs, val_labels, val_inputs)
                    total_val_loss += val_loss
                total_val_loss = total_val_loss / len(cached_data_batches)

                ratio = _loss_change_ratio(ILP_loss, total_val_loss - self.original_total_loss)
                logger.info(f'update_size={update_size}, ILP_loss:{ILP_loss}, new_total_loss(total_val_loss): {total_val_loss},  original_total_loss:{self.original_total_loss},ratio={ratio}, best_loss={best_loss}')
                logger.info(f'combination={combination}, resource={resource}, resource_constraint={step_resource}')
                if eval_during_search:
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

        logger.info(f'net after bit selection: {self.net}')
        self.evaluate_both_modes(train_mode, "after bit selection", track_loss=True)
        logger.info(f'ILP_loss:{ILP_loss}, new_total_loss: {self.track_loss},  original_total_loss:{self.original_total_loss}')
        logger.info(f'ratio of loss increase after bit selection: {_loss_change_ratio(ILP_loss, self.track_loss - self.original_total_loss)}')
        self.evaluate_both_modes("test", "after bit selection", track_loss=False)

        logger.info('implemented bit selection')
        return search_s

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
            # RepQ calibration evaluates the student against the teacher.
            self.setup_teacher_model()
            self.setup_criterion()
            if self.cfg.quant.reparametrization == 'RepQtrick':
                self.set_RepQreparam(self.net,  self.dataloader['train_noaug'], make_scale_bias=True)
            if self.cfg.ddp:
                self.setup_ddp()
            scale_bias_dict = load_model_state.make_scale_bias(self.net)
            load_model_state.save_scale_bias(scale_bias_dict, bit, cfg)
            self.net = None  # Release the model.

        # Restore and freeze the original configuration.
        cfg.merge_from_other_cfg(default_cfg)
        cfg.freeze()
