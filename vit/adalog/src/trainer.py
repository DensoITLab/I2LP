import logging
import os
from copy import deepcopy
from functools import partial

import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.layers import convert_sync_batchnorm
from torch.nn.parallel import DistributedDataParallel as DDP
from tqdm import tqdm

from . import datasets
from .initializer import INITIALISER_REGISTRY
from .models import create_model
from .quantizer import QUANTIZER_REGISTRY, module_quantization as Q
from .utils import (
    adalog_bit_selection, adalog_calibrator, ddp_utils, loss_utils,
    module_utils, ptq_utils, solver, train_utils,
)

logger = logging.getLogger('I2LP.trainer')
Attention = ptq_utils.resolve_timm_attention()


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
        if self.cfg.criterion.task_loss != "KDLoss":
            raise ValueError("The Table 2 search requires KDLoss.")
        self.criterion = loss_utils.Multiple_Loss({
            "task_loss": loss_utils.KDLoss(self.teacher_net, weighting=1.0),
        })

    def setup_dataloader(self):
        if self.cfg.bitselection.dataset_augmentation:
            raise ValueError("Table 2 uses fixed calibration images without augmentation.")
        self.dataloader = datasets.setup_dataloader(self.cfg.dataset, ddp=self.cfg.ddp)

    def setup_ddp(self):
        logger.info(f"Let's use {torch.cuda.device_count()}GPUs per node!")
        # Convert BatchNorm to SyncBatchNorm.
        self.net = convert_sync_batchnorm(self.net)
        self.net = DDP(self.net, device_ids=[self.local_rank])

    def initialize(self):
        logger.info(f'==> Preparing  {self.cfg.dataset.name}..')
        self.setup_model()
        self.setup_teacher_model()
        self.setup_criterion()
        init_bit = int(self.cfg.bitselection.init_bit)
        initial_bank = adalog_bit_selection.load_candidate_bank(
            init_bit, self.cfg
        )
        initial_targets = (
            adalog_bit_selection.build_layer_targets(
                self.net,
                self.cfg.bitselection.adalog_attention_groups,
            )
        )
        adalog_bit_selection.validate_candidate_banks(
            initial_targets,
            {init_bit: initial_bank},
            [init_bit],
        )
        adalog_bit_selection.apply_candidate_bank(
            self.net, initial_bank
        )
        logger.info(
            "Restored initial %dbit AdaLog model from the calibrated "
            "candidate bank; skipped duplicate raw calibration.",
            init_bit,
        )
        if self.cfg.ddp:
            self.setup_ddp()
        self.adalog_targets = (
            adalog_bit_selection.build_layer_targets(
                self.net,
                self.cfg.bitselection.adalog_attention_groups,
            )
        )
        resource_method = (
            self.cfg.bitselection.resource_method.lower()
        )
        if resource_method == "memory":
            default_resource_constraint = (
                adalog_bit_selection.uniform_resource_constraint(
                    self.adalog_targets,
                    self.cfg.bitselection.resource_bit,
                    resource_method,
                )
            )
            self.resource_constraint = (
                default_resource_constraint
                if self.cfg.bitselection.resource_constraint is None
                else int(self.cfg.bitselection.resource_constraint)
            )
        else:
            # Target MACs are profiled on the already cached selection
            # input in run_adalog_global_bit_selection.
            self.resource_constraint = (
                None
                if self.cfg.bitselection.resource_constraint is None
                else int(self.cfg.bitselection.resource_constraint)
            )
        logger.info(
            "AdaLog layer-wise targets (%s): %s",
            self.cfg.bitselection.adalog_attention_groups,
            [target.key for target in self.adalog_targets],
        )
        if self.resource_constraint is None:
            logger.info(
                "AdaLog BOP constraint will be computed after "
                "per-target MAC profiling."
            )
        else:
            logger.info(
                "AdaLog %s resource constraint: %d",
                self.cfg.bitselection.resource_method,
                self.resource_constraint,
            )
        self.evaluate_both_modes('train_noaug', "after initialization")
        self.evaluate_both_modes("test", "after initialization")

    def set_RepQreparam(self, net, dataloader, make_scale_bias=False):
        model_cfg = self.cfg.model
        device = self.cfg.device
        calibration_mode = self.cfg.quant.calibration_mode
        if calibration_mode != "adalog_raw":
            raise ValueError("The Table 2 search requires adalog_raw calibration.")
        w_candidate_selection = (
            self.cfg.quant.w_initializer_candidate_selection
        )
        x_candidate_selection = (
            self.cfg.quant.x_initializer_candidate_selection
        )
        supported_selections = {"input_mse", "output_mse_fpcs"}
        for name, value in (
            ("w_initializer_candidate_selection", w_candidate_selection),
            ("x_initializer_candidate_selection", x_candidate_selection),
        ):
            if value not in supported_selections:
                raise ValueError(
                    f"quant.{name} must be one of "
                    f"{sorted(supported_selections)}, got {value!r}"
                )
        if w_candidate_selection != x_candidate_selection:
            raise ValueError(
                "AdaLog raw output-aware calibration currently requires "
                "matching weight and activation candidate-selection "
                "modes."
            )
        output_search = {
            "enabled": (
                w_candidate_selection == "output_mse_fpcs"
            ),
            "eq_n": self.cfg.quant.adalog_eq_n,
            "search_rounds": self.cfg.quant.adalog_search_rounds,
            "fpcs_steps": self.cfg.quant.adalog_fpcs_steps,
            "fpcs_width": self.cfg.quant.adalog_fpcs_width,
            "parallel_candidates": (
                self.cfg.quant.adalog_parallel_candidates
            ),
            "calibration_batch_size": (
                self.cfg.quant.adalog_calibration_batch_size
            ),
            "post_gelu_base_candidates": (
                self.cfg.quant.adalog_post_gelu_base_candidates
            ),
            "post_gelu_scale_candidates": (
                self.cfg.quant.adalog_post_gelu_scale_candidates
            ),
            "post_gelu_fpcs_width": (
                self.cfg.quant.adalog_post_gelu_fpcs_width
            ),
        }
        calibrator = adalog_calibrator.AdaLogRawCalibrator(
            net,
            dataloader,
            device,
            num_batches=model_cfg.init_num,
            reparameterize=True,
            output_search=output_search,
        )
        summary = calibrator.calibrate()
        logger.info(
            "Finished AdaLog raw module-wise calibration: %s",
            summary,
        )
        logger.info(f"after AdaLog raw module-wise calibration {net}")
        if not make_scale_bias:
            self.evaluate_both_modes(
                "train_noaug",
                "after AdaLog raw module-wise calibration",
            )
            self.evaluate_both_modes(
                "test",
                "after AdaLog raw module-wise calibration",
            )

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
        x_num_bits = w_num_bits = self.cfg.bitselection.init_bit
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
                            Attention: partial(Q.QAttention,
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
                                                attention_qkv_qmode=quant_cfg.attention_qkv_qmode,
                                                act_quant_place=quant_cfg.act_quant_place,
                                                reparm_trick=quant_cfg.reparametrization),
                            }
        return replacement_dict

    def _make_exception_dict(self):
        quant_cfg = self.cfg.quant
        model_cfg = self.cfg.model
        model_name = model_cfg.name
        # The AdaLog global search only owns qkv/proj/fc1/fc2.  Patch
        # embedding and classifier head retain the explicit YAML bits.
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
            specific_x_num_bits = specific_w_num_bits = self.cfg.bitselection.init_bit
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

        if model_cfg.ln_foldings:
            logger.info("==> Folding Layer normalization ..")
            ptq_utils.search_fold_and_disable_ln_affine(net)

        logger.info(net)

        logger.info("==> Replacing model parameters ..")
        replacement_dict = self._make_replacement_dict()
        exception_dict = self._make_exception_dict()

        net = module_utils.replace_module(net, replacement_dict=replacement_dict, exception_dict=exception_dict)
        net = net.to(device)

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

        if model_cfg.ln_foldings:
            logger.info("==> Folding Layer normalization of teacher model ..")
            ptq_utils.search_fold_and_disable_ln_affine(teacher_net)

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
        # Preserve the two evaluation passes and log labels of the recorded runs.
        # Neither LSQ nor AdaLog changes rounding between passes.
        for mode_name in ("soft", "hard"):
            avg_meter = self.run_evaluation(self.net, self.dataloader, self.criterion,
                                            evaluation_mode,
                                            not (cfg.verbose and self.global_rank == 0),
                                            cfg.device, cfg.ddp, track_loss=track_loss)
            if cfg.device != 'cpu':
                torch.cuda.synchronize()
            state_txt = avg_meter.avg_state_txt(f"{evaluation_mode} {stage_label} @ {mode_name} mode: ")
            logger.info(state_txt)
            if track_loss:
                self.track_loss =  avg_meter.state_dict["total_loss"]
                self.track_acc = avg_meter.state_dict["top1_acc"]
                logger.info(f'info track loss{self.track_loss}')

    @torch.no_grad()
    def _prepare_adalog_selection_cache(self, dataloader):
        """Cache fixed selection inputs and, for pure KD, teacher probabilities."""
        task_loss = self.criterion.loss_dict.get("task_loss")
        cache_teacher = (
            len(self.criterion.loss_dict) == 1
            and isinstance(task_loss, loss_utils.KDLoss)
            and task_loss.reduction == "mean"
        )
        self._adalog_kd_weighting = (
            float(task_loss.weighting) if cache_teacher else 1.0
        )
        cached = []
        for inputs, labels in dataloader:
            inputs = inputs.to(self.cfg.device, non_blocking=True)
            labels = labels.to(self.cfg.device, non_blocking=True)
            teacher_prob = None
            if cache_teacher:
                teacher_prob = F.softmax(
                    self.teacher_net(inputs), dim=1
                ).detach()
            cached.append((inputs, labels, teacher_prob))
        if not cached:
            raise RuntimeError("AdaLog bit-selection dataloader is empty.")
        logger.info(
            "Cached %d batch(es), %d sample(s), for AdaLog global search%s",
            len(cached),
            sum(inputs.shape[0] for inputs, _, _ in cached),
            " with teacher probabilities" if cache_teacher else "",
        )
        return cached

    @torch.no_grad()
    def _adalog_selection_loss(self, cached_data):
        total_loss = 0.0
        total_samples = 0
        for inputs, labels, teacher_prob in cached_data:
            outputs = self.net(inputs)
            if teacher_prob is not None:
                loss = -(
                    teacher_prob * F.log_softmax(outputs, dim=1)
                ).sum(dim=1).mean() * self._adalog_kd_weighting
            else:
                loss, _ = self.criterion(outputs, labels, inputs)
            batch_size = inputs.shape[0]
            total_loss += float(loss.item()) * batch_size
            total_samples += batch_size
        return total_loss / total_samples

    @torch.no_grad()
    def _measure_adalog_candidate_deltas(
        self,
        targets,
        banks,
        bits,
        cached_data,
        baseline_loss,
    ):
        """Globally re-score every 2--8 bit candidate in the current context."""
        current_packages = {
            target.key: adalog_bit_selection.snapshot_target(target)
            for target in targets
        }
        deltas = {}
        for target in targets:
            current_bit = adalog_bit_selection.get_target_bit(target)
            target_deltas = {}
            for bit in bits:
                if bit == current_bit:
                    delta = 0.0
                else:
                    package = (
                        adalog_bit_selection.candidate_package_for_target(
                            target, banks[bit]
                        )
                    )
                    try:
                        adalog_bit_selection.apply_target_package(
                            target, package
                        )
                        candidate_loss = self._adalog_selection_loss(
                            cached_data
                        )
                    finally:
                        adalog_bit_selection.apply_target_package(
                            target, current_packages[target.key]
                        )
                    delta = candidate_loss - baseline_loss
                target_deltas[bit] = float(delta)
                logger.info(
                    "AdaLog candidate: layer=%s current=%d candidate=%d "
                    "delta_kd=%.9f",
                    target.key,
                    current_bit,
                    bit,
                    delta,
                )
            deltas[target.key] = target_deltas
        return deltas, current_packages

    @torch.no_grad()
    def _rebuild_selected_adalog_model(self, allocation):
        """Rebuild from FP and run one mixed-bit AdaLog raw calibration."""
        logger.info(
            "Rebuilding selected mixed-bit model from FP checkpoint: %s",
            allocation,
        )
        self.net = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        self.setup_model()
        targets = adalog_bit_selection.build_layer_targets(
            self.net,
            self.cfg.bitselection.adalog_attention_groups,
        )
        if len(targets) != len(allocation):
            raise RuntimeError(
                f"Selected allocation has {len(allocation)} entries, "
                f"but rebuilt model has {len(targets)} targets."
            )
        for target, bit in zip(targets, allocation):
            adalog_bit_selection.set_target_bit(target, int(bit))

        self.set_RepQreparam(
            self.net,
            self.dataloader["train_noaug"],
            make_scale_bias=True,
        )
        if self.cfg.ddp:
            self.setup_ddp()
        self.adalog_targets = (
            adalog_bit_selection.build_layer_targets(
                self.net,
                self.cfg.bitselection.adalog_attention_groups,
            )
        )
        logger.info(
            "Finished final mixed-bit AdaLog raw calibration: %s",
            {
                target.key: adalog_bit_selection.get_target_bit(target)
                for target in self.adalog_targets
            },
        )

    @torch.no_grad()
    def run_adalog_global_bit_selection(self):
        """Run full-candidate layer-wise AdaLog search without recalibration."""
        cfg = self.cfg
        if (
            torch.distributed.is_available()
            and torch.distributed.is_initialized()
            and torch.distributed.get_world_size() > 1
        ):
            raise NotImplementedError(
                "AdaLog global bit selection currently requires one process. "
                "Use torchrun --nproc_per_node=1."
            )
        bits = sorted({int(bit) for bit in cfg.bitselection.bit_list})
        if not bits:
            raise ValueError("bitselection.bit_list must not be empty.")
        if cfg.quant.calibration_mode != "adalog_raw":
            raise ValueError(
                "AdaLog global search requires "
                "quant.calibration_mode='adalog_raw'."
            )
        if not (cfg.bitselection.var_x and cfg.bitselection.var_w):
            raise ValueError(
                "AdaLog global search currently requires var_x=True and "
                "var_w=True."
            )

        targets = adalog_bit_selection.build_layer_targets(
            self.net,
            cfg.bitselection.adalog_attention_groups,
        )
        banks = {
            bit: adalog_bit_selection.load_candidate_bank(bit, cfg)
            for bit in bits
        }
        adalog_bit_selection.validate_candidate_banks(
            targets, banks, bits
        )
        self.adalog_targets = targets

        train_mode = (
            "train"
            if cfg.bitselection.dataset_augmentation
            else "train_noaug"
        )
        cached_data = self._prepare_adalog_selection_cache(
            self.dataloader[train_mode]
        )
        resource_method = cfg.bitselection.resource_method
        target_macs = None
        if resource_method.lower() == "bops":
            target_macs = adalog_bit_selection.profile_target_macs(
                self.net,
                targets,
                cached_data[0][0],
            )
            logger.info("AdaLog target MACs: %s", target_macs)
        default_resource_constraint = (
            adalog_bit_selection.uniform_resource_constraint(
                targets,
                cfg.bitselection.resource_bit,
                resource_method,
                target_macs,
            )
        )
        resource_constraint = (
            default_resource_constraint
            if cfg.bitselection.resource_constraint is None
            else int(cfg.bitselection.resource_constraint)
        )
        minimum_resource = (
            adalog_bit_selection.uniform_resource_constraint(
                targets,
                min(bits),
                resource_method,
                target_macs,
            )
        )
        if resource_constraint < minimum_resource:
            raise ValueError(
                "AdaLog resource constraint is infeasible: "
                f"{resource_constraint} < minimum {minimum_resource}."
            )
        logger.info(
            "AdaLog global search: candidates=%s, targets=%d, "
            "resource_method=%s uniform_budget_bit=%d constraint=%d",
            bits,
            len(targets),
            resource_method,
            cfg.bitselection.resource_bit,
            resource_constraint,
        )

        current_allocation = [
            adalog_bit_selection.get_target_bit(target)
            for target in targets
        ]
        unsupported_current_bits = sorted(
            set(current_allocation) - set(bits)
        )
        if unsupported_current_bits:
            raise ValueError(
                "The initial allocation must use a candidate bit. "
                f"Missing from bitselection.bit_list: "
                f"{unsupported_current_bits}"
            )
        self.net.eval()
        self.teacher_net.eval()
        seen_allocations = {tuple(current_allocation)}
        eps = float(cfg.bitselection.eps)

        timer = train_utils.BitSelectionTimer(cfg.device)
        for epoch in range(cfg.bitselection.max_epochs_for_bit_selection):
            baseline_loss = self._adalog_selection_loss(cached_data)
            logger.info(
                "AdaLog global epoch=%d baseline_kd=%.9f allocation=%s",
                epoch,
                baseline_loss,
                current_allocation,
            )
            deltas, current_packages = (
                self._measure_adalog_candidate_deltas(
                    targets,
                    banks,
                    bits,
                    cached_data,
                    baseline_loss,
                )
            )
            problem = adalog_bit_selection.make_problem(
                targets,
                bits,
                deltas,
                resource_method,
                target_macs,
            )

            sweep_sizes = [len(targets)]
            sweep_sizes.extend(int(size) for size in cfg.bitselection.sweep_list)
            sweep_sizes = list(dict.fromkeys(
                max(1, min(len(targets), size))
                for size in sweep_sizes
            ))

            best_loss = baseline_loss
            best_allocation = list(current_allocation)
            best_update_size = 0
            best_ilp_loss = 0.0
            best_resource = adalog_bit_selection.allocation_resource(
                targets,
                current_allocation,
                resource_method,
                target_macs,
            )

            for update_size in sweep_sizes:
                try:
                    ilp_loss, resource, allocation = (
                        solver.mip_update_blocks(
                            problem,
                            resource_constraint,
                            current_allocation,
                            update_size,
                        )
                    )
                except ValueError as error:
                    logger.info(
                        "AdaLog sweep update_size=%d is infeasible: %s",
                        update_size,
                        error,
                    )
                    continue
                allocation = [int(bit) for bit in allocation]
                allocation_key = tuple(allocation)
                if allocation == current_allocation:
                    logger.info(
                        "AdaLog sweep update_size=%d returned the current "
                        "allocation.",
                        update_size,
                    )
                    continue
                if allocation_key in seen_allocations:
                    logger.info(
                        "AdaLog sweep update_size=%d skipped previously "
                        "visited allocation=%s",
                        update_size,
                        allocation,
                    )
                    continue

                # The full allocation loss is deterministic for the fixed
                # packages/data, so never pay to evaluate it again in a later
                # sweep or epoch, even when it was rejected.
                seen_allocations.add(allocation_key)
                try:
                    adalog_bit_selection.apply_allocation(
                        targets, allocation, banks
                    )
                    actual_loss = self._adalog_selection_loss(cached_data)
                finally:
                    adalog_bit_selection.restore_packages(
                        targets, current_packages
                    )
                logger.info(
                    "AdaLog sweep: epoch=%d update_size=%d "
                    "ilp_delta=%.9f actual_kd=%.9f resource=%d "
                    "allocation=%s",
                    epoch,
                    update_size,
                    ilp_loss,
                    actual_loss,
                    resource,
                    allocation,
                )

                if actual_loss < best_loss - eps:
                    best_loss = actual_loss
                    best_allocation = allocation
                    best_update_size = update_size
                    best_ilp_loss = ilp_loss
                    best_resource = resource

            if best_allocation == current_allocation:
                logger.info(
                    "AdaLog global search converged at epoch=%d: no "
                    "unseen allocation improved KD loss by more than %.9f.",
                    epoch,
                    eps,
                )
                break

            adalog_bit_selection.apply_allocation(
                targets, best_allocation, banks
            )
            current_allocation = best_allocation
            seen_allocations.add(tuple(current_allocation))
            logger.info(
                "Accepted AdaLog allocation: epoch=%d update_size=%d "
                "kd=%.9f ilp_delta=%.9f resource=%d allocation=%s",
                epoch,
                best_update_size,
                best_loss,
                best_ilp_loss,
                best_resource,
                current_allocation,
            )

        search_s = timer.log(logger)
        self.adalog_selected_allocation = list(current_allocation)
        self.adalog_selected_combination = {
            target.key: bit
            for target, bit in zip(targets, current_allocation)
        }
        logger.info(
            "Selected AdaLog layer-wise allocation: %s",
            self.adalog_selected_combination,
        )

        if cfg.bitselection.adalog_final_raw_calibration:
            self._rebuild_selected_adalog_model(current_allocation)
        else:
            logger.info(
                "Skipping final AdaLog raw calibration because "
                "bitselection.adalog_final_raw_calibration=False."
            )

        self.evaluate_both_modes(
            train_mode,
            "after AdaLog global bit selection",
            track_loss=True,
        )
        self.evaluate_both_modes(
            "test",
            "after AdaLog global bit selection",
            track_loss=False,
        )
        return search_s

    def setup_adalog_candidate_banks(self):
        """Calibrate and save one layer-wise candidate bank per uniform bit."""
        cfg = self.cfg
        if (
            torch.distributed.is_available()
            and torch.distributed.is_initialized()
            and torch.distributed.get_world_size() > 1
        ):
            raise NotImplementedError(
                "AdaLog global candidate generation currently requires one "
                "process. Use torchrun --nproc_per_node=1."
            )
        if cfg.quant.calibration_mode != "adalog_raw":
            raise ValueError(
                "bitselection.strategy='adalog_global' requires "
                "quant.calibration_mode='adalog_raw'"
            )
        if not (cfg.bitselection.var_x and cfg.bitselection.var_w):
            raise ValueError(
                "AdaLog global search assigns shared W/A bits to Linear "
                "targets; "
                "set bitselection.var_x=True and var_w=True."
            )
        if cfg.bitselection.adalog_attention_groups not in (
            "lampq",
            "qk_vsoftmax",
        ):
            raise ValueError(
                "bitselection.adalog_attention_groups must be 'lampq' or "
                f"'qk_vsoftmax', got "
                f"{cfg.bitselection.adalog_attention_groups!r}"
            )
        if (
            cfg.bitselection.adalog_attention_groups == "qk_vsoftmax"
            and cfg.bitselection.resource_method.lower() != "bops"
        ):
            raise ValueError(
                "qk_vsoftmax contains activation-only targets and therefore "
                "requires bitselection.resource_method='BOPs'."
            )

        default_cfg = deepcopy(cfg)
        cfg.defrost()
        try:
            for raw_bit in cfg.bitselection.bit_list:
                bit = int(raw_bit)
                filename = (
                    adalog_bit_selection.candidate_bank_file_name(bit, cfg)
                )
                if os.path.exists(filename):
                    logger.info(
                        "==> AdaLog %dbit candidate bank already exists: %s",
                        bit,
                        filename,
                    )
                    continue

                logger.info(
                    "==> Building AdaLog %dbit layer candidate bank", bit
                )
                cfg.bitselection.init_bit = bit
                self.setup_model()
                if cfg.quant.reparametrization != "RepQtrick":
                    raise ValueError(
                        "AdaLog layer candidate packages require "
                        "quant.reparametrization='RepQtrick'"
                    )
                self.set_RepQreparam(
                    self.net,
                    self.dataloader["train_noaug"],
                    make_scale_bias=True,
                )
                bank = adalog_bit_selection.make_candidate_bank(
                    self.net, bit
                )
                bank["config_signature"] = (
                    adalog_bit_selection.candidate_config_signature(cfg)
                )
                saved = adalog_bit_selection.save_candidate_bank(
                    bank, bit, cfg
                )
                logger.info(
                    "Saved AdaLog %dbit layer candidate bank: %s",
                    bit,
                    saved,
                )
                self.net = None
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        finally:
            cfg.merge_from_other_cfg(default_cfg)
            cfg.freeze()
