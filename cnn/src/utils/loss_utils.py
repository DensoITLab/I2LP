from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from ..quantizer import module_quantization as Q

import logging
logger = logging.getLogger('I2LP.loss_utils')

def lp_loss(input, target, p=2.0):
    """
    Compute the Lp loss between input and target.
    Returns:
        torch.Tensor: The computed Lp loss.
    """
    return (input - target).abs().pow(p).sum(1).mean()

def calculate_positive_l1(scale):
    l1 = torch.sum(torch.abs(F.relu(scale)))
    return l1

class Multiple_Loss:
    def __init__(self, loss_dict):
        self.loss_dict = loss_dict

    def __call__(self, prediction, target, *args, **kwargs):
        losses = {}
        total_loss = 0
        for loss_name, loss_fn in self.loss_dict.items():
            if loss_name == "task_loss":
                if isinstance(loss_fn, nn.CrossEntropyLoss):
                    losses[loss_name] = loss_fn(prediction, target)
                else:
                    losses[loss_name] = loss_fn(prediction, target, *args)
            else:
                losses[loss_name] = loss_fn(prediction, target, *args, **kwargs)
            total_loss += losses[loss_name]
        return total_loss, losses

class LpLoss:
    def __init__(self, model, weighting=1.0, p=2.0, last_act=None):
        """
        Calculates Lp
        """
        self.model = model
        self.weighting = weighting
        self.p = p
        self.last_act = last_act

    def __call__(self, prediction, target, *args, **kwargs):
        if self.last_act == "relu":
            prediction = F.relu(prediction)
            target = F.relu(target)
        elif self.last_act == "relu6":
            prediction = F.relu6(prediction)
            target = F.relu6(target)
        elif self.last_act == "sigmoid":
            prediction = torch.sigmoid(prediction)
            target = torch.sigmoid(target)
        elif self.last_act == "gelu":
            prediction = F.gelu(prediction)
            target = F.gelu(target)
        loss = lp_loss(prediction, target, self.p)

        return loss * self.weighting

class L1Loss:
    def __init__(self, model, weighting=1.0):
        """
        Calculates L1 loss for step sizes in a given quantized model.
        """
        self.model = model
        self.weighting = weighting

    def __call__(self, *args, **kwargs):
        total_L1_loss = 0
        for name, m in self.model.named_modules():
            if type(m) in (Q.QLinear, Q.QConv2d):
                if name not in ['features.init_block', 'output', 'features.init_block.conv']:
                    x_scale = m.x_scale
                    w_scale = m.w_scale
                    total_L1_loss += calculate_positive_l1(x_scale)
                    total_L1_loss += calculate_positive_l1(w_scale)
        return total_L1_loss * self.weighting

@dataclass(eq=False)
class KDLoss:
    """Cross-entropy between a frozen teacher's probabilities and student logits."""

    teacher_model: nn.Module
    weighting: float = 1.0
    reduction: str = "mean"

    def __call__(self, student_output, target, inputs, *args, **kwargs):
        logits = self.teacher_model(inputs)
        if logits.requires_grad:
            raise ValueError("KDLoss requires a frozen teacher.")
        if logits.ndim != 2 or logits.shape != student_output.shape:
            raise ValueError("Teacher and student logits must have matching [batch, classes] shapes.")

        # Reduce over classes first to preserve the search's per-example dot products.
        losses = -torch.einsum("nc,nc->n", logits.softmax(1), student_output.log_softmax(1))
        batch_loss = losses.mean() if self.reduction == "mean" else losses.sum()
        return self.weighting * batch_loss


class SofttoHardLoss:
    def __init__(self, model, weighting=1.0, beta = 1.0, device=None):
        """
        Calculates the loss to be close to binary value (0 or 1).
        The loss is given by Adaround paper:  Up or Down? Adaptive Rounding for Post-Training Quantization ICML2020
        """
        self.model = model
        self.weighting = weighting
        self.beta = beta
        self.device = device

    def __call__(self, *args, **kwargs):
        total_sth_loss = torch.tensor(0.0).to(self.device)
        count = 0
        layer = kwargs.get('layer', None)
        if layer is not None:
            for name, m in layer.named_modules():
                if hasattr(m, 'get_sigmoid'):
                    sigmoid_vals = m.get_sigmoid()
                    total_sth_loss += (1 - ((sigmoid_vals - .5).abs() * 2).pow(self.beta)).sum()
                    count += 1
        else:
            for name, m in self.model.named_modules():
                if hasattr(m, 'get_sigmoid'):
                    sigmoid_vals = m.get_sigmoid()
                    logger.info(f"sigmoid_vals: {sigmoid_vals}")
                    total_sth_loss += (1 - ((sigmoid_vals - .5).abs() * 2).pow(self.beta)).sum()
                    count += 1
        return total_sth_loss * self.weighting
