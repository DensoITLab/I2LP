from dataclasses import dataclass

import torch
import torch.nn as nn

import logging
logger = logging.getLogger('I2LP.loss_utils')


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
