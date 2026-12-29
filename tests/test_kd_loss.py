"""Check each distillation loss with a common set of CPU inputs."""
import unittest

import torch
from torch.nn import functional as F

from cnn.src.utils.loss_utils import KDLoss as CNNLoss
from dinov3.src.utils.loss_utils import KDLoss as DINOv3Loss
from vit.adalog.src.utils.loss_utils import KDLoss as AdaLogLoss
from vit.repq.src.utils.loss_utils import KDLoss as RepQLoss


LOSSES = (CNNLoss, DINOv3Loss, AdaLogLoss, RepQLoss)


class TestKDLoss(unittest.TestCase):
    def test_soft_targets_and_student_gradient(self):
        inputs = torch.tensor([[1., 5., -2.], [0., 2., 3.]], dtype=torch.float64)
        teacher = torch.nn.Softsign()
        probabilities = teacher(inputs).softmax(dim=1)
        labels = torch.tensor([0, 1])
        for loss in LOSSES:
            for reduction in ("mean", "sum"):
                with self.subTest(module=loss.__module__, reduction=reduction):
                    logits = inputs.flip(1).requires_grad_()
                    reference = 0.75 * F.cross_entropy(logits, probabilities, reduction=reduction)
                    criterion = loss(teacher, weighting=0.75, reduction=reduction)
                    actual = criterion(logits, labels, inputs)
                    torch.testing.assert_close(actual, reference)
                    torch.testing.assert_close(
                        torch.autograd.grad(actual, logits)[0],
                        torch.autograd.grad(reference, logits)[0],
                    )

    def test_rejects_trainable_teacher_outputs(self):
        inputs = torch.zeros(2, 3)
        for loss in LOSSES:
            with self.subTest(module=loss.__module__), self.assertRaises(ValueError):
                loss(torch.nn.Linear(3, 3))(inputs, None, inputs)

    def test_rejects_broadcasting_between_examples(self):
        for loss in LOSSES:
            with self.subTest(module=loss.__module__), self.assertRaises(ValueError):
                loss(torch.nn.Identity())(torch.zeros(2, 3), None, torch.zeros(1, 3))
