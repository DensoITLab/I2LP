"""Check timing arithmetic and CUDA boundaries without using a GPU."""
import logging
import unittest
from unittest.mock import Mock, patch

import torch

from cnn.src.utils import train_utils as cnn
from dinov3.src.utils import train_utils as dinov3
from vit.adalog.src.utils import train_utils as adalog
from vit.repq.src.utils import train_utils as repq


class TestBitSelectionTimer(unittest.TestCase):
    def test_evaluation_preserves_search_rng(self):
        for utils in (cnn, dinov3, adalog, repq):
            with self.subTest(module=utils.__name__), torch.random.fork_rng(devices=[]):
                timer = utils.BitSelectionTimer("cpu")
                loader = torch.utils.data.DataLoader([0], shuffle=False)
                before = torch.get_rng_state()
                with timer.exclude_evaluation():
                    next(iter(loader))
                self.assertTrue(torch.equal(before, torch.get_rng_state()))

    def test_multiple_evaluations(self):
        for utils in (cnn, dinov3, adalog, repq):
            with self.subTest(module=utils.__name__), patch.object(
                utils, "perf_counter", side_effect=[10, 12, 15, 16, 20, 25]
            ), patch.object(torch.cuda, "synchronize") as sync:
                timer = utils.BitSelectionTimer("cpu")
                with timer.exclude_evaluation():
                    pass
                with timer.exclude_evaluation():
                    pass
                with self.assertLogs("timing") as logs:
                    search_s = timer.log(logging.getLogger("timing"))
                self.assertEqual(search_s, 8)
                self.assertIn("wall_s=15.000000 val_test_s=7.000000 search_s=8.000000 "
                              "val_test_calls=2", logs.output[0])
                sync.assert_not_called()

    def test_no_evaluations_and_cuda_boundaries(self):
        for utils in (cnn, dinov3, adalog, repq):
            events = []
            device = torch.device("cuda:1")
            with self.subTest(module=utils.__name__), patch.object(
                utils, "perf_counter", side_effect=lambda: events.append("clock") or len(events)
            ), patch.object(torch.cuda, "synchronize", side_effect=events.append):
                timer = utils.BitSelectionTimer(device)
                logger = Mock()
                self.assertEqual(timer.log(logger), 2)
                self.assertEqual(logger.info.call_args.args[1:], (2, 0, 2, 0))
                self.assertEqual(events, [device, "clock"] * 2)
                events.clear()
                timer = utils.BitSelectionTimer(device)
                with timer.exclude_evaluation():
                    pass
                timer.log(logger)
                self.assertEqual(events, [device, "clock"] * 4)
                self.assertEqual(logger.info.call_args.args[1:], (6, 2, 4, 1))
