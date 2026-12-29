"""Offline checks shared by all four implementations."""
from pathlib import Path
import random
import unittest
from unittest.mock import patch

import numpy as np
import torch
import yaml

from cnn.src.utils import engine as cnn
from dinov3.src.utils import engine as dinov3
from vit.adalog.src.utils import engine as adalog
from vit.repq.src.utils import engine as repq


ROOT = Path(__file__).resolve().parents[1]
PROJECTS = ("cnn", "dinov3", "vit/adalog", "vit/repq")


class TestConfig(unittest.TestCase):
    def test_unique_yaml_keys(self):
        # Check each mapping before YAML loading silently replaces earlier keys.
        # Overrides between a base file and its child remain valid.
        def check(node):
            if isinstance(node, yaml.MappingNode):
                seen = {}
                for key, child in node.value:
                    line = key.start_mark.line + 1
                    self.assertNotIn(key.value, seen,
                                     f"Duplicate {key.value!r} on lines {seen.get(key.value)} and {line}")
                    seen[key.value] = line
                    check(child)
            elif isinstance(node, yaml.SequenceNode):
                for child in node.value:
                    check(child)

        for project in PROJECTS:
            files = sorted((ROOT / project / "yaml_configs").rglob("*.yaml"))
            self.assertTrue(files, project)
            for path in files:
                with self.subTest(path=path.relative_to(ROOT)):
                    check(yaml.compose(path.read_text(encoding="utf-8"), Loader=yaml.SafeLoader))

    def test_seed_and_cudnn_flags(self):
        self.addCleanup(random.setstate, random.getstate())
        self.addCleanup(np.random.set_state, np.random.get_state())
        for engine in (cnn, dinov3, adalog, repq):
            with self.subTest(module=engine.__name__), torch.random.fork_rng(devices=[]), \
                 torch.backends.cudnn.flags(), patch.object(torch, "use_deterministic_algorithms") as strict:
                samples = []
                for deterministic in (True, False):
                    engine.set_seed(1, deterministic)
                    self.assertIs(torch.use_deterministic_algorithms, strict)
                    strict.assert_not_called()
                    self.assertEqual(torch.backends.cudnn.deterministic, deterministic)
                    self.assertEqual(torch.backends.cudnn.benchmark, not deterministic)
                    samples.append((random.random(), np.random.random(), torch.rand(3).tolist()))
                self.assertEqual(samples[0], samples[1])
