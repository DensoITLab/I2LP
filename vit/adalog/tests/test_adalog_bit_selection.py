import unittest
from unittest.mock import patch

import torch
import torch.nn as nn

from src import configs
from src.initializer.adalog_init import AdaLogMSE_initializer
from src.initializer.mse_init import uniMSE_initializer
from src.quantizer.module_quantization import QAttention, QLinear
from src.quantizer.nonuniform import (
    PostGeluAdaLog_quantizer,
    PostSoftmaxAdaLog_quantizer,
)
from src.quantizer.uniform.lsq import LSQ_quantizer
from src.trainer import Trainer
from src.utils import adalog_bit_selection, ptq_utils, train_utils


Attention = ptq_utils.resolve_timm_attention()


def make_qlinear(in_features, out_features, post_gelu=False):
    return QLinear(
        nn.Linear(in_features, out_features),
        w_num_bits=4,
        x_num_bits=4,
        w_quantizer=LSQ_quantizer,
        x_quantizer=(
            PostGeluAdaLog_quantizer if post_gelu else LSQ_quantizer
        ),
        w_initializer=uniMSE_initializer,
        x_initializer=(
            AdaLogMSE_initializer if post_gelu else uniMSE_initializer
        ),
        w_qmode="channel_wise",
        x_qmode="layer_wise",
        w_bias=True,
        x_bias=not post_gelu,
        x_initializer_act="straight_through",
        reparm_trick="RepQtrick",
    )


class TinyMlp(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.fc1 = make_qlinear(dim, dim * 2)
        self.fc2 = make_qlinear(dim * 2, dim, post_gelu=True)

    def forward(self, x):
        return self.fc2(torch.nn.functional.gelu(self.fc1(x)))


class TinyBlock(nn.Module):
    def __init__(self, dim=8):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = QAttention(
            Attention(dim=dim, num_heads=2),
            w_num_bits=4,
            x_num_bits=4,
            w_quantizer=LSQ_quantizer,
            x_quantizer=LSQ_quantizer,
            softmax_quantizer=PostSoftmaxAdaLog_quantizer,
            w_initializer=uniMSE_initializer,
            x_initializer=uniMSE_initializer,
            softmax_initializer=AdaLogMSE_initializer,
            w_qmode="channel_wise",
            x_qmode="layer_wise",
            attention_qkv_qmode="head_wise",
            w_bias=True,
            x_bias=True,
            x_initializer_act="straight_through",
            reparm_trick="RepQtrick",
        )
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = TinyMlp(dim)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class TinyDeiT(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList([TinyBlock()])
        self.head = make_qlinear(8, 3)

    def forward(self, x):
        return self.head(self.blocks[0](x).mean(dim=1))


class AdaLogBitSelectionTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1)
        self.model = TinyDeiT()
        self.targets = adalog_bit_selection.build_layer_targets(self.model)

    def test_timing_stops_before_final_calibration(self):
        cfg = configs.get_config().clone()
        cfg.device, cfg.ddp = "cpu", False
        cfg.quant.calibration_mode = "adalog_raw"
        cfg.bitselection.bit_list = [4]
        cfg.bitselection.sweep_list = []
        trainer = Trainer(cfg, 0, 0)
        trainer.net = self.model
        trainer.teacher_net = nn.Identity()
        trainer.dataloader = {"train_noaug": []}
        bank = adalog_bit_selection.make_candidate_bank(self.model, 4)
        times = iter([5., 17.])

        def finish(allocation):
            self.assertEqual(allocation, [4] * len(self.targets))
            self.assertIsNone(next(times, None))

        with patch.object(adalog_bit_selection, "load_candidate_bank", return_value=bank), \
             patch.object(trainer, "_prepare_adalog_selection_cache", return_value=[]), \
             patch.object(trainer, "_adalog_selection_loss", return_value=1.), \
             patch.object(trainer, "_rebuild_selected_adalog_model", side_effect=finish) as rebuild, \
             patch.object(trainer, "evaluate_both_modes") as evaluate, \
             patch.object(train_utils, "perf_counter", side_effect=times), \
             self.assertLogs("I2LP.trainer") as logs:
            search_s = trainer.run_adalog_global_bit_selection()
        self.assertEqual(search_s, 12)
        rebuild.assert_called_once()
        self.assertEqual(evaluate.call_count, 2)
        self.assertEqual(trainer.adalog_selected_allocation, [4] * len(self.targets))
        self.assertIn("AdaLog global search converged at epoch=0", "\n".join(logs.output))
        self.assertIn("wall_s=12.000000 val_test_s=0.000000 search_s=12.000000 val_test_calls=0",
                      "\n".join(logs.output))

    def test_builds_four_independent_decisions_per_block(self):
        self.assertEqual(
            [target.key for target in self.targets],
            [
                "blocks.0.attn.qkv",
                "blocks.0.attn.proj",
                "blocks.0.mlp.fc1",
                "blocks.0.mlp.fc2",
            ],
        )
        for target in self.targets:
            self.assertEqual(
                target.parameter_count,
                target.linear.weight.numel(),
            )

    def test_qkv_bit_owns_attention_matmuls_but_not_proj(self):
        qkv, proj, fc1, fc2 = self.targets

        adalog_bit_selection.set_target_bit(qkv, 2)
        self.assertEqual(qkv.linear.w_num_bits, 2)
        self.assertEqual(qkv.linear.x_num_bits, 2)
        for quantizer in (
            qkv.attention.q_quantizer,
            qkv.attention.k_quantizer,
            qkv.attention.v_quantizer,
            qkv.attention.softmax_quantizer,
        ):
            self.assertEqual(quantizer.num_bits, 2)
            self.assertEqual(quantizer.Qp, 3)
        self.assertEqual(proj.linear.x_num_bits, 4)

        adalog_bit_selection.set_target_bit(proj, 6)
        adalog_bit_selection.set_target_bit(fc1, 7)
        adalog_bit_selection.set_target_bit(fc2, 8)
        self.assertEqual(qkv.linear.x_num_bits, 2)
        self.assertEqual(proj.linear.x_num_bits, 6)
        self.assertEqual(fc1.linear.x_num_bits, 7)
        self.assertEqual(fc2.linear.x_num_bits, 8)

    def test_qk_vsoftmax_builds_six_decisions_and_changes_only_its_group(self):
        targets = adalog_bit_selection.build_layer_targets(
            self.model, "qk_vsoftmax"
        )
        self.assertEqual(
            [target.key for target in targets],
            [
                "blocks.0.attn.qkv",
                "blocks.0.attn.qk",
                "blocks.0.attn.vsoftmax",
                "blocks.0.attn.proj",
                "blocks.0.mlp.fc1",
                "blocks.0.mlp.fc2",
            ],
        )
        qkv, qk, vsoftmax, proj, _, _ = targets

        adalog_bit_selection.set_target_bit(qkv, 6)
        self.assertEqual(qkv.linear.w_num_bits, 6)
        self.assertEqual(qkv.linear.x_num_bits, 6)
        self.assertEqual(qk.attention.q_quantizer.num_bits, 4)
        self.assertEqual(qk.attention.k_quantizer.num_bits, 4)
        self.assertEqual(vsoftmax.attention.v_quantizer.num_bits, 4)
        self.assertEqual(
            vsoftmax.attention.softmax_quantizer.num_bits, 4
        )

        adalog_bit_selection.set_target_bit(qk, 2)
        self.assertEqual(qk.attention.q_quantizer.num_bits, 2)
        self.assertEqual(qk.attention.k_quantizer.num_bits, 2)
        self.assertEqual(vsoftmax.attention.v_quantizer.num_bits, 4)
        self.assertEqual(
            vsoftmax.attention.softmax_quantizer.num_bits, 4
        )

        adalog_bit_selection.set_target_bit(vsoftmax, 7)
        self.assertEqual(qk.attention.q_quantizer.num_bits, 2)
        self.assertEqual(qk.attention.k_quantizer.num_bits, 2)
        self.assertEqual(vsoftmax.attention.v_quantizer.num_bits, 7)
        self.assertEqual(
            vsoftmax.attention.softmax_quantizer.num_bits, 7
        )
        self.assertEqual(proj.linear.x_num_bits, 4)

    def test_split_targets_reuse_canonical_uniform_candidate_banks(self):
        bank4 = adalog_bit_selection.make_candidate_bank(self.model, 4)
        for target in self.targets:
            adalog_bit_selection.set_target_bit(target, 6)
        bank6 = adalog_bit_selection.make_candidate_bank(self.model, 6)

        targets = adalog_bit_selection.build_layer_targets(
            self.model, "qk_vsoftmax"
        )
        banks = {4: bank4, 6: bank6}
        allocation = [4, 6, 4, 6, 4, 6]
        adalog_bit_selection.validate_candidate_banks(
            targets, banks, [4, 6]
        )
        adalog_bit_selection.apply_allocation(
            targets, allocation, banks
        )

        self.assertEqual(
            [
                adalog_bit_selection.get_target_bit(target)
                for target in targets
            ],
            allocation,
        )

    def test_package_restores_reparameterized_norm_and_quantizers(self):
        qkv = self.targets[0]
        with torch.no_grad():
            qkv.norm.weight.fill_(1.25)
            qkv.linear.x_quantizer.scale.fill_(0.125)
            qkv.attention.q_quantizer.scale.copy_(
                torch.tensor([0.25, 0.5])
            )
            qkv.attention.softmax_quantizer.set_adalog_q(73)
        package = adalog_bit_selection.snapshot_target(qkv)

        adalog_bit_selection.set_target_bit(qkv, 7)
        with torch.no_grad():
            qkv.norm.weight.zero_()
            qkv.linear.x_quantizer.scale.fill_(9.0)
            qkv.attention.q_quantizer.scale.fill_(9.0)
            qkv.attention.softmax_quantizer.set_adalog_q(10)

        adalog_bit_selection.apply_target_package(qkv, package)

        self.assertEqual(adalog_bit_selection.get_target_bit(qkv), 4)
        torch.testing.assert_close(
            qkv.norm.weight,
            torch.full_like(qkv.norm.weight, 1.25),
        )
        torch.testing.assert_close(
            qkv.linear.x_quantizer.scale,
            torch.full_like(qkv.linear.x_quantizer.scale, 0.125),
        )
        torch.testing.assert_close(
            qkv.attention.q_quantizer.scale,
            torch.tensor([0.25, 0.5]),
        )
        self.assertEqual(
            int(qkv.attention.softmax_quantizer.q.item()),
            73,
        )

    def test_candidate_banks_swap_without_initialization(self):
        bank4 = adalog_bit_selection.make_candidate_bank(self.model, 4)
        for target in self.targets:
            adalog_bit_selection.set_target_bit(target, 6)
        bank6 = adalog_bit_selection.make_candidate_bank(self.model, 6)

        banks = {4: bank4, 6: bank6}
        allocation = [4, 6, 4, 6]
        adalog_bit_selection.validate_candidate_banks(
            self.targets, banks, [4, 6]
        )
        adalog_bit_selection.apply_allocation(
            self.targets, allocation, banks
        )

        self.assertEqual(
            [
                adalog_bit_selection.get_target_bit(target)
                for target in self.targets
            ],
            allocation,
        )

    def test_full_bank_also_restores_fixed_classifier(self):
        bank4 = adalog_bit_selection.make_candidate_bank(self.model, 4)
        adalog_bit_selection._set_qmodule_bits(self.model.head, 8, 8)
        with torch.no_grad():
            self.model.head.x_quantizer.scale.fill_(9.0)

        adalog_bit_selection.apply_candidate_bank(self.model, bank4)

        self.assertEqual(self.model.head.x_num_bits, 4)
        self.assertEqual(self.model.head.w_num_bits, 4)
        torch.testing.assert_close(
            self.model.head.x_quantizer.scale,
            bank4["fixed_modules"]["head"]["state"][
                "x_quantizer.scale"
            ],
        )

    def test_ilp_problem_uses_weight_parameter_bit_resource(self):
        bits = [2, 4, 8]
        deltas = {
            target.key: {2: 0.2, 4: 0.0, 8: -0.1}
            for target in self.targets
        }

        problem = adalog_bit_selection.make_problem(
            self.targets, bits, deltas
        )

        self.assertEqual(len(problem), 4)
        for target, item in zip(self.targets, problem):
            self.assertEqual(item["param"], bits)
            self.assertEqual(
                item["resource"],
                [target.linear.weight.numel() * bit for bit in bits],
            )
            self.assertEqual(item["value"], [0.2, 0.0, -0.1])

    def test_bops_partition_is_equal_for_lampq_and_split_groups(self):
        inputs = torch.randn(2, 4, 8)
        lampq_targets = adalog_bit_selection.build_layer_targets(
            self.model, "lampq"
        )
        lampq_macs = adalog_bit_selection.profile_target_macs(
            self.model, lampq_targets, inputs
        )
        split_targets = adalog_bit_selection.build_layer_targets(
            self.model, "qk_vsoftmax"
        )
        split_macs = adalog_bit_selection.profile_target_macs(
            self.model, split_targets, inputs
        )

        self.assertEqual(
            lampq_macs["blocks.0.attn.qkv"],
            4 * 8 * (3 * 8) + 2 * (4 * 4 * 8),
        )
        self.assertEqual(
            split_macs["blocks.0.attn.qkv"],
            4 * 8 * (3 * 8),
        )
        self.assertEqual(
            split_macs["blocks.0.attn.qk"],
            4 * 4 * 8,
        )
        self.assertEqual(
            split_macs["blocks.0.attn.vsoftmax"],
            4 * 4 * 8,
        )
        self.assertEqual(sum(lampq_macs.values()), sum(split_macs.values()))
        self.assertEqual(
            adalog_bit_selection.uniform_resource_constraint(
                lampq_targets, 4, "BOPs", lampq_macs
            ),
            adalog_bit_selection.uniform_resource_constraint(
                split_targets, 4, "BOPs", split_macs
            ),
        )

        bits = [2, 4, 8]
        deltas = {
            target.key: {2: 0.2, 4: 0.0, 8: -0.1}
            for target in split_targets
        }
        problem = adalog_bit_selection.make_problem(
            split_targets,
            bits,
            deltas,
            "BOPs",
            split_macs,
        )
        for target, item in zip(split_targets, problem):
            self.assertEqual(
                item["resource"],
                [
                    split_macs[target.key] * bit * bit
                    for bit in bits
                ],
            )


if __name__ == "__main__":
    unittest.main()
