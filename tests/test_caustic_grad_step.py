"""Unit tests for caustic_grad_step deterministic gradient accumulation and clipping."""

import unittest

from brine_cell_align.brine_feature_norm import BrineFeatureNormService
from brine_cell_align.caustic_grad_step import CausticGradStepService, StaleGradientPolicyError
from brine_cell_align.chlor_policy_wal import ChlorPolicyWalService
from brine_cell_align.electrolyzer_feed import BrineCellReading, ElectrolyzerFeedService, WindowGatePolicy
from brine_cell_align.membrane_shard_red import MembraneShardRedService


class TestCausticGradStep(unittest.TestCase):
    def setUp(self) -> None:
        self.wal = ChlorPolicyWalService(":memory:")
        self.policy = self.wal.get_snapshot()
        self.feed = ElectrolyzerFeedService()
        self.norm = BrineFeatureNormService()
        self.red = MembraneShardRedService()
        self.grad = CausticGradStepService()

    def tearDown(self) -> None:
        self.wal.close()

    def _readings(self, n: int = 12) -> list[BrineCellReading]:
        return [
            BrineCellReading(
                f"g-{i:02d}",
                "BANK-A",
                i + 1,
                1000 + i * 10,
                303.0 + (i % 5) * 1.2,
                12.0 + i * 0.6,
                4.2 + (i % 4) * 0.25,
                3.12 + (i % 4) * 0.03,
                31.6 + (i % 3) * 0.3,
                2170.0 + i * 4.5,
            )
            for i in range(n)
        ]

    def test_micro_batch_matches_full_batch_gradient_update(self) -> None:
        items = self._readings(12)
        full_plan = self.feed.build_slice_plan(items, WindowGatePolicy(1000, 5000, 0, 12))
        full_moments = self.red.reduce_micro_batches(self.norm.normalize_slices(full_plan.slices, self.policy), self.policy)
        full_step = self.grad.apply_step(self.grad.accumulate_moments(full_moments, self.policy), self.policy)

        micro_plan = self.feed.build_slice_plan(items, WindowGatePolicy(1000, 5000, 0, 3), pad_to_batch=True)
        micro_norm = self.norm.normalize_slices(micro_plan.slices, self.policy)
        accs = [
            self.grad.accumulate_moments(self.red.reduce_micro_batches([nb], self.policy), self.policy)
            for nb in micro_norm
        ]
        merged_acc = self.grad.merge_accumulators(accs, self.policy)
        micro_step = self.grad.apply_step(merged_acc, self.policy)
        self.assertEqual(full_step.new_weights, micro_step.new_weights)
        self.assertEqual(full_step.new_bias, micro_step.new_bias)

    def test_all_padding_batch_produces_zero_update(self) -> None:
        pads = [
            BrineCellReading(f"pad-{i}", "BANK-A", i + 1, 1000 + i, 305.0, 10.0, 4.5, 3.15, 32.0, 2180.0, "PAD")
            for i in range(4)
        ]
        plan = self.feed.build_slice_plan(pads, WindowGatePolicy(1000, 2000, 0, 4))
        moments = self.red.reduce_micro_batches(self.norm.normalize_slices(plan.slices, self.policy), self.policy)
        step = self.grad.apply_step(self.grad.accumulate_moments(moments, self.policy), self.policy)
        self.assertTrue(step.zero_update)
        self.assertEqual(step.new_weights, self.policy.weights)
        self.assertEqual(step.new_bias, self.policy.bias)
        self.assertEqual(step.new_step_count, self.policy.step_count)

    def test_gradient_norm_clipping_caps_update_magnitude(self) -> None:
        extreme = [
            BrineCellReading("ex-1", "BANK-A", 1, 1000, 340.0, 45.0, 6.0, 3.6, 33.0, 3100.0),
        ]
        plan = self.feed.build_slice_plan(extreme, WindowGatePolicy(1000, 2000, 0, 1))
        moments = self.red.reduce_micro_batches(self.norm.normalize_slices(plan.slices, self.policy), self.policy)
        step = self.grad.apply_step(self.grad.accumulate_moments(moments, self.policy), self.policy)
        self.assertTrue(step.was_clipped)
        self.assertLessEqual(step.clipped_grad_norm, self.policy.clip_norm + 1e-6)

    def test_lr_schedule_decays_with_step_count(self) -> None:
        lr0 = self.grad.scheduled_learning_rate(0.04, 0)
        lr10 = self.grad.scheduled_learning_rate(0.04, 10)
        self.assertGreater(lr0, lr10)

    def test_merged_accumulators_match_single_pass(self) -> None:
        items = self._readings(8)
        plan_a = self.feed.build_slice_plan(items[:4], WindowGatePolicy(1000, 5000, 0, 4))
        plan_b = self.feed.build_slice_plan(items[4:], WindowGatePolicy(1000, 5000, 0, 4))
        m_a = self.red.reduce_micro_batches(self.norm.normalize_slices(plan_a.slices, self.policy), self.policy)
        m_b = self.red.reduce_micro_batches(self.norm.normalize_slices(plan_b.slices, self.policy), self.policy)
        merged = self.grad.merge_accumulators(
            [self.grad.accumulate_moments(m_a, self.policy), self.grad.accumulate_moments(m_b, self.policy)],
            self.policy,
        )
        full_plan = self.feed.build_slice_plan(items, WindowGatePolicy(1000, 5000, 0, 8))
        full_m = self.red.reduce_micro_batches(self.norm.normalize_slices(full_plan.slices, self.policy), self.policy)
        single = self.grad.accumulate_moments(full_m, self.policy)
        self.assertEqual(merged.sum_grad_weights, single.sum_grad_weights)
        self.assertEqual(merged.sum_grad_bias, single.sum_grad_bias)

    def test_stale_policy_version_raises_gradient_error(self) -> None:
        plan = self.feed.build_slice_plan(self._readings(2), WindowGatePolicy(1000, 5000, 0, 2))
        moments = self.red.reduce_micro_batches(self.norm.normalize_slices(plan.slices, self.policy), self.policy)
        p2 = self.wal.register_policy_version("v2.0", expected_revision=self.policy.revision)
        with self.assertRaises(StaleGradientPolicyError):
            self.grad.accumulate_moments(moments, p2)


if __name__ == "__main__":
    unittest.main()
