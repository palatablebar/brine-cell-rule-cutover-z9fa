"""Unit tests for brine_feature_norm scaling, masking, and sentinel isolation."""

import math
import unittest
from decimal import Decimal

from brine_cell_align.brine_feature_norm import BrineFeatureNormService, MIN_SCALE_FLOOR
from brine_cell_align.chlor_policy_wal import ChlorPolicyWalService
from brine_cell_align.electrolyzer_feed import BrineCellReading


class TestBrineFeatureNorm(unittest.TestCase):
    def setUp(self) -> None:
        self.wal = ChlorPolicyWalService(":memory:")
        self.policy = self.wal.get_snapshot()
        self.svc = BrineFeatureNormService()

    def tearDown(self) -> None:
        self.wal.close()

    def test_inactive_slot_states_produce_zero_weight_and_zero_features(self) -> None:
        for state in ("STANDBY", "BYPASS", "PAD"):
            r = BrineCellReading("id-1", "BANK-A", 1, 1000, 310.0, 20.0, 5.0, 3.25, 33.0, 2220.0, state)
            normed = self.svc.normalize_reading(r, self.policy)
            self.assertEqual(normed.mask_weight, Decimal("0"))
            self.assertFalse(normed.is_effective)
            self.assertTrue(all(v == Decimal("0") for v in normed.features))

    def test_missing_sentinel_and_non_finite_isolated(self) -> None:
        cases = [
            BrineCellReading("miss", "BANK-A", 1, 1000, None, 10.0, 4.5, 3.15, 32.0, 2180.0),
            BrineCellReading("sent", "BANK-A", 2, 1000, -9999.0, 10.0, 4.5, 3.15, 32.0, 2180.0),
            BrineCellReading("nanv", "BANK-A", 3, 1000, 305.0, math.nan, 4.5, 3.15, 32.0, 2180.0),
            BrineCellReading("infv", "BANK-A", 4, 1000, 305.0, 10.0, math.inf, 3.15, 32.0, 2180.0),
        ]
        normed = [self.svc.normalize_reading(c, self.policy) for c in cases]
        self.assertTrue(all(s.is_quarantined for s in normed))
        self.assertTrue(all(s.mask_weight == Decimal("0") for s in normed))
        summary = self.svc.summarize_shifted_stats(normed, self.policy)
        self.assertEqual(summary.active_count, 0)
        self.assertEqual(summary.sentinel_isolated_count, 4)

    def test_zero_variance_uses_min_scale_floor(self) -> None:
        const_readings = [
            BrineCellReading(f"c{i}", "BANK-A", i + 1, 1000 + i, 305.0, 12.5, 4.5, 3.15, 32.0, 2180.0)
            for i in range(5)
        ]
        normed = [self.svc.normalize_reading(r, self.policy) for r in const_readings]
        summary = self.svc.summarize_shifted_stats(normed, self.policy)
        self.assertTrue(summary.zero_variance_guarded)
        self.assertTrue(all(std >= MIN_SCALE_FLOOR for std in summary.feature_stds))

    def test_shifted_stats_resist_large_offset_cancellation(self) -> None:
        base_vals = [304.0, 305.0, 306.0, 307.0]
        plain = [
            self.svc.normalize_reading(
                BrineCellReading(f"p{i}", "BANK-A", i + 1, 1000 + i, v, 10.0, 4.5, 3.15, 32.0, 2180.0),
                self.policy,
            )
            for i, v in enumerate(base_vals)
        ]
        shifted = [
            self.svc.normalize_reading(
                BrineCellReading(
                    f"s{i}",
                    "BANK-A",
                    i + 1,
                    1000 + i,
                    1e9 + v,
                    10.0,
                    4.5,
                    3.15,
                    32.0,
                    2180.0,
                    baseline_offset=1e9,
                ),
                self.policy,
            )
            for i, v in enumerate(base_vals)
        ]
        s_plain = self.svc.summarize_shifted_stats(plain, self.policy)
        s_shift = self.svc.summarize_shifted_stats(shifted, self.policy)
        self.assertAlmostEqual(float(s_plain.feature_means[0]), float(s_shift.feature_means[0]), places=6)
        self.assertAlmostEqual(float(s_plain.feature_stds[0]), float(s_shift.feature_stds[0]), places=6)

    def test_policy_target_and_impurity_limit_propagate(self) -> None:
        p2 = self.wal.register_policy_version("v2.0", expected_revision=self.policy.revision, brine_target_gpl=315.0, impurity_limit_ppm=50.0)
        r = BrineCellReading("r1", "BANK-A", 1, 1000, 315.0, 25.0, 4.5, 3.15, 32.0, 2180.0)
        n1 = self.svc.normalize_reading(r, self.policy)
        n2 = self.svc.normalize_reading(r, p2)
        self.assertEqual(n2.policy_version, "v2.0")
        self.assertEqual(n2.features[0], Decimal("0"))
        self.assertNotEqual(n1.features[0], n2.features[0])
        self.assertEqual(n2.features[1], Decimal("0.5"))

    def test_empty_effective_batch_returns_safe_floors(self) -> None:
        summary = self.svc.summarize_shifted_stats([], self.policy)
        self.assertEqual(summary.active_count, 0)
        self.assertTrue(summary.zero_variance_guarded)
        self.assertEqual(summary.feature_stds[0], MIN_SCALE_FLOOR)


if __name__ == "__main__":
    unittest.main()
