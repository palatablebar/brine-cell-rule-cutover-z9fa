"""Unit tests for membrane_shard_red exact Decimal canonical aggregation."""

import random
import unittest
from decimal import Decimal

from brine_cell_align.brine_feature_norm import BrineFeatureNormService
from brine_cell_align.chlor_policy_wal import ChlorPolicyWalService
from brine_cell_align.electrolyzer_feed import BrineCellReading, ElectrolyzerFeedService, WindowGatePolicy
from brine_cell_align.membrane_shard_red import MembraneShardRedService, ShardMismatchError


class TestMembraneShardRed(unittest.TestCase):
    def setUp(self) -> None:
        self.wal = ChlorPolicyWalService(":memory:")
        self.policy = self.wal.get_snapshot()
        self.feed = ElectrolyzerFeedService()
        self.norm = BrineFeatureNormService()
        self.red = MembraneShardRedService()

    def tearDown(self) -> None:
        self.wal.close()

    def _sample_readings(self, count: int = 24, offset: float = 0.0) -> list[BrineCellReading]:
        rng = random.Random(12)
        rows = []
        for i in range(count):
            rows.append(
                BrineCellReading(
                    reading_id=f"m-{i:03d}",
                    bank_id=f"BANK-{chr(65 + (i % 3))}",
                    cell_slot=(i % 8) + 1,
                    event_ms=1000 + i * 10,
                    brine_nacl_gpl=305.0 + rng.uniform(-2.0, 2.0) + offset,
                    impurity_ppm=12.0 + rng.uniform(0.0, 5.0),
                    current_density_ka=4.4 + rng.uniform(-0.3, 0.3),
                    cell_voltage_v=3.14 + rng.uniform(-0.02, 0.02),
                    caustic_pct=32.0 + rng.uniform(-0.4, 0.4),
                    dc_kwh_per_ton=2175.0 + rng.uniform(-15.0, 15.0) + offset,
                    slot_state="STANDBY" if i % 9 == 4 else "ACTIVE",
                    baseline_offset=offset,
                )
            )
        return rows

    def test_decimal_reduction_invariant_to_micro_batch_size(self) -> None:
        readings = self._sample_readings(24)
        outputs = []
        for bs in (1, 5, 24):
            plan = self.feed.build_slice_plan(readings, WindowGatePolicy(1000, 5000, 0, bs), pad_to_batch=True)
            normed = self.norm.normalize_slices(plan.slices, self.policy)
            outputs.append(self.red.reduce_micro_batches(normed, self.policy))
        self.assertEqual(outputs[0].reduction_digest, outputs[1].reduction_digest)
        self.assertEqual(outputs[1].reduction_digest, outputs[2].reduction_digest)
        self.assertEqual(outputs[0].feature_variances, outputs[2].feature_variances)

    def test_permutation_and_shard_split_invariance(self) -> None:
        readings = self._sample_readings(21)
        shuffled = list(readings)
        random.Random(99).shuffle(shuffled)
        norm_direct = [self.norm.normalize_reading(r, self.policy) for r in readings]
        bucket_direct = self.red.reduce_shard_samples("all", norm_direct, self.policy)
        full_reduced = self.red.merge_shard_buckets([bucket_direct], self.policy)

        shards = self.feed.partition_by_shard(shuffled, shard_count=4)
        buckets = [
            self.red.reduce_shard_samples(sid, [self.norm.normalize_reading(r, self.policy) for r in items], self.policy)
            for sid, items in shards.items()
        ]
        merged = self.red.merge_shard_buckets(buckets, self.policy)
        self.assertEqual(full_reduced.reduction_digest, merged.reduction_digest)
        self.assertEqual(full_reduced.target_variance, merged.target_variance)

    def test_large_offset_moments_stay_accurate(self) -> None:
        # Target values carry a 1e10 constant baseline offset + tiny variance
        base = [
            self.norm.normalize_reading(
                BrineCellReading(f"r{i}", "BANK-A", i + 1, 1000 + i, 305.0 + i, 10.0, 4.5, 3.15, 32.0, 1e10 + i * 0.5),
                self.policy,
            )
            for i in range(4)
        ]
        bucket_a = self.red.reduce_shard_samples("s0", base[:2], self.policy)
        bucket_b = self.red.reduce_shard_samples("s1", base[2:], self.policy)
        merged = self.red.merge_shard_buckets([bucket_a, bucket_b], self.policy)
        # Values 0.0, 0.5, 1.0, 1.5 -> mean = 0.75, pop variance = 0.3125
        self.assertAlmostEqual(float(merged.target_variance), 0.3125, places=6)

    def test_masked_and_quarantined_samples_have_zero_moment_contribution(self) -> None:
        active = [
            BrineCellReading(f"a{i}", "BANK-A", i + 1, 1000 + i, 305.0 + i, 12.0, 4.5, 3.15, 32.0, 2180.0 + i)
            for i in range(4)
        ]
        extra_inactive = [
            BrineCellReading("p1", "BANK-A", 10, 1010, 999.0, 999.0, 99.0, 9.0, 99.0, 99999.0, "BYPASS"),
            BrineCellReading("s1", "BANK-A", 11, 1011, -9999.0, 10.0, 4.5, 3.15, 32.0, 2180.0, "ACTIVE"),
        ]
        r_clean = self.red.reduce_shard_samples(
            "clean", [self.norm.normalize_reading(x, self.policy) for x in active], self.policy
        )
        r_mixed = self.red.reduce_shard_samples(
            "mixed", [self.norm.normalize_reading(x, self.policy) for x in active + extra_inactive], self.policy
        )
        m_clean = self.red.merge_shard_buckets([r_clean], self.policy)
        m_mixed = self.red.merge_shard_buckets([r_mixed], self.policy)
        self.assertEqual(m_clean.reduction_digest, m_mixed.reduction_digest)
        self.assertEqual(m_mixed.masked_count, 1)
        self.assertEqual(m_mixed.quarantined_count, 1)

    def test_all_masked_buckets_reduce_to_zero_moments(self) -> None:
        masked = [
            self.norm.normalize_reading(
                BrineCellReading(f"m{i}", "BANK-A", i + 1, 1000 + i, 305.0, 12.0, 4.5, 3.15, 32.0, 2180.0, "PAD"),
                self.policy,
            )
            for i in range(3)
        ]
        bucket = self.red.reduce_shard_samples("pad", masked, self.policy)
        merged = self.red.merge_shard_buckets([bucket], self.policy)
        self.assertEqual(merged.active_count, 0)
        self.assertEqual(merged.total_weight, Decimal("0"))
        self.assertEqual(merged.target_mean, Decimal("0"))

    def test_mismatched_policy_revision_raises_shard_error(self) -> None:
        r = self.norm.normalize_reading(
            BrineCellReading("x", "BANK-A", 1, 1000, 305.0, 10.0, 4.5, 3.15, 32.0, 2180.0),
            self.policy,
        )
        p2 = self.wal.register_policy_version("v2.0", expected_revision=self.policy.revision)
        with self.assertRaises(ShardMismatchError):
            self.red.reduce_shard_samples("s0", [r], p2)


if __name__ == "__main__":
    unittest.main()
