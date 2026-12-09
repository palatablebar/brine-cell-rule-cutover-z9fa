"""Unit tests for brine_replay_bench five-way parity, fault replay, and linear bench."""

import unittest

from brine_cell_align.brine_replay_bench import BrineReplayBenchService
from brine_cell_align.chlor_policy_wal import ChlorPolicyWalService
from brine_cell_align.electrolyzer_feed import WindowGatePolicy


class TestBrineReplayBench(unittest.TestCase):
    def setUp(self) -> None:
        self.wal = ChlorPolicyWalService(":memory:")
        self.policy = self.wal.get_snapshot()
        self.bench = BrineReplayBenchService()

    def tearDown(self) -> None:
        self.wal.close()

    def test_five_way_parity_all_modes_match(self) -> None:
        readings = self.bench.generate_synthetic_readings(45, seed=77)
        gate = WindowGatePolicy(1_700_000_000_000, 1_700_000_050_000, 5000, 9)
        report = self.bench.verify_five_way_parity(readings, gate, self.policy, micro_batch_size=9, shard_count=4, seed=77)
        self.assertTrue(report.all_matched)
        self.assertLessEqual(report.max_abs_diff, 1e-9)
        self.assertEqual(len(set(report.digests_by_mode.values())), 1)

    def test_five_way_parity_with_large_baseline_offset(self) -> None:
        readings = self.bench.generate_synthetic_readings(32, seed=88, baseline_offset=1e10)
        gate = WindowGatePolicy(1_700_000_000_000, 1_700_000_050_000, 5000, 5)
        report = self.bench.verify_five_way_parity(readings, gate, self.policy, micro_batch_size=5, seed=88)
        self.assertTrue(report.all_matched)
        self.assertLessEqual(report.max_abs_diff, 1e-9)

    def test_linear_bench_reports_bounded_memory_and_scaling(self) -> None:
        report = self.bench.run_linear_bench(items=300, batch_size=30, seed=19)
        self.assertEqual(report.items, 300)
        self.assertEqual(report.slice_count, 10)
        self.assertGreater(report.throughput_items_per_sec, 0.0)
        self.assertGreater(report.peak_memory_kb, 0.0)
        self.assertGreater(report.linear_scaling_ratio, 0.0)

    def test_fault_replay_passes_all_scenarios(self) -> None:
        report = self.bench.run_fault_replay(seed=33)
        self.assertTrue(report.passed)
        self.assertEqual(report.scenarios_passed, report.scenarios_run)
        self.assertLessEqual(report.max_parity_diff, 1e-9)

    def test_synthetic_generator_is_deterministic_by_seed(self) -> None:
        a = self.bench.generate_synthetic_readings(15, seed=10)
        b = self.bench.generate_synthetic_readings(15, seed=10)
        self.assertEqual(a, b)

    def test_five_way_parity_rejects_zero_batch_size_in_gate(self) -> None:
        readings = self.bench.generate_synthetic_readings(10, seed=11)
        with self.assertRaises(ValueError):
            self.bench.verify_five_way_parity(
                readings,
                WindowGatePolicy(1_700_000_000_000, 1_700_000_050_000, 0, 0),
                self.policy,
            )


if __name__ == "__main__":
    unittest.main()
