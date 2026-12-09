"""Five-way parity verification, adversarial fault replay, and O(N) tracemalloc bench."""

import random
import time
import tracemalloc
from dataclasses import replace
from typing import Callable, Iterable, TypeVar

from brine_cell_align.brine_feature_norm import BrineFeatureNormService
from brine_cell_align.caustic_grad_step import CausticGradStepService
from brine_cell_align.chlor_policy_wal import (
    BatchCommitRequest,
    ChlorPolicyWalService,
    FrozenPolicyError,
    OptimisticLockError,
    PolicySnapshot,
)
from brine_cell_align.electrolyzer_feed import (
    BrineCellReading,
    ElectrolyzerFeedService,
    WindowGatePolicy,
)
from brine_cell_align.membrane_shard_red import MembraneShardRedService
from brine_cell_align.pinhole_leak_gate import PinholeLeakGateService

from .contracts import BenchReport, DualPathBenchReport, FaultReplayReport, FiveWayParityReport, ScenarioOutcome

_T = TypeVar("_T")


class BrineReplayBenchService:
    """Runs 5-way equivalence parity checks, linear memory benchmarks, and fault replays."""

    def __init__(self, tolerance: float = 1e-9) -> None:
        self._tol = tolerance
        self._feed = ElectrolyzerFeedService()
        self._norm = BrineFeatureNormService()
        self._red = MembraneShardRedService()
        self._grad = CausticGradStepService()
        self._gate = PinholeLeakGateService(parity_tolerance=tolerance)

    def generate_synthetic_readings(
        self, count: int, *, seed: int = 42, window_start_ms: int = 1_700_000_000_000,
        baseline_offset: float = 0.0, include_inactive: bool = True,
    ) -> list[BrineCellReading]:
        rng = random.Random(seed)
        banks = ("BANK-A", "BANK-B", "BANK-C", "BANK-D")
        items: list[BrineCellReading] = []
        for idx in range(count):
            curr = 4.4 + rng.uniform(-0.4, 0.5)
            volt = 2.38 + 0.17 * curr + rng.uniform(-0.012, 0.012)
            imp = 14.0 + rng.uniform(-4.0, 6.0)
            nacl = 305.0 + rng.uniform(-3.5, 3.5) + baseline_offset
            kwh = 2160.0 + (volt - 3.12) * 420.0 + (imp - 15.0) * 2.5 + rng.uniform(-5.0, 5.0)
            state = "STANDBY" if (include_inactive and idx % 17 == 5) else ("BYPASS" if (include_inactive and idx % 29 == 11) else "ACTIVE")
            items.append(
                BrineCellReading(
                    reading_id=f"cell-{seed}-{idx:05d}", bank_id=banks[idx % 4], cell_slot=(idx % 24) + 1,
                    event_ms=window_start_ms + idx * 25, brine_nacl_gpl=round(nacl, 6),
                    impurity_ppm=round(imp, 6), current_density_ka=round(curr, 6),
                    cell_voltage_v=round(volt, 6), caustic_pct=round(32.0 + rng.uniform(-0.6, 0.6), 6),
                    dc_kwh_per_ton=round(kwh, 6), slot_state=state, shard_tag=f"shard-{idx % 3}",
                    baseline_offset=baseline_offset,
                )
            )
        return items

    def verify_five_way_parity(
        self, readings: Iterable[BrineCellReading], gate_policy: WindowGatePolicy, policy: PolicySnapshot,
        *, micro_batch_size: int = 7, shard_count: int = 3, seed: int = 42,
    ) -> FiveWayParityReport:
        gate_policy.validate()
        base_list = list(readings)
        shuffled_list = list(base_list)
        random.Random(seed).shuffle(shuffled_list)

        s, e, l = gate_policy.window_start_ms, gate_policy.window_end_ms, gate_policy.allow_late_ms
        mode_plans = {
            "single": self._feed.build_slice_plan(base_list, WindowGatePolicy(s, e, l, 1)),
            "micro_batch": self._feed.build_slice_plan(base_list, WindowGatePolicy(s, e, l, micro_batch_size), pad_to_batch=True),
            "full_batch": self._feed.build_slice_plan(base_list, WindowGatePolicy(s, e, l, max(1, len(base_list)))),
            "shuffled": self._feed.build_slice_plan(shuffled_list, WindowGatePolicy(s, e, l, micro_batch_size), pad_to_batch=True),
        }

        digests, weights_map, bias_map, means_map = {}, {}, {}, {}
        active_samples = 0
        for mode, plan in mode_plans.items():
            moments = self._red.reduce_micro_batches(self._norm.normalize_slices(plan.slices, policy), policy)
            step = self._grad.apply_step(self._grad.accumulate_moments(moments, policy), policy)
            digests[mode], weights_map[mode], bias_map[mode] = moments.reduction_digest, list(step.new_weights), step.new_bias
            means_map[mode] = tuple(float(m) for m in moments.feature_means)
            active_samples = moments.active_count

        admitted = mode_plans["full_batch"].admitted_readings
        sharded = self._feed.partition_by_shard(admitted, shard_count=shard_count)
        shard_buckets = [
            self._red.reduce_shard_samples(sid, [self._norm.normalize_reading(x, policy) for x in s_items], policy)
            for sid, s_items in sharded.items()
        ]
        merged = self._red.merge_shard_buckets(shard_buckets, policy)
        step_sharded = self._grad.apply_step(self._grad.accumulate_moments(merged, policy), policy)
        digests["sharded"], weights_map["sharded"], bias_map["sharded"] = merged.reduction_digest, list(step_sharded.new_weights), step_sharded.new_bias
        means_map["sharded"] = tuple(float(m) for m in merged.feature_means)

        ref_w, ref_b, ref_m, ref_d = weights_map["single"], bias_map["single"], means_map["single"], digests["single"]
        max_diff = 0.0
        for mode in ("micro_batch", "full_batch", "shuffled", "sharded"):
            max_diff = max(max_diff, abs(bias_map[mode] - ref_b))
            max_diff = max([max_diff] + [abs(a - b) for a, b in zip(weights_map[mode], ref_w)] + [abs(a - b) for a, b in zip(means_map[mode], ref_m)])

        return FiveWayParityReport(
            all_matched=all(d == ref_d for d in digests.values()) and max_diff <= self._tol,
            max_abs_diff=max_diff, digests_by_mode=digests, weights_by_mode=weights_map,
            bias_by_mode=bias_map, active_samples=active_samples, tolerance=self._tol,
        )

    def run_linear_bench(self, items: int = 1500, batch_size: int = 50, seed: int = 42) -> BenchReport:
        if items <= 0 or batch_size <= 0:
            raise ValueError("items and batch_size must be positive")
        wal = ChlorPolicyWalService(":memory:")
        try:
            policy = wal.get_snapshot()
        finally:
            wal.close()

        small_n = max(50, items // 3)
        small_data = self.generate_synthetic_readings(small_n, seed=seed)
        full_data = self.generate_synthetic_readings(items, seed=seed + 1)

        t_small_0 = time.perf_counter()
        self._execute_slice_pipeline(small_data, batch_size, policy)
        t_small_ms = max((time.perf_counter() - t_small_0) * 1000.0, 1e-6)

        t0 = time.perf_counter()
        slice_latencies, slice_count = self._execute_slice_pipeline(full_data, batch_size, policy)
        elapsed_ms = max((time.perf_counter() - t0) * 1000.0, 1e-6)

        tracemalloc.start()
        self._execute_slice_pipeline(full_data, batch_size, policy)
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        sorted_lat = sorted(slice_latencies)
        p95_ms = sorted_lat[min(len(sorted_lat) - 1, int(0.95 * len(sorted_lat)))] if sorted_lat else 0.0
        linear_ratio = (elapsed_ms / t_small_ms) / (items / float(small_n))
        parity = self.verify_five_way_parity(
            full_data[: min(120, len(full_data))],
            WindowGatePolicy(1_700_000_000_000, 1_700_000_000_000 + items * 30, 0, batch_size),
            policy, micro_batch_size=min(batch_size, 17), seed=seed,
        )

        return BenchReport(
            items=items, batch_size=batch_size, slice_count=slice_count, elapsed_ms=round(elapsed_ms, 3),
            throughput_items_per_sec=round(items / (elapsed_ms / 1000.0), 2),
            p95_batch_ms=round(p95_ms, 4), peak_memory_kb=round(peak_bytes / 1024.0, 2),
            linear_scaling_ratio=round(linear_ratio, 3), parity_max_diff=parity.max_abs_diff,
        )

    def _execute_slice_pipeline(self, readings: list[BrineCellReading], batch_size: int, policy: PolicySnapshot) -> tuple[list[float], int]:
        gate = WindowGatePolicy(1_700_000_000_000, 1_700_000_100_000, 5000, batch_size)
        plan = self._feed.build_slice_plan(readings, gate)
        norm_batches = self._norm.normalize_slices(plan.slices, policy)
        latencies, buckets = [], []
        for nb in norm_batches:
            b0 = time.perf_counter()
            buckets.append(self._red.reduce_shard_samples(f"s-{nb.slice_index}", nb.samples, policy))
            latencies.append((time.perf_counter() - b0) * 1000.0)
        merged = self._red.merge_shard_buckets(buckets, policy)
        self._grad.apply_step(self._grad.accumulate_moments(merged, policy), policy)
        return latencies, len(norm_batches)

    @staticmethod
    def _timed_peak(fn: Callable[[], _T]) -> tuple[_T, float, float]:
        """Runs fn under tracemalloc; returns (result, elapsed_ms, peak_kb)."""
        tracemalloc.start()
        t0 = time.perf_counter()
        try:
            result = fn()
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            _, peak_bytes = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        return result, elapsed_ms, peak_bytes / 1024.0

    def run_dual_path_bench(
        self, items: int = 800, batch_size: int = 40, *, seed: int = 42,
        max_time_ratio: float = 2.0, max_mem_ratio: float = 2.0,
    ) -> DualPathBenchReport:
        """Measures dual (official + shadow) path cost against the single-path production baseline."""
        if items <= 0 or batch_size <= 0:
            raise ValueError("items and batch_size must be positive")
        wal = ChlorPolicyWalService(":memory:")
        try:
            policy_official = wal.get_snapshot()
        finally:
            wal.close()
        policy_shadow = replace(
            policy_official,
            policy_version="v-dual-shadow",
            brine_target_gpl=policy_official.brine_target_gpl + 5.0,
            checkpoint_digest="shadow-bench",
        )
        data = self.generate_synthetic_readings(items, seed=seed)

        _, single_ms, single_peak = self._timed_peak(lambda: self._execute_slice_pipeline(data, batch_size, policy_official))

        def _dual() -> None:
            self._execute_slice_pipeline(data, batch_size, policy_official)
            self._execute_slice_pipeline(data, batch_size, policy_shadow)

        _, dual_ms, dual_peak = self._timed_peak(_dual)

        time_ratio = dual_ms / max(single_ms, 1e-9)
        mem_ratio = dual_peak / max(single_peak, 1e-9)
        return DualPathBenchReport(
            items=items, batch_size=batch_size,
            single_elapsed_ms=round(single_ms, 3), dual_elapsed_ms=round(dual_ms, 3),
            single_peak_kb=round(single_peak, 2), dual_peak_kb=round(dual_peak, 2),
            time_ratio=round(time_ratio, 3), mem_ratio=round(mem_ratio, 3),
            max_time_ratio=max_time_ratio, max_mem_ratio=max_mem_ratio,
            within_budget=(time_ratio <= max_time_ratio and mem_ratio <= max_mem_ratio),
        )

    def run_fault_replay(self, seed: int = 42) -> FaultReplayReport:
        outcomes: list[ScenarioOutcome] = []
        max_diff = 0.0
        wal = ChlorPolicyWalService(":memory:")
        try:
            policy = wal.get_snapshot()
            gate = WindowGatePolicy(1_700_000_000_000, 1_700_000_050_000, 5000, 11)
            parity = self.verify_five_way_parity(self.generate_synthetic_readings(75, seed=seed), gate, policy, micro_batch_size=11, seed=seed)
            max_diff = max(max_diff, parity.max_abs_diff)
            outcomes.append(ScenarioOutcome("five_way_parity", parity.all_matched, f"max_diff={parity.max_abs_diff}"))

            off_parity = self.verify_five_way_parity(self.generate_synthetic_readings(30, seed=seed + 2, baseline_offset=1e9), gate, policy, micro_batch_size=7, seed=seed + 2)
            max_diff = max(max_diff, off_parity.max_abs_diff)
            outcomes.append(ScenarioOutcome("large_offset_parity", off_parity.all_matched, f"max_diff={off_parity.max_abs_diff}"))

            pad_only = [BrineCellReading(f"pad-{i}", "BANK-A", i + 1, 1_700_000_000_100, 305.0, 10.0, 4.5, 3.15, 32.0, 2180.0, "PAD") for i in range(6)]
            pad_moments = self._red.reduce_micro_batches(self._norm.normalize_slices(self._feed.build_slice_plan(pad_only, gate).slices, policy), policy)
            pad_step = self._grad.apply_step(self._grad.accumulate_moments(pad_moments, policy), policy)
            outcomes.append(ScenarioOutcome("all_masked_zero_update", pad_step.zero_update and pad_step.new_weights == policy.weights, f"zero_update={pad_step.zero_update}"))

            snap_v2 = wal.register_policy_version("v2.0", expected_revision=policy.revision, brine_target_gpl=310.0)
            wal.commit_batch(BatchCommitRequest("replay-b1", "dig-1", snap_v2.policy_version, snap_v2.revision, snap_v2.revision, 10, tuple(w + 0.1 for w in snap_v2.weights), snap_v2.bias + 1.0, snap_v2.step_count + 1, "PASS"))
            wal.rollback_policy("v1.0", expected_revision=wal.get_snapshot().revision, reason="fault_replay_check")
            rolled = wal.get_snapshot()
            stale_blocked, lock_blocked = False, False
            try:
                wal.commit_batch(BatchCommitRequest("replay-stale", "dig-stale", snap_v2.policy_version, snap_v2.revision, rolled.revision, 5, rolled.weights, rolled.bias, 1, "PASS"))
            except FrozenPolicyError:
                stale_blocked = True
            try:
                wal.rollback_policy("v1.0", expected_revision=1)
            except OptimisticLockError:
                lock_blocked = True
            outcomes.append(ScenarioOutcome("rollback_freeze_and_lock", stale_blocked and lock_blocked, f"stale={stale_blocked},lock={lock_blocked}"))
        finally:
            wal.close()

        passed_n = sum(1 for o in outcomes if o.passed)
        return FaultReplayReport(passed=passed_n == len(outcomes), scenarios_run=len(outcomes), scenarios_passed=passed_n, max_parity_diff=max_diff, outcomes=tuple(outcomes))
