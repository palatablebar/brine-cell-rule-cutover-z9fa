"""Contracts for five-way parity verification, fault replay, and O(N) benchmarks."""

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class FiveWayParityReport:
    """Comparison across single, micro-batch, full-batch, shuffled, and sharded modes."""

    all_matched: bool
    max_abs_diff: float
    digests_by_mode: dict[str, str]
    weights_by_mode: dict[str, list[float]]
    bias_by_mode: dict[str, float]
    active_samples: int
    tolerance: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "all_matched": self.all_matched,
            "max_abs_diff": self.max_abs_diff,
            "digests_by_mode": self.digests_by_mode,
            "weights_by_mode": self.weights_by_mode,
            "bias_by_mode": self.bias_by_mode,
            "active_samples": self.active_samples,
            "tolerance": self.tolerance,
        }


@dataclass(frozen=True, slots=True)
class BenchReport:
    """Linear scaling and tracemalloc memory footprint metrics."""

    items: int
    batch_size: int
    slice_count: int
    elapsed_ms: float
    throughput_items_per_sec: float
    p95_batch_ms: float
    peak_memory_kb: float
    linear_scaling_ratio: float
    parity_max_diff: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "items": self.items,
            "batch_size": self.batch_size,
            "slice_count": self.slice_count,
            "elapsed_ms": self.elapsed_ms,
            "throughput_items_per_sec": self.throughput_items_per_sec,
            "p95_batch_ms": self.p95_batch_ms,
            "peak_memory_kb": self.peak_memory_kb,
            "linear_scaling_ratio": self.linear_scaling_ratio,
            "parity_max_diff": self.parity_max_diff,
        }


@dataclass(frozen=True, slots=True)
class DualPathBenchReport:
    """Dual (official + shadow) path cost measured against the single-path production baseline."""

    items: int
    batch_size: int
    single_elapsed_ms: float
    dual_elapsed_ms: float
    single_peak_kb: float
    dual_peak_kb: float
    time_ratio: float
    mem_ratio: float
    max_time_ratio: float
    max_mem_ratio: float
    within_budget: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "items": self.items,
            "batch_size": self.batch_size,
            "single_elapsed_ms": self.single_elapsed_ms,
            "dual_elapsed_ms": self.dual_elapsed_ms,
            "single_peak_kb": self.single_peak_kb,
            "dual_peak_kb": self.dual_peak_kb,
            "time_ratio": self.time_ratio,
            "mem_ratio": self.mem_ratio,
            "max_time_ratio": self.max_time_ratio,
            "max_mem_ratio": self.max_mem_ratio,
            "within_budget": self.within_budget,
        }


@dataclass(frozen=True, slots=True)
class ScenarioOutcome:
    """Single adversarial replay check result."""

    name: str
    passed: bool
    detail: str


@dataclass(frozen=True, slots=True)
class FaultReplayReport:
    """Aggregated result of adversarial fault replay checks."""

    passed: bool
    scenarios_run: int
    scenarios_passed: int
    max_parity_diff: float
    outcomes: tuple[ScenarioOutcome, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "scenarios_run": self.scenarios_run,
            "scenarios_passed": self.scenarios_passed,
            "max_parity_diff": self.max_parity_diff,
            "outcomes": [
                {"name": o.name, "passed": o.passed, "detail": o.detail}
                for o in self.outcomes
            ],
        }
