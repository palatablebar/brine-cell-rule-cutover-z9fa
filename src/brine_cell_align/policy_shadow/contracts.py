"""Contracts for dual-policy shadow evaluation, coverage gating, and takeover control."""

from dataclasses import dataclass, field
from typing import Any

PHASE_IDLE = "IDLE"
PHASE_TRIAL = "TRIAL"
PHASE_READY = "READY"
PHASE_TAKEN_OVER = "TAKEN_OVER"
PHASE_ABORTED = "ABORTED"
PHASE_ROLLED_BACK = "ROLLED_BACK"

LOAD_BAND_LOW = "LOW"
LOAD_BAND_MID = "MID"
LOAD_BAND_HIGH = "HIGH"
LOAD_BANDS = (LOAD_BAND_LOW, LOAD_BAND_MID, LOAD_BAND_HIGH)


class ShadowStateError(RuntimeError):
    """Raised when a shadow lifecycle action is not allowed in the current phase."""


@dataclass(frozen=True, slots=True)
class LoadBandRule:
    """Classifies electrolyzer load bands from current density (kA/m²)."""

    low_max_ka: float = 3.8
    high_min_ka: float = 5.2

    def classify(self, current_ka: float) -> str:
        if current_ka < self.low_max_ka:
            return LOAD_BAND_LOW
        if current_ka >= self.high_min_ka:
            return LOAD_BAND_HIGH
        return LOAD_BAND_MID


@dataclass(frozen=True, slots=True)
class ShadowCandidateSpec:
    """Candidate policy parameters plus trial-coverage requirements and replay tolerances."""

    policy_version: str
    brine_target_gpl: float = 305.0
    impurity_limit_ppm: float = 25.0
    voltage_drift_mv_limit: float = 45.0
    clip_norm: float = 8.0
    learning_rate: float = 0.04
    l2_reg: float = 0.001
    allow_late_ms: int = 5000
    min_samples_per_band: int = 8
    auto_takeover: bool = False
    replay_parity_tol: float = 1e-9
    replay_max_loss_ratio: float = 1.5
    kwh_estimate_floor: float = 1500.0
    kwh_estimate_ceiling: float = 4000.0
    max_replay_readings: int = 4000


@dataclass(frozen=True, slots=True)
class DualRunBudget:
    """Production-envelope caps for the dual (official + shadow) evaluation path."""

    max_elapsed_ms: float = 250.0
    max_breaches: int = 3
    max_time_ratio: float = 2.0
    max_mem_ratio: float = 2.0


@dataclass(frozen=True, slots=True)
class ShadowBatchVerdict:
    """Per-batch shadow (candidate policy) trial outcome; never mutates official state."""

    batch_id: str
    candidate_version: str | None
    deferred: bool
    defer_reason: str | None
    would_be_weights: tuple[float, ...] = ()
    would_be_bias: float = 0.0
    would_be_loss_mse: float = 0.0
    would_be_gate_status: str = "NONE"
    would_be_alerts: tuple[dict[str, Any], ...] = ()
    band_counts: dict[str, int] = field(default_factory=dict)
    elapsed_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "batch_id": self.batch_id,
            "candidate_version": self.candidate_version,
            "deferred": self.deferred,
            "defer_reason": self.defer_reason,
            "would_be_weights": list(self.would_be_weights),
            "would_be_bias": self.would_be_bias,
            "would_be_loss_mse": self.would_be_loss_mse,
            "would_be_gate_status": self.would_be_gate_status,
            "would_be_alerts": list(self.would_be_alerts),
            "band_counts": dict(self.band_counts),
            "elapsed_ms": self.elapsed_ms,
        }


@dataclass(frozen=True, slots=True)
class ReplayVerdict:
    """Replay verification outcome: split-equivalence, estimate bounds, and loss drift."""

    passed: bool
    out_of_bounds: bool
    over_tolerance: bool
    checked_batches: int
    checked_readings: int
    max_parity_diff: float
    min_kwh_estimate: float
    max_kwh_estimate: float
    failures: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "out_of_bounds": self.out_of_bounds,
            "over_tolerance": self.over_tolerance,
            "checked_batches": self.checked_batches,
            "checked_readings": self.checked_readings,
            "max_parity_diff": self.max_parity_diff,
            "min_kwh_estimate": self.min_kwh_estimate,
            "max_kwh_estimate": self.max_kwh_estimate,
            "failures": list(self.failures),
        }


@dataclass(frozen=True, slots=True)
class ReplayEntry:
    """Retained admitted readings of one shadowed batch plus its official loss."""

    batch_id: str
    readings: tuple[Any, ...]
    official_loss_mse: float
