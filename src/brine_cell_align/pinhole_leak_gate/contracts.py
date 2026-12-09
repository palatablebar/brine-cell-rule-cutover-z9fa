"""Contracts for membrane pinhole voltage-drift detection and replacement gating."""

from dataclasses import dataclass
from typing import Any

DEFAULT_PARITY_TOLERANCE = 1e-9


@dataclass(frozen=True, slots=True)
class CellDriftAlert:
    """Alert emitted for an individual cell slot or bank showing membrane drift."""

    bank_id: str
    cell_slot: int
    event_ms: int
    drift_mv: float
    severity: str
    action: str


@dataclass(frozen=True, slots=True)
class ShardAnomalySummary:
    """Per-bank isolation and long-tail preservation tally."""

    bank_id: str
    sample_count: int
    max_abs_drift_mv: float
    tail_preserved_count: int
    quarantined_count: int
    disposition: str


@dataclass(frozen=True, slots=True)
class PinholeGateDecision:
    """Final gate adjudication controlling parameter commit and membrane replacement alerts."""

    policy_version: str
    policy_revision: int
    gate_status: str
    allow_commit: bool
    frozen_reason: str | None
    parity_max_diff: float
    max_abs_drift_mv: float
    tail_preserved_count: int
    quarantined_count: int
    alerts: tuple[CellDriftAlert, ...]
    bank_summaries: tuple[ShardAnomalySummary, ...]
    diagnostics: dict[str, Any]
