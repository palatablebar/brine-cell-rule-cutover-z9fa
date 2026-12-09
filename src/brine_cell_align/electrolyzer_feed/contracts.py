"""Public data contracts for chlor-alkali brine cell feed ingestion."""

from dataclasses import dataclass, field
from typing import Any

ACTIVE_SLOT_STATE = "ACTIVE"
INACTIVE_SLOT_STATES = frozenset({"STANDBY", "BYPASS", "PAD"})
VALID_SLOT_STATES = frozenset({ACTIVE_SLOT_STATE}) | INACTIVE_SLOT_STATES


@dataclass(frozen=True, slots=True)
class BrineCellReading:
    """Single electrolyzer cell brine concentration and caustic power sample."""

    reading_id: str
    bank_id: str
    cell_slot: int
    event_ms: int
    brine_nacl_gpl: float | None
    impurity_ppm: float | None
    current_density_ka: float | None
    cell_voltage_v: float | None
    caustic_pct: float | None
    dc_kwh_per_ton: float | None
    slot_state: str = ACTIVE_SLOT_STATE
    shard_tag: str = "default"
    baseline_offset: float = 0.0

    @property
    def canonical_key(self) -> tuple[str, int, int, str]:
        return (self.bank_id, int(self.cell_slot), int(self.event_ms), self.reading_id)

    @property
    def is_active_slot(self) -> bool:
        return self.slot_state.upper() == ACTIVE_SLOT_STATE

    @classmethod
    def from_mapping(cls, raw: dict[str, Any]) -> "BrineCellReading":
        slot_state = str(raw.get("slot_state", ACTIVE_SLOT_STATE)).upper()
        if slot_state not in VALID_SLOT_STATES:
            raise ValueError(f"unsupported slot_state: {slot_state}")
        return cls(
            reading_id=str(raw["reading_id"]),
            bank_id=str(raw["bank_id"]),
            cell_slot=int(raw["cell_slot"]),
            event_ms=int(raw["event_ms"]),
            brine_nacl_gpl=_opt_float(raw.get("brine_nacl_gpl")),
            impurity_ppm=_opt_float(raw.get("impurity_ppm")),
            current_density_ka=_opt_float(raw.get("current_density_ka")),
            cell_voltage_v=_opt_float(raw.get("cell_voltage_v")),
            caustic_pct=_opt_float(raw.get("caustic_pct")),
            dc_kwh_per_ton=_opt_float(raw.get("dc_kwh_per_ton")),
            slot_state=slot_state,
            shard_tag=str(raw.get("shard_tag", "default")),
            baseline_offset=float(raw.get("baseline_offset", 0.0)),
        )


@dataclass(frozen=True, slots=True)
class WindowGatePolicy:
    """Inclusive time-window admission bounds with late arrival tolerance."""

    window_start_ms: int
    window_end_ms: int
    allow_late_ms: int = 0
    batch_size: int = 32

    def validate(self) -> None:
        if self.window_end_ms < self.window_start_ms:
            raise ValueError("window_end_ms must be >= window_start_ms")
        if self.allow_late_ms < 0:
            raise ValueError("allow_late_ms must be >= 0")
        if self.batch_size <= 0:
            raise ValueError("batch_size must be > 0")

    @property
    def earliest_allowed_ms(self) -> int:
        return self.window_start_ms - self.allow_late_ms


@dataclass(frozen=True, slots=True)
class RejectedReading:
    """Reading quarantined at the feed boundary due to time-window or schema violation."""

    reading_id: str
    bank_id: str
    event_ms: int
    reason: str


@dataclass(frozen=True, slots=True)
class MicroBatchSlice:
    """Deterministic micro-batch slice produced after window admission and canonical ordering."""

    slice_index: int
    readings: tuple[BrineCellReading, ...]
    active_count: int
    inactive_count: int


@dataclass(frozen=True, slots=True)
class FeedSlicePlan:
    """Result of window filtering, deduplication, and micro-batch slicing."""

    admitted_readings: tuple[BrineCellReading, ...]
    rejected_readings: tuple[RejectedReading, ...]
    slices: tuple[MicroBatchSlice, ...]
    duplicate_count: int
    inactive_count: int
    future_rejected_count: int
    expired_rejected_count: int
    metadata: dict[str, Any] = field(default_factory=dict)


def _opt_float(value: Any) -> float | None:
    if value is None:
        return None
    return float(value)
