"""Contracts for brine impurity/concentration normalization and slot masking."""

from dataclasses import dataclass
from decimal import Decimal

FEATURE_NAMES = (
    "nacl_deviation_scaled",
    "impurity_ratio_scaled",
    "current_density_scaled",
    "cell_voltage_scaled",
    "caustic_pct_scaled",
)

SENTINEL_LOW_THRESHOLD = -9000.0
SENTINEL_HIGH_THRESHOLD = 9e15
MIN_SCALE_FLOOR = Decimal("1e-6")
NOMINAL_CELL_VOLTAGE_V = Decimal("3.15")
NOMINAL_CURRENT_DENSITY_KA = Decimal("4.50")
NOMINAL_CAUSTIC_PCT = Decimal("32.0")


@dataclass(frozen=True, slots=True)
class NormalizedCellSample:
    """Single cell sample after sentinel isolation, masking, and Decimal scaling."""

    reading_id: str
    bank_id: str
    cell_slot: int
    event_ms: int
    canonical_key: tuple[str, int, int, str]
    shard_tag: str
    policy_version: str
    policy_revision: int
    mask_weight: Decimal
    features: tuple[Decimal, ...]
    target_kwh: Decimal
    voltage_drift_mv: Decimal
    is_quarantined: bool
    quarantine_reason: str | None = None

    @property
    def is_effective(self) -> bool:
        return self.mask_weight > Decimal("0") and not self.is_quarantined


@dataclass(frozen=True, slots=True)
class NormStatsSummary:
    """Shifted Decimal variance and scale diagnostics across active masked samples."""

    policy_version: str
    policy_revision: int
    active_count: int
    masked_inactive_count: int
    sentinel_isolated_count: int
    feature_means: tuple[Decimal, ...]
    feature_stds: tuple[Decimal, ...]
    zero_variance_guarded: bool


@dataclass(frozen=True, slots=True)
class NormalizedMicroBatch:
    """Normalized micro-batch carrying policy version provenance."""

    slice_index: int
    policy_version: str
    policy_revision: int
    samples: tuple[NormalizedCellSample, ...]
    active_count: int
    masked_count: int
    isolated_count: int
