"""Contracts for exact Decimal shard moment aggregation."""

from dataclasses import dataclass
from decimal import Decimal

DECIMAL_CONTEXT_PREC = 60
QUANTIZE_PLACES = Decimal("1e-18")


class ShardMismatchError(ValueError):
    """Raised when shard buckets carry incompatible policy versions or dimensions."""


@dataclass(frozen=True, slots=True)
class ShardMomentBucket:
    """Partial anchored Decimal moment state for a single electrolyzer shard or micro-batch."""

    shard_id: str
    policy_version: str
    policy_revision: int
    active_count: int
    masked_count: int
    quarantined_count: int
    total_weight: Decimal
    feature_anchors: tuple[Decimal, ...]
    feature_shifted_sums: tuple[Decimal, ...]
    feature_shifted_sq: tuple[Decimal, ...]
    target_anchor: Decimal
    target_shifted_sum: Decimal
    target_shifted_sq: Decimal
    max_abs_drift_mv: Decimal
    canonical_keys: tuple[tuple[str, int, int, str], ...]
    ordered_effective: tuple[tuple[tuple[str, int, int, str], tuple[Decimal, ...], Decimal, Decimal], ...]


@dataclass(frozen=True, slots=True)
class ReducedBatchMoments:
    """Merged exact Decimal moments invariant to micro-batch size, shard cut, and permutation."""

    policy_version: str
    policy_revision: int
    shard_count: int
    active_count: int
    masked_count: int
    quarantined_count: int
    total_weight: Decimal
    feature_means: tuple[Decimal, ...]
    feature_variances: tuple[Decimal, ...]
    target_mean: Decimal
    target_variance: Decimal
    max_abs_drift_mv: Decimal
    reduction_digest: str
    ordered_effective: tuple[tuple[tuple[str, int, int, str], tuple[Decimal, ...], Decimal, Decimal], ...]
