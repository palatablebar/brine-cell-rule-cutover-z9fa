"""Brine feature scaling, inactive-slot zero masking, and sentinel isolation."""

from .contracts import (
    FEATURE_NAMES,
    MIN_SCALE_FLOOR,
    SENTINEL_HIGH_THRESHOLD,
    SENTINEL_LOW_THRESHOLD,
    NormalizedCellSample,
    NormalizedMicroBatch,
    NormStatsSummary,
)
from .service import BrineFeatureNormService, repack_screened_batches

__all__ = [
    "BrineFeatureNormService",
    "FEATURE_NAMES",
    "MIN_SCALE_FLOOR",
    "NormalizedCellSample",
    "NormalizedMicroBatch",
    "NormStatsSummary",
    "SENTINEL_HIGH_THRESHOLD",
    "SENTINEL_LOW_THRESHOLD",
    "repack_screened_batches",
]
