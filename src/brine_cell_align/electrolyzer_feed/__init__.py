"""Electrolyzer brine feed ingestion, window gating, and micro-batch slicing."""

from .contracts import (
    ACTIVE_SLOT_STATE,
    INACTIVE_SLOT_STATES,
    BrineCellReading,
    FeedSlicePlan,
    MicroBatchSlice,
    RejectedReading,
    WindowGatePolicy,
)
from .service import ElectrolyzerFeedService

__all__ = [
    "ACTIVE_SLOT_STATE",
    "INACTIVE_SLOT_STATES",
    "BrineCellReading",
    "ElectrolyzerFeedService",
    "FeedSlicePlan",
    "MicroBatchSlice",
    "RejectedReading",
    "WindowGatePolicy",
]
