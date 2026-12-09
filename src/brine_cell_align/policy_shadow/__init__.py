"""Dual-policy shadow trial, coverage-gated takeover, and replay-breach rollback."""

from .contracts import (
    LOAD_BAND_HIGH,
    LOAD_BAND_LOW,
    LOAD_BAND_MID,
    LOAD_BANDS,
    PHASE_ABORTED,
    PHASE_IDLE,
    PHASE_READY,
    PHASE_ROLLED_BACK,
    PHASE_TAKEN_OVER,
    PHASE_TRIAL,
    DualRunBudget,
    LoadBandRule,
    ReplayEntry,
    ReplayVerdict,
    ShadowBatchVerdict,
    ShadowCandidateSpec,
    ShadowStateError,
)
from .service import PolicyShadowService

__all__ = [
    "DualRunBudget",
    "LOAD_BANDS",
    "LOAD_BAND_HIGH",
    "LOAD_BAND_LOW",
    "LOAD_BAND_MID",
    "LoadBandRule",
    "PHASE_ABORTED",
    "PHASE_IDLE",
    "PHASE_READY",
    "PHASE_ROLLED_BACK",
    "PHASE_TAKEN_OVER",
    "PHASE_TRIAL",
    "PolicyShadowService",
    "ReplayEntry",
    "ReplayVerdict",
    "ShadowBatchVerdict",
    "ShadowCandidateSpec",
    "ShadowStateError",
]
