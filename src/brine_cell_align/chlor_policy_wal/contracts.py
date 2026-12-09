"""Public contracts and exceptions for the SQLite WAL chlor-alkali policy ledger."""

from dataclasses import dataclass, field
from typing import Any


class OptimisticLockError(RuntimeError):
    """Raised when expected_revision does not match the active ledger revision."""


class IdempotencyConflictError(RuntimeError):
    """Raised when a batch_id is replayed with a conflicting payload digest."""


class FrozenPolicyError(RuntimeError):
    """Raised when committing against a rolled-back policy version or frozen batch."""


class PolicyNotFoundError(KeyError):
    """Raised when a requested policy version or batch does not exist."""


@dataclass(frozen=True, slots=True)
class PolicySnapshot:
    """Immutable policy configuration and checkpoint anchor propagated across modules."""

    policy_version: str
    revision: int
    brine_target_gpl: float
    impurity_limit_ppm: float
    voltage_drift_mv_limit: float
    clip_norm: float
    learning_rate: float
    l2_reg: float
    allow_late_ms: int
    step_count: int
    weights: tuple[float, ...]
    bias: float
    checkpoint_digest: str
    frozen_versions: tuple[str, ...] = ()
    frozen_revisions: tuple[int, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "policy_version": self.policy_version,
            "revision": self.revision,
            "brine_target_gpl": self.brine_target_gpl,
            "impurity_limit_ppm": self.impurity_limit_ppm,
            "voltage_drift_mv_limit": self.voltage_drift_mv_limit,
            "clip_norm": self.clip_norm,
            "learning_rate": self.learning_rate,
            "l2_reg": self.l2_reg,
            "allow_late_ms": self.allow_late_ms,
            "step_count": self.step_count,
            "weights": list(self.weights),
            "bias": self.bias,
            "checkpoint_digest": self.checkpoint_digest,
            "frozen_versions": list(self.frozen_versions),
            "frozen_revisions": list(self.frozen_revisions),
        }


@dataclass(frozen=True, slots=True)
class BatchCommitRequest:
    """Payload submitted to commit an aligned batch step under optimistic lock."""

    batch_id: str
    payload_digest: str
    policy_version: str
    policy_revision: int
    expected_revision: int
    active_samples: int
    new_weights: tuple[float, ...]
    new_bias: float
    new_step_count: int
    gate_status: str
    summary: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class BatchCommitReceipt:
    """Result of an idempotent WAL commit."""

    batch_id: str
    deduplicated: bool
    pre_revision: int
    post_revision: int
    policy_version: str
    checkpoint_digest: str
    gate_status: str


@dataclass(frozen=True, slots=True)
class RollbackReceipt:
    """Result of a policy rollback or late batch retraction."""

    action: str
    target_version: str
    pre_revision: int
    post_revision: int
    frozen_versions: tuple[str, ...]
    frozen_revisions: tuple[int, ...]
    restored_digest: str
    reason: str
