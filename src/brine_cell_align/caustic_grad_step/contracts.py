"""Contracts for deterministic caustic specific-energy gradient accumulation."""

from dataclasses import dataclass
from decimal import Decimal

GRAD_DECIMAL_PREC = 50


class StaleGradientPolicyError(ValueError):
    """Raised when reduced moments do not match the active policy snapshot."""


@dataclass(frozen=True, slots=True)
class GradAccumulator:
    """Unnormalized gradient sum accumulated across micro-batches or shards."""

    policy_version: str
    policy_revision: int
    total_weight: Decimal
    active_samples: int
    sum_grad_weights: tuple[Decimal, ...]
    sum_grad_bias: Decimal
    sum_sq_error: Decimal


@dataclass(frozen=True, slots=True)
class GradStepResult:
    """Deterministic parameter update produced after full-batch gradient reduction."""

    policy_version: str
    policy_revision: int
    active_samples: int
    total_weight: float
    loss_mse: float
    raw_grad_norm: float
    clipped_grad_norm: float
    effective_lr: float
    was_clipped: bool
    new_weights: tuple[float, ...]
    new_bias: float
    new_step_count: int
    zero_update: bool
