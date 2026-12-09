"""Deterministic regression gradient accumulation, norm clipping, and LR scheduling."""

import math
from decimal import Decimal, localcontext
from typing import Iterable

from brine_cell_align.chlor_policy_wal.contracts import PolicySnapshot
from brine_cell_align.membrane_shard_red.contracts import ReducedBatchMoments

from .contracts import (
    GRAD_DECIMAL_PREC,
    GradAccumulator,
    GradStepResult,
    StaleGradientPolicyError,
)


class CausticGradStepService:
    """Accumulates exact unnormalized gradients across micro-batches before clipping and stepping."""

    def __init__(self, prec: int = GRAD_DECIMAL_PREC, decay_rate: float = 0.05) -> None:
        if prec < 28:
            raise ValueError("prec must be >= 28")
        if decay_rate < 0.0:
            raise ValueError("decay_rate must be >= 0.0")
        self._prec = prec
        self._decay_rate = Decimal(str(decay_rate))

    def accumulate_moments(
        self,
        moments: ReducedBatchMoments,
        policy: PolicySnapshot,
    ) -> GradAccumulator:
        if moments.policy_version != policy.policy_version or moments.policy_revision != policy.revision:
            raise StaleGradientPolicyError(
                f"moments bound to {moments.policy_version}@{moments.policy_revision}, "
                f"expected {policy.policy_version}@{policy.revision}"
            )
        dim = len(policy.weights)
        if not moments.ordered_effective or moments.total_weight <= Decimal("0"):
            return GradAccumulator(
                policy_version=policy.policy_version,
                policy_revision=policy.revision,
                total_weight=Decimal("0"),
                active_samples=0,
                sum_grad_weights=tuple(Decimal("0") for _ in range(dim)),
                sum_grad_bias=Decimal("0"),
                sum_sq_error=Decimal("0"),
            )

        with localcontext() as ctx:
            ctx.prec = self._prec
            w_dec = tuple(Decimal(str(w)) for w in policy.weights)
            b_dec = Decimal(str(policy.bias))
            grad_w = [Decimal("0") for _ in range(dim)]
            grad_b = Decimal("0")
            sq_err_sum = Decimal("0")
            total_w = Decimal("0")

            for _, feats, target_kwh, weight in moments.ordered_effective:
                if weight <= Decimal("0"):
                    continue
                pred = b_dec
                for idx in range(dim):
                    pred += w_dec[idx] * feats[idx]
                err = pred - target_kwh
                total_w += weight
                sq_err_sum += weight * err * err
                grad_b += weight * err
                for idx in range(dim):
                    grad_w[idx] += weight * err * feats[idx]

            return GradAccumulator(
                policy_version=policy.policy_version,
                policy_revision=policy.revision,
                total_weight=total_w,
                active_samples=moments.active_count,
                sum_grad_weights=tuple(grad_w),
                sum_grad_bias=grad_b,
                sum_sq_error=sq_err_sum,
            )

    def merge_accumulators(
        self,
        accumulators: Iterable[GradAccumulator],
        policy: PolicySnapshot,
    ) -> GradAccumulator:
        acc_list = list(accumulators)
        dim = len(policy.weights)
        sum_w = [Decimal("0") for _ in range(dim)]
        sum_b = Decimal("0")
        sum_sq = Decimal("0")
        total_w = Decimal("0")
        active = 0
        with localcontext() as ctx:
            ctx.prec = self._prec
            for acc in acc_list:
                if acc.policy_version != policy.policy_version or acc.policy_revision != policy.revision:
                    raise StaleGradientPolicyError(
                        f"accumulator bound to {acc.policy_version}@{acc.policy_revision}, "
                        f"expected {policy.policy_version}@{policy.revision}"
                    )
                total_w += acc.total_weight
                active += acc.active_samples
                sum_b += acc.sum_grad_bias
                sum_sq += acc.sum_sq_error
                for idx in range(dim):
                    sum_w[idx] += acc.sum_grad_weights[idx]
        return GradAccumulator(
            policy_version=policy.policy_version,
            policy_revision=policy.revision,
            total_weight=total_w,
            active_samples=active,
            sum_grad_weights=tuple(sum_w),
            sum_grad_bias=sum_b,
            sum_sq_error=sum_sq,
        )

    def apply_step(
        self,
        accumulator: GradAccumulator,
        policy: PolicySnapshot,
    ) -> GradStepResult:
        if accumulator.policy_version != policy.policy_version or accumulator.policy_revision != policy.revision:
            raise StaleGradientPolicyError(
                f"accumulator bound to {accumulator.policy_version}@{accumulator.policy_revision}, "
                f"expected {policy.policy_version}@{policy.revision}"
            )

        effective_lr = self.scheduled_learning_rate(policy.learning_rate, policy.step_count)
        if accumulator.total_weight <= Decimal("0") or accumulator.active_samples == 0:
            return GradStepResult(
                policy_version=policy.policy_version,
                policy_revision=policy.revision,
                active_samples=0,
                total_weight=0.0,
                loss_mse=0.0,
                raw_grad_norm=0.0,
                clipped_grad_norm=0.0,
                effective_lr=effective_lr,
                was_clipped=False,
                new_weights=policy.weights,
                new_bias=policy.bias,
                new_step_count=policy.step_count,
                zero_update=True,
            )

        with localcontext() as ctx:
            ctx.prec = self._prec
            dim = len(policy.weights)
            w_dec = [Decimal(str(w)) for w in policy.weights]
            b_dec = Decimal(str(policy.bias))
            l2_dec = Decimal(str(policy.l2_reg))
            clip_dec = Decimal(str(policy.clip_norm))
            lr_dec = Decimal(str(effective_lr))

            mean_gw = [
                (accumulator.sum_grad_weights[idx] / accumulator.total_weight) + (l2_dec * w_dec[idx])
                for idx in range(dim)
            ]
            mean_gb = accumulator.sum_grad_bias / accumulator.total_weight
            mse_dec = accumulator.sum_sq_error / accumulator.total_weight

            sq_norm = sum(g * g for g in mean_gw) + (mean_gb * mean_gb)
            raw_norm = sq_norm.sqrt() if sq_norm > Decimal("0") else Decimal("0")
            scale = Decimal("1")
            was_clipped = False
            if clip_dec > Decimal("0") and raw_norm > clip_dec:
                scale = clip_dec / raw_norm
                was_clipped = True

            clipped_gw = [g * scale for g in mean_gw]
            clipped_gb = mean_gb * scale
            clipped_norm = raw_norm * scale

            next_w = tuple(round(float(w_dec[idx] - lr_dec * clipped_gw[idx]), 12) for idx in range(dim))
            next_b = round(float(b_dec - lr_dec * clipped_gb), 12)

            return GradStepResult(
                policy_version=policy.policy_version,
                policy_revision=policy.revision,
                active_samples=accumulator.active_samples,
                total_weight=float(accumulator.total_weight),
                loss_mse=round(float(mse_dec), 10),
                raw_grad_norm=round(float(raw_norm), 10),
                clipped_grad_norm=round(float(clipped_norm), 10),
                effective_lr=round(effective_lr, 10),
                was_clipped=was_clipped,
                new_weights=next_w,
                new_bias=next_b,
                new_step_count=policy.step_count + 1,
                zero_update=False,
            )

    def scheduled_learning_rate(self, base_lr: float, step_count: int) -> float:
        denom = math.sqrt(1.0 + float(self._decay_rate) * max(0, step_count))
        return float(base_lr) / denom
