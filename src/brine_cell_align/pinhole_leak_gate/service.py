"""Membrane pinhole anomaly isolation, parity verification, and replacement gating."""

from dataclasses import replace
from decimal import Decimal
from typing import Iterable

from brine_cell_align.brine_feature_norm.contracts import NormalizedCellSample
from brine_cell_align.caustic_grad_step.contracts import GradStepResult
from brine_cell_align.chlor_policy_wal.contracts import PolicySnapshot
from brine_cell_align.membrane_shard_red.contracts import ReducedBatchMoments

from .contracts import (
    DEFAULT_PARITY_TOLERANCE,
    CellDriftAlert,
    PinholeGateDecision,
    ShardAnomalySummary,
)


class PinholeLeakGateService:
    """Adjudicates stale-policy freezes, cross-shard parity, and membrane pinhole alerts."""

    def __init__(
        self,
        parity_tolerance: float = DEFAULT_PARITY_TOLERANCE,
        quarantine_multiplier: float = 2.4,
        high_load_z_threshold: float = 1.4,
    ) -> None:
        if parity_tolerance <= 0.0:
            raise ValueError("parity_tolerance must be positive")
        if quarantine_multiplier <= 1.0:
            raise ValueError("quarantine_multiplier must be > 1.0")
        self._parity_tol = parity_tolerance
        self._quarantine_mult = quarantine_multiplier
        self._high_load_z = high_load_z_threshold

    def screen_samples(
        self, samples: Iterable[NormalizedCellSample], active_policy: PolicySnapshot, *, tail_weight: Decimal = Decimal("0.5"),
    ) -> tuple[tuple[NormalizedCellSample, ...], tuple[CellDriftAlert, ...], int]:
        """Isolates severe pinhole voltage-drift outliers while downweighting legitimate high-load tails."""
        watch_mv = float(active_policy.voltage_drift_mv_limit)
        quarantine_mv = watch_mv * self._quarantine_mult
        screened, alerts, tail_count = [], [], 0

        for sample in samples:
            if not sample.is_effective:
                screened.append(sample)
                continue
            abs_drift = abs(float(sample.voltage_drift_mv))
            curr_scaled = abs(float(sample.features[2])) if len(sample.features) > 2 else 0.0
            if abs_drift >= quarantine_mv:
                alerts.append(CellDriftAlert(sample.bank_id, sample.cell_slot, sample.event_ms, round(float(sample.voltage_drift_mv), 3), "CRITICAL", "REPLACE_MEMBRANE"))
                screened.append(replace(sample, mask_weight=Decimal("0"), is_quarantined=True, quarantine_reason="PINHOLE_VOLTAGE_EXCURSION"))
            elif abs_drift >= watch_mv:
                alerts.append(CellDriftAlert(sample.bank_id, sample.cell_slot, sample.event_ms, round(float(sample.voltage_drift_mv), 3), "WATCH", "INSPECT_CELL"))
                screened.append(sample)
            elif curr_scaled >= self._high_load_z:
                tail_count += 1
                screened.append(replace(sample, mask_weight=tail_weight))
            else:
                screened.append(sample)
        return tuple(screened), tuple(alerts), tail_count

    def evaluate_gate(
        self,
        moments: ReducedBatchMoments,
        grad_step: GradStepResult,
        active_policy: PolicySnapshot,
        *,
        cell_drifts: Iterable[tuple[str, int, int, Decimal, Decimal]] = (),
        parity_max_diff: float = 0.0,
    ) -> PinholeGateDecision:
        """Evaluates freshness, parity, and pinhole drift."""
        frozen_reason = self._check_version_freshness(moments, grad_step, active_policy)
        if frozen_reason is not None:
            return PinholeGateDecision(
                moments.policy_version, moments.policy_revision, "FROZEN_STALE_POLICY", False, frozen_reason,
                parity_max_diff, float(moments.max_abs_drift_mv), 0, 0, (), (),
                {"active_policy_version": active_policy.policy_version, "active_policy_revision": active_policy.revision},
            )
        if parity_max_diff > self._parity_tol:
            return PinholeGateDecision(
                active_policy.policy_version, active_policy.revision, "PARITY_BREACH", False, None,
                parity_max_diff, float(moments.max_abs_drift_mv), 0, 0, (), (), {"parity_tolerance": self._parity_tol},
            )

        watch_mv = float(active_policy.voltage_drift_mv_limit)
        quarantine_mv = watch_mv * self._quarantine_mult
        alerts, bank_stats = [], {}
        tail_preserved_total, quarantined_total, watch_count = 0, 0, 0

        for bank_id, cell_slot, event_ms, drift_dec, curr_scaled_dec in sorted(cell_drifts, key=lambda r: (r[0], r[1], r[2])):
            drift_val = float(drift_dec)
            abs_drift, curr_scaled = abs(drift_val), float(curr_scaled_dec)
            stat = bank_stats.setdefault(bank_id, {"count": 0, "max_drift": 0.0, "tail": 0, "quarantined": 0, "watch": 0})
            stat["count"] = int(stat["count"]) + 1
            stat["max_drift"] = max(float(stat["max_drift"]), abs_drift)

            if abs_drift >= quarantine_mv:
                quarantined_total += 1
                stat["quarantined"] = int(stat["quarantined"]) + 1
                alerts.append(CellDriftAlert(bank_id, cell_slot, event_ms, round(drift_val, 3), "CRITICAL", "REPLACE_MEMBRANE"))
            elif abs_drift >= watch_mv:
                watch_count += 1
                stat["watch"] = int(stat["watch"]) + 1
                alerts.append(CellDriftAlert(bank_id, cell_slot, event_ms, round(drift_val, 3), "WATCH", "INSPECT_CELL"))
            elif abs(curr_scaled) >= self._high_load_z:
                tail_preserved_total += 1
                stat["tail"] = int(stat["tail"]) + 1

        bank_summaries = []
        for bank_id in sorted(bank_stats):
            st = bank_stats[bank_id]
            q_n, w_n, t_n = int(st["quarantined"]), int(st["watch"]), int(st["tail"])
            disp = "QUARANTINED" if q_n > 0 else ("WATCH" if w_n > 0 else ("TAIL_DOWNWEIGHTED_PRESERVED" if t_n > 0 else "NOMINAL"))
            bank_summaries.append(ShardAnomalySummary(bank_id, int(st["count"]), round(float(st["max_drift"]), 3), t_n, q_n, disp))

        max_obs_drift = max([float(moments.max_abs_drift_mv)] + [abs(a.drift_mv) for a in alerts], default=0.0)
        gate_status = "REPLACE_MEMBRANE" if quarantined_total > 0 else ("WATCH" if (watch_count > 0 or max_obs_drift >= watch_mv) else "PASS")
        return PinholeGateDecision(
            active_policy.policy_version, active_policy.revision, gate_status, True, None, parity_max_diff,
            round(max_obs_drift, 3), tail_preserved_total, quarantined_total, tuple(alerts), tuple(bank_summaries),
            {"watch_mv_limit": watch_mv, "quarantine_mv_limit": round(quarantine_mv, 3), "watch_count": watch_count, "loss_mse": grad_step.loss_mse, "zero_update": grad_step.zero_update},
        )

    def _check_version_freshness(self, moments: ReducedBatchMoments, grad_step: GradStepResult, active_policy: PolicySnapshot) -> str | None:
        if moments.policy_version in active_policy.frozen_versions:
            return f"frozen_version:{moments.policy_version}"
        if moments.policy_revision in active_policy.frozen_revisions:
            return f"frozen_revision:{moments.policy_revision}"
        if grad_step.policy_version in active_policy.frozen_versions:
            return f"frozen_grad_version:{grad_step.policy_version}"
        if grad_step.policy_revision in active_policy.frozen_revisions:
            return f"frozen_grad_revision:{grad_step.policy_revision}"
        if moments.policy_version != active_policy.policy_version or moments.policy_revision != active_policy.revision:
            return f"stale_snapshot:{moments.policy_version}@{moments.policy_revision}!=active:{active_policy.policy_version}@{active_policy.revision}"
        if grad_step.policy_version != active_policy.policy_version or grad_step.policy_revision != active_policy.revision:
            return f"stale_grad:{grad_step.policy_version}@{grad_step.policy_revision}!=active:{active_policy.policy_version}@{active_policy.revision}"
        return None
