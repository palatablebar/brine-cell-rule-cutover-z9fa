"""End-to-end pipeline coordinator propagating policy snapshots across all seven modules."""

import hashlib
import json
import threading
from pathlib import Path
from typing import Any

from brine_cell_align.brine_feature_norm import BrineFeatureNormService, repack_screened_batches
from brine_cell_align.brine_replay_bench import BrineReplayBenchService
from brine_cell_align.caustic_grad_step import CausticGradStepService
from brine_cell_align.chlor_policy_wal import (
    BatchCommitRequest,
    ChlorPolicyWalService,
    FrozenPolicyError,
    PolicySnapshot,
)
from brine_cell_align.electrolyzer_feed import ElectrolyzerFeedService, WindowGatePolicy
from brine_cell_align.membrane_shard_red import MembraneShardRedService
from brine_cell_align.pinhole_leak_gate import PinholeLeakGateService
from brine_cell_align.policy_shadow import (
    PHASE_TAKEN_OVER,
    PHASE_READY,
    PHASE_TRIAL,
    DualRunBudget,
    PolicyShadowService,
    ShadowCandidateSpec,
)


class BrineCellCoordinator:
    """Coordinates feed ingestion, normalization, shard reduction, gradient step, gating, and WAL commits."""

    def __init__(self, db_path: str | Path = ":memory:", shadow_budget: DualRunBudget | None = None) -> None:
        self._wal = ChlorPolicyWalService(db_path)
        self._feed = ElectrolyzerFeedService()
        self._norm = BrineFeatureNormService()
        self._red = MembraneShardRedService()
        self._grad = CausticGradStepService()
        self._gate = PinholeLeakGateService()
        self._bench = BrineReplayBenchService()
        self._shadow = PolicyShadowService(budget=shadow_budget)
        self._lock = threading.RLock()
        self._last_batch_report: dict[str, Any] | None = None

    def close(self) -> None:
        self._wal.close()

    @property
    def wal(self) -> ChlorPolicyWalService:
        return self._wal

    @property
    def shadow(self) -> PolicyShadowService:
        return self._shadow

    def get_state(self) -> dict[str, Any]:
        with self._lock:
            return {
                "policy": self._wal.get_snapshot().to_dict(),
                "shadow": self._shadow.state_dict(),
                "last_batch_report": self._last_batch_report,
            }

    def get_audit(self, limit: int = 50) -> dict[str, Any]:
        with self._lock:
            snap = self._wal.get_snapshot()
            events = self._wal.list_audit_events(limit=limit)
            return {"active_version": snap.policy_version, "revision": snap.revision, "checkpoint_digest": snap.checkpoint_digest, "event_count": len(events), "events": events}

    def register_policy(self, policy_version: str, *, expected_revision: int, **kwargs: Any) -> dict[str, Any]:
        with self._lock:
            return self._wal.register_policy_version(policy_version, expected_revision=expected_revision, **kwargs).to_dict()

    def rollback_policy(self, target_version: str, *, expected_revision: int, reason: str = "operator_rollback") -> dict[str, Any]:
        with self._lock:
            r = self._wal.rollback_policy(target_version, expected_revision, reason=reason)
            return {"action": r.action, "target_version": r.target_version, "pre_revision": r.pre_revision, "post_revision": r.post_revision, "frozen_versions": list(r.frozen_versions), "frozen_revisions": list(r.frozen_revisions), "restored_digest": r.restored_digest, "reason": r.reason}

    def retract_batch(self, batch_id: str, *, expected_revision: int, reason: str = "late_retraction") -> dict[str, Any]:
        with self._lock:
            r = self._wal.retract_batch(batch_id, expected_revision, reason=reason)
            return {"action": r.action, "target_version": r.target_version, "pre_revision": r.pre_revision, "post_revision": r.post_revision, "frozen_versions": list(r.frozen_versions), "frozen_revisions": list(r.frozen_revisions), "restored_digest": r.restored_digest, "reason": r.reason}

    # ------------------------------------------------------------------ shadow lifecycle

    def register_shadow_candidate(self, spec: ShadowCandidateSpec) -> dict[str, Any]:
        with self._lock:
            state = self._shadow.register_candidate(spec, self._wal.get_snapshot())
            self._wal.append_audit_event(
                "SHADOW_REGISTER", spec.policy_version, self._wal.get_snapshot().revision, None,
                {"auto_takeover": spec.auto_takeover, "min_samples_per_band": spec.min_samples_per_band},
            )
            return state

    def shadow_state(self) -> dict[str, Any]:
        with self._lock:
            return self._shadow.state_dict()

    def attempt_takeover(self) -> dict[str, Any]:
        """System-gated takeover: only proceeds once coverage is complete and replay passes."""
        with self._lock:
            return self._shadow.takeover(self._wal)

    def abort_shadow(self, reason: str = "operator_abort") -> dict[str, Any]:
        with self._lock:
            return self._shadow.abort(self._wal, reason=reason)

    def run_shadow_replay(self) -> dict[str, Any]:
        """Replay verification; restores the old version on out-of-bounds or over-tolerance."""
        with self._lock:
            return self._shadow.replay_and_enforce(self._wal)

    # ------------------------------------------------------------------ batch pipeline

    def submit_batch(
        self, *, batch_id: str, expected_revision: int, raw_readings: list[dict[str, Any]],
        window_start_ms: int, window_end_ms: int, batch_size: int = 32,
        pad_to_batch: bool = False, snapshot_override: PolicySnapshot | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            active_snap = self._wal.get_snapshot()
            eval_snap = snapshot_override if snapshot_override is not None else active_snap
            gate_policy = WindowGatePolicy(window_start_ms, window_end_ms, eval_snap.allow_late_ms, batch_size)

            feed_plan = self._feed.ingest_mappings(raw_readings, gate_policy, pad_to_batch=pad_to_batch)
            norm_batches = self._norm.normalize_slices(feed_plan.slices, eval_snap)
            all_norm_samples = [s for nb in norm_batches for s in nb.samples]
            screened_samples, _, _ = self._gate.screen_samples(all_norm_samples, eval_snap)

            screened_batches = repack_screened_batches(norm_batches, screened_samples, eval_snap)
            moments = self._red.reduce_micro_batches(screened_batches, eval_snap)
            grad_step = self._grad.apply_step(self._grad.accumulate_moments(moments, eval_snap), eval_snap)

            drift_rows = [
                (s.bank_id, s.cell_slot, s.event_ms, s.voltage_drift_mv, s.features[2] if len(s.features) > 2 else s.mask_weight)
                for s in all_norm_samples if s.mask_weight > 0 or s.is_quarantined
            ]
            parity_report = self._bench.verify_five_way_parity(
                feed_plan.admitted_readings, gate_policy, eval_snap, micro_batch_size=max(1, min(batch_size, 7))
            )
            gate_decision = self._gate.evaluate_gate(moments, grad_step, active_snap, cell_drifts=drift_rows, parity_max_diff=parity_report.max_abs_diff)
            if not gate_decision.allow_commit:
                raise FrozenPolicyError(f"gate blocked commit ({gate_decision.gate_status}): {gate_decision.frozen_reason}")

            payload_digest = self._compute_payload_digest(batch_id, raw_readings, window_start_ms, window_end_ms, batch_size)
            summary = {
                "admitted": len(feed_plan.admitted_readings), "rejected_window": len(feed_plan.rejected_readings),
                "inactive_masked": feed_plan.inactive_count, "active_effective": moments.active_count,
                "quarantined_pinhole": gate_decision.quarantined_count, "tail_preserved": gate_decision.tail_preserved_count,
                "reduction_digest": moments.reduction_digest, "parity_max_diff": parity_report.max_abs_diff, "loss_mse": grad_step.loss_mse,
            }
            receipt = self._wal.commit_batch(
                BatchCommitRequest(
                    batch_id, payload_digest, eval_snap.policy_version, eval_snap.revision, expected_revision,
                    moments.active_count, grad_step.new_weights, grad_step.new_bias, grad_step.new_step_count,
                    gate_decision.gate_status, summary,
                )
            )
            report = {
                "commit": {"batch_id": receipt.batch_id, "deduplicated": receipt.deduplicated, "pre_revision": receipt.pre_revision, "post_revision": receipt.post_revision, "policy_version": receipt.policy_version, "checkpoint_digest": receipt.checkpoint_digest},
                "gate": {
                    "status": gate_decision.gate_status, "max_abs_drift_mv": gate_decision.max_abs_drift_mv,
                    "quarantined_count": gate_decision.quarantined_count, "tail_preserved_count": gate_decision.tail_preserved_count,
                    "alerts": [{"bank_id": a.bank_id, "cell_slot": a.cell_slot, "drift_mv": a.drift_mv, "severity": a.severity, "action": a.action} for a in gate_decision.alerts],
                },
                "metrics": summary, "weights": list(grad_step.new_weights), "bias": grad_step.new_bias,
            }
            report["shadow"] = (
                self._run_shadow_section(
                    batch_id=batch_id, raw_readings=raw_readings,
                    window_start_ms=window_start_ms, window_end_ms=window_end_ms,
                    batch_size=batch_size, pad_to_batch=pad_to_batch,
                    admitted_readings=feed_plan.admitted_readings, official_loss_mse=grad_step.loss_mse,
                )
                if not receipt.deduplicated
                else {"phase": self._shadow.phase, "skipped": "deduplicated_commit"}
            )
            self._last_batch_report = report
            return report

    def _run_shadow_section(
        self, *, batch_id: str, raw_readings: list[dict[str, Any]], window_start_ms: int, window_end_ms: int,
        batch_size: int, pad_to_batch: bool, admitted_readings: tuple, official_loss_mse: float,
    ) -> dict[str, Any]:
        """Runs the isolated shadow path after the official commit; never raises into it."""
        try:
            phase = self._shadow.phase
            if phase in (PHASE_TRIAL, PHASE_READY):
                verdict = self._shadow.evaluate_batch(
                    batch_id=batch_id, raw_readings=raw_readings,
                    window_start_ms=window_start_ms, window_end_ms=window_end_ms,
                    batch_size=batch_size, pad_to_batch=pad_to_batch,
                    official_loss_mse=official_loss_mse,
                )
                section = {"phase": self._shadow.phase, **verdict.to_dict()}
                if self._shadow.auto_takeover_ready:
                    try:
                        section["takeover"] = self._shadow.takeover(self._wal)
                    except Exception as exc:
                        section["takeover"] = {"performed": False, "reason": str(exc)}
                return section
            if phase == PHASE_TAKEN_OVER:
                self._shadow.record_post_takeover(batch_id, admitted_readings, official_loss_mse)
            return {"phase": phase}
        except Exception as exc:  # shadow path must never modify or break official results
            return {"phase": "ERROR", "error": f"{type(exc).__name__}:{exc}"}

    def run_demo(self) -> dict[str, Any]:
        snap = self._wal.get_snapshot()
        readings = self._bench.generate_synthetic_readings(48, seed=101)
        raw_dicts = [
            {
                "reading_id": r.reading_id, "bank_id": r.bank_id, "cell_slot": r.cell_slot, "event_ms": r.event_ms,
                "brine_nacl_gpl": r.brine_nacl_gpl, "impurity_ppm": r.impurity_ppm, "current_density_ka": r.current_density_ka,
                "cell_voltage_v": r.cell_voltage_v, "caustic_pct": r.caustic_pct, "dc_kwh_per_ton": r.dc_kwh_per_ton,
                "slot_state": r.slot_state, "shard_tag": r.shard_tag, "baseline_offset": r.baseline_offset,
            }
            for r in readings
        ]
        raw_dicts.append({"reading_id": "pinhole-outlier-01", "bank_id": "BANK-C", "cell_slot": 9, "event_ms": 1_700_000_000_500, "brine_nacl_gpl": 304.2, "impurity_ppm": 18.0, "current_density_ka": 4.5, "cell_voltage_v": 3.31, "caustic_pct": 31.8, "dc_kwh_per_ton": 2380.0, "slot_state": "ACTIVE", "shard_tag": "shard-1"})
        raw_dicts.append({"reading_id": "highload-tail-01", "bank_id": "BANK-D", "cell_slot": 12, "event_ms": 1_700_000_000_700, "brine_nacl_gpl": 306.0, "impurity_ppm": 12.5, "current_density_ka": 6.9, "cell_voltage_v": 3.555, "caustic_pct": 32.3, "dc_kwh_per_ton": 2255.0, "slot_state": "ACTIVE", "shard_tag": "shard-2"})
        return self.submit_batch(
            batch_id="demo-chlor-batch-001", expected_revision=snap.revision, raw_readings=raw_dicts,
            window_start_ms=1_700_000_000_000, window_end_ms=1_700_000_005_000, batch_size=12, pad_to_batch=True,
        )

    def _compute_payload_digest(self, batch_id: str, raw_readings: list[dict[str, Any]], window_start_ms: int, window_end_ms: int, batch_size: int) -> str:
        payload = json.dumps({"batch_id": batch_id, "window_start_ms": window_start_ms, "window_end_ms": window_end_ms, "batch_size": batch_size, "readings": raw_readings}, sort_keys=True).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()[:24]
