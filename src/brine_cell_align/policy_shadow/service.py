"""Dual-policy shadow evaluation, load-band coverage gating, replay verification, and takeover."""

import math
import threading
import time
from collections import deque
from dataclasses import replace
from typing import Any, Iterable

from brine_cell_align.brine_feature_norm import BrineFeatureNormService, repack_screened_batches
from brine_cell_align.brine_replay_bench import BrineReplayBenchService
from brine_cell_align.caustic_grad_step import CausticGradStepService
from brine_cell_align.chlor_policy_wal import ChlorPolicyWalService, PolicySnapshot
from brine_cell_align.electrolyzer_feed import (
    BrineCellReading,
    ElectrolyzerFeedService,
    WindowGatePolicy,
)
from brine_cell_align.membrane_shard_red import MembraneShardRedService
from brine_cell_align.pinhole_leak_gate import PinholeLeakGateService

from .contracts import (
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

_LARGE_OFFSET = 1e9
_ABS_LOSS_CAP = 1e9


class PolicyShadowService:
    """Runs a candidate policy in parallel with the official path without mutating it.

    The shadow path re-evaluates each committed batch under the candidate snapshot purely
    in memory, accumulates per-load-band trial coverage, retains admitted readings for
    replay verification, and only takes over (activates the candidate in the WAL) once
    coverage is complete and replay stays in bounds and within tolerance. Replay breaches
    restore the old version: the candidate is aborted before takeover, or rolled back after.
    """

    def __init__(self, budget: DualRunBudget | None = None, band_rule: LoadBandRule | None = None) -> None:
        self._budget = budget or DualRunBudget()
        self._band_rule = band_rule or LoadBandRule()
        self._feed = ElectrolyzerFeedService()
        self._norm = BrineFeatureNormService()
        self._red = MembraneShardRedService()
        self._grad = CausticGradStepService()
        self._gate = PinholeLeakGateService()
        self._bench = BrineReplayBenchService()
        self._lock = threading.RLock()
        self._spec: ShadowCandidateSpec | None = None
        self._candidate_snap: PolicySnapshot | None = None
        self._taken_over_spec: ShadowCandidateSpec | None = None
        self._phase = PHASE_IDLE
        self._coverage = {band: 0 for band in LOAD_BANDS}
        self._batches_shadowed = 0
        self._budget_breaches = 0
        self._circuit_open = False
        self._replay_store: deque[ReplayEntry] = deque()
        self._replay_readings = 0
        self._previous_version: str | None = None
        self._taken_over_revision: int | None = None
        self._last_replay: ReplayVerdict | None = None
        self._last_error: str | None = None

    # ------------------------------------------------------------------ lifecycle

    def register_candidate(self, spec: ShadowCandidateSpec, active_snap: PolicySnapshot) -> dict[str, Any]:
        """Registers (or replaces) a candidate policy; shadow trial restarts from the active checkpoint."""
        if not spec.policy_version.strip():
            raise ShadowStateError("candidate policy_version must be non-empty")
        if spec.min_samples_per_band < 0:
            raise ShadowStateError("min_samples_per_band must be >= 0")
        if spec.replay_parity_tol <= 0.0 or spec.replay_max_loss_ratio <= 0.0:
            raise ShadowStateError("replay tolerances must be positive")
        if spec.kwh_estimate_floor >= spec.kwh_estimate_ceiling:
            raise ShadowStateError("kwh estimate bounds are inverted")
        with self._lock:
            self._spec = spec
            self._candidate_snap = replace(
                active_snap,
                policy_version=spec.policy_version,
                brine_target_gpl=spec.brine_target_gpl,
                impurity_limit_ppm=spec.impurity_limit_ppm,
                voltage_drift_mv_limit=spec.voltage_drift_mv_limit,
                clip_norm=spec.clip_norm,
                learning_rate=spec.learning_rate,
                l2_reg=spec.l2_reg,
                allow_late_ms=spec.allow_late_ms,
                checkpoint_digest=f"shadow:{active_snap.checkpoint_digest}",
                frozen_versions=(),
                frozen_revisions=(),
            )
            self._phase = PHASE_TRIAL
            self._coverage = {band: 0 for band in LOAD_BANDS}
            self._batches_shadowed = 0
            self._budget_breaches = 0
            self._circuit_open = False
            self._replay_store.clear()
            self._replay_readings = 0
            self._previous_version = None
            self._taken_over_revision = None
            self._taken_over_spec = None
            self._last_replay = None
            self._last_error = None
            return self.state_dict()

    def abort(self, wal: ChlorPolicyWalService, reason: str = "operator_abort") -> dict[str, Any]:
        """Aborts the candidate before takeover and freezes its version in the WAL."""
        with self._lock:
            if self._phase not in (PHASE_TRIAL, PHASE_READY):
                raise ShadowStateError(f"cannot abort candidate in phase {self._phase}")
            self._abort_locked(wal, reason)
            return self.state_dict()

    def takeover(self, wal: ChlorPolicyWalService) -> dict[str, Any]:
        """Activates the candidate once coverage is complete and replay passes; system-gated."""
        with self._lock:
            if self._phase not in (PHASE_TRIAL, PHASE_READY) or self._spec is None or self._candidate_snap is None:
                raise ShadowStateError(f"no active candidate to take over (phase={self._phase})")
            missing = self.missing_bands()
            if missing or self._batches_shadowed < 1:
                raise ShadowStateError(
                    f"coverage incomplete; shadow trial still missing bands {missing} "
                    f"(batches_shadowed={self._batches_shadowed})"
                )
            verdict = self._replay_verify(self._candidate_snap, self._spec)
            self._last_replay = verdict
            if not verdict.passed:
                self._abort_locked(wal, f"replay_breach:{';'.join(verdict.failures)}")
                raise ShadowStateError(
                    f"replay verification failed ({'; '.join(verdict.failures)}); candidate aborted, old version kept"
                )
            active = wal.get_snapshot()
            spec = self._spec
            self._previous_version = active.policy_version
            new_snap = wal.register_policy_version(
                spec.policy_version,
                expected_revision=active.revision,
                brine_target_gpl=spec.brine_target_gpl,
                impurity_limit_ppm=spec.impurity_limit_ppm,
                voltage_drift_mv_limit=spec.voltage_drift_mv_limit,
                clip_norm=spec.clip_norm,
                learning_rate=spec.learning_rate,
                l2_reg=spec.l2_reg,
                allow_late_ms=spec.allow_late_ms,
            )
            self._taken_over_spec = spec
            self._taken_over_revision = new_snap.revision
            self._phase = PHASE_TAKEN_OVER
            wal.append_audit_event(
                "SHADOW_TAKEOVER", spec.policy_version, new_snap.revision, None,
                {
                    "previous_version": self._previous_version,
                    "coverage": dict(self._coverage),
                    "batches_shadowed": self._batches_shadowed,
                    "replay_max_parity_diff": verdict.max_parity_diff,
                },
            )
            return {
                "performed": True,
                "candidate_version": spec.policy_version,
                "previous_version": self._previous_version,
                "post_revision": new_snap.revision,
                "checkpoint_digest": new_snap.checkpoint_digest,
            }

    def rollback_after_takeover(self, wal: ChlorPolicyWalService, reason: str = "shadow_replay_breach") -> dict[str, Any]:
        """Restores the pre-takeover official version after a post-takeover replay breach."""
        with self._lock:
            if self._phase != PHASE_TAKEN_OVER or not self._previous_version:
                raise ShadowStateError(f"no taken-over candidate to roll back (phase={self._phase})")
            receipt = wal.rollback_policy(self._previous_version, wal.get_snapshot().revision, reason=reason)
            wal.append_audit_event(
                "SHADOW_ROLLBACK", self._previous_version, receipt.post_revision, None,
                {"reason": reason, "rolled_back_from": self._spec.policy_version if self._spec else None},
            )
            self._phase = PHASE_ROLLED_BACK
            self._spec = None
            self._candidate_snap = None
            return {
                "action": receipt.action,
                "restored_version": receipt.target_version,
                "post_revision": receipt.post_revision,
                "frozen_versions": list(receipt.frozen_versions),
                "reason": reason,
            }

    def replay_and_enforce(self, wal: ChlorPolicyWalService) -> dict[str, Any]:
        """Runs replay verification and restores the old version on any breach."""
        with self._lock:
            phase = self._phase
            if phase in (PHASE_TRIAL, PHASE_READY):
                snap, spec = self._candidate_snap, self._spec
            elif phase == PHASE_TAKEN_OVER:
                snap, spec = wal.get_snapshot(), self._taken_over_spec
            else:
                return {"action": "none", "phase": phase, "verdict": None}
            if snap is None or spec is None:
                return {"action": "none", "phase": phase, "verdict": None}
            verdict = self._replay_verify(snap, spec)
            self._last_replay = verdict
            if verdict.passed:
                return {"action": "none", "phase": phase, "verdict": verdict.to_dict()}
            if phase == PHASE_TAKEN_OVER:
                rollback = self.rollback_after_takeover(wal, reason=f"replay_breach:{';'.join(verdict.failures)}")
                return {"action": "rolled_back", "phase": self._phase, "verdict": verdict.to_dict(), "rollback": rollback}
            self._abort_locked(wal, f"replay_breach:{';'.join(verdict.failures)}")
            return {"action": "aborted", "phase": self._phase, "verdict": verdict.to_dict()}

    def update_replay_bounds(self, kwh_floor: float, kwh_ceiling: float) -> dict[str, Any]:
        """Tightens post-takeover replay estimate bounds (process envelope change)."""
        if kwh_floor >= kwh_ceiling:
            raise ShadowStateError("kwh estimate bounds are inverted")
        with self._lock:
            if self._phase != PHASE_TAKEN_OVER or self._taken_over_spec is None:
                raise ShadowStateError(f"replay bounds only apply after takeover (phase={self._phase})")
            self._taken_over_spec = replace(
                self._taken_over_spec,
                kwh_estimate_floor=float(kwh_floor),
                kwh_estimate_ceiling=float(kwh_ceiling),
            )
            return self.state_dict()

    # ------------------------------------------------------------------ per-batch shadow path

    def evaluate_batch(
        self,
        *,
        batch_id: str,
        raw_readings: list[dict[str, Any]],
        window_start_ms: int,
        window_end_ms: int,
        batch_size: int,
        pad_to_batch: bool,
        official_loss_mse: float,
    ) -> ShadowBatchVerdict:
        """Re-runs one committed batch under the candidate policy, fully isolated from official state."""
        with self._lock:
            spec, snap = self._spec, self._candidate_snap
            if spec is None or snap is None or self._phase not in (PHASE_TRIAL, PHASE_READY):
                return ShadowBatchVerdict(batch_id, None, True, f"phase={self._phase}")
            if self._circuit_open:
                return ShadowBatchVerdict(batch_id, spec.policy_version, True, "budget_circuit_open")

        t0 = time.perf_counter()
        try:
            gate = WindowGatePolicy(window_start_ms, window_end_ms, snap.allow_late_ms, batch_size)
            plan = self._feed.ingest_mappings(raw_readings, gate, pad_to_batch=pad_to_batch)
            norm_batches = self._norm.normalize_slices(plan.slices, snap)
            all_samples = [s for nb in norm_batches for s in nb.samples]
            screened, _, _ = self._gate.screen_samples(all_samples, snap)
            repacked = repack_screened_batches(norm_batches, screened, snap)
            moments = self._red.reduce_micro_batches(repacked, snap)
            step = self._grad.apply_step(self._grad.accumulate_moments(moments, snap), snap)
            drift_rows = [
                (s.bank_id, s.cell_slot, s.event_ms, s.voltage_drift_mv, s.features[2] if len(s.features) > 2 else s.mask_weight)
                for s in all_samples if s.mask_weight > 0 or s.is_quarantined
            ]
            decision = self._gate.evaluate_gate(moments, step, snap, cell_drifts=drift_rows, parity_max_diff=0.0)
            band_counts = self._classify_bands(plan.admitted_readings)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            with self._lock:
                self._batches_shadowed += 1
                for band, count in band_counts.items():
                    self._coverage[band] += count
                self._append_replay_entry(ReplayEntry(batch_id, plan.admitted_readings, float(official_loss_mse)), spec)
                if elapsed_ms > self._budget.max_elapsed_ms:
                    self._budget_breaches += 1
                    if self._budget_breaches >= self._budget.max_breaches:
                        self._circuit_open = True
                if self._phase == PHASE_TRIAL and not self.missing_bands():
                    self._phase = PHASE_READY

            return ShadowBatchVerdict(
                batch_id=batch_id,
                candidate_version=spec.policy_version,
                deferred=False,
                defer_reason=None,
                would_be_weights=tuple(step.new_weights),
                would_be_bias=step.new_bias,
                would_be_loss_mse=step.loss_mse,
                would_be_gate_status=decision.gate_status,
                would_be_alerts=tuple(
                    {"bank_id": a.bank_id, "cell_slot": a.cell_slot, "drift_mv": a.drift_mv, "severity": a.severity, "action": a.action}
                    for a in decision.alerts
                ),
                band_counts=band_counts,
                elapsed_ms=round(elapsed_ms, 4),
            )
        except Exception as exc:  # shadow must never break the official path
            with self._lock:
                self._last_error = f"{type(exc).__name__}:{exc}"
            return ShadowBatchVerdict(batch_id, spec.policy_version, True, f"shadow_error:{exc}")

    def record_post_takeover(self, batch_id: str, readings: Iterable[BrineCellReading], official_loss_mse: float) -> None:
        """Retains post-takeover official batches so replay keeps supervising the new version."""
        with self._lock:
            if self._phase != PHASE_TAKEN_OVER or self._taken_over_spec is None:
                return
            self._append_replay_entry(ReplayEntry(batch_id, tuple(readings), float(official_loss_mse)), self._taken_over_spec)

    # ------------------------------------------------------------------ state queries

    @property
    def phase(self) -> str:
        with self._lock:
            return self._phase

    def missing_bands(self) -> list[str]:
        with self._lock:
            spec = self._spec
            if spec is None:
                return list(LOAD_BANDS)
            return [band for band in LOAD_BANDS if self._coverage[band] < spec.min_samples_per_band]

    @property
    def auto_takeover_ready(self) -> bool:
        with self._lock:
            return (
                self._spec is not None
                and self._spec.auto_takeover
                and self._phase in (PHASE_TRIAL, PHASE_READY)
                and self._batches_shadowed >= 1
                and not self._circuit_open
                and not self.missing_bands()
            )

    def state_dict(self) -> dict[str, Any]:
        with self._lock:
            spec = self._spec
            return {
                "phase": self._phase,
                "candidate_version": spec.policy_version if spec else None,
                "previous_version": self._previous_version,
                "taken_over_revision": self._taken_over_revision,
                "coverage": dict(self._coverage),
                "required_per_band": spec.min_samples_per_band if spec else 0,
                "missing_bands": self.missing_bands(),
                "coverage_satisfied": spec is not None and not self.missing_bands() and self._batches_shadowed >= 1,
                "auto_takeover": spec.auto_takeover if spec else False,
                "batches_shadowed": self._batches_shadowed,
                "budget_breaches": self._budget_breaches,
                "circuit_open": self._circuit_open,
                "replay_readings_retained": self._replay_readings,
                "last_replay": self._last_replay.to_dict() if self._last_replay else None,
                "last_error": self._last_error,
            }

    # ------------------------------------------------------------------ internals

    def _abort_locked(self, wal: ChlorPolicyWalService, reason: str) -> None:
        candidate = self._spec.policy_version if self._spec else None
        if candidate:
            wal.freeze_scope("version", candidate, reason)
            wal.append_audit_event("SHADOW_ABORT", candidate, wal.get_snapshot().revision, None, {"reason": reason})
        self._phase = PHASE_ABORTED
        self._spec = None
        self._candidate_snap = None

    def _append_replay_entry(self, entry: ReplayEntry, spec: ShadowCandidateSpec) -> None:
        self._replay_store.append(entry)
        self._replay_readings += len(entry.readings)
        while self._replay_readings > spec.max_replay_readings and self._replay_store:
            dropped = self._replay_store.popleft()
            self._replay_readings -= len(dropped.readings)

    def _classify_bands(self, readings: Iterable[BrineCellReading]) -> dict[str, int]:
        counts = {band: 0 for band in LOAD_BANDS}
        for r in readings:
            ka = r.current_density_ka
            if not r.is_active_slot or ka is None or not math.isfinite(ka) or not (-9000.0 < ka < 9e15):
                continue
            counts[self._band_rule.classify(float(ka))] += 1
        return counts

    def _replay_verify(self, base_snap: PolicySnapshot, spec: ShadowCandidateSpec) -> ReplayVerdict:
        """Replays retained batches under the candidate: split-equivalence, bounds, loss drift."""
        with self._lock:
            entries = list(self._replay_store)
        failures: list[str] = []
        out_of_bounds = False
        over_tolerance = False
        max_parity = 0.0
        min_est = math.inf
        max_est = -math.inf
        checked_readings = 0

        # Sequential replay: step the candidate checkpoint through every retained batch.
        cur = base_snap
        for entry in entries:
            if not entry.readings:
                continue
            events = [r.event_ms for r in entry.readings]
            gate = WindowGatePolicy(min(events), max(events), 0, 7)
            plan = self._feed.build_slice_plan(entry.readings, gate, pad_to_batch=True)
            moments = self._red.reduce_micro_batches(self._norm.normalize_slices(plan.slices, cur), cur)
            step = self._grad.apply_step(self._grad.accumulate_moments(moments, cur), cur)
            if entry.official_loss_mse > 0.0:
                if step.loss_mse > entry.official_loss_mse * spec.replay_max_loss_ratio:
                    over_tolerance = True
                    failures.append(
                        f"loss_drift:{entry.batch_id}:candidate_mse={step.loss_mse}>official_mse={entry.official_loss_mse}x{spec.replay_max_loss_ratio}"
                    )
            elif step.loss_mse > _ABS_LOSS_CAP:
                over_tolerance = True
                failures.append(f"loss_drift:{entry.batch_id}:candidate_mse={step.loss_mse} exceeds absolute cap")
            cur = replace(cur, weights=step.new_weights, bias=step.new_bias, step_count=step.new_step_count)

        all_readings = [r for entry in entries for r in entry.readings]
        if all_readings:
            checked_readings = len(all_readings)
            events = [r.event_ms for r in all_readings]
            gate_all = WindowGatePolicy(min(events), max(events), 0, 7)

            # Split-vs-whole equivalence, including a large-offset (1e9) replica.
            parity = self._bench.verify_five_way_parity(all_readings, gate_all, base_snap, micro_batch_size=7)
            max_parity = max(max_parity, parity.max_abs_diff)
            offset_readings = [
                replace(
                    r,
                    brine_nacl_gpl=(r.brine_nacl_gpl + _LARGE_OFFSET) if r.brine_nacl_gpl is not None else None,
                    baseline_offset=r.baseline_offset + _LARGE_OFFSET,
                )
                for r in all_readings
            ]
            off_parity = self._bench.verify_five_way_parity(offset_readings, gate_all, base_snap, micro_batch_size=7)
            max_parity = max(max_parity, off_parity.max_abs_diff)
            if max_parity > spec.replay_parity_tol:
                over_tolerance = True
                failures.append(f"parity_breach:max_abs_diff={max_parity}>tol={spec.replay_parity_tol}")

            # DC kWh estimate bounds under the replayed candidate checkpoint.
            plan_all = self._feed.build_slice_plan(all_readings, gate_all, pad_to_batch=True)
            moments_all = self._red.reduce_micro_batches(self._norm.normalize_slices(plan_all.slices, cur), cur)
            for _, feats, _, weight in moments_all.ordered_effective:
                if weight <= 0:
                    continue
                pred = float(cur.bias) + sum(float(w) * float(f) for w, f in zip(cur.weights, feats))
                min_est = min(min_est, pred)
                max_est = max(max_est, pred)
            if min_est < spec.kwh_estimate_floor or max_est > spec.kwh_estimate_ceiling:
                out_of_bounds = True
                failures.append(
                    f"estimate_out_of_bounds:[{min_est},{max_est}] outside "
                    f"[{spec.kwh_estimate_floor},{spec.kwh_estimate_ceiling}]"
                )

        passed = not failures
        return ReplayVerdict(
            passed=passed,
            out_of_bounds=out_of_bounds,
            over_tolerance=over_tolerance,
            checked_batches=len(entries),
            checked_readings=checked_readings,
            max_parity_diff=max_parity,
            min_kwh_estimate=0.0 if min_est is math.inf else min_est,
            max_kwh_estimate=0.0 if max_est is -math.inf else max_est,
            failures=tuple(failures),
        )
