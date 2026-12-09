"""Integration tests for dual-policy shadow trial, gated takeover, replay rollback, and concurrency."""

import json
import threading
import unittest

from brine_cell_align.brine_replay_bench import BrineReplayBenchService
from brine_cell_align.chlor_policy_wal import OptimisticLockError
from brine_cell_align.coordinator import BrineCellCoordinator
from brine_cell_align.http_api import dispatch_request
from brine_cell_align.policy_shadow import (
    DualRunBudget,
    ShadowCandidateSpec,
    ShadowStateError,
)

BASE_MS = 1_700_000_000_000


def _reading(rid, bank, slot, event_ms, ka, *, drift_mv=0.0, offset=0.0, brine=305.0, kwh=2180.0, state="ACTIVE"):
    volt = 2.38 + 0.17 * ka + drift_mv / 1000.0
    return {
        "reading_id": rid, "bank_id": bank, "cell_slot": slot, "event_ms": event_ms,
        "brine_nacl_gpl": brine + offset, "impurity_ppm": 15.0, "current_density_ka": ka,
        "cell_voltage_v": round(volt, 6), "caustic_pct": 32.0, "dc_kwh_per_ton": kwh,
        "slot_state": state, "shard_tag": f"shard-{slot % 3}", "baseline_offset": offset,
    }


def _band_batch(prefix, event_base, ka_values, *, brine=305.0):
    return [
        _reading(f"{prefix}-{i}", f"BANK-{chr(65 + (i % 4))}", i + 1, event_base + i * 20, ka, brine=brine)
        for i, ka in enumerate(ka_values)
    ]


def _submit(coord, batch_id, readings, **kwargs):
    return coord.submit_batch(
        batch_id=batch_id,
        expected_revision=coord.wal.get_snapshot().revision,
        raw_readings=readings,
        window_start_ms=kwargs.pop("window_start_ms", BASE_MS),
        window_end_ms=kwargs.pop("window_end_ms", BASE_MS + 100_000),
        **kwargs,
    )


class TestShadowIsolation(unittest.TestCase):
    def setUp(self) -> None:
        self.coords = []

    def tearDown(self) -> None:
        for c in self.coords:
            c.close()

    def _coord(self, **kwargs) -> BrineCellCoordinator:
        c = BrineCellCoordinator(":memory:", **kwargs)
        self.coords.append(c)
        return c

    def test_shadow_does_not_modify_official_results(self) -> None:
        c_shadow = self._coord()
        c_control = self._coord()
        c_shadow.register_shadow_candidate(
            ShadowCandidateSpec(policy_version="v2.0", brine_target_gpl=310.0, voltage_drift_mv_limit=20.0, min_samples_per_band=2)
        )
        batches = [_band_batch(f"iso-{k}", BASE_MS + k * 1_000, [3.0, 4.5, 6.0, 4.8]) for k in range(3)]

        reps_shadow, reps_control = [], []
        for k, readings in enumerate(batches):
            reps_shadow.append(_submit(c_shadow, f"iso-{k}", readings, batch_size=4))
            reps_control.append(_submit(c_control, f"iso-{k}", readings, batch_size=4))

        snap_shadow, snap_control = c_shadow.wal.get_snapshot(), c_control.wal.get_snapshot()
        self.assertEqual(snap_shadow.policy_version, "v1.0")
        self.assertEqual(snap_shadow.weights, snap_control.weights)
        self.assertEqual(snap_shadow.bias, snap_control.bias)
        self.assertEqual(snap_shadow.revision, snap_control.revision)
        self.assertEqual(snap_shadow.step_count, snap_control.step_count)
        self.assertEqual(snap_shadow.checkpoint_digest, snap_control.checkpoint_digest)

        for rep_s, rep_c in zip(reps_shadow, reps_control):
            self.assertEqual(rep_s["weights"], rep_c["weights"])
            self.assertFalse(rep_s["shadow"]["deferred"])
            self.assertEqual(rep_s["shadow"]["candidate_version"], "v2.0")
            # Candidate brine target differs, so its trial weights diverge from official ones.
            self.assertNotEqual(rep_s["shadow"]["would_be_weights"], rep_s["weights"])
            self.assertEqual(rep_c["shadow"]["phase"], "IDLE")

    def test_deduplicated_replay_does_not_double_count_coverage(self) -> None:
        coord = self._coord()
        coord.register_shadow_candidate(ShadowCandidateSpec(policy_version="v2.0", min_samples_per_band=2))
        readings = _band_batch("dedup", BASE_MS, [3.0, 4.5])
        _submit(coord, "dedup-1", readings, batch_size=2)
        _submit(coord, "dedup-1", readings, batch_size=2)  # idempotent replay
        state = coord.shadow_state()
        self.assertEqual(state["batches_shadowed"], 1)
        self.assertEqual(state["coverage"], {"LOW": 1, "MID": 1, "HIGH": 0})


class TestShadowTakeoverGating(unittest.TestCase):
    def setUp(self) -> None:
        self.coord = BrineCellCoordinator(":memory:")

    def tearDown(self) -> None:
        self.coord.close()

    def test_takeover_blocked_until_low_load_coverage_complete(self) -> None:
        self.coord.register_shadow_candidate(
            ShadowCandidateSpec(policy_version="v2.0", brine_target_gpl=310.0, min_samples_per_band=2)
        )
        _submit(self.coord, "cov-1", _band_batch("mh", BASE_MS, [4.5, 4.5, 6.0, 6.0], brine=310.0), batch_size=4)

        # Maintenance urges the switch, but LOW-band trials are not complete: system refuses.
        with self.assertRaises(ShadowStateError) as ctx:
            self.coord.attempt_takeover()
        self.assertIn("LOW", str(ctx.exception))
        self.assertEqual(self.coord.wal.get_snapshot().policy_version, "v1.0")

        _submit(self.coord, "cov-2", _band_batch("lo", BASE_MS + 1_000, [3.0, 3.2], brine=310.0), batch_size=2)
        receipt = self.coord.attempt_takeover()
        self.assertTrue(receipt["performed"])
        self.assertEqual(receipt["previous_version"], "v1.0")
        self.assertEqual(self.coord.wal.get_snapshot().policy_version, "v2.0")
        self.assertEqual(self.coord.shadow_state()["phase"], "TAKEN_OVER")
        events = self.coord.get_audit()["events"]
        self.assertTrue(any(e["event_type"] == "SHADOW_TAKEOVER" for e in events))

    def test_auto_takeover_and_alerts_follow_new_version(self) -> None:
        self.coord.register_shadow_candidate(
            ShadowCandidateSpec(
                policy_version="v2.0", brine_target_gpl=310.0, voltage_drift_mv_limit=20.0,
                min_samples_per_band=2, auto_takeover=True,
            )
        )
        rep = _submit(self.coord, "auto-1", _band_batch("mix", BASE_MS, [3.0, 3.0, 4.5, 4.5, 6.0, 6.0], brine=310.0), batch_size=6)
        self.assertTrue(rep["shadow"]["takeover"]["performed"])
        self.assertEqual(self.coord.wal.get_snapshot().policy_version, "v2.0")

        # 50 mV drift: new limit 20 (quarantine at 48) -> CRITICAL; old limit 45 would only WATCH.
        drift = [_reading("drift-1", "BANK-A", 9, BASE_MS + 2_000, 4.5, drift_mv=50.0, brine=310.0)]
        rep_new = _submit(self.coord, "auto-2", drift, batch_size=2)
        self.assertEqual(rep_new["gate"]["status"], "REPLACE_MEMBRANE")
        self.assertEqual(rep_new["gate"]["alerts"][0]["severity"], "CRITICAL")
        self.assertEqual(rep_new["gate"]["alerts"][0]["action"], "REPLACE_MEMBRANE")

        control = BrineCellCoordinator(":memory:")
        try:
            rep_old = _submit(control, "ctrl-1", drift, batch_size=2)
            self.assertEqual(rep_old["gate"]["alerts"][0]["severity"], "WATCH")
            self.assertEqual(rep_old["gate"]["status"], "WATCH")
        finally:
            control.close()

    def test_post_takeover_large_offset_split_equivalence(self) -> None:
        self.coord.register_shadow_candidate(
            ShadowCandidateSpec(policy_version="v2.0", brine_target_gpl=310.0, min_samples_per_band=1, auto_takeover=True)
        )
        _submit(self.coord, "to-1", _band_batch("mix", BASE_MS, [3.0, 4.5, 6.0], brine=310.0), batch_size=3)
        self.assertEqual(self.coord.wal.get_snapshot().policy_version, "v2.0")

        big = [
            _reading(f"big-{i}", "BANK-B", i + 1, BASE_MS + 3_000 + i * 20, 4.5, offset=1e9, brine=310.0, kwh=2180.0 + i)
            for i in range(6)
        ]
        rep = _submit(self.coord, "to-2", big, batch_size=4, pad_to_batch=True)
        self.assertLessEqual(rep["metrics"]["parity_max_diff"], 1e-9)
        self.assertEqual(rep["commit"]["policy_version"], "v2.0")
        self.assertGreater(rep["metrics"]["active_effective"], 0)


class TestShadowReplayEnforcement(unittest.TestCase):
    def setUp(self) -> None:
        self.coord = BrineCellCoordinator(":memory:")

    def tearDown(self) -> None:
        self.coord.close()

    def test_replay_out_of_bounds_aborts_candidate_and_keeps_old_version(self) -> None:
        self.coord.register_shadow_candidate(
            ShadowCandidateSpec(
                policy_version="v2.0-bad", learning_rate=50.0, clip_norm=1_000_000.0, min_samples_per_band=0,
            )
        )
        _submit(self.coord, "bad-1", _band_batch("n1", BASE_MS, [4.5, 4.6, 4.4]), batch_size=3)
        _submit(self.coord, "bad-2", _band_batch("n2", BASE_MS + 1_000, [4.5, 4.6, 4.4]), batch_size=3)

        with self.assertRaises(ShadowStateError):
            self.coord.attempt_takeover()
        state = self.coord.shadow_state()
        self.assertEqual(state["phase"], "ABORTED")
        self.assertIsNotNone(state["last_replay"])
        self.assertFalse(state["last_replay"]["passed"])
        self.assertTrue(state["last_replay"]["out_of_bounds"])

        snap = self.coord.wal.get_snapshot()
        self.assertEqual(snap.policy_version, "v1.0")
        self.assertIn("v2.0-bad", snap.frozen_versions)
        events = self.coord.get_audit()["events"]
        self.assertTrue(any(e["event_type"] == "SHADOW_ABORT" for e in events))

    def test_replay_breach_after_takeover_rolls_back_to_old_version(self) -> None:
        self.coord.register_shadow_candidate(
            ShadowCandidateSpec(policy_version="v2.0", brine_target_gpl=310.0, min_samples_per_band=1, auto_takeover=True)
        )
        _submit(self.coord, "rb-1", _band_batch("mix", BASE_MS, [3.0, 4.5, 6.0], brine=310.0), batch_size=3)
        self.assertEqual(self.coord.wal.get_snapshot().policy_version, "v2.0")

        # Process envelope tightens: DC kWh estimates above 2000 are now out of bounds.
        self.coord.shadow.update_replay_bounds(1500.0, 2000.0)
        result = self.coord.run_shadow_replay()
        self.assertEqual(result["action"], "rolled_back")
        self.assertTrue(result["verdict"]["out_of_bounds"])

        snap = self.coord.wal.get_snapshot()
        self.assertEqual(snap.policy_version, "v1.0")
        self.assertIn("v2.0", snap.frozen_versions)
        self.assertEqual(self.coord.shadow_state()["phase"], "ROLLED_BACK")
        events = self.coord.get_audit()["events"]
        self.assertTrue(any(e["event_type"] == "SHADOW_ROLLBACK" for e in events))

    def test_replay_passes_and_keeps_candidate(self) -> None:
        self.coord.register_shadow_candidate(
            ShadowCandidateSpec(policy_version="v2.0", brine_target_gpl=310.0, min_samples_per_band=1)
        )
        _submit(self.coord, "ok-1", _band_batch("mix", BASE_MS, [3.0, 4.5, 6.0], brine=310.0), batch_size=3)
        result = self.coord.run_shadow_replay()
        self.assertEqual(result["action"], "none")
        self.assertTrue(result["verdict"]["passed"])
        self.assertEqual(self.coord.shadow_state()["phase"], "READY")


class TestShadowConcurrencyAndBudget(unittest.TestCase):
    def test_concurrent_banks_shadow_isolation(self) -> None:
        coord = BrineCellCoordinator(":memory:")
        coord.register_shadow_candidate(
            ShadowCandidateSpec(policy_version="v2.0", brine_target_gpl=310.0, min_samples_per_band=100)
        )
        errors: list[str] = []
        commits: list[dict] = []
        lock = threading.Lock()

        def worker(tid: int) -> None:
            for k in range(3):
                readings = _band_batch(f"t{tid}-{k}", BASE_MS + tid * 1_000 + k * 100, [3.0, 4.5, 6.0])
                for _ in range(30):
                    try:
                        rep = coord.submit_batch(
                            batch_id=f"t{tid}-b{k}",
                            expected_revision=coord.wal.get_snapshot().revision,
                            raw_readings=readings,
                            window_start_ms=BASE_MS,
                            window_end_ms=BASE_MS + 100_000,
                            batch_size=3,
                        )
                        with lock:
                            commits.append(rep)
                        break
                    except OptimisticLockError:
                        continue
                    except Exception as exc:  # noqa: BLE001 - surface any race as a test failure
                        with lock:
                            errors.append(f"worker{tid} batch{k}: {type(exc).__name__}:{exc}")
                        break
                else:
                    with lock:
                        errors.append(f"worker{tid} batch{k}: exhausted retries")

        threads = [threading.Thread(target=worker, args=(t,)) for t in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=60)
        try:
            self.assertEqual(errors, [])
            self.assertEqual(len(commits), 24)
            snap = coord.wal.get_snapshot()
            self.assertEqual(snap.policy_version, "v1.0")  # candidate never took over
            self.assertEqual(snap.revision, 1 + 24)
            self.assertEqual(snap.step_count, 24)
            state = coord.shadow_state()
            self.assertEqual(state["batches_shadowed"], 24)
            self.assertEqual(sum(state["coverage"].values()), 24 * 3)
            self.assertEqual(state["coverage"], {"LOW": 24, "MID": 24, "HIGH": 24})
            self.assertFalse(state["circuit_open"])
            post_revisions = sorted(rep["commit"]["post_revision"] for rep in commits)
            self.assertEqual(post_revisions, list(range(2, 26)))
        finally:
            coord.close()

    def test_budget_circuit_defers_shadow_but_official_unaffected(self) -> None:
        coord = BrineCellCoordinator(":memory:", shadow_budget=DualRunBudget(max_elapsed_ms=1e-9, max_breaches=2))
        try:
            coord.register_shadow_candidate(ShadowCandidateSpec(policy_version="v2.0", min_samples_per_band=2))
            reps = [
                _submit(coord, f"bd-{k}", _band_batch(f"b{k}", BASE_MS + k * 100, [4.5, 4.6]), batch_size=2)
                for k in range(4)
            ]
            self.assertFalse(reps[0]["shadow"]["deferred"])
            self.assertFalse(reps[1]["shadow"]["deferred"])
            self.assertTrue(reps[2]["shadow"]["deferred"])
            self.assertEqual(reps[2]["shadow"]["defer_reason"], "budget_circuit_open")
            self.assertTrue(reps[3]["shadow"]["deferred"])

            state = coord.shadow_state()
            self.assertTrue(state["circuit_open"])
            self.assertGreaterEqual(state["budget_breaches"], 2)
            self.assertEqual(state["batches_shadowed"], 2)
            self.assertEqual(coord.wal.get_snapshot().revision, 1 + 4)
            self.assertEqual(coord.wal.get_snapshot().policy_version, "v1.0")
        finally:
            coord.close()


class TestShadowHttpApi(unittest.TestCase):
    def setUp(self) -> None:
        self.coord = BrineCellCoordinator(":memory:")

    def tearDown(self) -> None:
        self.coord.close()

    def test_http_shadow_lifecycle(self) -> None:
        st, body = dispatch_request(
            self.coord, "POST", "/api/v1/chlor/shadow/register",
            json.dumps({"policy_version": "v2.0", "brine_target_gpl": 310.0, "min_samples_per_band": 2}).encode(),
        )
        self.assertEqual(st, 200)
        self.assertEqual(body["phase"], "TRIAL")

        st, body = dispatch_request(self.coord, "GET", "/api/v1/chlor/shadow/state")
        self.assertEqual(st, 200)
        self.assertEqual(body["candidate_version"], "v2.0")
        self.assertEqual(body["missing_bands"], ["LOW", "MID", "HIGH"])

        st, body = dispatch_request(self.coord, "POST", "/api/v1/chlor/shadow/takeover")
        self.assertEqual(st, 409)
        self.assertEqual(body["code"], "SHADOW_NOT_READY")

        readings = _band_batch("http", BASE_MS, [3.0, 3.0, 4.5, 4.5, 6.0, 6.0], brine=310.0)
        payload = {
            "batch_id": "http-b1", "expected_revision": self.coord.wal.get_snapshot().revision,
            "window_start_ms": BASE_MS, "window_end_ms": BASE_MS + 5_000, "batch_size": 6, "readings": readings,
        }
        st, body = dispatch_request(self.coord, "POST", "/api/v1/chlor/batches", json.dumps(payload).encode())
        self.assertEqual(st, 200)
        self.assertFalse(body["shadow"]["deferred"])
        self.assertEqual(body["shadow"]["candidate_version"], "v2.0")

        st, body = dispatch_request(self.coord, "POST", "/api/v1/chlor/shadow/takeover")
        self.assertEqual(st, 200)
        self.assertTrue(body["performed"])

        st, body = dispatch_request(self.coord, "POST", "/api/v1/chlor/shadow/replay")
        self.assertEqual(st, 200)
        self.assertEqual(body["action"], "none")

        st, body = dispatch_request(self.coord, "GET", "/api/v1/chlor/state")
        self.assertEqual(st, 200)
        self.assertEqual(body["policy"]["policy_version"], "v2.0")
        self.assertEqual(body["shadow"]["phase"], "TAKEN_OVER")

    def test_http_abort_freezes_candidate_version(self) -> None:
        st, _ = dispatch_request(
            self.coord, "POST", "/api/v1/chlor/shadow/register",
            json.dumps({"policy_version": "v3.0", "min_samples_per_band": 1}).encode(),
        )
        self.assertEqual(st, 200)
        st, body = dispatch_request(
            self.coord, "POST", "/api/v1/chlor/shadow/abort", json.dumps({"reason": "maintenance_cancel"}).encode()
        )
        self.assertEqual(st, 200)
        self.assertEqual(body["phase"], "ABORTED")
        self.assertIn("v3.0", self.coord.wal.get_snapshot().frozen_versions)

        st, body = dispatch_request(self.coord, "POST", "/api/v1/chlor/shadow/takeover")
        self.assertEqual(st, 409)

    def test_http_register_validation_errors(self) -> None:
        st, body = dispatch_request(
            self.coord, "POST", "/api/v1/chlor/shadow/register",
            json.dumps({"policy_version": "v-bad", "kwh_estimate_floor": 5000.0, "kwh_estimate_ceiling": 1000.0}).encode(),
        )
        self.assertEqual(st, 409)
        st, body = dispatch_request(self.coord, "POST", "/api/v1/chlor/shadow/register", b"{}")
        self.assertEqual(st, 400)


class TestDualPathBench(unittest.TestCase):
    def test_dual_path_bench_reports_ratios_against_baseline(self) -> None:
        bench = BrineReplayBenchService()
        report = bench.run_dual_path_bench(items=200, batch_size=20, seed=7)
        d = report.to_dict()
        self.assertGreater(d["single_elapsed_ms"], 0.0)
        self.assertGreater(d["dual_elapsed_ms"], 0.0)
        self.assertGreater(d["time_ratio"], 1.0)
        self.assertLess(d["time_ratio"], 4.0)
        self.assertGreater(d["mem_ratio"], 1.0)
        self.assertIsInstance(d["within_budget"], bool)


if __name__ == "__main__":
    unittest.main()
