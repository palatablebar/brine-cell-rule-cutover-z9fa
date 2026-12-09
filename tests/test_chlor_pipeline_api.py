"""Integration tests for BrineCellCoordinator and HTTP API dispatch + ephemeral port smoke."""

import json
import threading
import unittest
import urllib.request

from brine_cell_align.chlor_policy_wal import FrozenPolicyError
from brine_cell_align.coordinator import BrineCellCoordinator
from brine_cell_align.http_api import create_http_server, dispatch_request


def _sample_payload_readings() -> list[dict]:
    return [
        {
            "reading_id": f"api-r-{i}",
            "bank_id": "BANK-A" if i % 2 == 0 else "BANK-B",
            "cell_slot": i + 1,
            "event_ms": 1000 + i * 20,
            "brine_nacl_gpl": 304.5 + i * 0.4,
            "impurity_ppm": 12.0 + i * 0.5,
            "current_density_ka": 4.5,
            "cell_voltage_v": 3.145,
            "caustic_pct": 32.0,
            "dc_kwh_per_ton": 2178.0 + i * 2.0,
            "slot_state": "STANDBY" if i == 3 else "ACTIVE",
        }
        for i in range(6)
    ]


class TestChlorPipelineApi(unittest.TestCase):
    def setUp(self) -> None:
        self.coord = BrineCellCoordinator(":memory:")

    def tearDown(self) -> None:
        self.coord.close()

    def test_healthz_and_routes_dispatch(self) -> None:
        st_h, body_h = dispatch_request(self.coord, "GET", "/healthz")
        self.assertEqual(st_h, 200)
        self.assertEqual(body_h["status"], "ok")

        st_r, body_r = dispatch_request(self.coord, "GET", "/routes")
        self.assertEqual(st_r, 200)
        paths = {r["path"] for r in body_r["routes"]}
        self.assertIn("/api/v1/chlor/batches", paths)
        self.assertIn("/api/v1/chlor/policies/rollback", paths)

    def test_batch_submit_idempotent_replay_and_state_audit(self) -> None:
        req = {
            "batch_id": "http-batch-1",
            "expected_revision": 1,
            "window_start_ms": 1000,
            "window_end_ms": 2000,
            "batch_size": 2,
            "pad_to_batch": True,
            "readings": _sample_payload_readings(),
        }
        raw = json.dumps(req).encode("utf-8")
        st1, b1 = dispatch_request(self.coord, "POST", "/api/v1/chlor/batches", raw)
        self.assertEqual(st1, 200)
        self.assertFalse(b1["commit"]["deduplicated"])
        self.assertEqual(b1["commit"]["post_revision"], 2)

        st2, b2 = dispatch_request(self.coord, "POST", "/api/v1/chlor/batches", raw)
        self.assertEqual(st2, 200)
        self.assertTrue(b2["commit"]["deduplicated"])

        st_s, body_s = dispatch_request(self.coord, "GET", "/api/v1/chlor/state")
        self.assertEqual(st_s, 200)
        self.assertEqual(body_s["policy"]["revision"], 2)

        st_a, body_a = dispatch_request(self.coord, "GET", "/api/v1/chlor/audit?limit=10")
        self.assertEqual(st_a, 200)
        self.assertGreaterEqual(body_a["event_count"], 2)

    def test_batch_submit_optimistic_lock_returns_409(self) -> None:
        req = {
            "batch_id": "http-batch-lock",
            "expected_revision": 99,
            "window_start_ms": 1000,
            "window_end_ms": 2000,
            "readings": _sample_payload_readings(),
        }
        st, body = dispatch_request(self.coord, "POST", "/api/v1/chlor/batches", json.dumps(req).encode("utf-8"))
        self.assertEqual(st, 409)
        self.assertEqual(body["code"], "OPTIMISTIC_LOCK_OR_IDEMPOTENCY_CONFLICT")

    def test_rollback_endpoint_freezes_stale_snapshot_returns_423(self) -> None:
        stale_snap = self.coord.wal.get_snapshot()
        v2 = self.coord.register_policy("v2.1", expected_revision=stale_snap.revision)
        rb_req = {
            "target_version": "v1.0",
            "expected_revision": v2["revision"],
            "reason": "api_rollback_test",
        }
        st_rb, body_rb = dispatch_request(
            self.coord, "POST", "/api/v1/chlor/policies/rollback", json.dumps(rb_req).encode("utf-8")
        )
        self.assertEqual(st_rb, 200)
        self.assertIn("v2.1", body_rb["frozen_versions"])

        # Attempting to process using frozen v2.1 snapshot fails at gate with FrozenPolicyError
        v2_snap = stale_snap.__class__(**{**stale_snap.to_dict(), "policy_version": "v2.1", "revision": v2["revision"]})
        with self.assertRaises(FrozenPolicyError):
            self.coord.submit_batch(
                batch_id="stale-api-b",
                expected_revision=body_rb["post_revision"],
                raw_readings=_sample_payload_readings(),
                window_start_ms=1000,
                window_end_ms=2000,
                snapshot_override=v2_snap,
            )

        # Committing then retracting a batch causes subsequent HTTP replay to return 423 Locked
        req_ok = {
            "batch_id": "retract-http-b",
            "expected_revision": body_rb["post_revision"],
            "window_start_ms": 1000,
            "window_end_ms": 2000,
            "readings": _sample_payload_readings(),
        }
        st_ok, b_ok = dispatch_request(self.coord, "POST", "/api/v1/chlor/batches", json.dumps(req_ok).encode("utf-8"))
        self.assertEqual(st_ok, 200)
        self.coord.retract_batch("retract-http-b", expected_revision=b_ok["commit"]["post_revision"])
        req_ok["expected_revision"] = self.coord.wal.get_snapshot().revision
        st_423, b_423 = dispatch_request(self.coord, "POST", "/api/v1/chlor/batches", json.dumps(req_ok).encode("utf-8"))
        self.assertEqual(st_423, 423)
        self.assertEqual(b_423["code"], "FROZEN_STALE_POLICY")

    def test_unknown_route_returns_404(self) -> None:
        st, body = dispatch_request(self.coord, "GET", "/api/v1/chlor/nonexistent")
        self.assertEqual(st, 404)
        self.assertEqual(body["code"], "NOT_FOUND")

    def test_ephemeral_port_http_smoke(self) -> None:
        server = create_http_server(self.coord, host="127.0.0.1", port=0)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=2) as resp:
                self.assertEqual(resp.status, 200)
                payload = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(payload["status"], "ok")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)


if __name__ == "__main__":
    unittest.main()
