"""Pure standard-library HTTP API for chlor-alkali micro-batch alignment and policy control."""

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlparse

from brine_cell_align.chlor_policy_wal import (
    FrozenPolicyError,
    IdempotencyConflictError,
    OptimisticLockError,
    PolicyNotFoundError,
)
from brine_cell_align.coordinator import BrineCellCoordinator
from brine_cell_align.policy_shadow import ShadowCandidateSpec, ShadowStateError

REGISTERED_ROUTES = (
    {"method": "GET", "path": "/healthz", "summary": "Service and WAL health probe"},
    {"method": "GET", "path": "/routes", "summary": "Registered HTTP API routes"},
    {"method": "GET", "path": "/api/v1/chlor/state", "summary": "Active policy snapshot and weights"},
    {"method": "POST", "path": "/api/v1/chlor/batches", "summary": "Ingest and commit brine cell micro-batch"},
    {"method": "POST", "path": "/api/v1/chlor/policies/rollback", "summary": "Rollback policy and freeze stale state"},
    {"method": "GET", "path": "/api/v1/chlor/audit", "summary": "Policy checkpoint and batch audit log"},
    {"method": "POST", "path": "/api/v1/chlor/shadow/register", "summary": "Register candidate policy for parallel shadow trial"},
    {"method": "GET", "path": "/api/v1/chlor/shadow/state", "summary": "Shadow trial phase, coverage, and budget state"},
    {"method": "POST", "path": "/api/v1/chlor/shadow/takeover", "summary": "System-gated candidate takeover attempt"},
    {"method": "POST", "path": "/api/v1/chlor/shadow/abort", "summary": "Abort candidate and freeze its version"},
    {"method": "POST", "path": "/api/v1/chlor/shadow/replay", "summary": "Replay verification; restores old version on breach"},
)


def dispatch_request(
    coordinator: BrineCellCoordinator,
    method: str,
    raw_path: str,
    body_bytes: bytes = b"",
) -> tuple[int, dict[str, Any]]:
    """Direct HTTP request dispatcher shared by ThreadingHTTPServer and fast unit tests."""
    parsed = urlparse(raw_path)
    path = parsed.path
    query = parse_qs(parsed.query)
    verb = method.upper()

    if verb == "GET" and path == "/healthz":
        snap = coordinator.wal.get_snapshot()
        return 200, {
            "status": "ok",
            "service": "brine_cell_align",
            "policy_version": snap.policy_version,
            "revision": snap.revision,
        }

    if verb == "GET" and path == "/routes":
        return 200, {"routes": list(REGISTERED_ROUTES)}

    if verb == "GET" and path == "/api/v1/chlor/state":
        return 200, coordinator.get_state()

    if verb == "GET" and path == "/api/v1/chlor/audit":
        limit = 50
        if "limit" in query and query["limit"]:
            try:
                limit = max(1, min(500, int(query["limit"][0])))
            except ValueError:
                return 400, {"error": "invalid limit query parameter"}
        return 200, coordinator.get_audit(limit=limit)

    if verb == "POST" and path == "/api/v1/chlor/batches":
        try:
            payload = _parse_json_object(body_bytes)
            batch_id = str(payload["batch_id"])
            expected_revision = int(payload["expected_revision"])
            raw_readings = payload["readings"]
            if not isinstance(raw_readings, list):
                raise ValueError("readings must be a list")
            window_start_ms = int(payload["window_start_ms"])
            window_end_ms = int(payload["window_end_ms"])
            batch_size = int(payload.get("batch_size", 32))
            pad_to_batch = bool(payload.get("pad_to_batch", False))
            result = coordinator.submit_batch(
                batch_id=batch_id,
                expected_revision=expected_revision,
                raw_readings=raw_readings,
                window_start_ms=window_start_ms,
                window_end_ms=window_end_ms,
                batch_size=batch_size,
                pad_to_batch=pad_to_batch,
            )
            return 200, result
        except (OptimisticLockError, IdempotencyConflictError) as exc:
            return 409, {"error": str(exc), "code": "OPTIMISTIC_LOCK_OR_IDEMPOTENCY_CONFLICT"}
        except FrozenPolicyError as exc:
            return 423, {"error": str(exc), "code": "FROZEN_STALE_POLICY"}
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            return 400, {"error": str(exc), "code": "BAD_REQUEST"}

    if verb == "POST" and path == "/api/v1/chlor/policies/rollback":
        try:
            payload = _parse_json_object(body_bytes)
            target_version = str(payload["target_version"])
            expected_revision = int(payload["expected_revision"])
            reason = str(payload.get("reason", "operator_rollback"))
            receipt = coordinator.rollback_policy(
                target_version,
                expected_revision=expected_revision,
                reason=reason,
            )
            return 200, receipt
        except OptimisticLockError as exc:
            return 409, {"error": str(exc), "code": "OPTIMISTIC_LOCK_CONFLICT"}
        except PolicyNotFoundError as exc:
            return 404, {"error": str(exc), "code": "POLICY_NOT_FOUND"}
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            return 400, {"error": str(exc), "code": "BAD_REQUEST"}

    if verb == "POST" and path == "/api/v1/chlor/shadow/register":
        try:
            payload = _parse_json_object(body_bytes)
            spec = ShadowCandidateSpec(
                policy_version=str(payload["policy_version"]),
                brine_target_gpl=float(payload.get("brine_target_gpl", 305.0)),
                impurity_limit_ppm=float(payload.get("impurity_limit_ppm", 25.0)),
                voltage_drift_mv_limit=float(payload.get("voltage_drift_mv_limit", 45.0)),
                clip_norm=float(payload.get("clip_norm", 8.0)),
                learning_rate=float(payload.get("learning_rate", 0.04)),
                l2_reg=float(payload.get("l2_reg", 0.001)),
                allow_late_ms=int(payload.get("allow_late_ms", 5000)),
                min_samples_per_band=int(payload.get("min_samples_per_band", 8)),
                auto_takeover=bool(payload.get("auto_takeover", False)),
                replay_parity_tol=float(payload.get("replay_parity_tol", 1e-9)),
                replay_max_loss_ratio=float(payload.get("replay_max_loss_ratio", 1.5)),
                kwh_estimate_floor=float(payload.get("kwh_estimate_floor", 1500.0)),
                kwh_estimate_ceiling=float(payload.get("kwh_estimate_ceiling", 4000.0)),
            )
            return 200, coordinator.register_shadow_candidate(spec)
        except ShadowStateError as exc:
            return 409, {"error": str(exc), "code": "SHADOW_STATE_CONFLICT"}
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            return 400, {"error": str(exc), "code": "BAD_REQUEST"}

    if verb == "GET" and path == "/api/v1/chlor/shadow/state":
        return 200, coordinator.shadow_state()

    if verb == "POST" and path == "/api/v1/chlor/shadow/takeover":
        try:
            return 200, coordinator.attempt_takeover()
        except ShadowStateError as exc:
            return 409, {"error": str(exc), "code": "SHADOW_NOT_READY", "shadow": coordinator.shadow_state()}

    if verb == "POST" and path == "/api/v1/chlor/shadow/abort":
        try:
            payload = _parse_json_object(body_bytes) if body_bytes else {}
            reason = str(payload.get("reason", "operator_abort"))
            return 200, coordinator.abort_shadow(reason=reason)
        except ShadowStateError as exc:
            return 409, {"error": str(exc), "code": "SHADOW_STATE_CONFLICT"}
        except (TypeError, ValueError, json.JSONDecodeError) as exc:
            return 400, {"error": str(exc), "code": "BAD_REQUEST"}

    if verb == "POST" and path == "/api/v1/chlor/shadow/replay":
        return 200, coordinator.run_shadow_replay()

    return 404, {"error": f"route not found: {verb} {path}", "code": "NOT_FOUND"}


def create_http_server(
    coordinator: BrineCellCoordinator,
    host: str = "0.0.0.0",
    port: int = 8000,
) -> ThreadingHTTPServer:
    """Creates a ThreadingHTTPServer bound to the given coordinator instance."""

    class BrineApiHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            status, body = dispatch_request(coordinator, "GET", self.path)
            self._send_json(status, body)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0") or "0")
            raw = self.rfile.read(length) if length > 0 else b""
            status, body = dispatch_request(coordinator, "POST", self.path, raw)
            self._send_json(status, body)

        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, status: int, body: dict[str, Any]) -> None:
            encoded = json.dumps(body, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

    return ThreadingHTTPServer((host, port), BrineApiHandler)


def _parse_json_object(body_bytes: bytes) -> dict[str, Any]:
    if not body_bytes:
        raise ValueError("empty request body")
    parsed = json.loads(body_bytes.decode("utf-8"))
    if not isinstance(parsed, dict):
        raise ValueError("JSON body must be an object")
    return parsed
