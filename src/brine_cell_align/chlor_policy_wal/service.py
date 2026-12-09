"""SQLite WAL policy version ledger, checkpoint snapshots, and rollback isolation."""

import hashlib
import json
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from .contracts import (
    BatchCommitReceipt,
    BatchCommitRequest,
    FrozenPolicyError,
    IdempotencyConflictError,
    OptimisticLockError,
    PolicyNotFoundError,
    PolicySnapshot,
    RollbackReceipt,
)

DEFAULT_WEIGHTS = (12.5, 4.2, 18.0, 22.0, -6.5)
DEFAULT_BIAS = 2180.0

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS policy_versions (
    policy_version TEXT PRIMARY KEY, brine_target_gpl REAL NOT NULL, impurity_limit_ppm REAL NOT NULL,
    voltage_drift_mv_limit REAL NOT NULL, clip_norm REAL NOT NULL, learning_rate REAL NOT NULL,
    l2_reg REAL NOT NULL, allow_late_ms INTEGER NOT NULL, created_ms INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS ledger_state (
    singleton_id INTEGER PRIMARY KEY CHECK (singleton_id = 1), active_version TEXT NOT NULL,
    revision INTEGER NOT NULL, step_count INTEGER NOT NULL, weights_json TEXT NOT NULL,
    bias REAL NOT NULL, checkpoint_digest TEXT NOT NULL, updated_ms INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS batch_commits (
    batch_id TEXT PRIMARY KEY, payload_digest TEXT NOT NULL, policy_version TEXT NOT NULL,
    policy_revision INTEGER NOT NULL, pre_revision INTEGER NOT NULL, post_revision INTEGER NOT NULL,
    active_samples INTEGER NOT NULL, gate_status TEXT NOT NULL, status TEXT NOT NULL,
    pre_weights_json TEXT NOT NULL, pre_bias REAL NOT NULL, pre_step_count INTEGER NOT NULL,
    post_weights_json TEXT NOT NULL, post_bias REAL NOT NULL, post_step_count INTEGER NOT NULL,
    summary_json TEXT NOT NULL, committed_ms INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS checkpoints (
    checkpoint_id INTEGER PRIMARY KEY AUTOINCREMENT, policy_version TEXT NOT NULL, revision INTEGER NOT NULL,
    step_count INTEGER NOT NULL, weights_json TEXT NOT NULL, bias REAL NOT NULL,
    checkpoint_digest TEXT NOT NULL, status TEXT NOT NULL, created_ms INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS frozen_scopes (
    scope_key TEXT PRIMARY KEY, scope_kind TEXT NOT NULL, scope_value TEXT NOT NULL,
    frozen_at_revision INTEGER NOT NULL, reason TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS audit_events (
    event_id INTEGER PRIMARY KEY AUTOINCREMENT, event_type TEXT NOT NULL, policy_version TEXT NOT NULL,
    revision INTEGER NOT NULL, batch_id TEXT, detail_json TEXT NOT NULL, created_ms INTEGER NOT NULL
);
"""


def compute_weights_digest(policy_version: str, weights: tuple[float, ...], bias: float, step_count: int) -> str:
    payload = json.dumps(
        {"v": policy_version, "w": [round(float(w), 12) for w in weights], "b": round(float(bias), 12), "s": int(step_count)},
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


class ChlorPolicyWalService:
    """Manages chlor-alkali policy snapshots, checkpoints, and WAL commits."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self._db_path = str(db_path)
        if self._db_path != ":memory:":
            Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self._db_path, isolation_level=None, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA busy_timeout = 3000")
        self._conn.execute("PRAGMA foreign_keys = ON")
        if self._db_path != ":memory:":
            self._conn.execute("PRAGMA journal_mode = WAL")
            self._conn.execute("PRAGMA synchronous = NORMAL")
        self._init_schema()

    def close(self) -> None:
        self._conn.close()

    @contextmanager
    def _tx(self) -> Iterator[int]:
        now_ms = int(time.time() * 1000)
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            yield now_ms
            self._conn.execute("COMMIT")
        except Exception:
            self._conn.execute("ROLLBACK")
            raise

    def _init_schema(self) -> None:
        self._conn.executescript(_SCHEMA_SQL)
        row = self._conn.execute("SELECT singleton_id FROM ledger_state WHERE singleton_id = 1").fetchone()
        if row is not None:
            return
        with self._tx() as now_ms:
            digest = compute_weights_digest("v1.0", DEFAULT_WEIGHTS, DEFAULT_BIAS, 0)
            self._conn.execute(
                "INSERT INTO policy_versions VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                ("v1.0", 305.0, 25.0, 45.0, 8.0, 0.04, 0.001, 5000, now_ms),
            )
            self._conn.execute(
                "INSERT INTO ledger_state VALUES (1, ?, 1, 0, ?, ?, ?, ?)",
                ("v1.0", json.dumps(list(DEFAULT_WEIGHTS)), DEFAULT_BIAS, digest, now_ms),
            )
            self._save_checkpoint("v1.0", 1, 0, DEFAULT_WEIGHTS, DEFAULT_BIAS, digest, now_ms)
            self._record_audit("INIT_POLICY", "v1.0", 1, None, {"digest": digest}, now_ms)

    def get_snapshot(self) -> PolicySnapshot:
        row = self._conn.execute(
            "SELECT l.*, p.brine_target_gpl, p.impurity_limit_ppm, p.voltage_drift_mv_limit, "
            "p.clip_norm, p.learning_rate, p.l2_reg, p.allow_late_ms "
            "FROM ledger_state l JOIN policy_versions p ON p.policy_version = l.active_version WHERE l.singleton_id = 1"
        ).fetchone()
        if row is None:
            raise PolicyNotFoundError("ledger_state missing")
        frozen_v, frozen_r = self._load_frozen()
        return PolicySnapshot(
            policy_version=row["active_version"],
            revision=int(row["revision"]),
            brine_target_gpl=float(row["brine_target_gpl"]),
            impurity_limit_ppm=float(row["impurity_limit_ppm"]),
            voltage_drift_mv_limit=float(row["voltage_drift_mv_limit"]),
            clip_norm=float(row["clip_norm"]),
            learning_rate=float(row["learning_rate"]),
            l2_reg=float(row["l2_reg"]),
            allow_late_ms=int(row["allow_late_ms"]),
            step_count=int(row["step_count"]),
            weights=tuple(float(x) for x in json.loads(row["weights_json"])),
            bias=float(row["bias"]),
            checkpoint_digest=row["checkpoint_digest"],
            frozen_versions=frozen_v,
            frozen_revisions=frozen_r,
        )

    def register_policy_version(
        self,
        policy_version: str,
        *,
        expected_revision: int,
        brine_target_gpl: float = 305.0,
        impurity_limit_ppm: float = 25.0,
        voltage_drift_mv_limit: float = 45.0,
        clip_norm: float = 8.0,
        learning_rate: float = 0.04,
        l2_reg: float = 0.001,
        allow_late_ms: int = 5000,
    ) -> PolicySnapshot:
        with self._tx() as now_ms:
            state = self._require_revision(expected_revision)
            cur_rev = int(state["revision"])
            self._conn.execute(
                "INSERT OR REPLACE INTO policy_versions VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (policy_version, brine_target_gpl, impurity_limit_ppm, voltage_drift_mv_limit, clip_norm, learning_rate, l2_reg, allow_late_ms, now_ms),
            )
            self._conn.execute("DELETE FROM frozen_scopes WHERE scope_key = ?", (f"version:{policy_version}",))
            weights = tuple(float(x) for x in json.loads(state["weights_json"]))
            bias, step_count = float(state["bias"]), int(state["step_count"])
            new_rev = cur_rev + 1
            digest = compute_weights_digest(policy_version, weights, bias, step_count)
            self._update_ledger(policy_version, new_rev, step_count, weights, bias, digest, now_ms)
            self._save_checkpoint(policy_version, new_rev, step_count, weights, bias, digest, now_ms)
            self._record_audit("ACTIVATE_POLICY", policy_version, new_rev, None, {"from_rev": cur_rev}, now_ms)
        return self.get_snapshot()

    def is_scope_frozen(self, policy_version: str, policy_revision: int, batch_id: str | None = None) -> tuple[bool, str | None]:
        keys = [f"version:{policy_version}", f"revision:{policy_revision}"]
        if batch_id is not None:
            keys.append(f"batch:{batch_id}")
        placeholders = ",".join("?" for _ in keys)
        row = self._conn.execute(
            f"SELECT scope_key, reason FROM frozen_scopes WHERE scope_key IN ({placeholders}) LIMIT 1", tuple(keys)
        ).fetchone()
        return (True, f"{row['scope_key']}:{row['reason']}") if row is not None else (False, None)

    def commit_batch(self, request: BatchCommitRequest) -> BatchCommitReceipt:
        with self._tx() as now_ms:
            existing = self._conn.execute("SELECT * FROM batch_commits WHERE batch_id = ?", (request.batch_id,)).fetchone()
            if existing is not None:
                if str(existing["status"]) == "RETRACTED":
                    raise FrozenPolicyError(f"batch {request.batch_id} was retracted and frozen")
                if existing["payload_digest"] != request.payload_digest:
                    raise IdempotencyConflictError(f"batch {request.batch_id} payload digest conflict")
                cur_digest = self._conn.execute("SELECT checkpoint_digest FROM ledger_state WHERE singleton_id = 1").fetchone()["checkpoint_digest"]
                return BatchCommitReceipt(
                    request.batch_id, True, int(existing["pre_revision"]), int(existing["post_revision"]),
                    str(existing["policy_version"]), str(cur_digest), str(existing["gate_status"]),
                )

            frozen, reason = self.is_scope_frozen(request.policy_version, request.policy_revision, request.batch_id)
            if frozen:
                raise FrozenPolicyError(f"stale or frozen policy scope: {reason}")
            state = self._require_revision(request.expected_revision)
            cur_rev = int(state["revision"])
            if state["active_version"] != request.policy_version or cur_rev != request.policy_revision:
                raise FrozenPolicyError(f"batch bound to {request.policy_version}@{request.policy_revision}, active is {state['active_version']}@{cur_rev}")

            new_rev = cur_rev + 1
            digest = compute_weights_digest(request.policy_version, request.new_weights, request.new_bias, request.new_step_count)
            self._conn.execute(
                "INSERT INTO batch_commits VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'COMMITTED', ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    request.batch_id, request.payload_digest, request.policy_version, request.policy_revision,
                    cur_rev, new_rev, request.active_samples, request.gate_status, state["weights_json"],
                    float(state["bias"]), int(state["step_count"]), json.dumps(list(request.new_weights)),
                    request.new_bias, request.new_step_count, json.dumps(request.summary, sort_keys=True), now_ms,
                ),
            )
            self._update_ledger(request.policy_version, new_rev, request.new_step_count, request.new_weights, request.new_bias, digest, now_ms)
            self._save_checkpoint(request.policy_version, new_rev, request.new_step_count, request.new_weights, request.new_bias, digest, now_ms)
            self._record_audit("COMMIT_BATCH", request.policy_version, new_rev, request.batch_id, {"gate_status": request.gate_status, "digest": digest}, now_ms)
            return BatchCommitReceipt(request.batch_id, False, cur_rev, new_rev, request.policy_version, digest, request.gate_status)

    def rollback_policy(self, target_version: str, expected_revision: int, reason: str = "operator_rollback") -> RollbackReceipt:
        with self._tx() as now_ms:
            state = self._require_revision(expected_revision)
            cur_rev = int(state["revision"])
            if self._conn.execute("SELECT 1 FROM policy_versions WHERE policy_version = ?", (target_version,)).fetchone() is None:
                raise PolicyNotFoundError(f"unknown policy version: {target_version}")
            ckpt = self._conn.execute(
                "SELECT * FROM checkpoints WHERE policy_version = ? AND status = 'ACTIVE' ORDER BY checkpoint_id DESC LIMIT 1",
                (target_version,),
            ).fetchone()
            if ckpt is not None:
                target_rev, weights, bias, step_count = int(ckpt["revision"]), tuple(float(x) for x in json.loads(ckpt["weights_json"])), float(ckpt["bias"]), int(ckpt["step_count"])
            else:
                target_rev, weights, bias, step_count = 0, DEFAULT_WEIGHTS, DEFAULT_BIAS, 0

            superseded = [r["policy_version"] for r in self._conn.execute("SELECT DISTINCT policy_version FROM checkpoints WHERE revision > ? AND policy_version != ?", (target_rev, target_version)).fetchall()]
            for ver in superseded:
                self._conn.execute("INSERT OR REPLACE INTO frozen_scopes VALUES (?, 'version', ?, ?, ?)", (f"version:{ver}", ver, cur_rev, reason))
            self._freeze_revisions_after(target_rev, cur_rev, reason)
            self._conn.execute("DELETE FROM frozen_scopes WHERE scope_key = ?", (f"version:{target_version}",))

            new_rev = cur_rev + 1
            digest = compute_weights_digest(target_version, weights, bias, step_count)
            self._update_ledger(target_version, new_rev, step_count, weights, bias, digest, now_ms)
            self._save_checkpoint(target_version, new_rev, step_count, weights, bias, digest, now_ms)
            self._record_audit("ROLLBACK_POLICY", target_version, new_rev, None, {"from_rev": cur_rev, "reason": reason, "restored_digest": digest}, now_ms)
            frozen_v, frozen_r = self._load_frozen()
            return RollbackReceipt("ROLLBACK_POLICY", target_version, cur_rev, new_rev, frozen_v, frozen_r, digest, reason)

    def retract_batch(self, batch_id: str, expected_revision: int, reason: str = "late_retraction") -> RollbackReceipt:
        with self._tx() as now_ms:
            state = self._require_revision(expected_revision)
            cur_rev = int(state["revision"])
            row = self._conn.execute("SELECT * FROM batch_commits WHERE batch_id = ?", (batch_id,)).fetchone()
            if row is None:
                raise PolicyNotFoundError(f"unknown batch_id: {batch_id}")
            pre_rev, target_version = int(row["pre_revision"]), str(row["policy_version"])
            weights = tuple(float(x) for x in json.loads(row["pre_weights_json"]))
            bias, step_count = float(row["pre_bias"]), int(row["pre_step_count"])

            self._conn.execute("UPDATE batch_commits SET status = 'RETRACTED' WHERE batch_id = ?", (batch_id,))
            self._conn.execute("INSERT OR REPLACE INTO frozen_scopes VALUES (?, 'batch', ?, ?, ?)", (f"batch:{batch_id}", batch_id, cur_rev, reason))
            self._freeze_revisions_after(pre_rev, cur_rev, reason)

            new_rev = cur_rev + 1
            digest = compute_weights_digest(target_version, weights, bias, step_count)
            self._update_ledger(target_version, new_rev, step_count, weights, bias, digest, now_ms)
            self._save_checkpoint(target_version, new_rev, step_count, weights, bias, digest, now_ms)
            self._record_audit("RETRACT_BATCH", target_version, new_rev, batch_id, {"pre_rev": pre_rev, "reason": reason, "restored_digest": digest}, now_ms)
            frozen_v, frozen_r = self._load_frozen()
            return RollbackReceipt("RETRACT_BATCH", target_version, cur_rev, new_rev, frozen_v, frozen_r, digest, reason)

    def list_audit_events(self, limit: int = 50) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT event_id, event_type, policy_version, revision, batch_id, detail_json, created_ms FROM audit_events ORDER BY event_id DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [
            {"event_id": int(r["event_id"]), "event_type": r["event_type"], "policy_version": r["policy_version"], "revision": int(r["revision"]), "batch_id": r["batch_id"], "detail": json.loads(r["detail_json"]), "created_ms": int(r["created_ms"])}
            for r in rows
        ]

    def append_audit_event(
        self,
        event_type: str,
        policy_version: str,
        revision: int,
        batch_id: str | None = None,
        detail: dict[str, Any] | None = None,
    ) -> None:
        """Appends an externally produced lifecycle event (e.g. shadow takeover) to the audit stream."""
        with self._tx() as now_ms:
            self._record_audit(event_type, policy_version, int(revision), batch_id, detail or {}, now_ms)

    def freeze_scope(self, scope_kind: str, scope_value: str, reason: str) -> None:
        """Freezes a version/revision/batch scope so later commits against it are rejected."""
        if scope_kind not in ("version", "revision", "batch"):
            raise ValueError(f"unsupported scope_kind: {scope_kind}")
        with self._tx() as now_ms:
            row = self._conn.execute("SELECT revision FROM ledger_state WHERE singleton_id = 1").fetchone()
            cur_rev = int(row["revision"])
            self._conn.execute(
                "INSERT OR REPLACE INTO frozen_scopes VALUES (?, ?, ?, ?, ?)",
                (f"{scope_kind}:{scope_value}", scope_kind, str(scope_value), cur_rev, reason),
            )
            self._record_audit(
                "FREEZE_SCOPE", str(scope_value), cur_rev, None,
                {"scope_kind": scope_kind, "scope_value": str(scope_value), "reason": reason}, now_ms,
            )

    def _require_revision(self, expected_revision: int) -> sqlite3.Row:
        state = self._conn.execute("SELECT * FROM ledger_state WHERE singleton_id = 1").fetchone()
        if int(state["revision"]) != expected_revision:
            raise OptimisticLockError(f"revision mismatch: expected {expected_revision}, got {int(state['revision'])}")
        return state

    def _freeze_revisions_after(self, start_rev: int, cur_rev: int, reason: str) -> None:
        for rev in range(start_rev + 1, cur_rev + 1):
            self._conn.execute("INSERT OR REPLACE INTO frozen_scopes VALUES (?, 'revision', ?, ?, ?)", (f"revision:{rev}", str(rev), cur_rev, reason))
        self._conn.execute("UPDATE checkpoints SET status = 'FROZEN' WHERE revision > ?", (start_rev,))

    def _update_ledger(self, version: str, rev: int, step_count: int, weights: tuple[float, ...], bias: float, digest: str, now_ms: int) -> None:
        self._conn.execute(
            "UPDATE ledger_state SET active_version = ?, revision = ?, step_count = ?, weights_json = ?, bias = ?, checkpoint_digest = ?, updated_ms = ? WHERE singleton_id = 1",
            (version, rev, step_count, json.dumps(list(weights)), bias, digest, now_ms),
        )

    def _save_checkpoint(self, version: str, rev: int, step_count: int, weights: tuple[float, ...], bias: float, digest: str, now_ms: int) -> None:
        self._conn.execute(
            "INSERT INTO checkpoints (policy_version, revision, step_count, weights_json, bias, checkpoint_digest, status, created_ms) VALUES (?, ?, ?, ?, ?, ?, 'ACTIVE', ?)",
            (version, rev, step_count, json.dumps(list(weights)), bias, digest, now_ms),
        )

    def _load_frozen(self) -> tuple[tuple[str, ...], tuple[int, ...]]:
        rows = self._conn.execute("SELECT scope_kind, scope_value FROM frozen_scopes").fetchall()
        return tuple(sorted(r["scope_value"] for r in rows if r["scope_kind"] == "version")), tuple(sorted(int(r["scope_value"]) for r in rows if r["scope_kind"] == "revision"))

    def _record_audit(self, event_type: str, policy_version: str, revision: int, batch_id: str | None, detail: dict[str, Any], now_ms: int) -> None:
        self._conn.execute(
            "INSERT INTO audit_events (event_type, policy_version, revision, batch_id, detail_json, created_ms) VALUES (?, ?, ?, ?, ?, ?)",
            (event_type, policy_version, revision, batch_id, json.dumps(detail, sort_keys=True), now_ms),
        )
