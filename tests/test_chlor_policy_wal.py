"""Unit tests for chlor_policy_wal SQLite WAL ledger, idempotency, locking, and rollback."""

import tempfile
import unittest
from pathlib import Path

from brine_cell_align.chlor_policy_wal import (
    BatchCommitRequest,
    ChlorPolicyWalService,
    FrozenPolicyError,
    IdempotencyConflictError,
    OptimisticLockError,
)


class TestChlorPolicyWal(unittest.TestCase):
    def setUp(self) -> None:
        self.wal = ChlorPolicyWalService(":memory:")

    def tearDown(self) -> None:
        self.wal.close()

    def test_idempotent_replay_returns_deduplicated_without_advancing_revision(self) -> None:
        snap = self.wal.get_snapshot()
        req = BatchCommitRequest(
            batch_id="batch-idem-1",
            payload_digest="digest-abc",
            policy_version=snap.policy_version,
            policy_revision=snap.revision,
            expected_revision=snap.revision,
            active_samples=10,
            new_weights=tuple(w + 0.5 for w in snap.weights),
            new_bias=snap.bias + 2.0,
            new_step_count=1,
            gate_status="PASS",
        )
        first = self.wal.commit_batch(req)
        replay = self.wal.commit_batch(req)
        self.assertFalse(first.deduplicated)
        self.assertTrue(replay.deduplicated)
        self.assertEqual(first.post_revision, replay.post_revision)
        self.assertEqual(self.wal.get_snapshot().revision, first.post_revision)

    def test_idempotent_key_with_conflicting_payload_raises_conflict(self) -> None:
        snap = self.wal.get_snapshot()
        self.wal.commit_batch(
            BatchCommitRequest(
                batch_id="batch-dup-1",
                payload_digest="digest-1",
                policy_version=snap.policy_version,
                policy_revision=snap.revision,
                expected_revision=snap.revision,
                active_samples=5,
                new_weights=snap.weights,
                new_bias=snap.bias,
                new_step_count=1,
                gate_status="PASS",
            )
        )
        cur = self.wal.get_snapshot()
        with self.assertRaises(IdempotencyConflictError):
            self.wal.commit_batch(
                BatchCommitRequest(
                    batch_id="batch-dup-1",
                    payload_digest="digest-DIFFERENT",
                    policy_version=cur.policy_version,
                    policy_revision=cur.revision,
                    expected_revision=cur.revision,
                    active_samples=5,
                    new_weights=cur.weights,
                    new_bias=cur.bias,
                    new_step_count=2,
                    gate_status="PASS",
                )
            )

    def test_optimistic_lock_rejects_stale_revision(self) -> None:
        snap = self.wal.get_snapshot()
        with self.assertRaises(OptimisticLockError):
            self.wal.commit_batch(
                BatchCommitRequest(
                    batch_id="batch-lock-1",
                    payload_digest="d1",
                    policy_version=snap.policy_version,
                    policy_revision=snap.revision,
                    expected_revision=snap.revision + 5,
                    active_samples=4,
                    new_weights=snap.weights,
                    new_bias=snap.bias,
                    new_step_count=1,
                    gate_status="PASS",
                )
            )

    def test_rollback_freezes_superseded_versions_and_restores_checkpoint(self) -> None:
        s1 = self.wal.get_snapshot()
        s2 = self.wal.register_policy_version("v2.0", expected_revision=s1.revision, brine_target_gpl=310.0)
        self.wal.commit_batch(
            BatchCommitRequest(
                batch_id="b-v2",
                payload_digest="d-v2",
                policy_version=s2.policy_version,
                policy_revision=s2.revision,
                expected_revision=s2.revision,
                active_samples=8,
                new_weights=(99.0, 99.0, 99.0, 99.0, 99.0),
                new_bias=2500.0,
                new_step_count=5,
                gate_status="PASS",
            )
        )
        cur = self.wal.get_snapshot()
        receipt = self.wal.rollback_policy("v1.0", expected_revision=cur.revision, reason="drift_regression")
        restored = self.wal.get_snapshot()
        self.assertEqual(restored.policy_version, "v1.0")
        self.assertEqual(restored.weights, s1.weights)
        self.assertIn("v2.0", receipt.frozen_versions)
        with self.assertRaises(FrozenPolicyError):
            self.wal.commit_batch(
                BatchCommitRequest(
                    batch_id="b-v2-stale",
                    payload_digest="d-v2-stale",
                    policy_version="v2.0",
                    policy_revision=s2.revision,
                    expected_revision=restored.revision,
                    active_samples=4,
                    new_weights=restored.weights,
                    new_bias=restored.bias,
                    new_step_count=1,
                    gate_status="PASS",
                )
            )

    def test_late_batch_retraction_freezes_dependent_checkpoints(self) -> None:
        s1 = self.wal.get_snapshot()
        r1 = self.wal.commit_batch(
            BatchCommitRequest(
                batch_id="b-retract-1",
                payload_digest="d-r1",
                policy_version=s1.policy_version,
                policy_revision=s1.revision,
                expected_revision=s1.revision,
                active_samples=6,
                new_weights=tuple(w + 1.0 for w in s1.weights),
                new_bias=2199.0,
                new_step_count=1,
                gate_status="PASS",
            )
        )
        receipt = self.wal.retract_batch("b-retract-1", expected_revision=r1.post_revision, reason="sensor_fault")
        after = self.wal.get_snapshot()
        self.assertEqual(after.weights, s1.weights)
        self.assertEqual(after.bias, s1.bias)
        self.assertIn(r1.post_revision, receipt.frozen_revisions)

    def test_wal_file_persists_state_across_reopen(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_file = Path(tmpdir) / "chlor.db"
            wal1 = ChlorPolicyWalService(db_file)
            s1 = wal1.get_snapshot()
            wal1.commit_batch(
                BatchCommitRequest(
                    batch_id="disk-b1",
                    payload_digest="disk-d1",
                    policy_version=s1.policy_version,
                    policy_revision=s1.revision,
                    expected_revision=s1.revision,
                    active_samples=3,
                    new_weights=(10.0, 5.0, 15.0, 20.0, -5.0),
                    new_bias=2175.0,
                    new_step_count=1,
                    gate_status="PASS",
                )
            )
            wal1.close()

            wal2 = ChlorPolicyWalService(db_file)
            try:
                s2 = wal2.get_snapshot()
                self.assertEqual(s2.revision, 2)
                self.assertEqual(s2.bias, 2175.0)
            finally:
                wal2.close()


if __name__ == "__main__":
    unittest.main()
