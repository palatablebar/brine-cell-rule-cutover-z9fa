"""Unit tests for pinhole_leak_gate anomaly isolation, tail preservation, and version gating."""

import unittest
from decimal import Decimal

from brine_cell_align.brine_feature_norm import BrineFeatureNormService
from brine_cell_align.caustic_grad_step import CausticGradStepService
from brine_cell_align.chlor_policy_wal import ChlorPolicyWalService
from brine_cell_align.electrolyzer_feed import BrineCellReading, ElectrolyzerFeedService, WindowGatePolicy
from brine_cell_align.membrane_shard_red import MembraneShardRedService
from brine_cell_align.pinhole_leak_gate import PinholeLeakGateService


class TestPinholeLeakGate(unittest.TestCase):
    def setUp(self) -> None:
        self.wal = ChlorPolicyWalService(":memory:")
        self.policy = self.wal.get_snapshot()
        self.feed = ElectrolyzerFeedService()
        self.norm = BrineFeatureNormService()
        self.red = MembraneShardRedService()
        self.grad = CausticGradStepService()
        self.gate = PinholeLeakGateService()

    def tearDown(self) -> None:
        self.wal.close()

    def _run_to_step(self, readings: list[BrineCellReading], screen: bool = True):
        plan = self.feed.build_slice_plan(readings, WindowGatePolicy(1000, 5000, 0, max(1, len(readings))))
        norm_batches = self.norm.normalize_slices(plan.slices, self.policy)
        samples = [s for nb in norm_batches for s in nb.samples]
        if screen:
            samples, _, _ = self.gate.screen_samples(samples, self.policy)
        bucket = self.red.reduce_shard_samples("b0", samples, self.policy)
        moments = self.red.merge_shard_buckets([bucket], self.policy)
        step = self.grad.apply_step(self.grad.accumulate_moments(moments, self.policy), self.policy)
        drifts = [(s.bank_id, s.cell_slot, s.event_ms, s.voltage_drift_mv, s.features[2]) for s in samples]
        return moments, step, drifts, samples

    def test_severe_pinhole_drift_is_quarantined_with_replace_alert(self) -> None:
        nominal = BrineCellReading("ok-1", "BANK-A", 1, 1000, 305.0, 12.0, 4.5, 3.145, 32.0, 2180.0)
        pinhole = BrineCellReading("ph-1", "BANK-B", 5, 1010, 305.0, 12.0, 4.5, 3.31, 32.0, 2400.0)
        moments, step, drifts, screened = self._run_to_step([nominal, pinhole], screen=True)
        self.assertTrue(screened[1].is_quarantined)
        self.assertEqual(moments.active_count, 1)
        decision = self.gate.evaluate_gate(moments, step, self.policy, cell_drifts=drifts)
        self.assertEqual(decision.gate_status, "REPLACE_MEMBRANE")
        self.assertEqual(decision.quarantined_count, 1)
        self.assertEqual(decision.alerts[0].action, "REPLACE_MEMBRANE")

    def test_high_load_tail_cell_is_downweighted_and_preserved(self) -> None:
        nominal = BrineCellReading("ok-1", "BANK-A", 1, 1000, 305.0, 12.0, 4.5, 3.145, 32.0, 2180.0)
        # current_density=6.9 -> scaled=(6.9-4.5)/1.5=1.6 >= 1.4, voltage follows curve 2.38+0.17*6.9=3.553
        tail = BrineCellReading("tl-1", "BANK-D", 3, 1020, 305.5, 13.0, 6.9, 3.555, 32.2, 2245.0)
        moments, step, drifts, screened = self._run_to_step([nominal, tail], screen=True)
        self.assertFalse(screened[1].is_quarantined)
        self.assertEqual(screened[1].mask_weight, Decimal("0.5"))
        decision = self.gate.evaluate_gate(moments, step, self.policy, cell_drifts=drifts)
        self.assertEqual(decision.tail_preserved_count, 1)
        self.assertEqual(decision.quarantined_count, 0)
        self.assertEqual(decision.gate_status, "PASS")

    def test_moderate_drift_triggers_watch_alert(self) -> None:
        # expected V at 4.5 kA = 3.145; +60 mV -> 3.205 (>= 45 mV watch, < 108 mV quarantine)
        watch_cell = BrineCellReading("w-1", "BANK-C", 2, 1000, 305.0, 12.0, 4.5, 3.205, 32.0, 2210.0)
        moments, step, drifts, _ = self._run_to_step([watch_cell], screen=True)
        decision = self.gate.evaluate_gate(moments, step, self.policy, cell_drifts=drifts)
        self.assertEqual(decision.gate_status, "WATCH")
        self.assertEqual(decision.alerts[0].severity, "WATCH")

    def test_stale_or_frozen_policy_version_freezes_commit(self) -> None:
        nominal = BrineCellReading("ok-1", "BANK-A", 1, 1000, 305.0, 12.0, 4.5, 3.145, 32.0, 2180.0)
        moments, step, drifts, _ = self._run_to_step([nominal], screen=True)
        p2 = self.wal.register_policy_version("v2.0", expected_revision=self.policy.revision)
        self.wal.rollback_policy("v1.0", expected_revision=p2.revision, reason="revert_check")
        active = self.wal.get_snapshot()
        decision = self.gate.evaluate_gate(moments, step, active, cell_drifts=drifts)
        self.assertEqual(decision.gate_status, "FROZEN_STALE_POLICY")
        self.assertFalse(decision.allow_commit)

    def test_parity_breach_blocks_commit(self) -> None:
        nominal = BrineCellReading("ok-1", "BANK-A", 1, 1000, 305.0, 12.0, 4.5, 3.145, 32.0, 2180.0)
        moments, step, drifts, _ = self._run_to_step([nominal], screen=True)
        decision = self.gate.evaluate_gate(moments, step, self.policy, cell_drifts=drifts, parity_max_diff=1e-4)
        self.assertEqual(decision.gate_status, "PARITY_BREACH")
        self.assertFalse(decision.allow_commit)

    def test_nominal_cells_pass_without_alerts(self) -> None:
        nominal = BrineCellReading("ok-1", "BANK-A", 1, 1000, 305.0, 12.0, 4.5, 3.145, 32.0, 2180.0)
        moments, step, drifts, _ = self._run_to_step([nominal], screen=True)
        decision = self.gate.evaluate_gate(moments, step, self.policy, cell_drifts=drifts)
        self.assertEqual(decision.gate_status, "PASS")
        self.assertTrue(decision.allow_commit)
        self.assertEqual(len(decision.alerts), 0)


if __name__ == "__main__":
    unittest.main()
