"""Unit tests for electrolyzer_feed ingestion, window gating, and micro-batch slicing."""

import unittest

from brine_cell_align.electrolyzer_feed import (
    BrineCellReading,
    ElectrolyzerFeedService,
    WindowGatePolicy,
)


def _reading(rid: str, bank: str = "BANK-A", slot: int = 1, ems: int = 1000, state: str = "ACTIVE") -> BrineCellReading:
    return BrineCellReading(
        reading_id=rid,
        bank_id=bank,
        cell_slot=slot,
        event_ms=ems,
        brine_nacl_gpl=305.0,
        impurity_ppm=12.0,
        current_density_ka=4.5,
        cell_voltage_v=3.145,
        caustic_pct=32.0,
        dc_kwh_per_ton=2180.0,
        slot_state=state,
    )


class TestElectrolyzerFeed(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = ElectrolyzerFeedService(default_batch_size=4)
        self.gate = WindowGatePolicy(window_start_ms=1000, window_end_ms=2000, allow_late_ms=200, batch_size=2)

    def test_canonical_ordering_independent_of_input_order(self) -> None:
        items = [_reading("r3", "BANK-B", 2, 1500), _reading("r1", "BANK-A", 1, 1200), _reading("r2", "BANK-A", 2, 1100)]
        plan_a = self.svc.build_slice_plan(items, self.gate)
        plan_b = self.svc.build_slice_plan(list(reversed(items)), self.gate)
        self.assertEqual([r.reading_id for r in plan_a.admitted_readings], ["r1", "r2", "r3"])
        self.assertEqual(plan_a.admitted_readings, plan_b.admitted_readings)

    def test_future_window_leakage_is_blocked(self) -> None:
        items = [_reading("ok", ems=2000), _reading("future-1", ems=2001), _reading("future-2", ems=2500)]
        plan = self.svc.build_slice_plan(items, self.gate)
        self.assertEqual([r.reading_id for r in plan.admitted_readings], ["ok"])
        self.assertEqual(plan.future_rejected_count, 2)
        self.assertTrue(all(r.reason == "FUTURE_WINDOW_LEAK" for r in plan.rejected_readings))

    def test_expired_late_sample_rejected_while_within_grace_admitted(self) -> None:
        items = [_reading("grace", ems=800), _reading("expired", ems=799), _reading("in-win", ems=1000)]
        plan = self.svc.build_slice_plan(items, self.gate)
        self.assertEqual([r.reading_id for r in plan.admitted_readings], ["grace", "in-win"])
        self.assertEqual(plan.expired_rejected_count, 1)
        self.assertEqual(plan.rejected_readings[0].reason, "EXPIRED_LATE_SAMPLE")

    def test_padding_slices_mark_inactive_without_altering_active_count(self) -> None:
        items = [_reading("r1"), _reading("r2", slot=2), _reading("r3", slot=3)]
        plan = self.svc.build_slice_plan(items, self.gate, pad_to_batch=True)
        self.assertEqual(len(plan.slices), 2)
        self.assertEqual(plan.slices[1].active_count, 1)
        self.assertEqual(plan.slices[1].inactive_count, 1)
        self.assertEqual(plan.slices[1].readings[1].slot_state, "PAD")

    def test_duplicate_canonical_keys_deduplicated(self) -> None:
        items = [_reading("dup", ems=1200), _reading("dup", ems=1200)]
        plan = self.svc.build_slice_plan(items, self.gate)
        self.assertEqual(len(plan.admitted_readings), 1)
        self.assertEqual(plan.duplicate_count, 1)

    def test_shard_partition_preserves_all_readings(self) -> None:
        items = [_reading(f"r{i}", bank=f"BANK-{chr(65 + (i % 3))}", slot=i + 1) for i in range(10)]
        shards = self.svc.partition_by_shard(items, shard_count=3)
        self.assertEqual(len(shards), 3)
        flattened = [r for grp in shards.values() for r in grp]
        self.assertEqual(len(flattened), 10)
        self.assertEqual({r.reading_id for r in flattened}, {r.reading_id for r in items})


if __name__ == "__main__":
    unittest.main()
