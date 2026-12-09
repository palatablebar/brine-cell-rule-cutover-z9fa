"""Electrolyzer brine feed ingestion, window admission, and micro-batch slicing."""

from typing import Iterable

from .contracts import (
    ACTIVE_SLOT_STATE,
    VALID_SLOT_STATES,
    BrineCellReading,
    FeedSlicePlan,
    MicroBatchSlice,
    RejectedReading,
    WindowGatePolicy,
)


class ElectrolyzerFeedService:
    """Admits, canonically orders, and slices chlor-alkali cell readings into micro-batches."""

    def __init__(self, default_batch_size: int = 32) -> None:
        if default_batch_size <= 0:
            raise ValueError("default_batch_size must be positive")
        self._default_batch_size = default_batch_size

    def ingest_mappings(
        self,
        raw_items: Iterable[dict],
        gate: WindowGatePolicy,
        *,
        pad_to_batch: bool = False,
    ) -> FeedSlicePlan:
        readings: list[BrineCellReading] = []
        rejected: list[RejectedReading] = []
        for idx, item in enumerate(raw_items):
            if not isinstance(item, dict):
                rejected.append(RejectedReading(f"row-{idx}", "UNKNOWN", 0, "INVALID_RECORD_TYPE"))
                continue
            try:
                reading = BrineCellReading.from_mapping(item)
            except (KeyError, TypeError, ValueError) as exc:
                rid = str(item.get("reading_id", f"row-{idx}"))
                bank = str(item.get("bank_id", "UNKNOWN"))
                ems = int(item.get("event_ms", 0)) if str(item.get("event_ms", "0")).lstrip("-").isdigit() else 0
                rejected.append(RejectedReading(rid, bank, ems, f"SCHEMA_ERROR:{exc}"))
                continue
            readings.append(reading)
        return self.build_slice_plan(readings, gate, pre_rejected=rejected, pad_to_batch=pad_to_batch)

    def build_slice_plan(
        self,
        readings: Iterable[BrineCellReading],
        gate: WindowGatePolicy,
        *,
        pre_rejected: Iterable[RejectedReading] = (),
        pad_to_batch: bool = False,
        shard_filter: str | None = None,
    ) -> FeedSlicePlan:
        gate.validate()
        batch_size = gate.batch_size or self._default_batch_size
        earliest = gate.earliest_allowed_ms
        latest = gate.window_end_ms

        admitted_by_key: dict[tuple[str, int, int, str], BrineCellReading] = {}
        rejected = list(pre_rejected)
        duplicate_count = 0
        future_rejected = 0
        expired_rejected = 0

        for item in readings:
            if shard_filter is not None and item.shard_tag != shard_filter:
                continue
            if item.slot_state.upper() not in VALID_SLOT_STATES or item.cell_slot < 0 or not item.reading_id.strip():
                rejected.append(RejectedReading(item.reading_id, item.bank_id, item.event_ms, "INVALID_CELL_IDENTITY"))
                continue
            if item.event_ms > latest:
                future_rejected += 1
                rejected.append(RejectedReading(item.reading_id, item.bank_id, item.event_ms, "FUTURE_WINDOW_LEAK"))
                continue
            if item.event_ms < earliest:
                expired_rejected += 1
                rejected.append(RejectedReading(item.reading_id, item.bank_id, item.event_ms, "EXPIRED_LATE_SAMPLE"))
                continue
            key = item.canonical_key
            if key in admitted_by_key:
                duplicate_count += 1
                continue
            admitted_by_key[key] = item

        ordered = [admitted_by_key[k] for k in sorted(admitted_by_key)]
        inactive_count = sum(1 for r in ordered if not r.is_active_slot)
        slices = self._chunk_ordered(ordered, batch_size, pad_to_batch=pad_to_batch, window_end_ms=latest)

        return FeedSlicePlan(
            admitted_readings=tuple(ordered),
            rejected_readings=tuple(rejected),
            slices=tuple(slices),
            duplicate_count=duplicate_count,
            inactive_count=inactive_count,
            future_rejected_count=future_rejected,
            expired_rejected_count=expired_rejected,
            metadata={
                "window_start_ms": gate.window_start_ms,
                "window_end_ms": gate.window_end_ms,
                "allow_late_ms": gate.allow_late_ms,
                "batch_size": batch_size,
                "admitted_count": len(ordered),
                "slice_count": len(slices),
            },
        )

    def _chunk_ordered(
        self,
        ordered: list[BrineCellReading],
        batch_size: int,
        *,
        pad_to_batch: bool,
        window_end_ms: int,
    ) -> list[MicroBatchSlice]:
        if not ordered:
            return []
        slices: list[MicroBatchSlice] = []
        for idx in range(0, len(ordered), batch_size):
            chunk = list(ordered[idx : idx + batch_size])
            if pad_to_batch and len(chunk) < batch_size:
                pad_needed = batch_size - len(chunk)
                for p in range(pad_needed):
                    chunk.append(
                        BrineCellReading(
                            reading_id=f"__pad_{idx // batch_size}_{p}",
                            bank_id="PAD_BANK",
                            cell_slot=0,
                            event_ms=window_end_ms,
                            brine_nacl_gpl=0.0,
                            impurity_ppm=0.0,
                            current_density_ka=0.0,
                            cell_voltage_v=0.0,
                            caustic_pct=0.0,
                            dc_kwh_per_ton=0.0,
                            slot_state="PAD",
                            shard_tag="pad",
                        )
                    )
            active_n = sum(1 for r in chunk if r.slot_state.upper() == ACTIVE_SLOT_STATE)
            inactive_n = len(chunk) - active_n
            slices.append(
                MicroBatchSlice(
                    slice_index=len(slices),
                    readings=tuple(chunk),
                    active_count=active_n,
                    inactive_count=inactive_n,
                )
            )
        return slices

    def partition_by_shard(
        self,
        readings: Iterable[BrineCellReading],
        shard_count: int = 3,
    ) -> dict[str, tuple[BrineCellReading, ...]]:
        if shard_count <= 0:
            raise ValueError("shard_count must be positive")
        buckets: dict[str, list[BrineCellReading]] = {f"shard-{i}": [] for i in range(shard_count)}
        for item in readings:
            idx = (sum(ord(ch) for ch in item.bank_id) + item.cell_slot) % shard_count
            buckets[f"shard-{idx}"].append(item)
        return {k: tuple(v) for k, v in buckets.items()}
