"""Brine concentration scaling, sentinel guard, and zero-contribution cell masking."""

import math
from dataclasses import replace
from decimal import Decimal, localcontext
from typing import Iterable, Sequence

from brine_cell_align.chlor_policy_wal.contracts import PolicySnapshot
from brine_cell_align.electrolyzer_feed.contracts import BrineCellReading, MicroBatchSlice

from .contracts import (
    FEATURE_NAMES,
    MIN_SCALE_FLOOR,
    NOMINAL_CAUSTIC_PCT,
    NOMINAL_CELL_VOLTAGE_V,
    NOMINAL_CURRENT_DENSITY_KA,
    SENTINEL_HIGH_THRESHOLD,
    SENTINEL_LOW_THRESHOLD,
    NormalizedCellSample,
    NormalizedMicroBatch,
    NormStatsSummary,
)


class BrineFeatureNormService:
    """Scales brine & cell telemetry with exact Decimal shifted statistics and zero masking."""

    def __init__(self, decimal_prec: int = 50, min_scale_floor: Decimal = MIN_SCALE_FLOOR) -> None:
        if decimal_prec < 28:
            raise ValueError("decimal_prec must be >= 28")
        if min_scale_floor <= Decimal("0"):
            raise ValueError("min_scale_floor must be positive")
        self._prec = decimal_prec
        self._min_scale_floor = min_scale_floor

    def normalize_slices(
        self,
        slices: Iterable[MicroBatchSlice],
        policy: PolicySnapshot,
    ) -> tuple[NormalizedMicroBatch, ...]:
        batches: list[NormalizedMicroBatch] = []
        for sl in slices:
            samples = tuple(self.normalize_reading(r, policy) for r in sl.readings)
            active_n = sum(1 for s in samples if s.is_effective)
            masked_n = sum(1 for s in samples if s.mask_weight == Decimal("0") and not s.is_quarantined)
            isolated_n = sum(1 for s in samples if s.is_quarantined)
            batches.append(
                NormalizedMicroBatch(
                    slice_index=sl.slice_index,
                    policy_version=policy.policy_version,
                    policy_revision=policy.revision,
                    samples=samples,
                    active_count=active_n,
                    masked_count=masked_n,
                    isolated_count=isolated_n,
                )
            )
        return tuple(batches)

    def normalize_reading(
        self,
        reading: BrineCellReading,
        policy: PolicySnapshot,
    ) -> NormalizedCellSample:
        zero_vec = tuple(Decimal("0") for _ in FEATURE_NAMES)
        if not reading.is_active_slot:
            return NormalizedCellSample(
                reading_id=reading.reading_id,
                bank_id=reading.bank_id,
                cell_slot=reading.cell_slot,
                event_ms=reading.event_ms,
                canonical_key=reading.canonical_key,
                shard_tag=reading.shard_tag,
                policy_version=policy.policy_version,
                policy_revision=policy.revision,
                mask_weight=Decimal("0"),
                features=zero_vec,
                target_kwh=Decimal("0"),
                voltage_drift_mv=Decimal("0"),
                is_quarantined=False,
                quarantine_reason=None,
            )

        raw_fields = (
            reading.brine_nacl_gpl,
            reading.impurity_ppm,
            reading.current_density_ka,
            reading.cell_voltage_v,
            reading.caustic_pct,
            reading.dc_kwh_per_ton,
        )
        bad_reason = self._check_sentinel_or_non_finite(raw_fields)
        if bad_reason is not None:
            return NormalizedCellSample(
                reading_id=reading.reading_id,
                bank_id=reading.bank_id,
                cell_slot=reading.cell_slot,
                event_ms=reading.event_ms,
                canonical_key=reading.canonical_key,
                shard_tag=reading.shard_tag,
                policy_version=policy.policy_version,
                policy_revision=policy.revision,
                mask_weight=Decimal("0"),
                features=zero_vec,
                target_kwh=Decimal("0"),
                voltage_drift_mv=Decimal("0"),
                is_quarantined=True,
                quarantine_reason=bad_reason,
            )

        with localcontext() as ctx:
            ctx.prec = self._prec
            nacl = Decimal(str(reading.brine_nacl_gpl))
            impurity = Decimal(str(reading.impurity_ppm))
            current_d = Decimal(str(reading.current_density_ka))
            voltage = Decimal(str(reading.cell_voltage_v))
            caustic = Decimal(str(reading.caustic_pct))
            target_kwh = Decimal(str(reading.dc_kwh_per_ton))
            offset = Decimal(str(reading.baseline_offset))

            brine_target = Decimal(str(policy.brine_target_gpl))
            impurity_limit = max(Decimal(str(policy.impurity_limit_ppm)), self._min_scale_floor)

            # Anchor-shifted scaling: offset cancels cleanly when baseline_offset is added uniformly
            nacl_dev = ((nacl - offset) - brine_target) / Decimal("10.0")
            imp_ratio = impurity / impurity_limit
            curr_scaled = (current_d - NOMINAL_CURRENT_DENSITY_KA) / Decimal("1.5")
            volt_scaled = (voltage - NOMINAL_CELL_VOLTAGE_V) / Decimal("0.25")
            caustic_scaled = (caustic - NOMINAL_CAUSTIC_PCT) / Decimal("2.0")

            # Expected linear membrane cell voltage curve: 2.38 + 0.17 * current_density_ka
            expected_v = Decimal("2.38") + Decimal("0.17") * current_d
            drift_mv = (voltage - expected_v) * Decimal("1000")

            return NormalizedCellSample(
                reading_id=reading.reading_id,
                bank_id=reading.bank_id,
                cell_slot=reading.cell_slot,
                event_ms=reading.event_ms,
                canonical_key=reading.canonical_key,
                shard_tag=reading.shard_tag,
                policy_version=policy.policy_version,
                policy_revision=policy.revision,
                mask_weight=Decimal("1"),
                features=(nacl_dev, imp_ratio, curr_scaled, volt_scaled, caustic_scaled),
                target_kwh=target_kwh,
                voltage_drift_mv=drift_mv,
                is_quarantined=False,
                quarantine_reason=None,
            )

    def summarize_shifted_stats(
        self,
        samples: Iterable[NormalizedCellSample],
        policy: PolicySnapshot,
    ) -> NormStatsSummary:
        ordered = sorted(samples, key=lambda s: s.canonical_key)
        effective = [s for s in ordered if s.is_effective]
        masked_n = sum(1 for s in ordered if s.mask_weight == Decimal("0") and not s.is_quarantined)
        isolated_n = sum(1 for s in ordered if s.is_quarantined)

        dim = len(FEATURE_NAMES)
        if not effective:
            zeros = tuple(Decimal("0") for _ in range(dim))
            floors = tuple(self._min_scale_floor for _ in range(dim))
            return NormStatsSummary(
                policy_version=policy.policy_version,
                policy_revision=policy.revision,
                active_count=0,
                masked_inactive_count=masked_n,
                sentinel_isolated_count=isolated_n,
                feature_means=zeros,
                feature_stds=floors,
                zero_variance_guarded=True,
            )

        with localcontext() as ctx:
            ctx.prec = self._prec
            n_dec = Decimal(len(effective))
            anchors = effective[0].features
            shifted_sums = [Decimal("0") for _ in range(dim)]
            shifted_sq = [Decimal("0") for _ in range(dim)]

            for sample in effective:
                for idx in range(dim):
                    delta = sample.features[idx] - anchors[idx]
                    shifted_sums[idx] += delta
                    shifted_sq[idx] += delta * delta

            means: list[Decimal] = []
            stds: list[Decimal] = []
            guarded = False
            for idx in range(dim):
                mean_delta = shifted_sums[idx] / n_dec
                means.append(anchors[idx] + mean_delta)
                var = (shifted_sq[idx] / n_dec) - (mean_delta * mean_delta)
                if var <= Decimal("0"):
                    stds.append(self._min_scale_floor)
                    guarded = True
                else:
                    std = var.sqrt()
                    if std < self._min_scale_floor:
                        stds.append(self._min_scale_floor)
                        guarded = True
                    else:
                        stds.append(std)

            return NormStatsSummary(
                policy_version=policy.policy_version,
                policy_revision=policy.revision,
                active_count=len(effective),
                masked_inactive_count=masked_n,
                sentinel_isolated_count=isolated_n,
                feature_means=tuple(means),
                feature_stds=tuple(stds),
                zero_variance_guarded=guarded,
            )

    def _check_sentinel_or_non_finite(self, values: tuple[float | None, ...]) -> str | None:
        for val in values:
            if val is None:
                return "MISSING_MEASUREMENT"
            if not math.isfinite(val):
                return "NON_FINITE_READING"
            if val <= SENTINEL_LOW_THRESHOLD or val >= SENTINEL_HIGH_THRESHOLD:
                return "SENTINEL_VALUE"
        return None


def repack_screened_batches(
    norm_batches: Sequence[NormalizedMicroBatch],
    screened_samples: Sequence[NormalizedCellSample],
    policy: PolicySnapshot,
) -> tuple[NormalizedMicroBatch, ...]:
    """Rebinds gate-screened samples onto their original micro-batch slices in order."""
    idx = 0
    repacked: list[NormalizedMicroBatch] = []
    for nb in norm_batches:
        cnt = len(nb.samples)
        chunk = tuple(screened_samples[idx : idx + cnt])
        idx += cnt
        repacked.append(
            replace(
                nb,
                samples=chunk,
                active_count=sum(1 for s in chunk if s.is_effective),
                isolated_count=sum(1 for s in chunk if s.is_quarantined),
                policy_version=policy.policy_version,
                policy_revision=policy.revision,
            )
        )
    return tuple(repacked)
