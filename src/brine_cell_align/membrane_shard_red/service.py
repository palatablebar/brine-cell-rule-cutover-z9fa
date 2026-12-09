"""Canonical-key ordered Decimal moment aggregation invariant to split and permutation."""

import hashlib
from decimal import Decimal, localcontext
from typing import Iterable

from brine_cell_align.brine_feature_norm.contracts import (
    FEATURE_NAMES,
    NormalizedCellSample,
    NormalizedMicroBatch,
)
from brine_cell_align.chlor_policy_wal.contracts import PolicySnapshot

from .contracts import (
    DECIMAL_CONTEXT_PREC,
    QUANTIZE_PLACES,
    ReducedBatchMoments,
    ShardMismatchError,
    ShardMomentBucket,
)


class MembraneShardRedService:
    """Aggregates normalized cell moments using anchored high-precision Decimal arithmetic."""

    def __init__(self, prec: int = DECIMAL_CONTEXT_PREC) -> None:
        if prec < 34:
            raise ValueError("prec must be >= 34")
        self._prec = prec

    def reduce_micro_batches(self, batches: Iterable[NormalizedMicroBatch], policy: PolicySnapshot) -> ReducedBatchMoments:
        buckets: list[ShardMomentBucket] = []
        for batch in batches:
            if batch.policy_version != policy.policy_version or batch.policy_revision != policy.revision:
                raise ShardMismatchError(
                    f"micro-batch {batch.slice_index} bound to {batch.policy_version}@{batch.policy_revision}, "
                    f"expected {policy.policy_version}@{policy.revision}"
                )
            buckets.append(self.reduce_shard_samples(f"slice-{batch.slice_index}", batch.samples, policy))
        return self.merge_shard_buckets(buckets, policy)

    def reduce_shard_samples(
        self, shard_id: str, samples: Iterable[NormalizedCellSample], policy: PolicySnapshot,
    ) -> ShardMomentBucket:
        sample_list = list(samples)
        for sample in sample_list:
            if sample.policy_version != policy.policy_version or sample.policy_revision != policy.revision:
                raise ShardMismatchError(
                    f"sample {sample.reading_id} bound to {sample.policy_version}@{sample.policy_revision}, "
                    f"expected {policy.policy_version}@{policy.revision}"
                )

        dim = len(FEATURE_NAMES)
        ordered_all = sorted(sample_list, key=lambda s: s.canonical_key)
        effective = [s for s in ordered_all if s.is_effective]
        masked_n = sum(1 for s in ordered_all if s.mask_weight == Decimal("0") and not s.is_quarantined)
        quarantined_n = sum(1 for s in ordered_all if s.is_quarantined)

        if not effective:
            zeros = tuple(Decimal("0") for _ in range(dim))
            return ShardMomentBucket(
                shard_id, policy.policy_version, policy.revision, 0, masked_n, quarantined_n,
                Decimal("0"), zeros, zeros, zeros, Decimal("0"), Decimal("0"), Decimal("0"),
                Decimal("0"), (), (),
            )

        with localcontext() as ctx:
            ctx.prec = self._prec
            f_anchors, t_anchor = effective[0].features, effective[0].target_kwh
            f_sums = [Decimal("0") for _ in range(dim)]
            f_sq = [Decimal("0") for _ in range(dim)]
            t_sum, t_sq, total_w, max_drift = Decimal("0"), Decimal("0"), Decimal("0"), Decimal("0")
            keys: list[tuple[str, int, int, str]] = []
            packed: list[tuple[tuple[str, int, int, str], tuple[Decimal, ...], Decimal, Decimal]] = []

            for sample in effective:
                w = sample.mask_weight
                total_w += w
                for idx in range(dim):
                    delta = sample.features[idx] - f_anchors[idx]
                    f_sums[idx] += w * delta
                    f_sq[idx] += w * delta * delta
                t_delta = sample.target_kwh - t_anchor
                t_sum += w * t_delta
                t_sq += w * t_delta * t_delta
                max_drift = max(max_drift, abs(sample.voltage_drift_mv))
                keys.append(sample.canonical_key)
                packed.append((sample.canonical_key, sample.features, sample.target_kwh, sample.mask_weight))

            return ShardMomentBucket(
                shard_id, policy.policy_version, policy.revision, len(effective), masked_n, quarantined_n,
                total_w, f_anchors, tuple(f_sums), tuple(f_sq), t_anchor, t_sum, t_sq,
                max_drift, tuple(keys), tuple(packed),
            )

    def merge_shard_buckets(self, buckets: Iterable[ShardMomentBucket], policy: PolicySnapshot) -> ReducedBatchMoments:
        bucket_list = list(buckets)
        dim = len(FEATURE_NAMES)
        for bucket in bucket_list:
            if bucket.policy_version != policy.policy_version or bucket.policy_revision != policy.revision:
                raise ShardMismatchError(
                    f"bucket {bucket.shard_id} bound to {bucket.policy_version}@{bucket.policy_revision}, "
                    f"expected {policy.policy_version}@{policy.revision}"
                )

        masked_total = sum(b.masked_count for b in bucket_list)
        quarantined_total = sum(b.quarantined_count for b in bucket_list)
        non_empty = [b for b in bucket_list if b.active_count > 0]
        if not non_empty:
            zeros = tuple(Decimal("0") for _ in range(dim))
            digest = self._compute_digest(policy.policy_version, policy.revision, 0, zeros, Decimal("0"))
            return ReducedBatchMoments(
                policy.policy_version, policy.revision, len(bucket_list), 0, masked_total, quarantined_total,
                Decimal("0"), zeros, zeros, Decimal("0"), Decimal("0"), Decimal("0"), digest, (),
            )

        merged_entries = {item[0]: item for b in non_empty for item in b.ordered_effective}
        ordered_items = [merged_entries[k] for k in sorted(merged_entries)]

        with localcontext() as ctx:
            ctx.prec = self._prec
            f_sum_total = [Decimal("0") for _ in range(dim)]
            f_sq_total = [Decimal("0") for _ in range(dim)]
            t_sum_total, t_sq_total, total_w, max_drift = Decimal("0"), Decimal("0"), Decimal("0"), Decimal("0")

            if sum(b.active_count for b in non_empty) == len(ordered_items):
                non_empty_sorted = sorted(non_empty, key=lambda b: b.canonical_keys[0])
                common_f_anchor, common_t_anchor = non_empty_sorted[0].feature_anchors, non_empty_sorted[0].target_anchor
                for b in non_empty_sorted:
                    w = b.total_weight
                    total_w += w
                    max_drift = max(max_drift, b.max_abs_drift_mv)
                    for idx in range(dim):
                        shift = b.feature_anchors[idx] - common_f_anchor[idx]
                        s1, s2 = b.feature_shifted_sums[idx], b.feature_shifted_sq[idx]
                        f_sum_total[idx] += s1 + w * shift
                        f_sq_total[idx] += s2 + Decimal("2") * shift * s1 + w * shift * shift
                    t_shift = b.target_anchor - common_t_anchor
                    t_sum_total += b.target_shifted_sum + w * t_shift
                    t_sq_total += b.target_shifted_sq + Decimal("2") * t_shift * b.target_shifted_sum + w * t_shift * t_shift
            else:
                common_f_anchor, common_t_anchor = ordered_items[0][1], ordered_items[0][2]
                max_drift = max(b.max_abs_drift_mv for b in non_empty)
                for _, feats, tgt, w in ordered_items:
                    total_w += w
                    for idx in range(dim):
                        d = feats[idx] - common_f_anchor[idx]
                        f_sum_total[idx] += w * d
                        f_sq_total[idx] += w * d * d
                    td = tgt - common_t_anchor
                    t_sum_total += w * td
                    t_sq_total += w * td * td

            means, variances = [], []
            for idx in range(dim):
                mean_d = f_sum_total[idx] / total_w
                means.append((common_f_anchor[idx] + mean_d).quantize(QUANTIZE_PLACES))
                variances.append(max(Decimal("0"), (f_sq_total[idx] / total_w) - (mean_d * mean_d)).quantize(QUANTIZE_PLACES))

            t_mean_d = t_sum_total / total_w
            t_mean = (common_t_anchor + t_mean_d).quantize(QUANTIZE_PLACES)
            t_var = max(Decimal("0"), (t_sq_total / total_w) - (t_mean_d * t_mean_d)).quantize(QUANTIZE_PLACES)
            digest = self._compute_digest(policy.policy_version, policy.revision, len(ordered_items), tuple(means), t_mean)

            return ReducedBatchMoments(
                policy.policy_version, policy.revision, len(bucket_list), len(ordered_items),
                masked_total, quarantined_total, total_w, tuple(means), tuple(variances),
                t_mean, t_var, max_drift, digest, tuple(ordered_items),
            )

    def _compute_digest(
        self, policy_version: str, revision: int, active_count: int, means: tuple[Decimal, ...], t_mean: Decimal,
    ) -> str:
        raw = "|".join([policy_version, str(revision), str(active_count), *(str(m) for m in means), str(t_mean)]).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()[:16]
