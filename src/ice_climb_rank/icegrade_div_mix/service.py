from __future__ import annotations

import math
from typing import Mapping, Sequence

from ..pitch_safety_ranker.contracts import PitchRankItem
from .contracts import (
    DiversityPolicySpec,
    DiversityScatterResult,
    QuotaAllocationRow,
    ScatteredPitchItem,
)


def allocate_hamilton_quotas(
    total_slots: int,
    bucket_weights: Mapping[str, float],
    available_counts: Mapping[str, int],
) -> list[QuotaAllocationRow]:
    """Largest-remainder (Hamilton) quota allocation with exact count conservation."""
    if total_slots < 0:
        raise ValueError(f"total_slots must be >= 0, got {total_slots}")
    all_buckets = sorted(set(bucket_weights) | set(available_counts))
    total_available = sum(max(0, int(available_counts.get(b, 0))) for b in all_buckets)
    effective_target = min(total_slots, total_available)

    if effective_target == 0 or not all_buckets:
        return [
            QuotaAllocationRow(
                bucket=b,
                weight=float(bucket_weights.get(b, 0.0)),
                exact_quota=0.0,
                allocated_slots=0,
                available_count=max(0, int(available_counts.get(b, 0))),
                remainder=0.0,
            )
            for b in all_buckets
        ]

    active_weights: dict[str, float] = {}
    for b in all_buckets:
        avail = max(0, int(available_counts.get(b, 0)))
        w = max(0.0, float(bucket_weights.get(b, 0.0)))
        active_weights[b] = w if avail > 0 else 0.0

    weight_sum = sum(active_weights.values())
    if weight_sum <= 0.0:
        # Uniform fallback across buckets that actually have available pitches.
        non_empty = [b for b in all_buckets if available_counts.get(b, 0) > 0]
        for b in non_empty:
            active_weights[b] = 1.0
        weight_sum = float(len(non_empty))

    exact_quotas: dict[str, float] = {}
    floors: dict[str, int] = {}
    remainders: dict[str, float] = {}

    for b in all_buckets:
        avail = max(0, int(available_counts.get(b, 0)))
        exact = effective_target * (active_weights[b] / weight_sum) if weight_sum > 0 else 0.0
        capped_floor = min(avail, int(math.floor(exact)))
        exact_quotas[b] = exact
        floors[b] = capped_floor
        remainders[b] = max(0.0, exact - capped_floor)

    allocated = dict(floors)
    remaining = effective_target - sum(allocated.values())

    # Distribute remaining seats by largest remainder, breaking ties deterministically.
    while remaining > 0:
        candidates = [
            b for b in all_buckets if allocated[b] < max(0, int(available_counts.get(b, 0)))
        ]
        if not candidates:
            break
        candidates.sort(
            key=lambda b: (-remainders[b], -active_weights[b], b)
        )
        progressed = False
        for b in candidates:
            if remaining <= 0:
                break
            avail = max(0, int(available_counts.get(b, 0)))
            if allocated[b] < avail:
                allocated[b] += 1
                remainders[b] = max(0.0, remainders[b] - 1.0)
                remaining -= 1
                progressed = True
        if not progressed:
            break

    return [
        QuotaAllocationRow(
            bucket=b,
            weight=float(bucket_weights.get(b, 0.0)),
            exact_quota=exact_quotas[b],
            allocated_slots=allocated[b],
            available_count=max(0, int(available_counts.get(b, 0))),
            remainder=max(0.0, exact_quotas[b] - math.floor(exact_quotas[b])),
        )
        for b in all_buckets
    ]


class IceGradeDivMixService:
    """Applies Hamilton slope/condition quotas and sliding-window diversity scattering."""

    def _count_buckets(self, items: Sequence[PitchRankItem]) -> tuple[dict[str, int], dict[str, int]]:
        slope_counts: dict[str, int] = {}
        cond_counts: dict[str, int] = {}
        for item in items:
            slope_counts[item.slope_bucket] = slope_counts.get(item.slope_bucket, 0) + 1
            cond_counts[item.ice_condition] = cond_counts.get(item.ice_condition, 0) + 1
        return slope_counts, cond_counts

    def _window_violation_score(
        self,
        candidate: PitchRankItem,
        selected: Sequence[PitchRankItem],
        policy: DiversityPolicySpec,
    ) -> tuple[int, int]:
        win_len = max(1, policy.window_size - 1)
        tail = selected[-win_len:] if win_len > 0 else []
        slope_hits = sum(1 for item in tail if item.slope_bucket == candidate.slope_bucket)
        cond_hits = sum(1 for item in tail if item.ice_condition == candidate.ice_condition)
        grade_hits = 0
        if selected and policy.max_consecutive_same_grade >= 1:
            recent_grades = selected[-policy.max_consecutive_same_grade:]
            if all(item.wi_grade == candidate.wi_grade for item in recent_grades):
                grade_hits = 1
        hard_viol = 0
        if slope_hits >= policy.max_per_bucket_in_window:
            hard_viol += 1
        if cond_hits >= policy.max_per_bucket_in_window:
            hard_viol += 1
        soft_viol = slope_hits + cond_hits + grade_hits
        return hard_viol, soft_viol

    def diversify(
        self,
        ranked_items: Sequence[PitchRankItem],
        policy: DiversityPolicySpec | None = None,
    ) -> DiversityScatterResult:
        spec = policy or DiversityPolicySpec()
        pool = sorted(
            [item for item in ranked_items if item.valid],
            key=lambda x: (-x.safety_prob, -x.raw_logit, x.pitch_id),
        )
        target_k = min(max(0, spec.top_k), len(pool))
        slope_avail, cond_avail = self._count_buckets(pool)
        slope_rows = allocate_hamilton_quotas(target_k, spec.slope_bucket_weights, slope_avail)
        cond_rows = allocate_hamilton_quotas(target_k, spec.condition_bucket_weights, cond_avail)

        slope_rem = {row.bucket: row.allocated_slots for row in slope_rows}
        cond_rem = {row.bucket: row.allocated_slots for row in cond_rows}

        selected_items: list[PitchRankItem] = []
        scattered_records: list[ScatteredPitchItem] = []
        remaining = list(pool)
        orig_index = {item.pitch_id: idx for idx, item in enumerate(pool)}

        while remaining and len(selected_items) < target_k:
            best_idx = 0
            best_key: tuple[int, int, int, int, float, str] | None = None
            best_relaxed = False

            for idx, cand in enumerate(remaining):
                quota_miss = 0
                if slope_rem.get(cand.slope_bucket, 0) <= 0:
                    quota_miss += 1
                if cond_rem.get(cand.ice_condition, 0) <= 0:
                    quota_miss += 1
                hard_viol, soft_viol = self._window_violation_score(cand, selected_items, spec)
                rank_key = (
                    quota_miss,
                    hard_viol,
                    soft_viol,
                    idx,
                    -cand.safety_prob,
                    cand.pitch_id,
                )
                if best_key is None or rank_key < best_key:
                    best_key = rank_key
                    best_idx = idx
                    best_relaxed = hard_viol > 0

            chosen = remaining.pop(best_idx)
            slope_rem[chosen.slope_bucket] = max(0, slope_rem.get(chosen.slope_bucket, 0) - 1)
            cond_rem[chosen.ice_condition] = max(0, cond_rem.get(chosen.ice_condition, 0) - 1)
            pos = len(selected_items) + 1
            deferred = max(0, orig_index[chosen.pitch_id] - (pos - 1))
            selected_items.append(chosen)
            scattered_records.append(
                ScatteredPitchItem(
                    pitch=chosen,
                    scatter_position=pos,
                    deferred_steps=deferred,
                    window_conflict_relaxed=best_relaxed,
                )
            )

        consec_slope = sum(
            1
            for i in range(1, len(selected_items))
            if selected_items[i].slope_bucket == selected_items[i - 1].slope_bucket
        )
        consec_cond = sum(
            1
            for i in range(1, len(selected_items))
            if selected_items[i].ice_condition == selected_items[i - 1].ice_condition
        )

        return DiversityScatterResult(
            target_k=target_k,
            conserved_count=len(scattered_records),
            slope_quotas=tuple(slope_rows),
            condition_quotas=tuple(cond_rows),
            scattered_items=tuple(scattered_records),
            consecutive_slope_repeats=consec_slope,
            consecutive_condition_repeats=consec_cond,
        )
