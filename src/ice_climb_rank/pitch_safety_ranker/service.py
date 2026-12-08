from __future__ import annotations

import hashlib
import json
import math
from decimal import Decimal, localcontext
from typing import Sequence

from ..alpinist_ctx_prep.contracts import ClimberContext
from .contracts import (
    PitchRankItem,
    PitchSafetyInput,
    PitchSafetyQueueResult,
    SafetyModelWeights,
)


def stable_logsumexp(
    logits: Sequence[float],
    valid_mask: Sequence[bool] | None = None,
    temperature: float = 1.0,
) -> tuple[float, bool]:
    """Shifted LogSumExp over unmasked positions; safe fallback on all-masked rows."""
    if temperature <= 0.0 or not math.isfinite(temperature):
        raise ValueError(f"temperature must be positive finite, got {temperature}")
    mask = list(valid_mask) if valid_mask is not None else [True] * len(logits)
    if len(mask) != len(logits):
        raise ValueError("logits and valid_mask lengths must match")
    scaled = [float(x) / temperature for x, keep in zip(logits, mask) if keep]
    if not scaled:
        return float("-inf"), True
    max_val = max(scaled)
    acc = 0.0
    for val in scaled:
        acc += math.exp(val - max_val)
    return max_val + math.log(acc), False


def stable_softmax(
    logits: Sequence[float],
    valid_mask: Sequence[bool] | None = None,
    temperature: float = 1.0,
) -> tuple[list[float], float, bool]:
    """Batch-independent shifted Softmax with explicit mask isolation."""
    mask = list(valid_mask) if valid_mask is not None else [True] * len(logits)
    lse, all_masked = stable_logsumexp(logits, mask, temperature=temperature)
    if all_masked:
        return [0.0 for _ in logits], lse, True
    probs: list[float] = []
    for raw, keep in zip(logits, mask):
        if not keep:
            probs.append(0.0)
        else:
            probs.append(math.exp((float(raw) / temperature) - lse))
    return probs, lse, False


def decimal_logsumexp_softmax(
    logits: Sequence[float],
    valid_mask: Sequence[bool] | None = None,
    temperature: float = 1.0,
    prec: int = 50,
) -> tuple[list[float], float, bool]:
    """50-digit Decimal reference oracle for extreme-logit verification."""
    mask = list(valid_mask) if valid_mask is not None else [True] * len(logits)
    if len(mask) != len(logits):
        raise ValueError("logits and valid_mask lengths must match")
    with localcontext() as ctx:
        ctx.prec = prec
        temp_d = Decimal(str(temperature))
        scaled = [Decimal(str(x)) / temp_d for x, keep in zip(logits, mask) if keep]
        if not scaled:
            return [0.0 for _ in logits], float("-inf"), True
        max_d = max(scaled)
        exp_sum = sum((val - max_d).exp() for val in scaled)
        lse_d = max_d + exp_sum.ln()
        probs: list[float] = []
        for raw, keep in zip(logits, mask):
            if not keep:
                probs.append(0.0)
            else:
                p_d = ((Decimal(str(raw)) / temp_d) - lse_d).exp()
                probs.append(float(p_d))
        return probs, float(lse_d), False


class PitchSafetyRankerService:
    """Batch-invariant safety scorer with config_hash-bound result caching."""

    def __init__(
        self,
        weights: SafetyModelWeights | None = None,
        config_hash: str = "default-policy-v1",
    ) -> None:
        self._weights = weights or SafetyModelWeights()
        self._config_hash = config_hash
        self._cache: dict[str, PitchSafetyQueueResult] = {}
        self._invalidation_count = 0

    @property
    def config_hash(self) -> str:
        return self._config_hash

    @property
    def weights(self) -> SafetyModelWeights:
        return self._weights

    def invalidate_cache(self, new_config_hash: str, new_temperature: float | None = None) -> int:
        cleared = len(self._cache)
        self._cache.clear()
        self._config_hash = new_config_hash
        if new_temperature is not None and new_temperature > 0.0:
            self._weights = SafetyModelWeights(
                thickness_z=self._weights.thickness_z,
                cold_temp_z=self._weights.cold_temp_z,
                slope_penalty_z=self._weights.slope_penalty_z,
                candlestick_penalty=self._weights.candlestick_penalty,
                delamination_penalty=self._weights.delamination_penalty,
                grade_margin_bonus=self._weights.grade_margin_bonus,
                altitude_margin_bonus=self._weights.altitude_margin_bonus,
                temperature=float(new_temperature),
            )
        self._invalidation_count += 1
        return cleared

    def cache_stats(self) -> dict[str, object]:
        return {
            "config_hash": self._config_hash,
            "entries": len(self._cache),
            "invalidation_count": self._invalidation_count,
        }

    def compute_pitch_logit(self, ctx: ClimberContext, candidate: PitchSafetyInput) -> float:
        if not candidate.valid or not candidate.eligibility.eligible:
            return float("-inf")
        z = candidate.normalized_features.z_values
        w = self._weights
        thickness_term = w.thickness_z * z.get("ice_thickness_cm", 0.0)
        temp_term = w.cold_temp_z * z.get("ice_surface_temp_c", 0.0)
        slope_term = w.slope_penalty_z * z.get("slope_angle_deg", 0.0)
        candle_term = w.candlestick_penalty * float(candidate.candlestick_ratio)
        delam_term = w.delamination_penalty * float(candidate.delamination_risk)
        grade_term = w.grade_margin_bonus * float(candidate.eligibility.grade_margin)
        alt_term = w.altitude_margin_bonus * (candidate.eligibility.altitude_margin_m / 500.0)
        raw_logit = thickness_term + temp_term + slope_term + candle_term + delam_term + grade_term + alt_term
        return max(-450.0, min(450.0, raw_logit))

    def _build_cache_key(self, ctx: ClimberContext, candidates: Sequence[PitchSafetyInput]) -> str:
        payload = {
            "config_hash": self._config_hash,
            "guide_id": ctx.guide_id,
            "max_wi": ctx.max_wi_grade,
            "style": ctx.style_preference,
            "freezing_m": ctx.freezing_level_m,
            "temperature": self._weights.temperature,
            "candidates": [
                {
                    "id": c.pitch_id,
                    "valid": c.valid and c.eligibility.eligible,
                    "z": {k: round(v, 10) for k, v in sorted(c.normalized_features.z_values.items())},
                    "candle": c.candlestick_ratio,
                    "delam": c.delamination_risk,
                    "gm": c.eligibility.grade_margin,
                }
                for c in candidates
            ],
        }
        digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()
        return f"{self._config_hash}:{digest}"

    def rank_queue(
        self, ctx: ClimberContext, candidates: Sequence[PitchSafetyInput], use_cache: bool = True
    ) -> PitchSafetyQueueResult:
        cache_key = self._build_cache_key(ctx, candidates)
        if use_cache and cache_key in self._cache:
            cached = self._cache[cache_key]
            return PitchSafetyQueueResult(
                guide_id=cached.guide_id,
                config_hash=cached.config_hash,
                logsumexp_z=cached.logsumexp_z,
                all_masked=cached.all_masked,
                status_code=cached.status_code,
                cache_hit=True,
                ranked_items=cached.ranked_items,
                climber_warnings=cached.climber_warnings,
            )

        mask = [bool(c.valid and c.eligibility.eligible) for c in candidates]
        logits = [
            self.compute_pitch_logit(ctx, c) if keep else 0.0
            for c, keep in zip(candidates, mask)
        ]
        probs, lse, all_masked = stable_softmax(logits, valid_mask=mask, temperature=self._weights.temperature)

        valid_entries: list[tuple[PitchSafetyInput, float, float]] = []
        for cand, logit, prob, keep in zip(candidates, logits, probs, mask):
            if keep:
                valid_entries.append((cand, logit, prob))

        valid_entries.sort(key=lambda item: (-item[2], -item[1], item[0].pitch_id))
        ranked_items = tuple(
            PitchRankItem(
                pitch_id=cand.pitch_id,
                wi_grade=cand.wi_grade,
                ice_style=cand.ice_style,
                slope_bucket=cand.slope_bucket,
                ice_condition=cand.ice_condition,
                aspect=cand.aspect,
                ice_age_hours=cand.ice_age_hours,
                delamination_risk=cand.delamination_risk,
                solar_melt_windows=cand.solar_melt_windows,
                raw_logit=logit,
                safety_prob=prob,
                rank_index=idx + 1,
                valid=True,
            )
            for idx, (cand, logit, prob) in enumerate(valid_entries)
        )
        status = "ALL_MASKED_QUEUE" if all_masked else "OK"
        result = PitchSafetyQueueResult(
            guide_id=ctx.guide_id,
            config_hash=self._config_hash,
            logsumexp_z=lse,
            all_masked=all_masked,
            status_code=status,
            cache_hit=False,
            ranked_items=ranked_items,
            climber_warnings=ctx.warnings,
        )
        if use_cache:
            self._cache[cache_key] = result
        return result

    def rank_batch(
        self,
        contexts: Sequence[ClimberContext],
        padded_queues: Sequence[Sequence[PitchSafetyInput]],
        use_cache: bool = True,
    ) -> list[PitchSafetyQueueResult]:
        """Scores a dynamically padded batch strictly per-row without cross-row leakage."""
        if len(contexts) != len(padded_queues):
            raise ValueError("contexts and padded_queues batch dimensions must match")
        return [
            self.rank_queue(ctx, queue, use_cache=use_cache)
            for ctx, queue in zip(contexts, padded_queues)
        ]
