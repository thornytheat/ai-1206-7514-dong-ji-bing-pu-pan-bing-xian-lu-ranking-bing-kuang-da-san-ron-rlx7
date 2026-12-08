from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ..pitch_safety_ranker.contracts import PitchRankItem

SLOPE_ANGLE_BUCKETS: tuple[str, ...] = (
    "GENTLE_45_60",
    "STEEP_60_75",
    "VERTICAL_75_85",
    "OVERHANG_MIXED_85P",
)

ICE_CONDITION_BUCKETS: tuple[str, ...] = (
    "SOLID_BLUE",
    "BRITTLE_COLD",
    "CANDLE_SHELL",
    "MIXED_DRY",
)


@dataclass(frozen=True)
class DiversityPolicySpec:
    top_k: int = 6
    window_size: int = 3
    max_per_bucket_in_window: int = 1
    max_consecutive_same_grade: int = 1
    slope_bucket_weights: dict[str, float] = field(
        default_factory=lambda: {
            "GENTLE_45_60": 0.20,
            "STEEP_60_75": 0.35,
            "VERTICAL_75_85": 0.30,
            "OVERHANG_MIXED_85P": 0.15,
        }
    )
    condition_bucket_weights: dict[str, float] = field(
        default_factory=lambda: {
            "SOLID_BLUE": 0.40,
            "BRITTLE_COLD": 0.25,
            "CANDLE_SHELL": 0.15,
            "MIXED_DRY": 0.20,
        }
    )


@dataclass(frozen=True)
class QuotaAllocationRow:
    bucket: str
    weight: float
    exact_quota: float
    allocated_slots: int
    available_count: int
    remainder: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "bucket": self.bucket,
            "weight": round(self.weight, 6),
            "exact_quota": round(self.exact_quota, 6),
            "allocated_slots": self.allocated_slots,
            "available_count": self.available_count,
            "remainder": round(self.remainder, 6),
        }


@dataclass(frozen=True)
class ScatteredPitchItem:
    pitch: PitchRankItem
    scatter_position: int
    deferred_steps: int
    window_conflict_relaxed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "pitch_id": self.pitch.pitch_id,
            "wi_grade": self.pitch.wi_grade,
            "slope_bucket": self.pitch.slope_bucket,
            "ice_condition": self.pitch.ice_condition,
            "safety_prob": round(self.pitch.safety_prob, 8),
            "scatter_position": self.scatter_position,
            "deferred_steps": self.deferred_steps,
            "window_conflict_relaxed": self.window_conflict_relaxed,
        }


@dataclass(frozen=True)
class DiversityScatterResult:
    target_k: int
    conserved_count: int
    slope_quotas: tuple[QuotaAllocationRow, ...]
    condition_quotas: tuple[QuotaAllocationRow, ...]
    scattered_items: tuple[ScatteredPitchItem, ...]
    consecutive_slope_repeats: int
    consecutive_condition_repeats: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_k": self.target_k,
            "conserved_count": self.conserved_count,
            "slope_quotas": [row.to_dict() for row in self.slope_quotas],
            "condition_quotas": [row.to_dict() for row in self.condition_quotas],
            "scattered_items": [item.to_dict() for item in self.scattered_items],
            "consecutive_slope_repeats": self.consecutive_slope_repeats,
            "consecutive_condition_repeats": self.consecutive_condition_repeats,
        }
