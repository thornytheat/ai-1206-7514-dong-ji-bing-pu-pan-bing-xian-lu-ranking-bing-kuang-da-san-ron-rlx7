from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ..alpinist_ctx_prep.contracts import ClimberContext, PitchEligibilityDecision
from ..icethick_welford_norm.contracts import NormalizedIceFeatures


@dataclass(frozen=True)
class SafetyModelWeights:
    thickness_z: float = 0.45
    cold_temp_z: float = -0.35
    slope_penalty_z: float = -0.15
    candlestick_penalty: float = -2.4
    delamination_penalty: float = -3.1
    grade_margin_bonus: float = 0.35
    altitude_margin_bonus: float = 0.12
    temperature: float = 1.0


@dataclass(frozen=True)
class PitchSafetyInput:
    pitch_id: str
    wi_grade: str
    ice_style: str
    slope_bucket: str
    ice_condition: str
    aspect: str
    ice_age_hours: float
    candlestick_ratio: float
    delamination_risk: float
    solar_melt_windows: tuple[dict[str, str], ...]
    normalized_features: NormalizedIceFeatures
    eligibility: PitchEligibilityDecision
    valid: bool = True


@dataclass(frozen=True)
class PitchRankItem:
    pitch_id: str
    wi_grade: str
    ice_style: str
    slope_bucket: str
    ice_condition: str
    aspect: str
    ice_age_hours: float
    delamination_risk: float
    solar_melt_windows: tuple[dict[str, str], ...]
    raw_logit: float
    safety_prob: float
    rank_index: int
    valid: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "pitch_id": self.pitch_id,
            "wi_grade": self.wi_grade,
            "ice_style": self.ice_style,
            "slope_bucket": self.slope_bucket,
            "ice_condition": self.ice_condition,
            "aspect": self.aspect,
            "ice_age_hours": self.ice_age_hours,
            "delamination_risk": self.delamination_risk,
            "raw_logit": round(self.raw_logit, 8),
            "safety_prob": round(self.safety_prob, 8),
            "rank_index": self.rank_index,
        }


@dataclass(frozen=True)
class PitchSafetyQueueResult:
    guide_id: str
    config_hash: str
    logsumexp_z: float
    all_masked: bool
    status_code: str
    cache_hit: bool
    ranked_items: tuple[PitchRankItem, ...] = field(default_factory=tuple)
    climber_warnings: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "guide_id": self.guide_id,
            "config_hash": self.config_hash,
            "logsumexp_z": None if self.all_masked else round(self.logsumexp_z, 8),
            "all_masked": self.all_masked,
            "status_code": self.status_code,
            "cache_hit": self.cache_hit,
            "ranked_items": [item.to_dict() for item in self.ranked_items],
            "climber_warnings": list(self.climber_warnings),
        }


def make_dummy_pad_input(slot_idx: int) -> PitchSafetyInput:
    """Builds a masked padding slot for batch-invariance verification."""
    zero_norm = NormalizedIceFeatures(
        pitch_id=f"__PAD_{slot_idx}",
        z_values={
            "ice_thickness_cm": 99.0,
            "ice_surface_temp_c": 99.0,
            "slope_angle_deg": 99.0,
            "elevation_m": 99.0,
            "candlestick_ratio": 99.0,
            "delamination_risk": 99.0,
        },
    )
    from ..alpinist_ctx_prep.contracts import PitchEligibilityDecision

    pad_elig = PitchEligibilityDecision(
        pitch_id=f"__PAD_{slot_idx}",
        eligible=False,
        reason_code="PAD_SLOT",
        wi_level=7,
        grade_margin=-5,
        altitude_margin_m=-9999.0,
    )
    return PitchSafetyInput(
        pitch_id=f"__PAD_{slot_idx}",
        wi_grade="WI7",
        ice_style="MIXED_ROCK_ICE",
        slope_bucket="OVERHANG_MIXED_85P",
        ice_condition="CANDLE_SHELL",
        aspect="S",
        ice_age_hours=999.0,
        candlestick_ratio=1.0,
        delamination_risk=1.0,
        solar_melt_windows=(),
        normalized_features=zero_norm,
        eligibility=pad_elig,
        valid=False,
    )
