from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

WI_GRADES: tuple[str, ...] = ("WI2", "WI3", "WI4", "WI5", "WI6", "WI7")
WI_GRADE_LEVELS: dict[str, int] = {
    "WI2": 2,
    "WI3": 3,
    "WI4": 4,
    "WI5": 5,
    "WI6": 6,
    "WI7": 7,
}
STYLE_PREFERENCES: tuple[str, ...] = ("PURE_ICE", "MIXED_ROCK_ICE", "ALPINE_ANY")
MAX_PLAUSIBLE_ALTITUDE_M: float = 8849.0
MIN_PLAUSIBLE_ALTITUDE_M: float = 100.0


class AlpinistContextError(ValueError):
    """Raised when climber context or freezing altitude validation fails."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(frozen=True)
class ClimberContextInput:
    guide_id: str
    max_wi_grade: str | int
    style_preference: str
    freezing_level_m: float
    climb_time_utc: str
    top_k: int = 6
    allow_over_grade_steps: int = 0
    freezing_margin_m: float = 250.0


@dataclass(frozen=True)
class ClimberContext:
    guide_id: str
    max_wi_grade: str
    max_wi_level: int
    style_preference: str
    freezing_level_m: float
    safe_ceiling_m: float
    climb_time_utc: datetime
    top_k: int
    allow_over_grade_steps: int
    freezing_margin_m: float
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "guide_id": self.guide_id,
            "max_wi_grade": self.max_wi_grade,
            "max_wi_level": self.max_wi_level,
            "style_preference": self.style_preference,
            "freezing_level_m": self.freezing_level_m,
            "safe_ceiling_m": self.safe_ceiling_m,
            "climb_time_utc": self.climb_time_utc.isoformat().replace("+00:00", "Z"),
            "top_k": self.top_k,
            "allow_over_grade_steps": self.allow_over_grade_steps,
            "freezing_margin_m": self.freezing_margin_m,
            "warnings": list(self.warnings),
        }


@dataclass(frozen=True)
class IcePitchSpec:
    pitch_id: str
    wi_grade: str
    ice_style: str
    elevation_m: float
    slope_bucket: str = "STEEP_60_75"
    ice_condition: str = "SOLID_BLUE"


@dataclass(frozen=True)
class PitchEligibilityDecision:
    pitch_id: str
    eligible: bool
    reason_code: str
    wi_level: int
    grade_margin: int
    altitude_margin_m: float
    notes: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "pitch_id": self.pitch_id,
            "eligible": self.eligible,
            "reason_code": self.reason_code,
            "wi_level": self.wi_level,
            "grade_margin": self.grade_margin,
            "altitude_margin_m": round(self.altitude_margin_m, 2),
            "notes": list(self.notes),
        }
