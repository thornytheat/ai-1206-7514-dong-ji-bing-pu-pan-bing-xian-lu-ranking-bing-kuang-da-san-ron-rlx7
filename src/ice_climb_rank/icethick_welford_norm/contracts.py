from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

DEFAULT_ICE_FEATURES: tuple[str, ...] = (
    "ice_thickness_cm",
    "ice_surface_temp_c",
    "slope_angle_deg",
    "elevation_m",
    "candlestick_ratio",
    "delamination_risk",
)


class WelfordNormalizationError(ValueError):
    """Raised when feature vector preparation fails validation."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(frozen=True)
class IceFeatureRecord:
    pitch_id: str
    values: dict[str, float]


@dataclass(frozen=True)
class FeatureColumnStats:
    name: str
    count: int
    mean: float
    m2: float
    variance: float
    std_safe: float
    is_zero_variance: bool
    status_code: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "count": self.count,
            "mean": self.mean,
            "m2": self.m2,
            "variance": self.variance,
            "std_safe": self.std_safe,
            "is_zero_variance": self.is_zero_variance,
            "status_code": self.status_code,
        }


@dataclass(frozen=True)
class WelfordFeatureSnapshot:
    feature_names: tuple[str, ...]
    eps: float
    columns: dict[str, FeatureColumnStats]
    zero_variance_features: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "feature_names": list(self.feature_names),
            "eps": self.eps,
            "zero_variance_features": list(self.zero_variance_features),
            "columns": {k: v.to_dict() for k, v in self.columns.items()},
        }


@dataclass(frozen=True)
class NormalizedIceFeatures:
    pitch_id: str
    z_values: dict[str, float]
    imputed_features: tuple[str, ...] = field(default_factory=tuple)
    zero_variance_features: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "pitch_id": self.pitch_id,
            "z_values": {k: round(v, 8) for k, v in self.z_values.items()},
            "imputed_features": list(self.imputed_features),
            "zero_variance_features": list(self.zero_variance_features),
        }
