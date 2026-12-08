from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


class CragPolicyError(ValueError):
    """Base error for crag policy validation and version management."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


class StalePolicyVersionError(CragPolicyError):
    """Raised when optimistic version check fails inside BEGIN IMMEDIATE."""

    def __init__(self, expected_version: int, actual_version: int) -> None:
        super().__init__(
            "STALE_VERSION_CONFLICT",
            f"Expected active version {expected_version}, but store is at version {actual_version}",
        )
        self.expected_version = expected_version
        self.actual_version = actual_version


@dataclass(frozen=True)
class CragPolicyDocument:
    policy_name: str
    top_k: int
    window_size: int
    max_per_bucket_in_window: int
    max_consecutive_same_grade: int
    slope_bucket_weights: dict[str, float]
    condition_bucket_weights: dict[str, float]
    freshness_half_life_hours: float
    freezing_margin_m: float
    allow_over_grade_steps: int
    rerank_weights: dict[str, float]
    temperature: float
    global_melt_blackout_windows: tuple[dict[str, Any], ...] = field(default_factory=tuple)

    def to_canonical_dict(self) -> dict[str, Any]:
        return {
            "policy_name": self.policy_name,
            "top_k": int(self.top_k),
            "window_size": int(self.window_size),
            "max_per_bucket_in_window": int(self.max_per_bucket_in_window),
            "max_consecutive_same_grade": int(self.max_consecutive_same_grade),
            "slope_bucket_weights": {
                str(k): float(v) for k, v in sorted(self.slope_bucket_weights.items())
            },
            "condition_bucket_weights": {
                str(k): float(v) for k, v in sorted(self.condition_bucket_weights.items())
            },
            "freshness_half_life_hours": float(self.freshness_half_life_hours),
            "freezing_margin_m": float(self.freezing_margin_m),
            "allow_over_grade_steps": int(self.allow_over_grade_steps),
            "rerank_weights": {
                str(k): float(v) for k, v in sorted(self.rerank_weights.items())
            },
            "temperature": float(self.temperature),
            "global_melt_blackout_windows": list(self.global_melt_blackout_windows),
        }


@dataclass(frozen=True)
class PolicyVersionSnapshot:
    version: int
    config_hash: str
    policy: CragPolicyDocument
    published_by: str
    reason: str
    created_at_utc: str
    degraded: bool
    fallback_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "config_hash": self.config_hash,
            "policy": self.policy.to_canonical_dict(),
            "published_by": self.published_by,
            "reason": self.reason,
            "created_at_utc": self.created_at_utc,
            "degraded": self.degraded,
            "fallback_reason": self.fallback_reason,
        }


@dataclass(frozen=True)
class PolicyPublishReceipt:
    version: int
    previous_version: int
    config_hash: str
    invalidated_targets: dict[str, int]
    degraded: bool
    fallback_reason: str | None
    action: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "action": self.action,
            "version": self.version,
            "previous_version": self.previous_version,
            "config_hash": self.config_hash,
            "invalidated_targets": dict(self.invalidated_targets),
            "degraded": self.degraded,
            "fallback_reason": self.fallback_reason,
        }
