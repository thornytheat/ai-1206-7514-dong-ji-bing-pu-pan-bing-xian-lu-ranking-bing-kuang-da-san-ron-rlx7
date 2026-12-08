from __future__ import annotations

import math
import re
import unicodedata
from datetime import datetime, timezone
from typing import Iterable

from .contracts import (
    AlpinistContextError,
    ClimberContext,
    ClimberContextInput,
    IcePitchSpec,
    MAX_PLAUSIBLE_ALTITUDE_M,
    MIN_PLAUSIBLE_ALTITUDE_M,
    PitchEligibilityDecision,
    STYLE_PREFERENCES,
    WI_GRADE_LEVELS,
)

_GRADE_DIGITS_RE = re.compile(r"^(?:WI)?[-_\s]*([2-7])(?:\s*[+-])?$", re.IGNORECASE)

_STYLE_ALIASES: dict[str, str] = {
    "PURE": "PURE_ICE",
    "PURE_ICE": "PURE_ICE",
    "WATER_ICE": "PURE_ICE",
    "ICE_ONLY": "PURE_ICE",
    "纯冰": "PURE_ICE",
    "MIXED": "MIXED_ROCK_ICE",
    "MIXED_ROCK_ICE": "MIXED_ROCK_ICE",
    "DRY_TOOL": "MIXED_ROCK_ICE",
    "混合": "MIXED_ROCK_ICE",
    "混合攀": "MIXED_ROCK_ICE",
    "ALPINE": "ALPINE_ANY",
    "ALPINE_ANY": "ALPINE_ANY",
    "ANY": "ALPINE_ANY",
    "ALL": "ALPINE_ANY",
    "全类型": "ALPINE_ANY",
}


def normalize_wi_grade(raw_grade: str | int) -> tuple[str, int]:
    if isinstance(raw_grade, bool):
        raise AlpinistContextError("INVALID_WI_GRADE", f"Boolean cannot represent WI grade: {raw_grade!r}")
    if isinstance(raw_grade, int):
        if 2 <= raw_grade <= 7:
            label = f"WI{raw_grade}"
            return label, raw_grade
        raise AlpinistContextError("INVALID_WI_GRADE", f"WI grade integer out of range 2..7: {raw_grade}")
    normalized_text = unicodedata.normalize("NFKC", str(raw_grade)).strip().upper()
    match = _GRADE_DIGITS_RE.match(normalized_text)
    if not match:
        raise AlpinistContextError("INVALID_WI_GRADE", f"Unsupported WI grade token: {raw_grade!r}")
    level = int(match.group(1))
    label = f"WI{level}"
    return label, WI_GRADE_LEVELS[label]


def normalize_style_preference(raw_style: str) -> str:
    cleaned = unicodedata.normalize("NFKC", str(raw_style)).strip().upper().replace("-", "_").replace(" ", "_")
    if cleaned in _STYLE_ALIASES:
        return _STYLE_ALIASES[cleaned]
    if cleaned in STYLE_PREFERENCES:
        return cleaned
    raise AlpinistContextError("INVALID_STYLE_PREFERENCE", f"Unsupported ice style preference: {raw_style!r}")


def parse_utc_timestamp(raw_ts: str) -> datetime:
    text = str(raw_ts).strip()
    if not text:
        raise AlpinistContextError("INVALID_CLIMB_TIME", "climb_time_utc cannot be empty")
    if text.endswith("Z") or text.endswith("z"):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError as exc:
        raise AlpinistContextError("INVALID_CLIMB_TIME", f"Malformed ISO timestamp: {raw_ts!r}") from exc
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def validate_freezing_level(altitude_m: float, margin_m: float) -> tuple[float, float, tuple[str, ...]]:
    try:
        alt = float(altitude_m)
        margin = float(margin_m)
    except (TypeError, ValueError) as exc:
        raise AlpinistContextError("INVALID_FREEZING_ALTITUDE", f"Non-numeric freezing altitude: {altitude_m!r}") from exc
    if not math.isfinite(alt) or not math.isfinite(margin):
        raise AlpinistContextError("INVALID_FREEZING_ALTITUDE", "Freezing altitude and margin must be finite")
    if alt < MIN_PLAUSIBLE_ALTITUDE_M or alt > MAX_PLAUSIBLE_ALTITUDE_M:
        raise AlpinistContextError(
            "INVALID_FREEZING_ALTITUDE",
            f"Freezing level {alt}m outside valid alpine range [{MIN_PLAUSIBLE_ALTITUDE_M}, {MAX_PLAUSIBLE_ALTITUDE_M}]",
        )
    if margin < 0.0 or margin > 1500.0:
        raise AlpinistContextError("INVALID_FREEZING_ALTITUDE", f"Freezing margin {margin}m out of bounds [0, 1500]")
    warnings: list[str] = []
    if alt > 4300.0:
        warnings.append("HIGH_FREEZING_ISOTHERM_THAW_RISK")
    safe_ceiling = min(MAX_PLAUSIBLE_ALTITUDE_M, alt + margin)
    return alt, safe_ceiling, tuple(warnings)


class AlpinistCtxPrepService:
    """Validates guide capability, ice style preference, and freezing-level elevation."""

    def prepare_context(self, raw: ClimberContextInput) -> ClimberContext:
        guide_id = unicodedata.normalize("NFKC", str(raw.guide_id)).strip()
        if not guide_id:
            raise AlpinistContextError("INVALID_GUIDE_ID", "guide_id must be non-empty")
        if int(raw.top_k) < 1:
            raise AlpinistContextError("INVALID_TOP_K", f"top_k must be >= 1, got {raw.top_k}")
        if int(raw.allow_over_grade_steps) < 0 or int(raw.allow_over_grade_steps) > 2:
            raise AlpinistContextError("INVALID_OVER_GRADE_STEPS", "allow_over_grade_steps must be in 0..2")
        grade_label, grade_level = normalize_wi_grade(raw.max_wi_grade)
        style_pref = normalize_style_preference(raw.style_preference)
        freezing_m, safe_ceiling_m, warnings = validate_freezing_level(
            raw.freezing_level_m, raw.freezing_margin_m
        )
        climb_dt = parse_utc_timestamp(raw.climb_time_utc)
        return ClimberContext(
            guide_id=guide_id,
            max_wi_grade=grade_label,
            max_wi_level=grade_level,
            style_preference=style_pref,
            freezing_level_m=freezing_m,
            safe_ceiling_m=safe_ceiling_m,
            climb_time_utc=climb_dt,
            top_k=int(raw.top_k),
            allow_over_grade_steps=int(raw.allow_over_grade_steps),
            freezing_margin_m=float(raw.freezing_margin_m),
            warnings=warnings,
        )

    def evaluate_pitch_eligibility(
        self, ctx: ClimberContext, pitch: IcePitchSpec
    ) -> PitchEligibilityDecision:
        _, pitch_level = normalize_wi_grade(pitch.wi_grade)
        pitch_style = normalize_style_preference(pitch.ice_style)
        grade_margin = ctx.max_wi_level - pitch_level
        altitude_margin = ctx.freezing_level_m - float(pitch.elevation_m)
        notes: list[str] = []

        if pitch_level > ctx.max_wi_level + ctx.allow_over_grade_steps:
            return PitchEligibilityDecision(
                pitch_id=pitch.pitch_id,
                eligible=False,
                reason_code="GRADE_EXCEEDS_CAPABILITY",
                wi_level=pitch_level,
                grade_margin=grade_margin,
                altitude_margin_m=altitude_margin,
                notes=(f"pitch {pitch.wi_grade} exceeds cap {ctx.max_wi_grade}+{ctx.allow_over_grade_steps}",),
            )

        if ctx.style_preference != "ALPINE_ANY" and pitch_style != ctx.style_preference:
            return PitchEligibilityDecision(
                pitch_id=pitch.pitch_id,
                eligible=False,
                reason_code="STYLE_MISMATCH_PREFERENCE",
                wi_level=pitch_level,
                grade_margin=grade_margin,
                altitude_margin_m=altitude_margin,
                notes=(f"requested {ctx.style_preference}, pitch is {pitch_style}",),
            )

        if float(pitch.elevation_m) < ctx.freezing_level_m - 600.0:
            return PitchEligibilityDecision(
                pitch_id=pitch.pitch_id,
                eligible=False,
                reason_code="BELOW_FREEZING_BELT_SLUSH",
                wi_level=pitch_level,
                grade_margin=grade_margin,
                altitude_margin_m=altitude_margin,
                notes=(f"elevation {pitch.elevation_m}m >600m below freezing isotherm {ctx.freezing_level_m}m",),
            )

        if float(pitch.elevation_m) > ctx.safe_ceiling_m + 1200.0:
            notes.append("HIGH_ALTITUDE_EXPOSURE")

        if grade_margin < 0:
            notes.append("FOLLOW_OR_TOPROPE_OVERGRADE")

        return PitchEligibilityDecision(
            pitch_id=pitch.pitch_id,
            eligible=True,
            reason_code="OK_ELIGIBLE",
            wi_level=pitch_level,
            grade_margin=grade_margin,
            altitude_margin_m=altitude_margin,
            notes=tuple(notes),
        )

    def screen_candidates(
        self, ctx: ClimberContext, pitches: Iterable[IcePitchSpec]
    ) -> tuple[list[PitchEligibilityDecision], list[PitchEligibilityDecision]]:
        accepted: list[PitchEligibilityDecision] = []
        rejected: list[PitchEligibilityDecision] = []
        for pitch in pitches:
            decision = self.evaluate_pitch_eligibility(ctx, pitch)
            if decision.eligible:
                accepted.append(decision)
            else:
                rejected.append(decision)
        return accepted, rejected
