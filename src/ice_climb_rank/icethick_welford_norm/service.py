from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Sequence

from .contracts import (
    DEFAULT_ICE_FEATURES,
    FeatureColumnStats,
    IceFeatureRecord,
    NormalizedIceFeatures,
    WelfordFeatureSnapshot,
    WelfordNormalizationError,
)


def naive_second_moment_variance(values: Sequence[float]) -> float:
    """Diagnostic helper showing E[x^2] - E[x]^2 instability under large offsets."""
    if not values:
        return 0.0
    n = float(len(values))
    mean_x = sum(values) / n
    mean_sq = sum(v * v for v in values) / n
    return mean_sq - (mean_x * mean_x)


@dataclass
class _RunningColumn:
    count: int = 0
    mean: float = 0.0
    m2: float = 0.0

    def push(self, x: float) -> None:
        self.count += 1
        delta = x - self.mean
        self.mean += delta / self.count
        delta2 = x - self.mean
        self.m2 += delta * delta2

    def finalize(self, name: str, eps: float, const_tol: float) -> FeatureColumnStats:
        if self.count == 0:
            return FeatureColumnStats(
                name=name,
                count=0,
                mean=0.0,
                m2=0.0,
                variance=0.0,
                std_safe=math.sqrt(eps),
                is_zero_variance=True,
                status_code="EMPTY_FEATURE_COLUMN",
            )
        variance = max(0.0, self.m2 / self.count)
        is_zero_var = variance <= const_tol
        std_safe = math.sqrt(variance + eps)
        status = "ZERO_VARIANCE_CONSTANT" if is_zero_var else "OK"
        return FeatureColumnStats(
            name=name,
            count=self.count,
            mean=self.mean,
            m2=self.m2,
            variance=variance,
            std_safe=std_safe,
            is_zero_variance=is_zero_var,
            status_code=status,
        )


class IceThickWelfordNormService:
    """Single-pass Welford normalizer immune to large offsets and constant columns."""

    def __init__(
        self,
        feature_names: Sequence[str] = DEFAULT_ICE_FEATURES,
        eps: float = 1e-8,
        const_tol: float = 1e-12,
    ) -> None:
        if not feature_names:
            raise WelfordNormalizationError("EMPTY_FEATURE_SCHEMA", "feature_names cannot be empty")
        if eps <= 0.0 or not math.isfinite(eps):
            raise WelfordNormalizationError("INVALID_EPS", f"eps must be positive finite, got {eps}")
        self._feature_names = tuple(feature_names)
        self._eps = float(eps)
        self._const_tol = float(const_tol)
        self._running: dict[str, _RunningColumn] = {name: _RunningColumn() for name in self._feature_names}

    @property
    def feature_names(self) -> tuple[str, ...]:
        return self._feature_names

    def reset(self) -> None:
        self._running = {name: _RunningColumn() for name in self._feature_names}

    def update_record(self, record: IceFeatureRecord) -> None:
        for name in self._feature_names:
            raw_val = record.values.get(name)
            if raw_val is None:
                continue
            val = float(raw_val)
            if math.isfinite(val):
                self._running[name].push(val)

    def fit(self, records: Iterable[IceFeatureRecord]) -> WelfordFeatureSnapshot:
        self.reset()
        rec_list = list(records)
        if not rec_list:
            raise WelfordNormalizationError("EMPTY_FIT_BATCH", "Cannot fit Welford stats on empty batch")
        for rec in rec_list:
            self.update_record(rec)
        return self.snapshot()

    def snapshot(self) -> WelfordFeatureSnapshot:
        columns: dict[str, FeatureColumnStats] = {}
        zero_vars: list[str] = []
        for name in self._feature_names:
            col = self._running[name].finalize(name, self._eps, self._const_tol)
            columns[name] = col
            if col.is_zero_variance:
                zero_vars.append(name)
        return WelfordFeatureSnapshot(
            feature_names=self._feature_names,
            eps=self._eps,
            columns=columns,
            zero_variance_features=tuple(zero_vars),
        )

    def transform_one(
        self, record: IceFeatureRecord, frozen: WelfordFeatureSnapshot | None = None
    ) -> NormalizedIceFeatures:
        snap = frozen if frozen is not None else self.snapshot()
        z_values: dict[str, float] = {}
        imputed: list[str] = []
        zero_vars: list[str] = []
        for name in self._feature_names:
            col = snap.columns[name]
            raw_val = record.values.get(name)
            if raw_val is None or not math.isfinite(float(raw_val)):
                val = col.mean
                imputed.append(name)
            else:
                val = float(raw_val)
            if col.is_zero_variance:
                z_values[name] = 0.0
                zero_vars.append(name)
            else:
                z_values[name] = (val - col.mean) / col.std_safe
        return NormalizedIceFeatures(
            pitch_id=record.pitch_id,
            z_values=z_values,
            imputed_features=tuple(imputed),
            zero_variance_features=tuple(zero_vars),
        )

    def fit_transform(
        self, records: Sequence[IceFeatureRecord]
    ) -> tuple[WelfordFeatureSnapshot, list[NormalizedIceFeatures]]:
        snap = self.fit(records)
        transformed = [self.transform_one(rec, frozen=snap) for rec in records]
        return snap, transformed

    def check_offset_stability(self, values: Sequence[float]) -> dict[str, float]:
        runner = _RunningColumn()
        for val in values:
            runner.push(float(val))
        stats = runner.finalize("probe", self._eps, self._const_tol)
        naive_var = naive_second_moment_variance([float(v) for v in values])
        return {
            "count": float(stats.count),
            "welford_mean": stats.mean,
            "welford_variance": stats.variance,
            "welford_std_safe": stats.std_safe,
            "naive_variance": naive_var,
            "naive_negative_cancellation": 1.0 if naive_var < 0.0 else 0.0,
        }
