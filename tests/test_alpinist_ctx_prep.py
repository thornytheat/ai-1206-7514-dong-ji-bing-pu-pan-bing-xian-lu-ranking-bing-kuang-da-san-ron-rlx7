import math
import unittest

from ice_climb_rank.alpinist_ctx_prep import (
    AlpinistCtxPrepService,
    ClimberContextInput,
    IcePitchSpec,
    normalize_style_preference,
    normalize_wi_grade,
)
from ice_climb_rank.alpinist_ctx_prep.contracts import AlpinistContextError


class TestAlpinistCtxPrep(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = AlpinistCtxPrepService()

    def test_normalize_messy_wi_grades_and_styles(self) -> None:
        self.assertEqual(normalize_wi_grade("ＷＩ５+"), ("WI5", 5))
        self.assertEqual(normalize_wi_grade("wi-3"), ("WI3", 3))
        self.assertEqual(normalize_wi_grade(6), ("WI6", 6))
        self.assertEqual(normalize_style_preference("pure"), "PURE_ICE")
        self.assertEqual(normalize_style_preference("混合攀"), "MIXED_ROCK_ICE")
        self.assertEqual(normalize_style_preference("any"), "ALPINE_ANY")

    def test_invalid_wi_grade_and_boolean_rejected(self) -> None:
        with self.assertRaises(AlpinistContextError) as ctx_bool:
            normalize_wi_grade(True)
        self.assertEqual(ctx_bool.exception.code, "INVALID_WI_GRADE")
        with self.assertRaises(AlpinistContextError) as ctx_high:
            normalize_wi_grade("WI8")
        self.assertEqual(ctx_high.exception.code, "INVALID_WI_GRADE")

    def test_invalid_freezing_altitude_rejected(self) -> None:
        for bad_alt in (-50.0, 0.0, 9500.0, float("nan"), float("inf")):
            with self.assertRaises(AlpinistContextError) as exc_ctx:
                self.svc.prepare_context(
                    ClimberContextInput(
                        guide_id="G-ALT",
                        max_wi_grade="WI4",
                        style_preference="PURE_ICE",
                        freezing_level_m=bad_alt,
                        climb_time_utc="2026-01-18T06:00:00Z",
                    )
                )
            self.assertEqual(exc_ctx.exception.code, "INVALID_FREEZING_ALTITUDE")
        self.assertTrue(math.isfinite(3500.0))

    def test_over_grade_and_style_mismatch_screening(self) -> None:
        ctx = self.svc.prepare_context(
            ClimberContextInput(
                guide_id="G-1",
                max_wi_grade="WI4",
                style_preference="PURE_ICE",
                freezing_level_m=3600.0,
                climb_time_utc="2026-01-18T14:00:00+08:00",
                top_k=5,
            )
        )
        p_ok = IcePitchSpec("P1", "WI4", "PURE_ICE", 3550.0)
        p_hard = IcePitchSpec("P2", "WI6", "PURE_ICE", 3550.0)
        p_mixed = IcePitchSpec("P3", "WI3", "MIXED_ROCK_ICE", 3550.0)
        accepted, rejected = self.svc.screen_candidates(ctx, [p_ok, p_hard, p_mixed])
        self.assertEqual([d.pitch_id for d in accepted], ["P1"])
        reasons = {d.pitch_id: d.reason_code for d in rejected}
        self.assertEqual(reasons["P2"], "GRADE_EXCEEDS_CAPABILITY")
        self.assertEqual(reasons["P3"], "STYLE_MISMATCH_PREFERENCE")

    def test_below_freezing_belt_slush_rejection(self) -> None:
        ctx = self.svc.prepare_context(
            ClimberContextInput(
                guide_id="G-SLUSH",
                max_wi_grade="WI5",
                style_preference="ALPINE_ANY",
                freezing_level_m=4100.0,
                climb_time_utc="2026-01-18T05:00:00Z",
            )
        )
        p_low = IcePitchSpec("P-LOW", "WI3", "PURE_ICE", 3300.0)
        decision = self.svc.evaluate_pitch_eligibility(ctx, p_low)
        self.assertFalse(decision.eligible)
        self.assertEqual(decision.reason_code, "BELOW_FREEZING_BELT_SLUSH")

    def test_high_freezing_isotherm_warning_and_utc_normalization(self) -> None:
        ctx = self.svc.prepare_context(
            ClimberContextInput(
                guide_id="G-WARN",
                max_wi_grade="WI5",
                style_preference="ALPINE_ANY",
                freezing_level_m=4450.0,
                climb_time_utc="2026-01-18T14:30:00+08:00",
                allow_over_grade_steps=1,
            )
        )
        self.assertIn("HIGH_FREEZING_ISOTHERM_THAW_RISK", ctx.warnings)
        self.assertEqual(ctx.climb_time_utc.hour, 6)
        self.assertEqual(ctx.climb_time_utc.minute, 30)
        d_over = self.svc.evaluate_pitch_eligibility(
            ctx, IcePitchSpec("P-WI6", "WI6", "PURE_ICE", 4400.0)
        )
        self.assertTrue(d_over.eligible)
        self.assertIn("FOLLOW_OR_TOPROPE_OVERGRADE", d_over.notes)


if __name__ == "__main__":
    unittest.main()
