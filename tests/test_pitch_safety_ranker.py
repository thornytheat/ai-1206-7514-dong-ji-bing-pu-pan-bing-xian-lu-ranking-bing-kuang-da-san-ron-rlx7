import math
import unittest

from ice_climb_rank.alpinist_ctx_prep import (
    AlpinistCtxPrepService,
    ClimberContextInput,
    PitchEligibilityDecision,
)
from ice_climb_rank.icethick_welford_norm import NormalizedIceFeatures
from ice_climb_rank.pitch_safety_ranker import (
    PitchSafetyInput,
    PitchSafetyRankerService,
    decimal_logsumexp_softmax,
    stable_logsumexp,
    stable_softmax,
)
from ice_climb_rank.pitch_safety_ranker.contracts import make_dummy_pad_input


def _make_candidate(
    pitch_id: str,
    thickness_z: float,
    temp_z: float,
    slope_z: float,
    candle: float = 0.08,
    delam: float = 0.05,
    grade_margin: int = 1,
    eligible: bool = True,
) -> PitchSafetyInput:
    norm = NormalizedIceFeatures(
        pitch_id=pitch_id,
        z_values={
            "ice_thickness_cm": thickness_z,
            "ice_surface_temp_c": temp_z,
            "slope_angle_deg": slope_z,
            "elevation_m": 0.0,
            "candlestick_ratio": 0.0,
            "delamination_risk": 0.0,
        },
    )
    elig = PitchEligibilityDecision(
        pitch_id=pitch_id,
        eligible=eligible,
        reason_code="OK_ELIGIBLE" if eligible else "GRADE_EXCEEDS_CAPABILITY",
        wi_level=4,
        grade_margin=grade_margin,
        altitude_margin_m=200.0,
    )
    return PitchSafetyInput(
        pitch_id=pitch_id,
        wi_grade="WI4",
        ice_style="PURE_ICE",
        slope_bucket="STEEP_60_75",
        ice_condition="SOLID_BLUE",
        aspect="N",
        ice_age_hours=12.0,
        candlestick_ratio=candle,
        delamination_risk=delam,
        solar_melt_windows=(),
        normalized_features=norm,
        eligibility=elig,
        valid=eligible,
    )


class TestPitchSafetyRanker(unittest.TestCase):
    def setUp(self) -> None:
        self.ctx_svc = AlpinistCtxPrepService()
        self.ctx = self.ctx_svc.prepare_context(
            ClimberContextInput(
                guide_id="GUIDE-RANK",
                max_wi_grade="WI5",
                style_preference="PURE_ICE",
                freezing_level_m=3800.0,
                climb_time_utc="2026-01-18T06:00:00Z",
            )
        )
        self.ranker = PitchSafetyRankerService(config_hash="hash-v1")

    def test_shifted_logsumexp_softmax_extreme_500_matches_decimal(self) -> None:
        logits = [500.0, 499.2, -500.0, 495.5]
        mask = [True, True, True, False]
        probs, lse, all_masked = stable_softmax(logits, valid_mask=mask, temperature=1.0)
        dec_probs, dec_lse, dec_masked = decimal_logsumexp_softmax(logits, valid_mask=mask, temperature=1.0)
        self.assertFalse(all_masked)
        self.assertFalse(dec_masked)
        self.assertTrue(math.isfinite(lse))
        self.assertLess(abs(lse - dec_lse), 1e-6)
        self.assertEqual(probs[3], 0.0)
        for p, dp in zip(probs, dec_probs):
            self.assertTrue(math.isfinite(p))
            self.assertLess(abs(p - dp), 1e-6)
        self.assertAlmostEqual(sum(probs), 1.0, places=9)

    def test_all_negative_extreme_logits_no_underflow_nan(self) -> None:
        logits = [-500.0, -502.0, -499.0]
        probs, lse, all_masked = stable_softmax(logits)
        dec_probs, dec_lse, _ = decimal_logsumexp_softmax(logits)
        self.assertFalse(all_masked)
        self.assertLess(abs(lse - dec_lse), 1e-6)
        for p, dp in zip(probs, dec_probs):
            self.assertLess(abs(p - dp), 1e-6)

    def test_all_masked_row_returns_zero_probs_without_nan(self) -> None:
        probs, lse, all_masked = stable_softmax([10.0, 20.0, 30.0], valid_mask=[False, False, False])
        self.assertTrue(all_masked)
        self.assertEqual(lse, float("-inf"))
        self.assertEqual(probs, [0.0, 0.0, 0.0])

        c1 = _make_candidate("P-BAD", 0.5, -0.5, 0.1, eligible=False)
        res = self.ranker.rank_queue(self.ctx, [c1])
        self.assertTrue(res.all_masked)
        self.assertEqual(res.status_code, "ALL_MASKED_QUEUE")
        self.assertEqual(len(res.ranked_items), 0)

    def test_batch_invariance_single_vs_padded_batch8(self) -> None:
        target_queue = [
            _make_candidate("P-A", 1.2, -0.8, 0.2, candle=0.05, delam=0.04),
            _make_candidate("P-B", 0.4, -0.3, 0.5, candle=0.18, delam=0.12),
            _make_candidate("P-C", -0.2, 0.4, 0.9, candle=0.32, delam=0.28),
        ]
        single_res = self.ranker.rank_queue(self.ctx, target_queue, use_cache=False)

        padded_target = list(target_queue) + [make_dummy_pad_input(i) for i in range(5)]
        other_queues = [
            [_make_candidate(f"OTHER-{r}-0", 0.1 * r, -0.5, 0.0)] + [make_dummy_pad_input(j) for j in range(7)]
            for r in range(7)
        ]
        contexts = [self.ctx] + [
            self.ctx_svc.prepare_context(
                ClimberContextInput(
                    guide_id=f"G-BATCH-{r}",
                    max_wi_grade="WI4",
                    style_preference="ALPINE_ANY",
                    freezing_level_m=3500.0 + r * 50.0,
                    climb_time_utc="2026-01-18T06:00:00Z",
                )
            )
            for r in range(7)
        ]
        batch_res = self.ranker.rank_batch(contexts, [padded_target] + other_queues, use_cache=False)
        first_in_batch = batch_res[0]

        self.assertEqual(
            [x.pitch_id for x in single_res.ranked_items],
            [x.pitch_id for x in first_in_batch.ranked_items],
        )
        for s_item, b_item in zip(single_res.ranked_items, first_in_batch.ranked_items):
            self.assertLess(abs(s_item.raw_logit - b_item.raw_logit), 1e-12)
            self.assertLess(abs(s_item.safety_prob - b_item.safety_prob), 1e-12)

    def test_config_hash_cache_hit_and_invalidation(self) -> None:
        q = [_make_candidate("P-1", 1.0, -0.5, 0.0), _make_candidate("P-2", 0.2, 0.1, 0.3)]
        first = self.ranker.rank_queue(self.ctx, q)
        second = self.ranker.rank_queue(self.ctx, q)
        self.assertFalse(first.cache_hit)
        self.assertTrue(second.cache_hit)

        cleared = self.ranker.invalidate_cache("hash-v2", new_temperature=0.5)
        self.assertEqual(cleared, 1)
        third = self.ranker.rank_queue(self.ctx, q)
        self.assertFalse(third.cache_hit)
        self.assertEqual(third.config_hash, "hash-v2")
        self.assertGreater(third.ranked_items[0].safety_prob, first.ranked_items[0].safety_prob)

    def test_logsumexp_invalid_temperature_raises(self) -> None:
        with self.assertRaises(ValueError):
            stable_logsumexp([1.0, 2.0], temperature=0.0)


if __name__ == "__main__":
    unittest.main()
