import unittest

from ice_climb_rank.icegrade_div_mix import (
    DiversityPolicySpec,
    IceGradeDivMixService,
    allocate_hamilton_quotas,
)
from ice_climb_rank.pitch_safety_ranker.contracts import PitchRankItem


def _rank_item(
    pitch_id: str,
    prob: float,
    slope_bucket: str,
    ice_condition: str,
    wi_grade: str = "WI4",
) -> PitchRankItem:
    return PitchRankItem(
        pitch_id=pitch_id,
        wi_grade=wi_grade,
        ice_style="PURE_ICE",
        slope_bucket=slope_bucket,
        ice_condition=ice_condition,
        aspect="N",
        ice_age_hours=10.0,
        delamination_risk=0.05,
        solar_melt_windows=(),
        raw_logit=prob * 5.0,
        safety_prob=prob,
        rank_index=1,
        valid=True,
    )


class TestIceGradeDivMix(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = IceGradeDivMixService()

    def test_hamilton_largest_remainder_exact_count_conservation(self) -> None:
        weights = {
            "GENTLE_45_60": 0.21,
            "STEEP_60_75": 0.33,
            "VERTICAL_75_85": 0.29,
            "OVERHANG_MIXED_85P": 0.17,
        }
        avail = {
            "GENTLE_45_60": 3,
            "STEEP_60_75": 4,
            "VERTICAL_75_85": 4,
            "OVERHANG_MIXED_85P": 3,
        }
        for top_k in (1, 3, 5, 6, 7, 10, 14):
            rows = allocate_hamilton_quotas(top_k, weights, avail)
            self.assertEqual(sum(r.allocated_slots for r in rows), min(top_k, sum(avail.values())))
            for r in rows:
                self.assertLessEqual(r.allocated_slots, r.available_count)

    def test_hamilton_deficit_redistribution_when_bucket_under_supplied(self) -> None:
        weights = {"A": 0.70, "B": 0.20, "C": 0.10}
        avail = {"A": 1, "B": 5, "C": 5}
        rows = allocate_hamilton_quotas(6, weights, avail)
        by_b = {r.bucket: r.allocated_slots for r in rows}
        self.assertEqual(sum(by_b.values()), 6)
        self.assertEqual(by_b["A"], 1)
        self.assertEqual(by_b["B"] + by_b["C"], 5)

    def test_sliding_window_breaks_consecutive_slope_and_condition_clusters(self) -> None:
        items = [
            _rank_item("S1", 0.30, "STEEP_60_75", "SOLID_BLUE", "WI4"),
            _rank_item("S2", 0.28, "STEEP_60_75", "SOLID_BLUE", "WI4"),
            _rank_item("S3", 0.25, "STEEP_60_75", "SOLID_BLUE", "WI4"),
            _rank_item("G1", 0.10, "GENTLE_45_60", "BRITTLE_COLD", "WI3"),
            _rank_item("V1", 0.05, "VERTICAL_75_85", "CANDLE_SHELL", "WI5"),
            _rank_item("M1", 0.02, "OVERHANG_MIXED_85P", "MIXED_DRY", "WI5"),
        ]
        res = self.svc.diversify(
            items,
            DiversityPolicySpec(
                top_k=4,
                window_size=3,
                max_per_bucket_in_window=1,
                slope_bucket_weights={
                    "GENTLE_45_60": 0.25,
                    "STEEP_60_75": 0.25,
                    "VERTICAL_75_85": 0.25,
                    "OVERHANG_MIXED_85P": 0.25,
                },
                condition_bucket_weights={
                    "SOLID_BLUE": 0.25,
                    "BRITTLE_COLD": 0.25,
                    "CANDLE_SHELL": 0.25,
                    "MIXED_DRY": 0.25,
                },
            ),
        )
        self.assertEqual(res.conserved_count, 4)
        self.assertEqual(res.consecutive_slope_repeats, 0)
        self.assertEqual(res.consecutive_condition_repeats, 0)
        slopes = [x.pitch.slope_bucket for x in res.scattered_items]
        self.assertEqual(len(set(slopes)), 4)

    def test_top_k_exceeding_available_conserves_available_count(self) -> None:
        items = [
            _rank_item("P1", 0.6, "GENTLE_45_60", "SOLID_BLUE"),
            _rank_item("P2", 0.4, "VERTICAL_75_85", "BRITTLE_COLD"),
        ]
        res = self.svc.diversify(items, DiversityPolicySpec(top_k=10))
        self.assertEqual(res.target_k, 2)
        self.assertEqual(res.conserved_count, 2)

    def test_empty_input_produces_empty_conservation(self) -> None:
        res = self.svc.diversify([], DiversityPolicySpec(top_k=5))
        self.assertEqual(res.target_k, 0)
        self.assertEqual(res.conserved_count, 0)
        self.assertEqual(len(res.scattered_items), 0)

    def test_deterministic_tie_breaking_on_equal_probabilities(self) -> None:
        items = [
            _rank_item("Z-PITCH", 0.25, "STEEP_60_75", "SOLID_BLUE"),
            _rank_item("A-PITCH", 0.25, "GENTLE_45_60", "BRITTLE_COLD"),
            _rank_item("M-PITCH", 0.25, "VERTICAL_75_85", "CANDLE_SHELL"),
        ]
        r1 = self.svc.diversify(items, DiversityPolicySpec(top_k=3))
        r2 = self.svc.diversify(list(reversed(items)), DiversityPolicySpec(top_k=3))
        self.assertEqual(
            [x.pitch.pitch_id for x in r1.scattered_items],
            [x.pitch.pitch_id for x in r2.scattered_items],
        )


if __name__ == "__main__":
    unittest.main()
