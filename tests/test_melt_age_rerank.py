import unittest

from ice_climb_rank.melt_age_rerank import (
    MeltAgeRerankService,
    MeltRerankPolicy,
    MeltWindowUtc,
    compute_freshness_decay,
    is_in_half_open_window,
)
from ice_climb_rank.melt_age_rerank.service import to_utc_datetime
from ice_climb_rank.pitch_safety_ranker.contracts import PitchRankItem


def _pitch(
    pitch_id: str,
    safety_prob: float,
    ice_age_hours: float,
    aspect: str = "N",
    windows: tuple[dict[str, str], ...] = (),
    delam: float = 0.05,
) -> PitchRankItem:
    return PitchRankItem(
        pitch_id=pitch_id,
        wi_grade="WI4",
        ice_style="PURE_ICE",
        slope_bucket="STEEP_60_75",
        ice_condition="SOLID_BLUE",
        aspect=aspect,
        ice_age_hours=ice_age_hours,
        delamination_risk=delam,
        solar_melt_windows=windows,
        raw_logit=1.0,
        safety_prob=safety_prob,
        rank_index=1,
        valid=True,
    )


class TestMeltAgeRerank(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = MeltAgeRerankService(
            policy=MeltRerankPolicy(freshness_half_life_hours=24.0),
            config_hash="melt-v1",
        )

    def test_half_open_melt_window_boundary_and_tz_normalization(self) -> None:
        # 13:00+08:00 == 05:00Z, 16:00+08:00 == 08:00Z
        p_south = _pitch(
            "SOUTH-FACE",
            safety_prob=0.55,
            ice_age_hours=6.0,
            aspect="S",
            windows=({"start": "2026-01-18T13:00:00+08:00", "end": "2026-01-18T16:00:00+08:00", "severity": "HIGH"},),
        )
        p_north = _pitch("NORTH-FACE", safety_prob=0.45, ice_age_hours=12.0, aspect="N")

        # Exact start_utc (05:00:00Z) MUST be excluded
        at_start = self.svc.rerank([p_south, p_north], "2026-01-18T05:00:00Z", use_cache=False)
        self.assertEqual([x.pitch_id for x in at_start.excluded_pitches], ["SOUTH-FACE"])
        self.assertEqual(at_start.excluded_pitches[0].reason_code, "MELT_HAZARD_WINDOW_EXCLUDED")
        self.assertEqual([x.pitch_id for x in at_start.surviving_pitches], ["NORTH-FACE"])

        # Exact end_utc (08:00:00Z) MUST NOT be excluded under half-open [start, end)
        at_end = self.svc.rerank([p_south, p_north], "2026-01-18T16:00:00+08:00", use_cache=False)
        self.assertEqual(len(at_end.excluded_pitches), 0)
        self.assertEqual({x.pitch_id for x in at_end.surviving_pitches}, {"SOUTH-FACE", "NORTH-FACE"})

    def test_adjacent_windows_never_double_count_boundary(self) -> None:
        w1_s, w1_e = to_utc_datetime("2026-01-18T04:00:00Z"), to_utc_datetime("2026-01-18T06:00:00Z")
        w2_s, w2_e = to_utc_datetime("2026-01-18T06:00:00Z"), to_utc_datetime("2026-01-18T08:00:00Z")
        probe = to_utc_datetime("2026-01-18T06:00:00Z")
        self.assertFalse(is_in_half_open_window(probe, w1_s, w1_e))
        self.assertTrue(is_in_half_open_window(probe, w2_s, w2_e))

    def test_freshness_decay_promotes_newly_formed_ice(self) -> None:
        stale_ice = _pitch("STALE-72H", safety_prob=0.52, ice_age_hours=72.0)
        fresh_ice = _pitch("FRESH-2H", safety_prob=0.50, ice_age_hours=2.0)
        res = self.svc.rerank([stale_ice, fresh_ice], "2026-01-18T02:00:00Z")
        self.assertEqual(res.surviving_pitches[0].pitch_id, "FRESH-2H")
        self.assertAlmostEqual(compute_freshness_decay(24.0, 24.0), 0.5, places=9)
        self.assertAlmostEqual(compute_freshness_decay(0.0, 24.0), 1.0, places=9)

    def test_global_blackout_window_targets_only_sun_exposed_aspects(self) -> None:
        policy = MeltRerankPolicy(
            global_blackout_windows=(
                MeltWindowUtc(
                    window_id="global-south-afternoon",
                    start_utc=to_utc_datetime("2026-01-18T05:00:00Z"),
                    end_utc=to_utc_datetime("2026-01-18T08:30:00Z"),
                    severity="CRITICAL",
                    affected_aspects=("S", "SW"),
                ),
            )
        )
        svc = MeltAgeRerankService(policy=policy, config_hash="global-v1")
        p_sw = _pitch("SW-WALL", 0.5, 5.0, aspect="SW")
        p_n = _pitch("N-WALL", 0.5, 5.0, aspect="N")
        res = svc.rerank([p_sw, p_n], "2026-01-18T06:15:00Z")
        self.assertEqual([e.pitch_id for e in res.excluded_pitches], ["SW-WALL"])
        self.assertEqual([s.pitch_id for s in res.surviving_pitches], ["N-WALL"])

    def test_all_pitches_excluded_returns_explicit_status(self) -> None:
        p1 = _pitch(
            "P-MELT",
            0.9,
            4.0,
            windows=({"start": "2026-01-18T05:00:00Z", "end": "2026-01-18T09:00:00Z"},),
        )
        res = self.svc.rerank([p1], "2026-01-18T06:00:00Z")
        self.assertEqual(res.status_code, "ALL_EXCLUDED_MELT_HAZARD")
        self.assertEqual(len(res.surviving_pitches), 0)

    def test_cache_hit_and_invalidation_updates_half_life(self) -> None:
        items = [_pitch("P1", 0.5, 12.0)]
        r1 = self.svc.rerank(items, "2026-01-18T02:00:00Z")
        r2 = self.svc.rerank(items, "2026-01-18T02:00:00Z")
        self.assertFalse(r1.cache_hit)
        self.assertTrue(r2.cache_hit)

        cleared = self.svc.invalidate_cache("melt-v2", MeltRerankPolicy(freshness_half_life_hours=12.0))
        self.assertEqual(cleared, 1)
        r3 = self.svc.rerank(items, "2026-01-18T02:00:00Z")
        self.assertFalse(r3.cache_hit)
        self.assertAlmostEqual(r3.surviving_pitches[0].freshness_decay, 0.5, places=9)


if __name__ == "__main__":
    unittest.main()
