import tempfile
import unittest
from pathlib import Path

from ice_climb_rank.alpinist_ctx_prep import AlpinistCtxPrepService, ClimberContextInput, PitchEligibilityDecision
from ice_climb_rank.crag_policy_vault import CragPolicyVaultService, StalePolicyVersionError
from ice_climb_rank.crag_policy_vault.contracts import CragPolicyError
from ice_climb_rank.crag_wal_store import CragWalStore
from ice_climb_rank.icefall_rank_log import IcefallRankLogService
from ice_climb_rank.icethick_welford_norm import NormalizedIceFeatures
from ice_climb_rank.melt_age_rerank import MeltAgeRerankService
from ice_climb_rank.pitch_safety_ranker import PitchSafetyInput, PitchSafetyRankerService


def _sample_safety_input(pitch_id: str) -> PitchSafetyInput:
    norm = NormalizedIceFeatures(
        pitch_id=pitch_id,
        z_values={
            "ice_thickness_cm": 0.6,
            "ice_surface_temp_c": -0.4,
            "slope_angle_deg": 0.1,
            "elevation_m": 0.0,
            "candlestick_ratio": 0.0,
            "delamination_risk": 0.0,
        },
    )
    elig = PitchEligibilityDecision(
        pitch_id=pitch_id,
        eligible=True,
        reason_code="OK_ELIGIBLE",
        wi_level=4,
        grade_margin=1,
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
        candlestick_ratio=0.05,
        delamination_risk=0.05,
        solar_melt_windows=(),
        normalized_features=norm,
        eligibility=elig,
        valid=True,
    )


class TestCragPolicyVault(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp.name) / "vault.sqlite"
        self.store = CragWalStore(self.db_path)
        self.ranker = PitchSafetyRankerService()
        self.melt = MeltAgeRerankService()
        self.log = IcefallRankLogService(store=self.store)
        self.vault = CragPolicyVaultService(
            store=self.store,
            safety_ranker=self.ranker,
            melt_reranker=self.melt,
            rank_logger=self.log,
        )

    def tearDown(self) -> None:
        self.store.close()
        self.tmp.cleanup()

    def test_bootstrap_creates_version_1_wal_mode(self) -> None:
        active = self.vault.get_active_policy()
        self.assertEqual(active.version, 1)
        self.assertFalse(active.degraded)
        self.assertEqual(self.store.status.journal_mode, "wal")
        self.assertEqual(self.ranker.config_hash, active.config_hash)
        self.assertEqual(self.melt.config_hash, active.config_hash)
        self.assertEqual(self.log.config_hash, active.config_hash)

    def test_stale_expected_version_rejected(self) -> None:
        v1 = self.vault.get_active_policy()
        new_doc = v1.policy.to_canonical_dict()
        new_doc["top_k"] = 5
        receipt = self.vault.publish_policy(new_doc, expected_version=1, published_by="lead")
        self.assertEqual(receipt.version, 2)

        with self.assertRaises(StalePolicyVersionError) as ctx:
            new_doc["top_k"] = 3
            self.vault.publish_policy(new_doc, expected_version=1, published_by="stale-client")
        self.assertEqual(ctx.exception.code, "STALE_VERSION_CONFLICT")
        self.assertEqual(ctx.exception.actual_version, 2)
        self.assertEqual(self.vault.get_active_policy().policy.top_k, 5)

    def test_publish_and_rollback_invalidate_downstream_caches(self) -> None:
        ctx = AlpinistCtxPrepService().prepare_context(
            ClimberContextInput("G-1", "WI5", "PURE_ICE", 3800.0, "2026-01-18T04:00:00Z")
        )
        s_in = [_sample_safety_input("P1"), _sample_safety_input("P2")]
        r1 = self.ranker.rank_queue(ctx, s_in)
        self.melt.rerank(r1.ranked_items, "2026-01-18T04:00:00Z")
        self.log.list_entries()
        self.assertEqual(self.ranker.cache_stats()["entries"], 1)
        self.assertEqual(self.melt.cache_stats()["entries"], 1)
        self.assertEqual(self.log.cache_stats()["entries"], 1)

        doc = self.vault.get_active_policy().policy.to_canonical_dict()
        doc["freshness_half_life_hours"] = 18.0
        doc["temperature"] = 0.75
        pub = self.vault.publish_policy(doc, expected_version=1)
        self.assertEqual(pub.invalidated_targets["pitch_safety_ranker"], 1)
        self.assertEqual(pub.invalidated_targets["melt_age_rerank"], 1)
        self.assertEqual(pub.invalidated_targets["icefall_rank_log"], 1)
        self.assertEqual(self.ranker.cache_stats()["entries"], 0)
        self.assertEqual(self.melt.cache_stats()["entries"], 0)
        self.assertEqual(self.log.cache_stats()["entries"], 0)
        self.assertEqual(self.ranker.config_hash, pub.config_hash)
        self.assertEqual(self.melt.config_hash, pub.config_hash)
        self.assertEqual(self.log.config_hash, pub.config_hash)

        # Warm caches again, then rollback to v1
        r2 = self.ranker.rank_queue(ctx, s_in)
        self.melt.rerank(r2.ranked_items, "2026-01-18T04:00:00Z")
        self.log.list_entries()
        rb = self.vault.rollback_to_version(target_version=1, expected_version=2)
        self.assertEqual(rb.version, 3)
        self.assertEqual(rb.action, "ROLLBACK")
        self.assertEqual(self.ranker.cache_stats()["entries"], 0)
        self.assertEqual(self.melt.policy.freshness_half_life_hours, 36.0)

    def test_rollback_missing_target_or_stale_expected_version_fails(self) -> None:
        with self.assertRaises(CragPolicyError) as ctx_miss:
            self.vault.rollback_to_version(target_version=99, expected_version=1)
        self.assertEqual(ctx_miss.exception.code, "TARGET_VERSION_NOT_FOUND")
        with self.assertRaises(StalePolicyVersionError):
            self.vault.rollback_to_version(target_version=1, expected_version=0)

    def test_unwritable_blocker_file_triggers_degraded_fallback(self) -> None:
        blocker = Path(self.tmp.name) / "blocker_regular_file"
        blocker.write_text("blocks nested directory creation", encoding="utf-8")
        blocked_db = blocker / "nested.sqlite"
        blocked_store = CragWalStore(blocked_db)
        try:
            vault = CragPolicyVaultService(store=blocked_store)
            active = vault.get_active_policy()
            self.assertTrue(active.degraded)
            self.assertIsNotNone(active.fallback_reason)
            self.assertIn("DB_PATH_UNWRITABLE", active.fallback_reason or "")
            doc = active.policy.to_canonical_dict()
            doc["top_k"] = 4
            rec = vault.publish_policy(doc, expected_version=1)
            self.assertTrue(rec.degraded)
            self.assertEqual(rec.version, 2)
        finally:
            blocked_store.close()

    def test_invalid_policy_parameters_rejected(self) -> None:
        doc = self.vault.get_active_policy().policy.to_canonical_dict()
        doc["freshness_half_life_hours"] = -5.0
        with self.assertRaises(CragPolicyError) as ctx:
            self.vault.publish_policy(doc, expected_version=1)
        self.assertEqual(ctx.exception.code, "INVALID_POLICY")


if __name__ == "__main__":
    unittest.main()
