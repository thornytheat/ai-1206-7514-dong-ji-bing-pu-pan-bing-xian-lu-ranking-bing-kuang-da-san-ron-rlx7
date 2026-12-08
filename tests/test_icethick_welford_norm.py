import math
import unittest
from decimal import Decimal, localcontext

from ice_climb_rank.icethick_welford_norm import (
    IceFeatureRecord,
    IceThickWelfordNormService,
)
from ice_climb_rank.icethick_welford_norm.contracts import WelfordNormalizationError


class TestIceThickWelfordNorm(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = IceThickWelfordNormService(
            feature_names=("ice_thickness_cm", "ice_surface_temp_c", "slope_angle_deg")
        )

    def test_welford_stable_under_1e5_offset_and_zero_variance(self) -> None:
        deltas = [0.12, 0.18, 0.25, 0.31, 0.44]
        offset_vals = [1e5 + d for d in deltas]
        records = [
            IceFeatureRecord(
                pitch_id=f"P-{idx}",
                values={
                    "ice_thickness_cm": val,
                    "ice_surface_temp_c": -10.0,
                    "slope_angle_deg": 65.0 + idx * 3.0,
                },
            )
            for idx, val in enumerate(offset_vals)
        ]
        snap, normed = self.svc.fit_transform(records)
        with localcontext() as dec_ctx:
            dec_ctx.prec = 50
            dec_vals = [Decimal("100000") + Decimal(str(d)) for d in deltas]
            dec_mean = sum(dec_vals) / Decimal(len(dec_vals))
            dec_var = sum((x - dec_mean) ** 2 for x in dec_vals) / Decimal(len(dec_vals))

        thick_col = snap.columns["ice_thickness_cm"]
        self.assertFalse(thick_col.is_zero_variance)
        self.assertAlmostEqual(thick_col.variance, float(dec_var), places=8)
        self.assertTrue(all(math.isfinite(item.z_values["ice_thickness_cm"]) for item in normed))

        temp_col = snap.columns["ice_surface_temp_c"]
        self.assertTrue(temp_col.is_zero_variance)
        self.assertEqual(temp_col.status_code, "ZERO_VARIANCE_CONSTANT")
        self.assertIn("ice_surface_temp_c", snap.zero_variance_features)
        for item in normed:
            self.assertEqual(item.z_values["ice_surface_temp_c"], 0.0)
            self.assertIn("ice_surface_temp_c", item.zero_variance_features)

    def test_offset_probe_reports_mean_and_non_negative_variance(self) -> None:
        vals = [1e8 + 1.0, 1e8 + 2.0, 1e8 + 3.0]
        diag = self.svc.check_offset_stability(vals)
        self.assertGreater(diag["welford_variance"], 0.0)
        self.assertAlmostEqual(diag["welford_variance"], 2.0 / 3.0, places=9)
        self.assertAlmostEqual(diag["welford_mean"], 1e8 + 2.0, places=6)

    def test_missing_or_non_finite_values_imputed_with_frozen_mean(self) -> None:
        train = [
            IceFeatureRecord("T1", {"ice_thickness_cm": 40.0, "ice_surface_temp_c": -8.0, "slope_angle_deg": 60.0}),
            IceFeatureRecord("T2", {"ice_thickness_cm": 60.0, "ice_surface_temp_c": -12.0, "slope_angle_deg": 80.0}),
        ]
        snap = self.svc.fit(train)
        dirty = IceFeatureRecord(
            "DIRTY",
            {"ice_thickness_cm": float("nan"), "ice_surface_temp_c": -10.0, "slope_angle_deg": 70.0},
        )
        res = self.svc.transform_one(dirty, frozen=snap)
        self.assertIn("ice_thickness_cm", res.imputed_features)
        self.assertAlmostEqual(res.z_values["ice_thickness_cm"], 0.0, places=9)

    def test_frozen_snapshot_prevents_test_data_leakage(self) -> None:
        train = [
            IceFeatureRecord("A", {"ice_thickness_cm": 50.0, "ice_surface_temp_c": -10.0, "slope_angle_deg": 70.0}),
            IceFeatureRecord("B", {"ice_thickness_cm": 70.0, "ice_surface_temp_c": -14.0, "slope_angle_deg": 80.0}),
        ]
        frozen = self.svc.fit(train)
        probe = IceFeatureRecord("PROBE", {"ice_thickness_cm": 60.0, "ice_surface_temp_c": -12.0, "slope_angle_deg": 75.0})
        before = self.svc.transform_one(probe, frozen=frozen)
        # Fit a separate outlier batch without updating frozen snapshot
        other_svc = IceThickWelfordNormService(self.svc.feature_names)
        other_svc.fit([
            IceFeatureRecord("OUT", {"ice_thickness_cm": 500.0, "ice_surface_temp_c": -30.0, "slope_angle_deg": 90.0}),
        ])
        after = self.svc.transform_one(probe, frozen=frozen)
        self.assertEqual(before.z_values, after.z_values)

    def test_empty_batch_and_invalid_eps_raise(self) -> None:
        with self.assertRaises(WelfordNormalizationError) as ctx_empty:
            self.svc.fit([])
        self.assertEqual(ctx_empty.exception.code, "EMPTY_FIT_BATCH")
        with self.assertRaises(WelfordNormalizationError) as ctx_eps:
            IceThickWelfordNormService(eps=0.0)
        self.assertEqual(ctx_eps.exception.code, "INVALID_EPS")

    def test_single_sample_yields_zero_variance_without_division_error(self) -> None:
        snap, normed = self.svc.fit_transform(
            [IceFeatureRecord("ONLY", {"ice_thickness_cm": 55.0, "ice_surface_temp_c": -9.0, "slope_angle_deg": 75.0})]
        )
        self.assertEqual(len(snap.zero_variance_features), 3)
        self.assertEqual(normed[0].z_values["ice_thickness_cm"], 0.0)


if __name__ == "__main__":
    unittest.main()
