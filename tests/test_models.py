"""Unit tests for the modeling & analytics layer (stdlib unittest only).

Run from the project root:
    uv run python -m unittest discover -s tests -p 'test_models.py' -v
"""

import math
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ais import metrics as M  # noqa: E402


class TestHaversine(unittest.TestCase):
    def test_same_point_is_zero(self):
        self.assertEqual(float(M.haversine_km(37.0, 23.0, 37.0, 23.0)), 0.0)
        arr = M.haversine_km(np.array([37.0, 38.0]), np.array([23.0, 24.0]),
                             np.array([37.0, 38.0]), np.array([23.0, 24.0]))
        np.testing.assert_allclose(arr, [0.0, 0.0])

    def test_one_degree_latitude_at_equator(self):
        expected = math.pi / 180.0 * M.R_KM  # 111.195 km
        self.assertAlmostEqual(float(M.haversine_km(0.0, 0.0, 1.0, 0.0)),
                               expected, delta=0.01)
        self.assertAlmostEqual(float(M.haversine_km(0.0, 0.0, 0.0, 1.0)),
                               expected, delta=0.01)

    def test_equator_to_pole_quarter_circumference(self):
        expected = 0.5 * math.pi * M.R_KM  # 10007.56 km
        self.assertAlmostEqual(float(M.haversine_km(0.0, 0.0, 90.0, 0.0)),
                               expected, delta=0.05)

    def test_symmetry_and_known_large_distance(self):
        a = float(M.haversine_km(37.5, 23.0, 38.0, 23.75))
        b = float(M.haversine_km(38.0, 23.75, 37.5, 23.0))
        self.assertAlmostEqual(a, b, places=9)
        # ~0.5 deg lat (55.6 km) + 0.75 deg lon at 37.75N (~66.0 km) -> ~86.3 km
        self.assertGreater(a, 80.0)
        self.assertLess(a, 92.0)


class TestErrorTable(unittest.TestCase):
    def _frame(self):
        # pred always at (0, 0); future offset along the equator.
        # Moving rows (indices 0, 3) have the small errors; berthed rows
        # (indices 1, 2: speeds 0.5 and 0.2) have the larger errors.
        fut_lon = np.array([0.01, 0.08, 0.09, 0.02])
        return pd.DataFrame({
            "pred_lat": 0.0,
            "pred_lon": 0.0,
            "fut_lat": 0.0,
            "fut_lon": fut_lon,
            "speed": np.array([10.0, 0.5, 0.2, 5.0]),
        })

    def test_splits_at_moving_threshold(self):
        df = self._frame()
        m = M.error_table(df)
        err = M.haversine_km(0.0, 0.0, 0.0, df["fut_lon"].to_numpy())
        moving = np.array([True, False, False, True])  # speed > 0.5 strictly
        self.assertEqual(m["n"], 4)
        self.assertEqual(m["moving_n"], 2)
        self.assertEqual(m["berthed_n"], 2)
        self.assertAlmostEqual(m["mae"], float(err.mean()), places=9)
        self.assertAlmostEqual(m["rmse"], float(np.sqrt((err ** 2).mean())), places=9)
        self.assertAlmostEqual(m["moving_mae"], float(err[moving].mean()), places=9)
        self.assertAlmostEqual(m["berthed_mae"], float(err[~moving].mean()), places=9)
        # Moving errors are the smaller two offsets, berthed the larger two.
        self.assertLess(m["moving_mae"], m["berthed_mae"])

    def test_boundary_speed_is_berthed(self):
        df = pd.DataFrame({"pred_lat": [0.0], "pred_lon": [0.0],
                           "fut_lat": [0.0], "fut_lon": [0.01], "speed": [0.5]})
        m = M.error_table(df)
        self.assertEqual(m["moving_n"], 0)
        self.assertEqual(m["berthed_n"], 1)
        self.assertEqual(m["moving_mae"], 0.0)
        self.assertAlmostEqual(m["berthed_mae"], M.haversine_km(0, 0, 0, 0.01), places=9)

    def test_all_moving_empty_berthed(self):
        df = pd.DataFrame({"pred_lat": [0.0, 0.0], "pred_lon": [0.0, 0.0],
                           "fut_lat": [0.0, 0.0], "fut_lon": [0.0, 0.01],
                           "speed": [5.0, 10.0]})
        m = M.error_table(df)
        self.assertEqual(m["berthed_n"], 0)
        self.assertEqual(m["berthed_mae"], 0.0)
        self.assertEqual(m["moving_n"], 2)


class TestBootstrap(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(7)
        self.vessels = np.repeat(np.array([f"v{i:03d}" for i in range(40)]), 25)
        self.err_a = rng.gamma(2.0, 1.0, size=len(self.vessels))
        self.err_e = self.err_a - rng.normal(0.1, 0.3, size=len(self.vessels))

    def test_determinism_and_ci_ordering(self):
        r1 = M.vessel_bootstrap(self.err_a, self.err_e, self.vessels, reps=500, seed=42)
        r2 = M.vessel_bootstrap(self.err_a, self.err_e, self.vessels, reps=500, seed=42)
        self.assertEqual(r1, r2)
        self.assertLessEqual(r1["ci_low"], r1["ci_high"])
        self.assertAlmostEqual(r1["delta_km"], float((self.err_a - self.err_e).mean()),
                               places=12)
        self.assertEqual(r1["n_rows"], len(self.vessels))
        self.assertEqual(r1["n_vessels"], 40)
        # Different seed changes the Monte Carlo interval (same point estimate).
        r3 = M.vessel_bootstrap(self.err_a, self.err_e, self.vessels, reps=500, seed=43)
        self.assertAlmostEqual(r3["delta_km"], r1["delta_km"], places=12)
        self.assertNotEqual((r3["ci_low"], r3["ci_high"]),
                            (r1["ci_low"], r1["ci_high"]))

    def test_vessel_level_is_order_invariant(self):
        perm = np.random.default_rng(1).permutation(len(self.vessels))
        r1 = M.vessel_bootstrap(self.err_a, self.err_e, self.vessels, reps=300, seed=42)
        r2 = M.vessel_bootstrap(self.err_a[perm], self.err_e[perm],
                                self.vessels[perm], reps=300, seed=42)
        self.assertEqual(r1, r2)

    def test_verdicts(self):
        v = np.repeat(np.array(["a", "b", "c", "d"]), 5)
        ea = np.full(20, 2.0)
        ee = np.zeros(20)
        r = M.vessel_bootstrap(ea, ee, v, reps=200, seed=42)
        self.assertEqual(r["verdict"], "E better")
        self.assertGreater(r["ci_low"], 0.0)
        r_rev = M.vessel_bootstrap(ee, ea, v, reps=200, seed=42)
        self.assertEqual(r_rev["verdict"], "A better")
        self.assertLess(r_rev["ci_high"], 0.0)
        r_tie = M.vessel_bootstrap(ea, ea.copy(), v, reps=200, seed=42)
        self.assertEqual(r_tie["delta_km"], 0.0)
        self.assertEqual(r_tie["verdict"], "no clear gain")

    def test_shape_mismatch_raises(self):
        with self.assertRaises(ValueError):
            M.vessel_bootstrap([1.0, 2.0], [1.0], ["a", "b"])


class TestDeadReckoning(unittest.TestCase):
    def test_due_east_heading(self):
        lat = np.array([37.0])
        lon = np.array([23.0])
        lat_dr, lon_dr = M.dead_reckoning(lat, lon, [10.0], [90.0], 3600.0)
        self.assertAlmostEqual(float(lat_dr[0]), 37.0, places=12)
        dist_m = 10.0 * 1852.0  # 10 kn for one hour
        expected_lon = 23.0 + dist_m / (111_320.0 * math.cos(math.radians(37.0)))
        self.assertAlmostEqual(float(lon_dr[0]), expected_lon, places=10)

    def test_due_north_heading(self):
        lat_dr, lon_dr = M.dead_reckoning([37.0], [23.0], [10.0], [0.0], 3600.0)
        self.assertAlmostEqual(float(lat_dr[0]), 37.0 + 18520.0 / 111_320.0, places=10)
        self.assertAlmostEqual(float(lon_dr[0]), 23.0, places=12)

    def test_zero_speed_no_drift_and_time_scaling(self):
        lat_dr, lon_dr = M.dead_reckoning([37.0], [23.0], [0.0], [45.0], 900.0)
        self.assertAlmostEqual(float(lat_dr[0]), 37.0, places=12)
        self.assertAlmostEqual(float(lon_dr[0]), 23.0, places=12)
        l1, o1 = M.dead_reckoning([37.0], [23.0], [10.0], [90.0], 900.0)
        l4, o4 = M.dead_reckoning([37.0], [23.0], [10.0], [90.0], 3600.0)
        self.assertAlmostEqual((float(o4[0]) - 23.0) / 4.0, float(o1[0]) - 23.0,
                               places=10)

    def test_reconstruct_position_inverse(self):
        pred_lat, pred_lon = M.reconstruct_position(
            37.0, 23.0, 111.32, 111.32 * math.cos(math.radians(37.0)), 37.0)
        self.assertAlmostEqual(float(pred_lat), 38.0, places=10)
        self.assertAlmostEqual(float(pred_lon), 24.0, places=10)
        # Zero correction reproduces the DR position exactly.
        pl, po = M.reconstruct_position(37.2, 23.4, 0.0, 0.0, 37.0)
        self.assertAlmostEqual(float(pl), 37.2, places=12)
        self.assertAlmostEqual(float(po), 23.4, places=12)

    def test_direct_displacement_roundtrip(self):
        lat = np.array([37.0, 37.5])
        lon = np.array([23.0, 23.25])
        fut_lat = np.array([37.1, 37.4])
        fut_lon = np.array([23.2, 23.1])
        dy, dx = M.displacement_target(lat, lon, fut_lat, fut_lon)
        pl, po = M.reconstruct_position_from_displacement(lat, lon, dy, dx)
        np.testing.assert_allclose(pl, fut_lat, atol=1e-12)
        np.testing.assert_allclose(po, fut_lon, atol=1e-12)
        # A 1-degree north displacement is 111.32 km and back.
        pl2, po2 = M.reconstruct_position_from_displacement(
            [37.0], [23.0], [111.32], [0.0])
        self.assertAlmostEqual(float(pl2[0]), 38.0, places=10)
        self.assertAlmostEqual(float(po2[0]), 23.0, places=12)


class TestFeatureSets(unittest.TestCase):
    def test_additive_semantics_and_counts(self):
        sets = M.get_feature_sets()
        self.assertEqual(set(sets), {"A", "B", "C", "D", "E"})
        names = ["A", "B", "C", "D", "E"]
        cols = {n: set(sets[n]) for n in names}
        a = cols["A"]
        ship = {"shiptype"}
        geo = {"dist_nearest_harbour_km", "in_territorial_waters"}
        weather = {"tmp_c", "wspd", "ugrd", "vgrd", "rh", "prmsl", "apcp"}
        # Every set contains the kinematics base; B/C/D add one group each.
        for n in names:
            self.assertTrue(a.issubset(cols[n]), f"A not subset of {n}")
        self.assertEqual(cols["B"], a | ship)
        self.assertEqual(cols["C"], a | geo)
        self.assertEqual(cols["D"], a | weather)
        self.assertEqual(cols["E"], a | ship | geo | weather)
        self.assertEqual(cols["E"], set().union(*cols.values()))
        # D and E must differ (weather-only vs all context).
        self.assertNotEqual(cols["D"], cols["E"])
        self.assertEqual({n: len(cols[n]) for n in names},
                         {"A": 13, "B": 14, "C": 15, "D": 20, "E": 23})
        for n in names:
            self.assertEqual(len(sets[n]), len(set(sets[n])),
                             f"duplicate feature in set {n}")

    def test_group_composition(self):
        sets = M.get_feature_sets()
        self.assertEqual(set(sets["B"]) - set(sets["A"]), {"shiptype"})
        self.assertEqual(set(sets["C"]) - set(sets["A"]),
                         {"dist_nearest_harbour_km", "in_territorial_waters"})
        self.assertEqual(
            set(sets["D"]) - set(sets["A"]),
            {"tmp_c", "wspd", "ugrd", "vgrd", "rh", "prmsl", "apcp"})
        self.assertEqual(
            set(sets["E"]) - set(sets["A"]),
            {"shiptype", "dist_nearest_harbour_km", "in_territorial_waters",
             "tmp_c", "wspd", "ugrd", "vgrd", "rh", "prmsl", "apcp"})


class TestNoLeakageAndFill(unittest.TestCase):
    def test_features_contain_no_target_or_future_columns(self):
        forbidden_prefixes = ("p900_", "p1800_", "p3600_", "dr_", "res_",
                              "pred_", "fut_")
        forbidden_exact = {"err_km", "shiptype_code"}
        for name, feats in M.get_feature_sets().items():
            for f in feats:
                self.assertFalse(f.startswith(forbidden_prefixes),
                                 f"leaky feature {f} in set {name}")
                self.assertNotIn(f, forbidden_exact,
                                 f"leaky feature {f} in set {name}")
        # Current position is allowed; future horizon positions are not.
        self.assertIn("lat", M.get_feature_sets()["A"])
        self.assertNotIn("p900_lat", M.get_feature_sets()["E"])

    def test_fill_medians_fitted_on_may_only(self):
        df = pd.DataFrame({
            "month": [5, 5, 5, 6, 6],
            "speed": [1.0, 3.0, np.nan, 100.0, np.nan],
            "shiptype": [70.0, np.nan, 80.0, np.nan, 70.0],
            "in_territorial_waters": [True, False, None, True, None],
        })
        out, stats = M.apply_fill_rules(
            df, feature_cols=["speed", "shiptype", "in_territorial_waters"])
        # May median of speed is 2.0 (not June's 100.0).
        self.assertEqual(stats["fit_month"], 5)
        self.assertEqual(stats["fit_rows"], 3)
        self.assertAlmostEqual(stats["medians"]["speed"], 2.0)
        # Applied to the missing May row AND the missing June row.
        self.assertAlmostEqual(float(out.loc[2, "speed"]), 2.0)
        self.assertAlmostEqual(float(out.loc[4, "speed"]), 2.0)
        # Observed June values are untouched.
        self.assertAlmostEqual(float(out.loc[3, "speed"]), 100.0)
        # shiptype missing -> -1; territorial waters -> int8.
        self.assertEqual(float(out.loc[1, "shiptype"]), -1.0)
        self.assertEqual(float(out.loc[3, "shiptype"]), -1.0)
        self.assertEqual(out["in_territorial_waters"].dtype, np.int8)
        self.assertEqual(int(out.loc[4, "in_territorial_waters"]), 0)
        self.assertFalse(out["speed"].isna().any())
        self.assertFalse(out["shiptype"].isna().any())

    def test_cap_rows_deterministic_identical_across_feature_sets(self):
        df = pd.DataFrame({"x": np.arange(1000)})
        a = M.cap_rows(df, 100, seed=42)
        b = M.cap_rows(df.copy(), 100, seed=42)
        self.assertEqual(len(a), 100)
        self.assertTrue((a["x"].to_numpy() == b["x"].to_numpy()).all())
        self.assertEqual(list(a.index), list(range(100)))
        c = M.cap_rows(df, 100, seed=43)
        self.assertFalse((a["x"].to_numpy() == c["x"].to_numpy()).all())
        # Cap larger than frame returns all rows unchanged in order.
        small = df.iloc[:10]
        self.assertEqual(list(M.cap_rows(small, 100, seed=42)["x"]),
                         list(range(10)))


class TestDLSpecs(unittest.TestCase):
    def test_matched_target_mode_controls_and_seeds(self):
        from ais import models_sequence as MS
        specs = {(s["model"], s["variant"]): s for s in MS.DL_SPECS}
        # Every model has matched residual and direct controls for both
        # ais_only and context feature sides.
        pairs = [
            ("gru", "ais_only", "residual", "seq", False),
            ("gru", "ais_only_direct", "direct", "seq", False),
            ("gru", "context", "residual", "seq", True),
            ("gru", "context_direct", "direct", "seq", True),
            ("mlp", "ais_only", "residual", "A", None),
            ("mlp", "ais_only_direct", "direct", "A", None),
            ("mlp", "context", "residual", "E", None),
            ("mlp", "context_direct", "direct", "E", None),
        ]
        for model, variant, mode, feat, use_ctx in pairs:
            spec = specs[(model, variant)]
            self.assertEqual(spec["target_mode"], mode, (model, variant))
            self.assertEqual(spec["feature_set"], feat, (model, variant))
            self.assertIn(42, spec["seeds"], (model, variant))
            if mode == "direct":
                self.assertEqual(tuple(spec["seeds"]), (42, 43, 44),
                                 f"direct control {model}/{variant} must be multi-seed")
            if use_ctx is not None:
                self.assertEqual(bool(spec.get("use_context", False)), use_ctx,
                                 (model, variant))
        # At least one alternative sequence architecture must be present.
        self.assertIn(("lstm", "context"), specs)
        self.assertIn(("tcn", "context"), specs)


class TestEventThreshold(unittest.TestCase):
    def test_best_f1_threshold_perfect_separation(self):
        from ais.events import best_f1_threshold
        y = np.array([0, 0, 0, 1, 1])
        prob = np.array([0.05, 0.1, 0.2, 0.8, 0.9])
        thr, f1 = best_f1_threshold(y, prob)
        self.assertAlmostEqual(f1, 1.0, places=9)
        yhat = (prob >= thr).astype(int)
        self.assertEqual(int((yhat == y).sum()), len(y))

    def test_best_f1_threshold_handles_ties(self):
        from ais.events import best_f1_threshold
        y = np.array([0, 1, 1, 0, 0])
        prob = np.array([0.5, 0.5, 0.9, 0.1, 0.2])
        thr, f1 = best_f1_threshold(y, prob)
        # At threshold 0.9: precision 1, recall 0.5, F1 2/3.
        # At threshold 0.5 both tied 0.5 rows are included with the 0.9 row:
        # precision 2/3, recall 1.0, F1 0.8 -> unique best cut-off.
        self.assertAlmostEqual(f1, 0.8, places=9)
        self.assertAlmostEqual(thr, 0.5, places=12)
        # No positives -> safe default.
        thr0, f10 = best_f1_threshold([0, 0, 0], [0.1, 0.5, 0.9])
        self.assertEqual(thr0, 0.5)
        self.assertEqual(f10, 0.0)


if __name__ == "__main__":
    unittest.main()
