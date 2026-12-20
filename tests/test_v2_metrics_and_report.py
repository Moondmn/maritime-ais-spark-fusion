"""v2 unit & artifact tests for metrics, bootstrap, fill rules, and frozen reports."""

from __future__ import annotations

import json
import unittest

import numpy as np
import pandas as pd

from ais import config as C
from ais import metrics as M


class TestV2Metrics(unittest.TestCase):
    def test_haversine_zero_and_meridian(self):
        self.assertAlmostEqual(float(M.haversine_km(37.9, 23.6, 37.9, 23.6)), 0.0, places=9)
        d = float(M.haversine_km(37.0, 23.6, 38.0, 23.6))
        self.assertAlmostEqual(d, 111.195, delta=0.1)

    def test_reconstruct_position_roundtrip(self):
        lat = np.array([37.9, 38.0])
        dr_lat = np.array([37.9, 38.0])
        dr_lon = np.array([23.6, 23.7])
        res_n = np.array([1.1132, -0.5566])
        res_e = np.array([0.0, 1.0])
        plat, plon = M.reconstruct_position(dr_lat, dr_lon, res_n, res_e, lat)
        self.assertAlmostEqual(float(plat[0] - dr_lat[0]), 0.01, places=5)
        self.assertAlmostEqual(float(plon[0] - dr_lon[0]), 0.0, places=6)
        self.assertGreater(float(plon[1] - dr_lon[1]), 0.0)

    def test_error_table_splits_moving_and_berthed(self):
        df = pd.DataFrame({"speed": [0.0, 0.4, 5.0, 10.0, 12.0]})
        errs = np.array([0.1, 0.2, 1.0, 2.0, 3.0])
        tbl = M.error_table_from_errors(df, errs)
        self.assertEqual(tbl["berthed_n"], 2)
        self.assertEqual(tbl["moving_n"], 3)
        self.assertAlmostEqual(tbl["berthed_mae"], 0.15, places=5)
        self.assertAlmostEqual(tbl["moving_mae"], 2.0, places=5)

    def test_vessel_bootstrap_detects_improvement(self):
        rng = np.random.default_rng(42)
        vessels = np.repeat([f"v{i}" for i in range(40)], 10)
        err_a = rng.uniform(1.8, 2.2, size=len(vessels))
        err_b = err_a - 0.35
        res = M.vessel_bootstrap(err_a, err_b, vessels, reps=300, seed=42)
        self.assertGreater(res["delta_km"], 0.3)
        self.assertGreater(res["ci_low"], 0.2)
        self.assertEqual(res["verdict"], "E better")

    def test_apply_fill_rules_v2_no_nans_and_fit_reuse(self):
        tr = pd.DataFrame({
            "speed": [1.0, np.nan, 3.0],
            "wspd": [5.0, 7.0, np.nan],
            "shiptype_group": [1, np.nan, 2],
        })
        te = pd.DataFrame({
            "speed": [np.nan, 10.0],
            "wspd": [np.nan, 12.0],
            "shiptype_group": [np.nan, 1],
        })
        tr_f, stats = M.apply_fill_rules_v2(tr, feature_cols=["speed", "wspd", "shiptype_group"])
        te_f = M.apply_fitted_fill_rules_v2(te, stats["medians"], feature_cols=["speed", "wspd", "shiptype_group"])
        self.assertFalse(tr_f.isna().any().any())
        self.assertFalse(te_f.isna().any().any())
        self.assertAlmostEqual(float(te_f.loc[0, "speed"]), 2.0, places=5)


class TestV2FrozenArtifacts(unittest.TestCase):
    def test_frozen_reports_exist_and_are_v2(self):
        reports = C.REPORTS
        for name in ("pipeline.json", "metrics_trajectory.json", "events.json", "scaling.json"):
            p = reports / name
            self.assertTrue(p.is_file(), f"missing {p}")
            data = json.loads(p.read_text())
            self.assertIsInstance(data, dict)
        pipe = json.loads((reports / "pipeline.json").read_text())
        self.assertEqual(pipe.get("profile"), "full_16m")
        self.assertTrue(pipe.get("totals", {}).get("all_checks_ok"))

        traj = json.loads((reports / "metrics_trajectory.json").read_text())
        self.assertEqual(traj.get("version"), "v2")
        self.assertEqual(traj.get("profile"), "full_16m")
        self.assertGreaterEqual(len(traj.get("ablation", {}).get("lightgbm", [])), 21)
        self.assertGreaterEqual(len(traj.get("dl", [])), 21)
        self.assertGreaterEqual(len(traj.get("bootstrap", [])), 6)

    def test_expected_v2_figures_exist(self):
        figs = C.ROOT / "docs" / "figures"
        expected = [
            "architecture-nist.png",
            "v2-etl-monthly.png",
            "v2-ablation.png",
            "v2-model-comparison.png",
            "v2-feature-importance.png",
            "v2-bootstrap.png",
            "v2-subgroups.png",
            "v2-regime-heatmap.png",
            "v2-events-pr-auc.png",
            "v2-scaling.png",
            "v2-v1-vs-v2.png",
        ]
        for fname in expected:
            self.assertTrue((figs / fname).is_file(), f"missing figure {fname}")


if __name__ == "__main__":
    unittest.main()
