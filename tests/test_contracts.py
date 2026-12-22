"""Contract tests for the Piraeus AIS pipeline and modeling stack.

These tests encode every critical bug fix and schema invariant from the v2
implementation plan and are written before the module implementations.

Run with:
    PYTHONPATH=src uv run python -m unittest tests.test_v2_contracts -v
"""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from ais import config  # noqa: E402


class TestV2ConfigSchema(unittest.TestCase):
    def test_feature_sets_v2_additive_and_clean(self):
        self.assertEqual(
            config.FEATURE_SET_NAMES_V2, ("A", "A_T", "B", "C", "D", "E_nowx", "E")
        )
        a = config.set_features_v2("A")
        self.assertNotIn("msg_idx", a)
        self.assertNotIn("doy", a)
        self.assertNotIn("in_territorial_waters", config.set_features_v2("E"))
        self.assertNotIn("sin_doy_local", config.set_features_v2("E"))
        self.assertEqual(len(a), 14)
        self.assertEqual(len(config.set_features_v2("A_T")), 18)
        self.assertEqual(len(config.set_features_v2("B")), 16)
        self.assertEqual(len(config.set_features_v2("C")), 22)
        self.assertEqual(len(config.set_features_v2("D")), 24)
        self.assertEqual(len(config.set_features_v2("E_nowx")), 28)
        self.assertEqual(len(config.set_features_v2("E")), 38)
        # Every feature in E must exist in RESAMPLED_COLUMNS
        missing = [c for c in config.set_features_v2("E") if c not in config.RESAMPLED_DTYPES]
        self.assertEqual(missing, [])
        # Grid math consistency
        self.assertEqual(config.RESAMPLE_STEP_S, 180)
        self.assertEqual(config.HISTORY_STEPS * config.RESAMPLE_STEP_S, 1800)
        self.assertEqual(config.HORIZON_STEPS["p900"] * config.RESAMPLE_STEP_S, 900)
        self.assertEqual(config.HORIZON_STEPS["p1800"] * config.RESAMPLE_STEP_S, 1800)
        self.assertEqual(config.HORIZON_STEPS["p3600"] * config.RESAMPLE_STEP_S, 3600)

    def test_full_31m_profile_excludes_june_outage_and_has_no_overlap(self):
        prof = config.PROFILES["full_31m"]
        months = config.profile_months("full_31m")
        self.assertEqual(len(months), 31)
        self.assertEqual(months[0], (2017, 5))
        self.assertEqual(months[-1], (2019, 12))
        self.assertNotIn((2019, 6), months)
        self.assertEqual(len(prof.train), 18)
        self.assertEqual(len(prof.val), 2)
        self.assertEqual(len(prof.test), 11)
        splits = [set(split) for split in (prof.train, prof.val, prof.test)]
        self.assertFalse(splits[0] & splits[1])
        self.assertFalse(splits[0] & splits[2])
        self.assertFalse(splits[1] & splits[2])


class TestV2CleaningContracts(unittest.TestCase):
    def test_speed_null_not_capped_to_60(self):
        from ais.data_pipeline import clean_speed_values

        raw = np.array([np.nan, -1.0, 0.0, 12.5, 50.0, 50.1, 102.2, 102.3])
        cleaned = clean_speed_values(raw, max_valid_kn=config.SPEED_MAX_VALID_KN)
        self.assertTrue(np.isnan(cleaned[0]), "NULL speed must stay NaN, never 60")
        self.assertTrue(np.isnan(cleaned[1]), "negative speed must become NaN")
        self.assertAlmostEqual(float(cleaned[2]), 0.0)
        self.assertAlmostEqual(float(cleaned[3]), 12.5)
        self.assertAlmostEqual(float(cleaned[4]), 50.0)
        self.assertTrue(np.isnan(cleaned[5]), "speed > 50 kn must become NaN")
        self.assertTrue(np.isnan(cleaned[6]), "AIS 102.2 sentinel must become NaN")
        self.assertTrue(np.isnan(cleaned[7]), "AIS 102.3 sentinel must become NaN")
        self.assertFalse(np.any(cleaned == 60.0))

    def test_empirical_speed_filter(self):
        from ais.data_pipeline import empirical_speed_kn, filter_teleport_mask

        # Normal ~15 kn northward move over 60 s: ~463 m
        lat = np.array([37.8000, 37.8000 + 463.0 / 111320.0, 37.9500])
        lon = np.array([23.6000, 23.6000, 23.6000])
        t_ms = np.array([0, 60_000, 70_000], dtype=np.int64)  # 3rd jumps ~16.7 km in 10 s!
        emp = empirical_speed_kn(lat, lon, t_ms)
        self.assertTrue(np.isnan(emp[0]))
        self.assertGreater(emp[1], 14.0)
        self.assertLess(emp[1], 16.0)
        self.assertGreater(emp[2], 3000.0)
        keep = filter_teleport_mask(emp, dt_s=np.array([np.nan, 60.0, 10.0]), max_kn=50.0)
        np.testing.assert_array_equal(keep, np.array([True, True, False]))


class TestV2ResampleContracts(unittest.TestCase):
    def test_circular_dcourse_wrap(self):
        from ais.resample import wrap_angle_diff_deg

        # 359 -> 1 = +2 deg; 1 -> 359 = -2 deg; 180 -> 0 = 180 deg
        diffs = wrap_angle_diff_deg(np.array([359.0, 1.0, 350.0, 10.0, 180.0]),
                                    np.array([1.0, 359.0, 10.0, 350.0, 0.0]))
        np.testing.assert_allclose(diffs, [2.0, -2.0, 20.0, -20.0, 180.0], atol=1e-9)
        # All results strictly inside (-180, 180]
        rng = np.random.default_rng(42)
        c1 = rng.uniform(0.0, 360.0, 500)
        c2 = rng.uniform(0.0, 360.0, 500)
        w = wrap_angle_diff_deg(c1, c2)
        self.assertTrue(np.all((w > -180.0) & (w <= 180.0)))

    def test_resample_3min_grid_and_window_validity(self):
        from ais.resample import resample_segment_pdf

        # Build a 90-minute synthetic track with 60 s cadence, circular course
        # wrapping across 355 -> 5 deg, and a deliberate 12-minute gap (> 600 s)
        # starting at minute 62..74.
        n_min = 95
        mins = np.arange(n_min)
        keep_mask = ~((mins > 62) & (mins < 74))  # 12-min gap (720 s > 600 s)
        mins = mins[keep_mask]
        base_t = 1_514_764_800_000  # 2018-01-01 00:00:00 UTC (aligned to 180 s)
        t_ms = base_t + mins * 60_000
        # Course slowly wraps 355 -> 5 in first 10 minutes
        course = (355.0 + mins * 1.0) % 360.0
        lat = 37.75 + mins * 0.002
        lon = 23.55 + mins * 0.001
        pdf = pd.DataFrame({
            "t": t_ms,
            "vessel_id": "v" * 64,
            "segment_id": "2018-01-" + "v" * 64 + "-00001",
            "year": np.int32(2018),
            "month": np.int32(1),
            "lat": lat,
            "lon": lon,
            "speed": np.full(len(mins), 10.0),
            "course": course,
            "heading": course,
            "shiptype": np.full(len(mins), 60.0),
            "shiptype_group": np.full(len(mins), 6, dtype=np.int16),
            "is_greek_flag": np.full(len(mins), 1, dtype=np.int8),
            "dist_nearest_harbour_km": np.full(len(mins), 5.0),
            "nearest_harbour": "PIRAEUS",
            "nearest_harbour_type": np.full(len(mins), 0, dtype=np.int8),
            "harbour_rel_sin": np.zeros(len(mins)),
            "harbour_rel_cos": np.ones(len(mins)),
            "in_piraeus_port": np.zeros(len(mins), dtype=np.int8),
            "dist_nearest_island_km": np.full(len(mins), 3.0),
            "island_rel_sin": np.zeros(len(mins)),
            "island_rel_cos": np.ones(len(mins)),
            "tmp_c": np.full(len(mins), 15.0),
            "wspd": np.full(len(mins), 6.0),
            "ugrd": np.zeros(len(mins)),
            "vgrd": np.full(len(mins), -6.0),
            "gust": np.full(len(mins), 8.0),
            "headwind_ms": np.full(len(mins), 6.0),
            "crosswind_ms": np.zeros(len(mins)),
            "prmsl": np.full(len(mins), 101325.0),
            "dprmsl_3h": np.zeros(len(mins)),
            "rh": np.full(len(mins), 70.0),
            "apcp": np.zeros(len(mins)),
            "vis_km": np.full(len(mins), 20.0),
            "_wx_t_ms": np.full(len(mins), base_t, dtype=np.int64),
        })
        out = resample_segment_pdf(pdf)
        self.assertGreater(len(out), 0)
        # All columns match RESAMPLED_COLUMNS exactly
        self.assertEqual(list(out.columns), config.RESAMPLED_COLUMNS)
        # All timestamps aligned to exact 180 s UTC grid
        self.assertTrue(np.all((out["t"].to_numpy() % 180_000) == 0))
        # No grid points fabricated inside the 62..74 min gap (i.e. 63, 66, 69, 72 min absent)
        rel_min = (out["t"].to_numpy() - base_t) // 60_000
        for g_min in (63, 66, 69, 72):
            self.assertNotIn(g_min, set(rel_min))
        # Circular course interpolation check at minute 6: should be near 1 deg, not ~180 deg!
        row6 = out[rel_min == 6]
        self.assertEqual(len(row6), 1)
        self.assertLess(abs(((float(row6["course"].iloc[0]) - 1.0 + 180) % 360) - 180), 2.0)
        # Wrapped dcourse stays in (-180, 180]
        dc = out["dcourse_deg_wrapped"].dropna().to_numpy()
        self.assertTrue(np.all((dc > -180.0) & (dc <= 180.0)))
        # Early steps lack 10-step history -> valid_hist == 0
        self.assertEqual(int(out.iloc[0]["valid_hist"]), 0)
        # Step at minute 27 (index 9) has minutes 0,3,6,...,27 -> valid_hist == 1
        row27 = out[rel_min == 27]
        self.assertEqual(int(row27["valid_hist"].iloc[0]), 1)
        # Target for p900 at minute 27 is minute 42 (exact +5 steps = 900 s)
        self.assertEqual(int(row27["valid_p900"].iloc[0]), 1)
        self.assertAlmostEqual(float(row27["p900_lat"].iloc[0]), 37.75 + 42 * 0.002, places=6)
        # Target for p1800 at minute 36 would be minute 66 (inside gap!) -> valid_p1800 == 0
        row36 = out[rel_min == 36]
        self.assertEqual(int(row36["valid_p1800"].iloc[0]), 0)
        # Just after the gap (minute 75) has no contiguous 10-step history -> valid_hist == 0
        row75 = out[rel_min == 75]
        self.assertEqual(int(row75["valid_hist"].iloc[0]), 0)

    def test_adaptive_train_vs_uniform_test(self):
        from ais.resample import adaptive_sample_train, uniform_sample_test

        n = 100
        base_t = 1_514_764_800_000
        df = pd.DataFrame({
            "t": base_t + np.arange(n) * 180_000,
            "segment_id": "seg1",
            "step_idx": np.arange(n, dtype=np.int32),
            "speed": np.concatenate([np.full(20, 12.0), np.full(40, 12.0), np.full(40, 0.0)]),
            "is_maneuver": np.concatenate([
                np.ones(20, dtype=np.int8),
                np.zeros(80, dtype=np.int8),
            ]),
            "valid_p3600": np.ones(n, dtype=np.int8),
        })
        tr = adaptive_sample_train(df, seed=42)
        # 100% of maneuver rows kept
        self.assertEqual(int(tr["is_maneuver"].sum()), 20)
        # Straight moving downsampled (~50%) and berthed heavily downsampled (~10%)
        n_straight = int(((tr["is_maneuver"] == 0) & (tr["speed"] > 0.5)).sum())
        n_berthed = int(((tr["is_maneuver"] == 0) & (tr["speed"] <= 0.5)).sum())
        self.assertGreater(n_straight, 10)
        self.assertLess(n_straight, 32)
        self.assertGreater(n_berthed, 0)
        self.assertLess(n_berthed, 12)
        # Test sampler uses uniform non-overlapping stride=10 steps
        te = uniform_sample_test(df, stride_steps=10)
        self.assertEqual(len(te), 10)
        self.assertTrue(np.all((te["step_idx"].to_numpy() % 10) == 0))


class TestV2GeoAndWeatherContracts(unittest.TestCase):
    def test_geo_features_schema_and_values(self):
        from ais.geo_features import GeoEnricher

        geo = GeoEnricher()
        # Point 1: inside Piraeus port water polygon (verified inside piraeus_port.shp);
        # Point 2: open Saronic Gulf; Point 3: near Aegina
        lats = np.array([37.9410, 37.8200, 37.7500])
        lons = np.array([23.6320, 23.4500, 23.4200])
        courses = np.array([90.0, 180.0, 0.0])
        res = geo.enrich(lats, lons, courses)
        required = {
            "dist_nearest_harbour_km", "nearest_harbour", "nearest_harbour_type",
            "harbour_rel_sin", "harbour_rel_cos", "in_piraeus_port",
            "dist_nearest_island_km", "island_rel_sin", "island_rel_cos",
        }
        self.assertTrue(required.issubset(res.keys()))
        # Inside Piraeus port should be 1; open Saronic Gulf should be 0
        self.assertEqual(int(res["in_piraeus_port"][0]), 1)
        self.assertEqual(int(res["in_piraeus_port"][1]), 0)
        # Distances must be finite, non-negative, and vary across points
        self.assertGreater(float(np.std(res["dist_nearest_island_km"])), 0.1)
        self.assertGreater(float(np.std(res["dist_nearest_harbour_km"])), 0.1)
        # Piraeus main port basin lies between the PIRAEUS (37.950, 23.612) and ZEA (37.935, 23.649) points
        self.assertIn(str(res["nearest_harbour"][0]).upper(), {"PIRAEUS", "ZEA"})
        # Relative bearing unit vector check
        norm_h = np.hypot(res["harbour_rel_sin"], res["harbour_rel_cos"])
        np.testing.assert_allclose(norm_h, 1.0, atol=1e-6)

    def test_weather_prev_month_tail_and_wind(self):
        from ais.weather import load_weather_with_prev_tail, project_wind_to_course

        # Jan 2018 must include Dec 2017 tail slot (2017-12-31 21:00 UTC)
        wx, pts = load_weather_with_prev_tail(2018, 1)
        jan1_utc = int(pd.Timestamp("2018-01-01T00:00:00Z").value // 1_000_000)
        prev_slots = wx[wx["t_ms"] < jan1_utc]
        self.assertGreater(len(prev_slots), 0, "Jan 2018 must carry Dec 2017 tail slot")
        self.assertIn("vis_km", wx.columns)
        self.assertIn("gust", wx.columns)
        self.assertIn("dprmsl_3h", wx.columns)
        # 2018-01 VIS must be populated
        jan_rows = wx[wx["t_ms"] >= jan1_utc]
        self.assertEqual(float(jan_rows["vis_km"].isna().mean()), 0.0)
        # Physics sign test: northbound ship (course=0, vel=(0,1))
        # - northerly wind (blowing south: u=0, v=-10) -> headwind=+10, crosswind=0
        # - westerly wind (blowing east/starboard: u=10, v=0) -> headwind=0, crosswind=+10
        # - southerly wind (blowing north: u=0, v=+10) -> headwind=-10, crosswind=0
        hw, cw = project_wind_to_course(
            ugrd=np.array([0.0, 10.0, 0.0]),
            vgrd=np.array([-10.0, 0.0, 10.0]),
            course_deg=np.array([0.0, 0.0, 0.0]),
        )
        np.testing.assert_allclose(hw, [10.0, 0.0, -10.0], atol=1e-9)
        np.testing.assert_allclose(cw, [0.0, 10.0, 0.0], atol=1e-9)


class TestV2ModelingContracts(unittest.TestCase):
    def test_feature_importance_only_records_set_E(self):
        from ais.models_tabular import record_importance_for_set

        store: dict[str, dict[str, float]] = {}
        record_importance_for_set(store, "p3600", "A", {"speed": 1.0})
        record_importance_for_set(store, "p3600", "E", {"speed": 0.5, "shiptype_group": 0.2, "dist_nearest_island_km": 0.3})
        record_importance_for_set(store, "p3600", "D", {"speed": 0.8, "tmp_c": 0.2})
        self.assertIn("shiptype_group", store["p3600"])
        self.assertIn("dist_nearest_island_km", store["p3600"])
        self.assertNotIn("tmp_c", store["p3600"])

    def test_haversine_loss_small_and_large_distances(self):
        import torch
        from ais.models_sequence import haversine_loss_km

        def np_hav(lat1, lon1, lat2, lon2):
            p1, p2 = math.radians(lat1), math.radians(lat2)
            dp, dl = p2 - p1, math.radians(lon2 - lon1)
            a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
            return 2.0 * 6371.0088 * math.asin(math.sqrt(min(1.0, max(0.0, a))))

        # 0 m, ~100 m, ~1 km, ~20 km (proving NO 4 km clamp floor & NO bf16 rounding)
        lat0, lon0 = 37.9000, 23.6000
        for label, dlat in [("0m", 0.0), ("100m", 0.1 / 111.195), ("1km", 1.0 / 111.195), ("20km", 20.0 / 111.195)]:
            pl = torch.tensor([lat0 + dlat], dtype=torch.float64, requires_grad=True)
            pn = torch.tensor([lon0], dtype=torch.float64, requires_grad=True)
            tl = torch.tensor([lat0], dtype=torch.float64)
            tn = torch.tensor([lon0], dtype=torch.float64)
            loss = haversine_loss_km(pl, pn, tl, tn)
            expected = np_hav(lat0 + dlat, lon0, lat0, lon0)
            self.assertAlmostEqual(float(loss.item()), expected, delta=0.002, msg=f"value mismatch at {label}")
            loss.backward()
            self.assertTrue(torch.isfinite(pl.grad).all(), msg=f"non-finite grad at {label}")
            self.assertTrue(torch.isfinite(pn.grad).all(), msg=f"non-finite grad at {label}")
            if dlat > 0:
                # Finite difference gradient check: ~111.195 km/deg
                self.assertGreater(float(pl.grad.item()), 100.0, msg=f"vanished grad at {label}!")
                self.assertAlmostEqual(float(pl.grad.item()), 111.195, delta=1.0, msg=f"grad mismatch at {label}")

    def test_event_strict_future_window(self):
        from ais.events import label_messages

        base_t = 1_514_764_800_000
        msg = pd.DataFrame({
            "t": [base_t, base_t + 60_000, base_t + 300_000],
            "vessel_id": ["v1", "v1", "v1"],
        })
        # Event occurs at base_t + 300_000:
        # - msg[0] (t = base_t): t_hit - t = 300 s -> inside (60 s, 600 s] -> label 1
        # - msg[1] (t = base_t + 60_000): t_hit - t = 240 s -> label 1
        # - msg[2] (t = base_t + 300_000): t_hit - t = 0 s -> MUST BE 0 (no instantaneous leak!)
        ev = pd.DataFrame({
            "t_event": [base_t + 300_000],
            "vessel_id": ["v1"],
            "event_class": ["STOP"],
        })
        labels = label_messages(msg, ev, window_s=600, min_lead_s=60)
        np.testing.assert_array_equal(labels["STOP"].to_numpy(), np.array([1, 1, 0], dtype=np.int8))


if __name__ == "__main__":
    unittest.main()
