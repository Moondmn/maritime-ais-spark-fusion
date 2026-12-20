"""Unit and artifact checks for the AIS core data pipeline.

Uses stdlib ``unittest`` only.  Run with:

    uv run python -m unittest discover -s tests -p 'test_pipeline.py' -v

Pure helper tests always run; output-artifact tests run when the pipeline has
produced the corresponding parquet files under ``data/work``.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from ais import config  # noqa: E402
from ais import data_pipeline as dp  # noqa: E402


class TestPureHelpers(unittest.TestCase):
    def test_haversine(self):
        self.assertAlmostEqual(float(dp.haversine_km(37.94, 23.64, 37.94, 23.64)), 0.0, places=9)
        # One degree of latitude is about 111.195 km with R = 6371.0088 km.
        self.assertAlmostEqual(
            float(dp.haversine_km(0.0, 0.0, 1.0, 0.0)), 111.1950802335, places=5
        )
        # One degree of longitude at the equator has the same arc length.
        self.assertAlmostEqual(
            float(dp.haversine_km(0.0, 0.0, 0.0, 1.0)), 111.1950802335, places=5
        )
        # Symmetry and vectorised operation.
        a = dp.haversine_km(np.array([0.0, 0.0]), np.array([0.0, 0.0]),
                            np.array([1.0, 0.0]), np.array([0.0, 2.0]))
        self.assertEqual(a.shape, (2,))
        self.assertAlmostEqual(float(a[0]), float(dp.haversine_km(1.0, 0.0, 0.0, 0.0)), places=9)
        self.assertAlmostEqual(float(a[1]), float(dp.haversine_km(0.0, 2.0, 0.0, 0.0)), places=9)

    def test_dead_reckoning_formula(self):
        dist_m = 10.0 * (1852.0 / 3600.0) * 900.0  # 10 kn for 15 min
        lat, lon = 37.9, 23.6

        # Course 0 = due north: latitude increases, longitude unchanged.
        dr_lat, dr_lon = dp.dead_reckoning(lat, lon, 10.0, 0.0, 900)
        self.assertAlmostEqual(float(dr_lat), lat + dist_m / 111320.0, places=12)
        self.assertAlmostEqual(float(dr_lon), lon, places=12)

        # Course 90 = due east: longitude increases with cos(lat) scaling.
        dr_lat, dr_lon = dp.dead_reckoning(lat, lon, 10.0, 90.0, 900)
        self.assertAlmostEqual(float(dr_lat), lat, places=12)
        expected_lon = lon + dist_m / (111320.0 * np.cos(np.radians(lat)))
        self.assertAlmostEqual(float(dr_lon), expected_lon, places=12)

        # Course 180 (south) and 270 (west) go the opposite directions.
        south_lat, south_lon = dp.dead_reckoning(lat, lon, 10.0, 180.0, 900)
        west_lat, west_lon = dp.dead_reckoning(lat, lon, 10.0, 270.0, 900)
        self.assertLess(float(south_lat), lat)
        self.assertAlmostEqual(float(south_lon), lon, places=12)
        self.assertLess(float(west_lon), lon)
        self.assertAlmostEqual(float(west_lat), lat, places=12)

        # Null/NaN speed or course is handled as 0 independently.
        for speed, course in ((np.nan, np.nan), (np.nan, 45.0), (0.0, 45.0)):
            z_lat, z_lon = dp.dead_reckoning(lat, lon, speed, course, 900)
            self.assertAlmostEqual(float(z_lat), lat, places=12)
            self.assertAlmostEqual(float(z_lon), lon, places=12)
        # Missing course alone becomes course 0 (due north) with speed retained.
        north_lat, north_lon = dp.dead_reckoning(lat, lon, 12.0, np.nan, 900)
        expected_north_lat = lat + (12.0 * (1852.0 / 3600.0) * 900.0) / 111320.0
        self.assertAlmostEqual(float(north_lat), expected_north_lat, places=12)
        self.assertAlmostEqual(float(north_lon), lon, places=12)

        # Vectorised call matches scalar results.
        lats, lons = dp.dead_reckoning(
            np.array([lat, lat]), np.array([lon, lon]), np.array([10.0, 10.0]),
            np.array([0.0, 90.0]), 900,
        )
        self.assertAlmostEqual(float(lats[0]), lat + dist_m / 111320.0, places=12)
        self.assertAlmostEqual(float(lons[1]), expected_lon, places=12)

    def test_residual_formula(self):
        lat = np.array([38.0, 37.5])
        dr_lat = np.array([38.0, 37.5])
        dr_lon = np.array([23.5, 23.6])
        fut_lat = dr_lat.copy()
        fut_lon = dr_lon.copy()
        north, east = dp.residual_km(fut_lat, fut_lon, dr_lat, dr_lon, lat)
        np.testing.assert_allclose(north, 0.0)
        np.testing.assert_allclose(east, 0.0)

        north, east = dp.residual_km(dr_lat + 0.01, dr_lon + 0.01, dr_lat, dr_lon, lat)
        np.testing.assert_allclose(north, 0.01 * 111.32)
        np.testing.assert_allclose(
            east, 0.01 * 111.32 * np.cos(np.radians(lat))
        )

        # Null future target propagates as NaN residuals.
        north_nan, east_nan = dp.residual_km(
            np.array([np.nan]), np.array([np.nan]),
            np.array([38.0]), np.array([23.5]), np.array([38.0]),
        )
        self.assertTrue(np.isnan(north_nan[0]) and np.isnan(east_nan[0]))

    def test_bbox_helper(self):
        self.assertTrue(bool(dp.in_bbox(23.5, 37.8)))
        # Bounding box is inclusive at the study edges.
        self.assertTrue(bool(dp.in_bbox(22.99, 37.44)))
        self.assertTrue(bool(dp.in_bbox(24.03, 38.05)))
        self.assertFalse(bool(dp.in_bbox(22.989, 37.8)))
        self.assertFalse(bool(dp.in_bbox(24.031, 37.8)))
        self.assertFalse(bool(dp.in_bbox(23.5, 37.439)))
        self.assertFalse(bool(dp.in_bbox(23.5, 38.051)))
        self.assertFalse(bool(dp.in_bbox(np.nan, 37.8)))
        self.assertFalse(bool(dp.in_bbox(23.5, np.nan)))
        mask = dp.in_bbox(np.array([23.5, 25.0, np.nan]), np.array([37.8, 37.8, 37.8]))
        np.testing.assert_array_equal(mask, np.array([True, False, False]))

    def test_segment_start_helper(self):
        np.testing.assert_array_equal(dp.segment_start_flags([]), np.array([], dtype=bool))
        np.testing.assert_array_equal(dp.segment_start_flags([1000]), np.array([True]))
        # Exactly 600 s is not a new segment (gap > 600 s rule).
        np.testing.assert_array_equal(
            dp.segment_start_flags([0, 600_000]), np.array([True, False])
        )
        np.testing.assert_array_equal(
            dp.segment_start_flags([0, 600_001]), np.array([True, True])
        )
        flags = dp.segment_start_flags([0, 1_000, 602_000, 602_001, 1_202_002])
        np.testing.assert_array_equal(flags, np.array([True, False, True, False, True]))

    def test_feature_sets(self):
        self.assertEqual(set(config.SETS), {"A", "B", "C", "D", "E"})
        a = [
            "speed", "course", "heading", "dlat", "dlon", "dspeed", "dcourse",
            "dt_prev", "speed_roll5", "msg_idx", "hour", "lat", "lon",
        ]
        self.assertEqual(config.SETS["A"], a)
        self.assertEqual(config.SETS["B"], ["shiptype"])
        self.assertEqual(
            config.SETS["C"],
            ["dist_nearest_harbour_km", "in_territorial_waters"],
        )
        self.assertEqual(
            config.SETS["D"],
            ["tmp_c", "wspd", "ugrd", "vgrd", "rh", "prmsl", "apcp"],
        )
        self.assertEqual(
            config.SETS["E"],
            config.SETS["A"] + config.SETS["B"] + config.SETS["C"] + config.SETS["D"],
        )
        self.assertEqual(config.set_features("A"), a)
        self.assertEqual(config.set_features("B"), a + config.SETS["B"])
        self.assertEqual(config.set_features("C"), a + config.SETS["C"])
        self.assertEqual(config.set_features("D"), a + config.SETS["D"])
        self.assertEqual(config.set_features("E"), config.SETS["E"])
        # Returned list is a copy, so callers cannot corrupt SETS.
        mutable = config.set_features("A")
        mutable.append("bogus")
        self.assertNotIn("bogus", config.SETS["A"])
        with self.assertRaises(KeyError):
            config.set_features("Z")

    def test_config_constants_and_paths(self):
        self.assertTrue((config.ROOT / "pyproject.toml").is_file())
        self.assertEqual(config.BBOX, {"lon": (22.99, 24.03), "lat": (37.44, 38.05)})
        self.assertEqual(config.SEGMENT_GAP_S, 600)
        self.assertEqual(config.MIN_SEGMENT_MSGS, 5)
        self.assertEqual(config.HORIZONS_S, (900, 1800, 3600))
        self.assertEqual(config.GUIDE_DAYS, {5: (10, 11), 6: (5, 6), 7: (5, 6)})
        self.assertEqual(config.SPEED_CAP_KN, 60.0)
        self.assertEqual(config.SEED, 42)
        self.assertEqual(config.GFS_TOLERANCE_S, 3 * 3600)
        self.assertEqual(config.GFS_TOLERANCE_MS, 3 * 3600 * 1000)
        self.assertEqual(
            config.samples_path(), config.WORK / "samples" / "samples.parquet"
        )
        self.assertEqual(config.WORK, config.DATA / "work")

    def test_target_offset_tolerance_helper(self):
        self.assertFalse(bool(dp.target_offset_within_tolerance(-1.0)))
        self.assertTrue(bool(dp.target_offset_within_tolerance(0.0)))
        self.assertTrue(bool(dp.target_offset_within_tolerance(60_000.0)))
        self.assertFalse(bool(dp.target_offset_within_tolerance(60_001.0)))
        self.assertFalse(bool(dp.target_offset_within_tolerance(np.nan)))
        mask = dp.target_offset_within_tolerance(
            np.array([-5.0, 0.0, 59_999.0, 60_000.0, 60_001.0, np.nan])
        )
        np.testing.assert_array_equal(
            mask, np.array([False, True, True, True, False, False])
        )

    def test_forward_target_matching_tolerance_and_segment_isolation(self):
        # Forward-only, same-segment matching with a 60 s tolerance.
        df = pd.DataFrame(
            {
                "segment_id": ["A", "A", "A", "B", "A", "C"],
                "t": [0, 900_000, 960_000, 900_000, 1_800_000, 0],
                "lat": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
                "lon": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
            }
        )
        lat, lon, dt = dp.match_forward_targets(df, 900_000, "p900")
        # Row 0 matches the message at exactly t+h in segment A.
        self.assertAlmostEqual(lat[0], 2.0)
        self.assertAlmostEqual(lon[0], 20.0)
        self.assertAlmostEqual(dt[0], 0.0)
        # Row 1 skips the earlier 960 s message and matches t+h = 1,800,000.
        self.assertAlmostEqual(lat[1], 5.0)
        self.assertAlmostEqual(dt[1], 0.0)
        # Row 2 has no future message at/after t+h (1,800,000 is before target).
        self.assertTrue(np.isnan(lat[2]) and np.isnan(dt[2]))
        # Row 3 (segment B) must not match segment A's message at 1,800,000.
        self.assertTrue(np.isnan(lat[3]) and np.isnan(dt[3]))
        # Rows 4 and 5 have no future messages in their segments.
        self.assertTrue(np.isnan(lat[4]) and np.isnan(dt[4]))
        self.assertTrue(np.isnan(lat[5]) and np.isnan(dt[5]))

        # Exactly 60 s forward offset is accepted; 60,001 ms is rejected.
        edge_ok = pd.DataFrame(
            {"segment_id": ["A", "A"], "t": [0, 960_000],
             "lat": [1.0, 2.0], "lon": [10.0, 20.0]}
        )
        lat_ok, _, dt_ok = dp.match_forward_targets(edge_ok, 900_000, "p900")
        self.assertAlmostEqual(lat_ok[0], 2.0)
        self.assertAlmostEqual(dt_ok[0], 60_000.0)

        edge_bad = pd.DataFrame(
            {"segment_id": ["A", "A"], "t": [0, 960_001],
             "lat": [1.0, 2.0], "lon": [10.0, 20.0]}
        )
        lat_bad, _, dt_bad = dp.match_forward_targets(edge_bad, 900_000, "p900")
        self.assertTrue(np.isnan(lat_bad[0]) and np.isnan(dt_bad[0]))

        # A future message before t+h is not matched backward.
        before = pd.DataFrame(
            {"segment_id": ["A", "A"], "t": [0, 899_999],
             "lat": [1.0, 2.0], "lon": [10.0, 20.0]}
        )
        lat_before, _, dt_before = dp.match_forward_targets(before, 900_000, "p900")
        self.assertTrue(np.isnan(lat_before[0]) and np.isnan(dt_before[0]))

        # Returned arrays align to input order even when input is unsorted.
        unsorted = pd.DataFrame(
            {"segment_id": ["A", "A"], "t": [900_000, 0],
             "lat": [2.0, 1.0], "lon": [20.0, 10.0]}
        )
        lat_u, _, dt_u = dp.match_forward_targets(unsorted, 900_000, "p900")
        self.assertTrue(np.isnan(lat_u[0]))
        self.assertAlmostEqual(lat_u[1], 2.0)
        self.assertAlmostEqual(dt_u[1], 0.0)


@unittest.skipUnless(config.SUBSET_PATH.is_file(), "subset artifact not built")
class TestSubsetArtifact(unittest.TestCase):
    def test_subset_schema_and_rows(self):
        pf = pq.ParquetFile(str(config.SUBSET_PATH))
        self.assertEqual(list(pf.schema_arrow.names), dp.SUBSET_COLUMNS)
        self.assertEqual(pf.metadata.num_rows, dp.EXPECTED_OLD["subset"]["raw_rows_total"])
        months = pq.read_table(str(config.SUBSET_PATH), columns=["month"]).column("month").to_pylist()
        self.assertEqual(set(months), {5, 6, 7})


@unittest.skipUnless(config.CLEAN_PATH.is_file(), "clean artifact not built")
class TestCleanArtifact(unittest.TestCase):
    def test_clean_rules_and_segments(self):
        pf = pq.ParquetFile(str(config.CLEAN_PATH))
        self.assertEqual(list(pf.schema_arrow.names), dp.CLEAN_COLUMNS)
        self.assertEqual(pf.metadata.num_rows, dp.EXPECTED_OLD["clean"]["rows_final"])
        df = pq.read_table(
            str(config.CLEAN_PATH),
            columns=["t", "vessel_id", "lon", "lat", "speed", "segment_id"],
        ).to_pandas()
        self.assertFalse(bool(df.duplicated(["t", "vessel_id"]).any()))
        self.assertTrue(bool(dp.in_bbox(df["lon"], df["lat"]).all()))
        self.assertTrue(bool((df["speed"].dropna() <= config.SPEED_CAP_KN).all()))
        sizes = df.groupby("segment_id").size()
        self.assertGreaterEqual(int(sizes.min()), config.MIN_SEGMENT_MSGS)
        self.assertGreater(int(df["vessel_id"].nunique()), 0)


@unittest.skipUnless(config.FUSED_PATH.is_file(), "fused artifact not built")
class TestFusedArtifact(unittest.TestCase):
    def test_fused_schema_row_count_and_weather_match(self):
        pf = pq.ParquetFile(str(config.FUSED_PATH))
        self.assertEqual(list(pf.schema_arrow.names), dp.FUSED_COLUMNS)
        self.assertEqual(pf.metadata.num_rows, dp.EXPECTED_OLD["fuse"]["rows"])
        cols = [
            "t", "vessel_id", "lon", "lat", "month", "country", "shiptype",
            "dist_nearest_harbour_km", "nearest_harbour",
            "in_territorial_waters", "tmp_c", "wspd", "ugrd", "vgrd", "rh",
            "prmsl", "apcp",
        ]
        df = pq.read_table(str(config.FUSED_PATH), columns=cols).to_pandas()
        self.assertFalse(bool(df.duplicated(["t", "vessel_id"]).any()))
        self.assertTrue(bool(dp.in_bbox(df["lon"], df["lat"]).all()))
        # Geography and weather are fully populated for every clean row.
        self.assertTrue(bool(df["dist_nearest_harbour_km"].notna().all()))
        self.assertTrue(bool(df["nearest_harbour"].notna().all()))
        self.assertTrue(bool(df["in_territorial_waters"].notna().all()))
        for c in ("tmp_c", "wspd", "ugrd", "vgrd", "rh", "prmsl", "apcp"):
            self.assertTrue(bool(df[c].notna().all()), f"weather column {c} has nulls")
        self.assertAlmostEqual(
            100.0 * float(df["shiptype"].notna().mean()),
            dp.EXPECTED_OLD["fuse"]["static_matched_pct"],
            delta=0.2,
        )


@unittest.skipUnless(config.samples_path().is_file(), "samples artifact not built")
class TestSamplesArtifact(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pf = pq.ParquetFile(str(config.samples_path()))
        cls.cols = list(cls.pf.schema_arrow.names)
        read_cols = [
            "t", "speed", "segment_id", "msg_idx", "hour", "shiptype_code",
            "in_territorial_waters", "dt_prev", "dlat", "dlon", "dspeed",
            "dcourse", "speed_roll5",
            "p900_lat", "p900_lon", "p900_dt",
            "p1800_lat", "p1800_lon", "p1800_dt",
            "p3600_lat", "p3600_lon", "p3600_dt",
        ]
        cls.df = pq.read_table(str(config.samples_path()), columns=read_cols).to_pandas()

    def test_samples_schema_and_row_count(self):
        self.assertEqual(self.cols, dp.SAMPLES_COLUMNS)
        self.assertEqual(self.pf.metadata.num_rows, dp.EXPECTED_OLD["samples"]["rows"])
        # Feature sets referenced by downstream models must all exist.
        for name in ("A", "B", "C", "D", "E"):
            for feature in config.set_features(name):
                self.assertIn(feature, self.cols)
        self.assertIn("shiptype", self.cols)
        self.assertIn("shiptype_code", self.cols)
        self.assertIn("in_territorial_waters", self.cols)

    def test_samples_target_coverage_and_leakage_invariants(self):
        expected_cov = dp.EXPECTED_OLD["samples"]["coverage_pct"]
        for label in ("p900", "p1800", "p3600"):
            lat = self.df[f"{label}_lat"]
            lon = self.df[f"{label}_lon"]
            dt = pd.to_numeric(self.df[f"{label}_dt"], errors="coerce")
            cov = 100.0 * float(lat.notna().mean())
            self.assertLessEqual(abs(round(cov, 1) - expected_cov[label]), 0.2,
                                 msg=f"{label} coverage {cov:.2f}% drifted from expected")
            valid = dt.dropna()
            self.assertGreater(len(valid), 0)
            self.assertGreaterEqual(float(valid.min()), 0.0)
            self.assertLessEqual(float(valid.max()), float(config.TARGET_TOLERANCE_MS))
            self.assertTrue(bool(dp.target_offset_within_tolerance(valid).all()))
            # Null target positions and null offsets must agree exactly.
            self.assertTrue(bool((lat.isna() == lon.isna()).all()))
            self.assertTrue(bool((lat.isna() == dt.isna()).all()))

    def test_samples_trailing_feature_invariants(self):
        df = self.df
        first = df["msg_idx"] == 0
        self.assertTrue(bool(first.any()))
        for col in ("dt_prev", "dlat", "dlon", "dspeed", "dcourse"):
            self.assertTrue(bool(df.loc[first, col].isna().all()),
                            f"first segment row must have null {col}")
        roll_first = df.loc[first, "speed_roll5"].to_numpy(dtype=float)
        speed_first = df.loc[first, "speed"].to_numpy(dtype=float)
        self.assertTrue(bool(
            np.all((np.isnan(roll_first) & np.isnan(speed_first))
                   | np.isclose(roll_first, speed_first, equal_nan=True))
        ))
        # hour is UTC derived from t ms; shiptype_code is int with -1 sentinel.
        hours = ((df["t"] // 3_600_000) % 24).astype("int32").to_numpy()
        np.testing.assert_array_equal(hours, df["hour"].to_numpy())
        self.assertTrue(str(df["shiptype_code"].dtype).startswith("int"))
        self.assertTrue(bool((df["shiptype_code"] >= -1).all()))
        self.assertTrue(
            str(df["in_territorial_waters"].dtype) in ("bool", "int8", "uint8")
        )
        self.assertGreaterEqual(int(df["msg_idx"].min()), 0)


class TestArtifactReconciliation(unittest.TestCase):
    @unittest.skipUnless(
        config.CLEAN_PATH.is_file() and config.FUSED_PATH.is_file()
        and config.samples_path().is_file(),
        "work artifacts not all built",
    )
    def test_row_counts_reconcile_across_work_artifacts(self):
        clean_n = dp.parquet_num_rows(config.CLEAN_PATH)
        fused_n = dp.parquet_num_rows(config.FUSED_PATH)
        samples_n = dp.parquet_num_rows(config.samples_path())
        self.assertEqual(clean_n, fused_n)
        self.assertEqual(fused_n, samples_n)
        self.assertEqual(clean_n, dp.EXPECTED_OLD["clean"]["rows_final"])


if __name__ == "__main__":
    unittest.main()
