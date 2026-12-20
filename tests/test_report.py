"""Tests for the report/dashboard generator (stdlib unittest only).

Run:
    PYTHONPATH=src uv run python -m unittest discover -s tests -v
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ais import report  # noqa: E402


def _write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj), encoding="utf-8")


def _synthetic_files(root: Path) -> None:
    """Write a small, internally consistent set of report artifacts."""
    rdir = root / "reports"
    rdir.mkdir(parents=True, exist_ok=True)

    pipeline = {
        "stages": {
            "verify": {
                "stage": "verify", "status": "completed", "timing_s": 1.2,
                "manifest_record_id": 6323416,
                "manifest_doi": "10.5281/zenodo.6323416",
                "expected_files": 1, "checked": 1, "all_md5_match": True, "all_ok": True,
                "files": [{"key": "ais.zip", "size_bytes": 10, "expected_size": 10,
                           "md5_ok": True, "size_ok": True, "md5": "abc123"}],
                "checks": {"offline_cached_manifest": True},
            },
            "subset": {
                "stage": "subset", "status": "completed", "timing_s": 2.0,
                "days": {"5": [10, 11]}, "rows_in": 5000, "rows_out": 4000,
                "vessels": 12,
                "per_month": [{"month": "2017-05", "days": [10, 11],
                               "raw_file_rows": 5000, "raw_rows": 4000, "vessels": 12}],
                "reconciliation": [{"step": "filter days", "rows_in": 5000,
                                    "rows_out": 4000, "delta": -1000, "reason": "test"}],
            },
            "clean": {
                "stage": "clean", "status": "completed", "timing_s": 3.0,
                "rows_in": 4000, "rows_out": 3000, "rows_raw": 4000,
                "rows_final": 3000, "removal_pct": 25.0,
                "rules": [{"rule": "duplicate (t, vessel_id)", "removed": 1000},
                          {"rule": "speed cap", "affected": 5}],
                "reconciliation": [{"step": "dedup", "rows_in": 4000,
                                    "rows_out": 3000, "delta": -1000, "reason": "dup"}],
                "checks": {"reconciles": True},
            },
            "fuse": {
                "stage": "fuse", "status": "completed", "timing_s": 2.5,
                "rows_in": 3000, "rows_out": 3000, "rows_preserved": True,
                "joins": [
                    {"join": "vessel metadata (left join on vessel_id)", "rows": 3000,
                     "rows_ok": True, "matched_pct": 80.0, "country_matched_pct": 90.0},
                    {"join": "geography (nearest harbour + territorial waters)",
                     "rows": 3000, "rows_ok": True, "matched_pct": 100.0,
                     "harbour_median_km": 1.5, "harbour_p95_km": 9.0,
                     "in_waters_pct": 100.0},
                    {"join": "weather (latest record at or before message)", "rows": 3000,
                     "rows_ok": True, "matched_pct": 100.0,
                     "direction": "backward (at or before)", "tolerance_ms": 10800000,
                     "unmatched_rows": 0, "min_age_ms": 0, "max_age_ms": 10000000},
                ],
                "weather": {"direction": "backward (at or before)",
                            "tolerance_ms": 10800000, "tolerance_hours": 3.0,
                            "matched_pct": 100.0},
                "comparison": {"actual": {"rows": 3000, "vessels": 10,
                                          "static_matched_pct": 80.0},
                               "expected": {"rows": 3000, "vessels": 10,
                                            "static_matched_pct": 80.0},
                               "drift": {"rows": 0, "vessels": 0,
                                         "static_matched_pct": 0.0}},
                "reconciliation": [{"step": "clean -> fused", "rows_in": 3000,
                                    "rows_out": 3000, "delta": 0, "reason": "left joins"}],
            },
            "samples": {
                "stage": "samples", "status": "completed", "timing_s": 1.0,
                "rows_in": 3000, "rows_out": 3000, "vessels": 10, "segments": 40,
                "coverage": [
                    {"horizon": "p900", "horizon_s": 900, "horizon_min": 15,
                     "coverage_pct": 80.0, "rows_with_target": 2400,
                     "rows_without_future": 600},
                    {"horizon": "p1800", "horizon_s": 1800, "horizon_min": 30,
                     "coverage_pct": 70.0, "rows_with_target": 2100,
                     "rows_without_future": 900},
                    {"horizon": "p3600", "horizon_s": 3600, "horizon_min": 60,
                     "coverage_pct": 60.0, "rows_with_target": 1800,
                     "rows_without_future": 1200},
                ],
                "leakage_checks": [
                    {"horizon": "p900", "direction": "forward", "tolerance_ms": 60000,
                     "dt_min_s": 0.0, "dt_max_s": 60.0, "target_null_consistent": True,
                     "leakage_ok": True}],
                "feature_leakage_checks": {"trailing_only_by_construction": True,
                                           "first_row_nulls_ok": True},
                "all_horizons_present_pct": 55.0,
                "target_policy": "rows lacking a future target are kept with nulls",
                "dead_reckoning": {"units": "kn -> m/s 1852/3600", "residual_km_per_deg": 111.32},
                "dt_units": "milliseconds",
                "checks": {"rows_preserved": True},
            },
        },
        "rows": {"subset": 4000, "clean": 3000, "fused": 3000, "samples": 3000},
        "config": {"seed": 42, "segment_gap_s": 600, "feature_sets": {"A": ["speed"]}},
        "nist_activity_tags": {"framework": "NIST SP 1500-6r2"},
        "updated_at": "2026-12-19T00:00:00+00:00",
    }
    _write_json(rdir / "pipeline.json", pipeline)

    metrics = {
        "protocol": {
            "data_path": str(root / "data/work/samples/samples.parquet"),
            "data_source": "data/work", "rows_loaded": 3000,
            "cap": {"lgb_train": 100, "lgb_test": 50, "spark_train": 100,
                    "spark_test": 50, "gru_train": 100, "gru_test": 50},
            "seed": 42, "split": {"protocol": "May trains, June validates, July tests."},
            "features_sets": {"A": ["speed"], "E": ["speed", "shiptype"]},
            "fill_stats": {"fit_month": 5, "fit_rows": 100,
                           "inference_rule": "medians on May only"},
            "lgb_params": {"n_estimators": 300, "learning_rate": 0.05},
            "spark_gbt_params": {"maxDepth": 5, "maxIter": 50, "lossType": "absolute"},
            "gru_params": {"window": 10, "hidden": 128, "layers": 2},
        },
        "baselines": [
            {"horizon": "p900", "horizon_min": 15, "method": "stay", "n": 50,
             "mae": 0.9876, "rmse": 2.0, "moving_n": 20, "moving_mae": 3.1,
             "berthed_n": 30, "berthed_mae": 0.09},
            {"horizon": "p900", "horizon_min": 15, "method": "dr", "n": 50,
             "mae": 0.8123, "rmse": 2.4, "moving_n": 20, "moving_mae": 2.8,
             "berthed_n": 30, "berthed_mae": 0.11},
        ],
        "ablation": {
            "lightgbm": [
                {"horizon": "p900", "horizon_min": 15, "set": s, "n_features": 1,
                 "n_train": 100, "n_test": 50, "mae": mae, "rmse": 1.0,
                 "moving_mae": mae + 1.0, "berthed_mae": 0.1}
                for s, mae in [("A", 0.6123), ("B", 0.6011), ("C", 0.5511),
                               ("D", 0.6099), ("E", 0.5123)]
            ],
            "spark_gbt": [
                {"horizon": "p900", "horizon_min": 15, "set": s, "n_features": 1,
                 "n_train": 100, "n_test": 50, "mae": mae, "rmse": 1.1,
                 "moving_mae": mae + 1.1, "berthed_mae": 0.12}
                for s, mae in [("A", 0.7023), ("E", 0.6023)]
            ],
        },
        "bootstrap": [
            {"horizon": "p900", "horizon_min": 15, "delta_km": 0.1111,
             "ci_low": 0.0211, "ci_high": 0.2011, "verdict": "E better (95% CI)",
             "all_rows": {"delta_km": 0.1000, "ci_low": 0.01, "ci_high": 0.19,
                          "verdict": "E better (95% CI)"}},
        ],
        "gru": [
            {"horizon": "p900", "horizon_min": 15, "variant": "ais_only", "n": 50,
             "train_rows": 100, "epochs": 3, "seconds": 1.5, "mae": 0.7123,
             "rmse": 1.2, "moving_mae": 1.7, "berthed_mae": 0.13, "device": "cpu",
             "amp_bf16": False},
            {"horizon": "p900", "horizon_min": 15, "variant": "context", "n": 50,
             "train_rows": 100, "epochs": 4, "seconds": 1.8, "mae": 0.6923,
             "rmse": 1.1, "moving_mae": 1.6, "berthed_mae": 0.12, "device": "cpu",
             "amp_bf16": False},
        ],
        "subgroups": [
            {"horizon": "p900", "horizon_min": 15, "group": "all rows", "n": 50,
             "mae_a": 0.6123, "mae_e": 0.5123, "delta_pct": 16.3},
            {"horizon": "p900", "horizon_min": 15, "group": "harbour (0,1]", "n": 20,
             "mae_a": 0.4, "mae_e": 0.2, "delta_pct": 50.0},
        ],
        "comparison": {"note": ""},
        "validation": {
            "tuning": {"ridge": {"model": "ridge", "feature_set": "E",
                                 "horizon": "p1800", "horizon_min": 30,
                                 "train_rows": 100, "val_rows": 50,
                                 "grid": [{"alpha": 1.0, "val_mae": 2.0},
                                          {"alpha": 10.0, "val_mae": 1.5}],
                                 "chosen": {"alpha": 10.0}, "chosen_val_mae": 1.5}},
            "families": [
                {"horizon": "p900", "horizon_min": 15, "model": "lightgbm", "set": "A",
                 "n_train": 100, "n_val": 50, "mae": 0.40, "rmse": 0.9,
                 "moving_mae": 1.0, "berthed_mae": 0.2},
            ],
            "deep_learning": [
                {"horizon": "p900", "horizon_min": 15, "model": "gru", "variant": "context",
                 "target_mode": "residual", "best_epoch": 3, "validation_mae": 0.55,
                 "validation_moving_mae": 1.2, "val_loss": 0.3},
            ],
            "selection": {
                "p900": {"horizon": "p900", "horizon_min": 15,
                         "selected": {"model": "lightgbm", "set": "A",
                                      "validation_mae": 0.40, "july_mae": 0.6123,
                                      "july_moving_mae": 1.6},
                         "runner_up": {"model": "ridge", "set": "E",
                                       "validation_mae": 0.45},
                         "reason": "Lowest June validation MAE among 2 candidates."},
            },
        },
        "dl": [
            {"horizon": "p900", "horizon_min": 15, "model": "gru", "variant": "ais_only",
             "target_mode": "residual", "feature_set": "seq", "seed": 42,
             "n": 50, "train_rows": 100, "epochs": 3, "seconds": 1.0,
             "mae": 0.72, "rmse": 1.2, "moving_mae": 1.7, "berthed_mae": 0.13,
             "validation_mae": 0.60, "validation_moving_mae": 1.3,
             "device": "cpu", "amp_bf16": False},
            {"horizon": "p900", "horizon_min": 15, "model": "gru", "variant": "context",
             "target_mode": "residual", "feature_set": "seq", "seed": 42,
             "n": 50, "train_rows": 100, "epochs": 4, "seconds": 1.2,
             "mae": 0.69, "rmse": 1.1, "moving_mae": 1.6, "berthed_mae": 0.12,
             "validation_mae": 0.55, "validation_moving_mae": 1.2,
             "device": "cpu", "amp_bf16": False},
        ],
        "feature_importance_E": {
            "p900": {"speed": 0.40, "course": 0.10, "dist_nearest_harbour_km": 0.08},
        },
    }
    _write_json(rdir / "metrics_trajectory.json", metrics)

    events = {
        "classes": ["STOP", "CHANGE_IN_SPEED", "SLOW_MOTION"],
        "gap_note": "No GAP_START annotations exist; GAP dropped.",
        "census": {"full_annotations": {"STOP_START": 10, "STOP_END": 9}},
        "prevalence": {"STOP": {"train": 0.3, "test": 0.34, "train_pos": 30,
                                "test_pos": 17, "test_pct": 34.0}},
        "label_window_s": 600,
        "split": {"train": [5, 6], "test": [7]},
        "universe": "cleaned dynamic messages",
        "message_source": "data/work",
        "models": [
            {"class": "STOP", "model": "logreg", "prevalence": 0.34,
             "precision": 0.344, "recall": 0.496, "f1": 0.406, "pr_auc": 0.342,
             "pr_auc_baseline": 0.341},
            {"class": "STOP", "model": "rf", "prevalence": 0.34,
             "precision": 0.353, "recall": 0.415, "f1": 0.382, "pr_auc": 0.354,
             "pr_auc_baseline": 0.341},
        ],
        "macro_f1": {"always_no": 0.0, "logreg": 0.406, "rf": 0.382},
        "notes": "PR-AUC barely exceeds prevalence (null result).",
    }
    _write_json(rdir / "events.json", events)

    anomalies = {
        "messages_scored": 1000,
        "model": "set E, p3600 (LightGBM, July test; MAE 1.25 km)",
        "top_error_tail": {"n": 100, "err_min_km": 2.5},
        "isolation_forest": {"contamination": 0.005, "n_flagged": 5,
                             "n_estimators": 200, "features": ["speed", "dt_prev"],
                             "random_state": 42},
        "overlap_top_with_if": 4, "overlap_pct_of_tail": 4.0, "enrichment": 8.0,
        "inspection_30": [
            {"time_utc": "07-05 10:00", "vessel_id": "abcdef123456", "shiptype": 70,
             "speed": 5.0, "err_km": 9.5, "moved_km": 3.0, "implied_kn": 12.0,
             "dt_prev": 10.0, "dspeed": 1.0, "dist_nearest_harbour_km": 0.8,
             "nearest_harbour": "Piraeus", "in_territorial_waters": True,
             "lat": 37.9, "lon": 23.6, "pred_lat": 37.91, "pred_lon": 23.61},
        ],
        "plausible_flags": {"n_with_implied_speed_gt_60kn": 1,
                            "n_near_harbour_lt_3km": 27, "n_with_speed_gt_0_5": 30},
        "clustering": {
            "stop_points": 500, "ks": [4, 6], "silhouette_by_k": {"4": 0.65, "6": 0.67},
            "best_k": 6, "best_silhouette": 0.67,
            "clusters": [
                {"cluster": 0, "n": 300, "vessels": 8, "lat": 37.94, "lon": 23.62,
                 "share_pct": 60.0},
                {"cluster": 1, "n": 200, "vessels": 5, "lat": 37.90, "lon": 23.55,
                 "share_pct": 40.0},
            ],
        },
    }
    _write_json(rdir / "anomalies.json", anomalies)

    scaling = {
        "workload": "count, filter, groupby on Parquet",
        "dataset_rows": [1000, 2000],
        "results": [
            {"engine": "duckdb", "rows": 2000, "cores": 1, "stage": "count", "seconds": 0.02},
            {"engine": "duckdb", "rows": 2000, "cores": 1, "stage": "filter", "seconds": 0.03},
            {"engine": "duckdb", "rows": 2000, "cores": 1, "stage": "groupby", "seconds": 0.05},
            {"engine": "duckdb", "rows": 2000, "cores": 2, "stage": "count", "seconds": 0.02},
            {"engine": "spark", "rows": 2000, "cores": 1, "stage": "count", "seconds": 0.5},
            {"engine": "spark", "rows": 2000, "cores": 2, "stage": "count", "seconds": 0.4},
            {"engine": "spark", "rows": 2000, "cores": 2, "stage": "groupby", "seconds": 0.9},
        ],
        "repetitions": 3,
        "session_start_seconds": {"1": 2.0, "2": 2.1},
        "duckdb_version": "1.0", "spark_version": "4.3.0",
        "engine_total_seconds": {"duckdb": 0.2, "spark": 4.0},
        "notes": "Median of reps; startup excluded.",
    }
    _write_json(rdir / "scaling.json", scaling)

    _write_json(rdir / "setup-benchmark.json", {
        "summary": {"python": "3.12.16", "pandas_load_s": 0.2,
                    "duckdb_groupby_s": 0.02, "spark_groupby_s": 1.0,
                    "spark_read_count_s": 2.2, "ram_stress_s": 0.9,
                    "cpu_gflops": 495.5,
                    "gpu": {"fp32/tf32": {"ms": 12.3, "gflops": 11000.0}}},
        "dataset": {"rows": 3000, "vessels": 10, "segments": 40},
    })
    (rdir / "model-summary.md").write_text("# Summary\n\nSynthetic summary.\n", encoding="utf-8")


class TestFormatting(unittest.TestCase):
    def test_fmt_helpers(self):
        self.assertEqual(report.fmt(None), "—")
        self.assertEqual(report.fmt(float("nan")), "—")
        self.assertEqual(report.fmt("bad"), "—")
        self.assertEqual(report.fmt(1.23456, 2), "1.23")
        self.assertEqual(report.fmt(0, 4), "0.0000")
        self.assertEqual(report.fmt_int(1427200), "1,427,200")
        self.assertEqual(report.fmt_int(None), "—")
        self.assertEqual(report.fmt_pct(12.34), "12.3%")
        self.assertEqual(report.fmt_signed(0.12345), "+0.1235")
        self.assertEqual(report.fmt_signed(-0.5, 1), "-0.5")

    def test_md_table(self):
        md = report.md_table(["A", "B"], [[1, "x|y"], [2, "z"]])
        self.assertIn("| A | B |", md)
        self.assertIn("|---|---|", md)
        self.assertIn("x\\|y", md)

    def test_stage_and_row_helpers(self):
        pipe = {"stages": {"clean": {"rows_out": 5}}}
        self.assertEqual(report._stage(pipe, "clean")["rows_out"], 5)
        self.assertEqual(report._stage(pipe, "missing"), {})
        self.assertEqual(report._stage(None, "clean"), {})
        rows = [{"a": 1, "b": "x"}, {"a": 1, "b": "y"}]
        self.assertEqual(report._row(rows, a=1, b="y"), {"a": 1, "b": "y"})
        self.assertIsNone(report._row(rows, a=2))


class TestIO(unittest.TestCase):
    def test_load_json_missing_and_corrupt(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            self.assertIsNone(report.load_json(p / "nope.json"))
            (p / "bad.json").write_text("{not json", encoding="utf-8")
            self.assertIsNone(report.load_json(p / "bad.json"))
            (p / "list.json").write_text("[1,2,3]", encoding="utf-8")
            self.assertIsNone(report.load_json(p / "list.json"))
            (p / "ok.json").write_text('{"a": 1}', encoding="utf-8")
            self.assertEqual(report.load_json(p / "ok.json"), {"a": 1})

    def test_load_reports_empty(self):
        with tempfile.TemporaryDirectory() as tmp:
            reports = report.load_reports(tmp)
            for key in ("pipeline", "metrics", "events", "anomalies", "scaling", "setup"):
                self.assertIsNone(reports[key])
            self.assertIsNone(reports["model_summary"])
            self.assertIn("pipeline.json", reports["missing"])
            self.assertIn("model-summary.md", reports["missing"])

    def test_find_root_uses_pyproject(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "pyproject.toml").write_text("[project]\nname='x'\n", encoding="utf-8")
            sub = root / "a" / "b"
            sub.mkdir(parents=True)
            old = os.environ.pop("AIS_ROOT", None)
            try:
                self.assertEqual(report.find_root(sub), root.resolve())
            finally:
                if old is not None:
                    os.environ["AIS_ROOT"] = old


class TestMissingArtifacts(unittest.TestCase):
    def test_report_md_graceful_with_no_reports(self):
        with tempfile.TemporaryDirectory() as tmp:
            reports = report.load_reports(tmp)
            figs = {k: None for k in (
                "architecture", "monthly", "ablation", "baselines", "gru",
                "events", "anomalies", "scaling")}
            md = report.build_report_md(reports, figs)
            for heading in [
                "## Abstract", "## 1. Introduction", "## 2. Related work",
                "## 3. Data", "## 4. System architecture", "## 5. Methodology",
                "## 6. Results", "## 7. Discussion", "## 8. Limitations",
                "## 9. Ethics", "## 10. Reproducibility", "## 11. Conclusion",
                "## References", "## Appendix A",
            ]:
                self.assertIn(heading, md)
            self.assertIn("pending", md.lower())
            self.assertIn("5.1 Collection and verification", md)
            self.assertIn("5.3 Spark cleaning", md)
            self.assertIn("6.7 Movement-event classification", md)

    def test_dashboard_graceful_with_no_reports(self):
        with tempfile.TemporaryDirectory() as tmp:
            reports = report.load_reports(tmp)
            figs = {k: None for k in (
                "architecture", "monthly", "ablation", "baselines", "gru",
                "events", "anomalies", "scaling")}
            doc = report.build_dashboard_html(reports, figs, Path(tmp))
            self.assertTrue(doc.startswith("<!DOCTYPE html>"))
            self.assertIn("pending", doc.lower())
            self.assertIn("NIST", doc)
            self.assertNotIn("<script", doc)
            self.assertNotIn("<link", doc)
            self.assertNotIn('src="http', doc)

    def test_generate_empty_root_writes_core_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "pyproject.toml").write_text("[project]\nname='x'\n", encoding="utf-8")
            result = report.generate(root)
            self.assertTrue((root / "docs" / "report.md").is_file())
            self.assertTrue((root / "docs" / "dashboard.html").is_file())
            self.assertTrue((root / "docs" / "figures" / "architecture-nist.png").is_file())
            self.assertIn("pipeline.json", result["reports_missing"])
            self.assertIn("architecture", result["figures"])
            md = (root / "docs" / "report.md").read_text(encoding="utf-8")
            self.assertIn("pending", md.lower())


class TestSyntheticReports(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        (self.root / "pyproject.toml").write_text("[project]\nname='x'\n", encoding="utf-8")
        _synthetic_files(self.root)
        self.reports = report.load_reports(self.root)

    def tearDown(self):
        self._tmp.cleanup()

    def test_load_reports_reads_all(self):
        self.assertEqual(self.reports["missing"], [])
        self.assertIsNotNone(self.reports["pipeline"])
        self.assertEqual(self.reports["metrics"]["baselines"][0]["mae"], 0.9876)
        self.assertIn("Synthetic summary", self.reports["model_summary"])

    def test_report_contains_synthetic_numbers(self):
        figs = {k: None for k in (
            "architecture", "monthly", "ablation", "baselines", "gru",
            "events", "anomalies", "scaling")}
        md = report.build_report_md(self.reports, figs)
        self.assertIn("0.9876", md)          # baseline MAE
        self.assertIn("0.6123", md)          # LightGBM A MAE
        self.assertIn("0.7023", md)          # Spark GBT A MAE
        self.assertIn("E better (95% CI)", md)
        self.assertIn("0.7200", md)          # DL GRU ais_only July MAE
        self.assertIn("0.6900", md)          # DL GRU context July MAE
        self.assertIn("16.3", md)            # subgroup delta
        self.assertIn("harbour (0,1]", md)
        self.assertIn("PR-AUC barely exceeds prevalence", md)
        self.assertIn("4.0%", md)            # overlap pct of tail
        self.assertIn("8.00", md)            # enrichment
        self.assertIn("0.020", md)           # DuckDB count at 2000 rows
        self.assertIn("3,381,824", md)       # corpus fact, not from fixture
        self.assertIn("| 15 | A | 1 | 100 | 50 | 0.6123 |", md)
        self.assertNotIn("reports/metrics_trajectory.json` not generated", md)

    def test_headline_numbers(self):
        kpi = report.headline_numbers(self.reports)
        self.assertEqual(kpi["rows"], 3000)
        self.assertEqual(kpi["vessels"], 10)
        self.assertEqual(kpi["segments"], 40)
        self.assertAlmostEqual(kpi["best_mae"], 0.5123)
        self.assertIn("LightGBM set E", kpi["best_label"])
        self.assertAlmostEqual(kpi["enrichment"], 8.0)
        self.assertEqual(kpi["scaling_rows"], 2000)

    def test_dashboard_with_synthetic_reports(self):
        figs = {k: None for k in (
            "architecture", "monthly", "ablation", "baselines", "gru",
            "events", "anomalies", "scaling")}
        doc = report.build_dashboard_html(self.reports, figs, Path(self._tmp.name))
        self.assertIn("3,000", doc)          # fused rows KPI
        self.assertIn("0.5123", doc)         # best MAE KPI
        self.assertIn("Feature-set ablation", doc)
        self.assertIn("Movement-event classification", doc)
        self.assertIn("Spark vs DuckDB", doc)
        self.assertIn("NIST", doc)
        self.assertNotIn("<script", doc)
        self.assertNotIn('src="http', doc)

    def test_generate_creates_all_figures_and_outputs(self):
        result = report.generate(self.root)
        figdir = self.root / "docs" / "figures"
        for name in ["architecture-nist.png", "pipeline-monthly.png", "ablation.png",
                     "baselines.png", "gru-comparison.png", "dl-comparison.png",
                     "feature-importance.png", "validation-vs-test.png",
                     "events-pr-auc.png", "anomalies.png", "scaling.png"]:
            self.assertTrue((figdir / name).is_file(), name)
            self.assertGreater((figdir / name).stat().st_size, 1000, name)
        md = (self.root / "docs" / "report.md").read_text(encoding="utf-8")
        self.assertIn("figures/architecture-nist.png", md)
        self.assertIn("figures/ablation.png", md)
        self.assertIn("## 6. Results", md)
        self.assertNotIn("_LightGBM ablation pending._", md)
        self.assertNotIn("_Anomaly results pending", md)
        html_doc = (self.root / "docs" / "dashboard.html").read_text(encoding="utf-8")
        self.assertIn('src="data:image/png;base64,', html_doc)
        self.assertNotIn('src="http', html_doc)
        self.assertIn("0.5123", html_doc)
        self.assertEqual(result["reports_missing"], [])
        self.assertEqual(result["figures_missing"], [])


if __name__ == "__main__":
    unittest.main()
