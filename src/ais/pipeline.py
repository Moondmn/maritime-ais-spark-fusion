"""CLI orchestrator for the AIS core data pipeline.

Stages: verify -> subset -> clean -> fuse -> samples.  Every stage is
deterministic and offline; ``reports/pipeline.json`` records stage statistics,
row reconciliation, timings, checks, raw checksums and NIST activity tags.

Invocation (either form works from the project root or anywhere):

    PYTHONPATH=src uv run python -m ais.pipeline --stage all
    uv run python src/ais/pipeline.py --stage all

    # single stage (rebuilds that stage; other recorded stages are preserved)
    PYTHONPATH=src uv run python -m ais.pipeline --stage fuse
    uv run python src/ais/pipeline.py --stage verify

    # skip stages already recorded as complete with their artifact present
    uv run python src/ais/pipeline.py --stage all --resume

Outputs default under the discovered project root (override with AIS_ROOT):
    data/work/raw/subset.parquet
    data/work/clean/clean.parquet
    data/work/fused/fused.parquet
    data/work/samples/samples.parquet
    reports/pipeline.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

# Support both `python -m ais.pipeline` (PYTHONPATH=src) and direct path.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ais import config  # noqa: E402
from ais import data_pipeline as dp  # noqa: E402

STAGES = ("verify", "subset", "clean", "fuse", "samples")
STAGE_FUNCS = {
    "verify": dp.run_verify,
    "subset": dp.run_subset,
    "clean": dp.run_clean,
    "fuse": dp.run_fuse,
    "samples": dp.run_samples,
}
ARTIFACTS = {
    "subset": config.SUBSET_PATH,
    "clean": config.CLEAN_PATH,
    "fuse": config.FUSED_PATH,
    "samples": config.samples_path(),
}

NIST_ACTIVITY_TAGS = {
    "framework": "NIST Big Data Reference Architecture (NIST SP 1500-6r2)",
    "by_stage": {
        "verify": ["Data Provider", "Security and Privacy", "Management"],
        "subset": ["Data Provider", "Collection", "Curation"],
        "clean": ["Data Curation", "Data Preparation", "Quality"],
        "fuse": ["Data Integration", "Data Fusion", "Enrichment"],
        "samples": ["Analytics", "Feature Engineering", "Modeling Preparation"],
    },
    "roles": {
        "System Orchestrator": "src/ais/pipeline.py (ordered stages, --resume, JSON report)",
        "Data Provider": "raw Zenodo archives + cached _zenodo_manifest.json + DuckDB subset",
        "Application Provider": "src/ais/data_pipeline.py stage modules",
        "Framework Provider": "PySpark local[4] 3g shuffle=8, DuckDB, pandas/pyarrow/numpy",
        "Data Consumer": "data/work/*.parquet artifacts + reports/pipeline.json",
        "Security and Privacy": "offline cached manifest, MD5 verification, raw data untouched, anonymized ids",
        "Management": "row reconciliation, match rates, leakage checks, checksums, timings",
    },
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _json_default(value):
    import numpy as np

    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    return str(value)


def _report_path() -> Path:
    return config.REPORTS / "pipeline.json"


def _load_report(path: Path) -> dict:
    if path.is_file():
        try:
            data = json.loads(path.read_text())
            if isinstance(data, dict):
                return data
        except (json.JSONDecodeError, OSError):
            pass
    return {}


def _write_report(path: Path, report: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(report, indent=2, default=_json_default) + "\n")
    tmp.replace(path)


def _artifact_ok(name: str) -> bool:
    if name == "verify":
        return True
    path = ARTIFACTS[name]
    return path.is_file() and path.stat().st_size > 0


def _is_resumable(name: str, report: dict) -> bool:
    entry = report.get("stages", {}).get(name, {})
    if entry.get("status") != "completed":
        return False
    if name == "verify":
        return bool(entry.get("all_md5_match") and entry.get("all_ok"))
    return _artifact_ok(name)


def _refresh_summary(report: dict) -> None:
    stages = report.get("stages", {})

    raw_checksums = {}
    verify = stages.get("verify")
    if isinstance(verify, dict):
        for item in verify.get("files", []):
            raw_checksums[item["key"]] = {
                "md5": item.get("md5"),
                "expected_md5": item.get("expected_md5"),
                "md5_ok": item.get("md5_ok"),
                "size_bytes": item.get("size_bytes"),
                "expected_size": item.get("expected_size"),
                "size_ok": item.get("size_ok"),
            }
    report["raw_checksums"] = raw_checksums

    timings = {
        name: stages[name].get("timing_s")
        for name in STAGES
        if isinstance(stages.get(name), dict) and stages[name].get("timing_s") is not None
    }
    report["timings_s"] = timings
    report["total_timing_s"] = round(sum(timings.values()), 3) if timings else None

    reconciliation = {
        name: stages[name].get("reconciliation")
        for name in STAGES
        if isinstance(stages.get(name), dict) and stages[name].get("reconciliation") is not None
    }
    report["row_reconciliation"] = reconciliation

    checks = {}
    if isinstance(verify, dict):
        checks["verify"] = {
            "all_md5_match": bool(verify.get("all_md5_match")),
            "all_ok": bool(verify.get("all_ok")),
            "checked": verify.get("checked"),
        }
    for name in ("subset", "clean", "fuse", "samples"):
        if isinstance(stages.get(name), dict):
            entry = dict(stages[name].get("checks", {}))
            if name == "samples":
                entry["coverage"] = stages[name].get("coverage")
                entry["leakage_checks"] = stages[name].get("leakage_checks")
                entry["feature_leakage_checks"] = stages[name].get(
                    "feature_leakage_checks"
                )
            checks[name] = entry
    report["checks"] = checks

    if isinstance(stages.get("samples"), dict):
        report["rows"] = {
            "subset": stages.get("subset", {}).get("rows_out"),
            "clean": stages.get("clean", {}).get("rows_out"),
            "fused": stages.get("fuse", {}).get("rows_out"),
            "samples": stages["samples"].get("rows_out"),
        }
    report["completed_stages"] = [s for s in STAGES if _is_resumable(s, report)]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="AIS core data pipeline: v2 out-of-core per-month Spark ETL (or legacy v1)"
    )
    parser.add_argument(
        "--profile",
        default=None,
        choices=list(config.PROFILES.keys()),
        help="run v2 out-of-core per-month Spark ETL for the given profile (e.g. dev_local, full_16m)",
    )
    parser.add_argument(
        "--master",
        default="local[8]",
        help="Spark master for v2 ETL (default: local[8])",
    )
    parser.add_argument(
        "--driver-memory",
        default="4g",
        help="Spark driver memory for v2 ETL (default: 4g)",
    )
    parser.add_argument(
        "--stage",
        default="all",
        choices=["all", *STAGES],
        help="stage to run (default: all)",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="skip stages/months already recorded as complete with an existing artifact",
    )
    args = parser.parse_args(argv)

    if args.profile is not None:
        report = dp.run_v2_pipeline(
            profile=args.profile,
            resume=args.resume,
            master=args.master,
            driver_memory=args.driver_memory,
        )
        ok = bool(report.get("totals", {}).get("all_checks_ok"))
        print(
            f"v2 pipeline complete: profile={args.profile} "
            f"months={report.get('months_completed')}/{report.get('months_expected')} "
            f"resampled={report.get('totals', {}).get('resampled_rows'):,} "
            f"all_checks_ok={ok}",
            flush=True,
        )
        return 0 if ok else 1

    config.REPORTS.mkdir(parents=True, exist_ok=True)
    config.WORK.mkdir(parents=True, exist_ok=True)
    report_path = _report_path()
    report = _load_report(report_path)
    report.setdefault("stages", {})
    report["project"] = {
        "title": (
            "Scalable Maritime Data Fusion, Vessel Trajectory Prediction and "
            "Behaviour Analytics Using Apache Spark"
        ),
        "root": str(config.ROOT),
        "python": sys.version.split()[0],
    }
    report["config"] = {
        "year": config.YEAR,
        "guide_days": {str(k): list(v) for k, v in config.GUIDE_DAYS.items()},
        "bbox": config.BBOX,
        "segment_gap_s": config.SEGMENT_GAP_S,
        "min_segment_msgs": config.MIN_SEGMENT_MSGS,
        "horizons_s": list(config.HORIZONS_S),
        "horizon_labels": config.HORIZON_LABELS,
        "speed_cap_kn": config.SPEED_CAP_KN,
        "seed": config.SEED,
        "target_tolerance_ms": config.TARGET_TOLERANCE_MS,
        "gfs_tolerance_s": config.GFS_TOLERANCE_S,
        "gfs_tolerance_direction": "backward-only (at or before message; never future)",
        "spark": {
            "master": "local[4]",
            "driver_memory": "3g",
            "shuffle_partitions": 8,
            "ui_enabled": False,
        },
        "feature_sets": config.SETS,
    }
    report["nist_activity_tags"] = NIST_ACTIVITY_TAGS
    report["artifacts"] = {
        "subset": str(config.SUBSET_PATH),
        "clean": str(config.CLEAN_PATH),
        "fused": str(config.FUSED_PATH),
        "samples": str(config.samples_path()),
        "report": str(report_path),
    }
    report["generated_at"] = _utc_now()
    report["updated_at"] = report["generated_at"]

    selected = list(STAGES) if args.stage == "all" else [args.stage]
    failed = False
    for name in selected:
        if args.resume and _is_resumable(name, report):
            print(f"=== stage {name}: complete, skipped (--resume) ===", flush=True)
            continue

        print(f"=== stage {name} ===", flush=True)
        started = time.perf_counter()
        try:
            result = STAGE_FUNCS[name]()
        except Exception as exc:  # keep a trace in the report even on failure
            elapsed = round(time.perf_counter() - started, 3)
            report["stages"][name] = {
                "stage": name,
                "status": "failed",
                "timing_s": elapsed,
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(limit=12),
                "failed_at": _utc_now(),
            }
            report["updated_at"] = _utc_now()
            _refresh_summary(report)
            _write_report(report_path, report)
            print(f"stage {name} FAILED in {elapsed:.1f}s: {exc}", flush=True)
            raise
        elapsed = round(time.perf_counter() - started, 3)
        result = dict(result)
        result["status"] = "completed"
        result["timing_s"] = elapsed
        result["completed_at"] = _utc_now()
        # Prefer orchestrator wall time; keep stage-internal elapsed separately.
        result["stage_elapsed_s"] = result.pop("elapsed_s", None)
        report["stages"][name] = result
        report["updated_at"] = _utc_now()
        _refresh_summary(report)
        _write_report(report_path, report)
        print(f"=== stage {name} completed in {elapsed:.1f}s ===", flush=True)

        key_numbers = {}
        if name == "subset":
            key_numbers = {
                "rows_out": result.get("rows_out"),
                "vessels": result.get("vessels"),
                "drift": result.get("comparison", {}).get("drift_rows_total"),
            }
        elif name == "clean":
            key_numbers = {
                "rows_in": result.get("rows_in"),
                "rows_out": result.get("rows_out"),
                "rules": result.get("rules"),
                "drift": result.get("comparison", {}).get("drift"),
            }
        elif name == "fuse":
            key_numbers = {
                "rows_out": result.get("rows_out"),
                "joins": [
                    {"join": j.get("join"), "matched_pct": j.get("matched_pct")}
                    for j in result.get("joins", [])
                ],
            }
        elif name == "samples":
            key_numbers = {
                "rows_out": result.get("rows_out"),
                "coverage": result.get("coverage"),
                "leakage_checks": result.get("leakage_checks"),
            }
        elif name == "verify":
            key_numbers = {
                "checked": result.get("checked"),
                "all_md5_match": result.get("all_md5_match"),
                "all_ok": result.get("all_ok"),
            }
        print(json.dumps(key_numbers, indent=2, default=_json_default), flush=True)

        if name == "verify" and not (result.get("all_md5_match") and result.get("all_ok")):
            failed = True
            raise SystemExit("raw zip verification failed; see reports/pipeline.json")

    report["updated_at"] = _utc_now()
    _refresh_summary(report)
    _write_report(report_path, report)
    print(
        f"pipeline complete: stages={report.get('completed_stages')} "
        f"report={report_path}",
        flush=True,
    )
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
