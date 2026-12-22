"""CLI orchestrator for the multi-season / multi-year Piraeus AIS experiments.

Stage implementations live in :mod:`ais.stages`. Each stage is resumable and
writes frozen JSON artifacts under ``reports/``.

Usage:
    PYTHONPATH=src uv run python -m ais.run_experiments --profile dev_local --stage all
    PYTHONPATH=src uv run python -m ais.run_experiments --profile full_16m --stage all
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

_SRC = Path(__file__).resolve().parents[1]
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from ais import config as C  # noqa: E402
from ais import stages as ST  # noqa: E402
from ais.logging_utils import get_logger  # noqa: E402

log = get_logger(__name__)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="AIS experiment runner")
    parser.add_argument("--profile", default="dev_local", choices=list(C.PROFILES.keys()))
    parser.add_argument("--stage", default="all", choices=["all", *ST.STAGES_V2])
    parser.add_argument("--skip-spark", action="store_true")
    parser.add_argument("--fresh", action="store_true")
    parser.add_argument(
        "--master",
        default=None,
        help="Spark master override (default: AIS_SPARK_MASTER or local[8])",
    )
    parser.add_argument(
        "--driver-memory",
        default=None,
        help="Spark driver memory override (default: AIS_SPARK_DRIVER_MEMORY or 4g)",
    )
    args = parser.parse_args(argv)

    root = C.ROOT
    reports_dir = C.REPORTS
    pred_dir = reports_dir / "predictions"
    reports_dir.mkdir(parents=True, exist_ok=True)
    pred_dir.mkdir(parents=True, exist_ok=True)

    metrics = ST.load_or_init_metrics(reports_dir, args.profile, fresh=args.fresh)
    stages = list(ST.STAGES_V2) if args.stage == "all" else [args.stage]

    t0 = time.perf_counter()
    for st in stages:
        if st == "baselines":
            ST.stage_baselines(root, reports_dir, args.profile, metrics)
        elif st == "ml":
            ST.stage_ml(
                root, reports_dir, pred_dir, args.profile, metrics,
                skip_spark=args.skip_spark,
                master=args.master,
                driver_memory=args.driver_memory,
            )
        elif st == "dl":
            ST.stage_dl(root, reports_dir, pred_dir, args.profile, metrics)
        elif st == "bootstrap":
            ST.stage_bootstrap(root, reports_dir, pred_dir, args.profile, metrics)
        elif st == "events":
            ST.stage_events(
                root, reports_dir, args.profile,
                master=args.master,
                driver_memory=args.driver_memory,
            )
        elif st == "scaling":
            ST.stage_scaling(root, reports_dir, args.profile)
        elif st == "summary":
            ST.stage_summary(reports_dir, args.profile)

    log.info(
        "[run_experiments_v2] completed stages=%s profile=%s in %.1fs",
        stages, args.profile, time.perf_counter() - t0,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
