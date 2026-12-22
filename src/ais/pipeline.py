"""CLI orchestrator for the out-of-core per-month Spark AIS pipeline.

Runs zip extraction -> Spark cleaning (null-safe speed + empirical teleport
filter + full 64-hex segment_id) -> Spark fusion (weather + geo + static) ->
Spark ``applyInPandas`` 3-minute uniform resampling -> ZSTD Parquet under
``data/work/resampled/year=YYYY/month=MM/`` and writes ``reports/pipeline.json``.

Invocation:

    PYTHONPATH=src uv run python -m ais.pipeline --profile full_16m --resume
    PYTHONPATH=src uv run python -m ais.pipeline --profile dev_local --resume
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ais import config  # noqa: E402
from ais import data_pipeline as dp  # noqa: E402
from ais.logging_utils import get_logger  # noqa: E402

log = get_logger(__name__)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="AIS out-of-core per-month Spark ETL pipeline"
    )
    parser.add_argument(
        "--profile",
        default="full_16m",
        choices=list(config.PROFILES.keys()),
        help="ETL month profile to run (default: full_16m)",
    )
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
    parser.add_argument(
        "--resume",
        action="store_true",
        help="skip months already recorded as complete with an existing artifact",
    )
    args = parser.parse_args(argv)

    report = dp.run_v2_pipeline(
        profile=args.profile,
        resume=args.resume,
        master=args.master,
        driver_memory=args.driver_memory,
    )
    ok = bool(report.get("totals", {}).get("all_checks_ok"))
    log.info(
        "pipeline complete: profile=%s months=%s/%s resampled=%s all_checks_ok=%s",
        args.profile, report.get("months_completed"), report.get("months_expected"),
        f"{report.get('totals', {}).get('resampled_rows'):,}", ok,
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
