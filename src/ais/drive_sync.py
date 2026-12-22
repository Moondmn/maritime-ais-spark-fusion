"""Incremental Google Drive mirroring for completed ETL month partitions."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

from ais.logging_utils import get_logger

log = get_logger(__name__)


def sync_v2_month_to_drive(result: dict, report_path: Path) -> None:
    """Mirror a completed month partition and pipeline report to Drive when configured."""
    sync_root = os.environ.get("AIS_DRIVE_SYNC_ROOT")
    if not sync_root:
        return
    from ais.config import WORK_V2_RESAMPLED

    root = Path(sync_root)
    part_dir = Path(result["output_dir"])
    rel = (
        part_dir.relative_to(WORK_V2_RESAMPLED)
        if part_dir.is_relative_to(WORK_V2_RESAMPLED)
        else Path(part_dir.name)
    )
    dst = root / "data" / "work" / "resampled" / rel
    try:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(part_dir, dst, dirs_exist_ok=True)
        report_dst = root / "reports" / "pipeline.json"
        report_dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(report_path, report_dst)
        log.info("[etl_v2] synced %s -> %s and %s", result["label"], dst, report_dst)
    except Exception as exc:  # noqa: BLE001
        log.warning("[etl_v2] Drive sync failed for %s: %s", result["label"], exc)
