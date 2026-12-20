"""Core data pipeline stages for the AIS project.

Stages (all deterministic, offline, resumable through ``ais.pipeline``):

1. ``verify``  - MD5/size check the seven raw Zenodo zips against the cached
   ``data/raw/_zenodo_manifest.json``.
2. ``subset``  - extract only the needed 2017 monthly CSVs from the raw year
   zip and use DuckDB to select whole consecutive days (May 10-11, Jun 5-6,
   Jul 5-6) into ``data/work/raw/subset.parquet`` (ZSTD).
3. ``clean``   - PySpark local[4]: deduplicate on ``(t, vessel_id)``, enforce
   the study bounding box, cap speed at 60 kn (counted, not dropped), and
   segment each vessel on gaps > 600 s, dropping segments under 5 messages.
4. ``fuse``    - PySpark joins: static vessel metadata, geography (nearest of
   21 harbours via haversine + territorial-waters polygon), and GFS weather
   matched to the nearest weather grid point (3-D unit-sphere KDTree) with a
   backward-only as-of join (latest record at or before the message, within
   the 3 h GFS tolerance; never a future record).  Row count is preserved.
5. ``samples`` - trailing-only segment features, dead-reckoning extrapolation,
   and forward future-position targets with dead-reckoning residuals.  Rows
   without a future target are kept with null target values.

All artefacts live under ``data/work``; orchestrator statistics and checks are
written to ``reports/pipeline.json`` by :mod:`ais.pipeline`.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from ais.config import (
    BBOX,
    CLEAN_PATH,
    EXTERNAL,
    FUSED_PATH,
    GFS_TOLERANCE_MS,
    GFS_TOLERANCE_S,
    GUIDE_DAYS,
    HORIZONS_S,
    HORIZON_LABELS,
    MANIFEST_PATH,
    MIN_SEGMENT_MSGS,
    RAW,
    RAW_ZIP_NAMES,
    ROOT,
    SEGMENT_GAP_S,
    SPEED_CAP_KN,
    SUBSET_PATH,
    TARGET_TOLERANCE_MS,
    YEAR,
    samples_path,
)

# ---------------------------------------------------------------------------
# Constants and expected reference facts from the old guide experiment
# ---------------------------------------------------------------------------
R_KM = 6371.0088
KN_TO_MS = 1852.0 / 3600.0
M_PER_DEG = 111_320.0
KM_PER_DEG = 111.32
TARGET_TOLERANCE_MS = int(TARGET_TOLERANCE_MS)  # local alias for clarity
GFS_TOLERANCE_MS = int(GFS_TOLERANCE_MS)

MONTH_ABBR = {
    1: "jan", 2: "feb", 3: "mar", 4: "apr", 5: "may", 6: "jun",
    7: "jul", 8: "aug", 9: "sep", 10: "oct", 11: "nov", 12: "dec",
}

SUBSET_COLUMNS = [
    "t", "vessel_id", "lon", "lat", "heading", "speed", "course", "month",
]
CLEAN_COLUMNS = [
    "t", "vessel_id", "lon", "lat", "heading", "speed", "course", "month",
    "segment_id",
]
FUSED_COLUMNS = [
    "t", "vessel_id", "lon", "lat", "heading", "speed", "course", "month",
    "segment_id", "country", "shiptype", "dist_nearest_harbour_km",
    "nearest_harbour", "in_territorial_waters", "tmp_c", "wspd", "ugrd",
    "vgrd", "rh", "prmsl", "apcp",
]

HORIZON_LIST = [(h, HORIZON_LABELS[h]) for h in HORIZONS_S]

SAMPLES_COLUMNS = [
    "t", "vessel_id", "lon", "lat", "heading", "speed", "course", "month",
    "segment_id", "country", "shiptype", "shiptype_code",
    "dist_nearest_harbour_km", "nearest_harbour", "in_territorial_waters",
    "tmp_c", "wspd", "ugrd", "vgrd", "rh", "prmsl", "apcp",
    "dt_prev", "dlat", "dlon", "dspeed", "dcourse", "speed_roll5",
    "msg_idx", "hour",
    "p900_lat", "p900_lon", "p900_dt", "dr_p900_lat", "dr_p900_lon",
    "res_p900_north_km", "res_p900_east_km",
    "p1800_lat", "p1800_lon", "p1800_dt", "dr_p1800_lat", "dr_p1800_lon",
    "res_p1800_north_km", "res_p1800_east_km",
    "p3600_lat", "p3600_lon", "p3600_dt", "dr_p3600_lat", "dr_p3600_lon",
    "res_p3600_north_km", "res_p3600_east_km",
]

# Reference numbers from the old guide reports (reports/guide/step*.json).
EXPECTED_OLD = {
    "subset": {
        "raw_rows_total": 3_381_824,
        "per_month": {
            "2017-05": {"raw_rows": 1_679_462, "vessels": 370},
            "2017-06": {"raw_rows": 475_787, "vessels": 329},
            "2017-07": {"raw_rows": 1_226_575, "vessels": 356},
        },
    },
    "clean": {
        "rows_raw": 3_381_824,
        "duplicate_removed": 1_942_826,
        "invalid_position_removed": 0,
        "speed_capped": 156,
        "short_segment_removed": 11_798,
        "rows_final": 1_427_200,
    },
    "fuse": {
        "rows": 1_427_200,
        "vessels": 640,
        "static_matched_pct": 81.8,
        "geo_matched_pct": 100.0,
        "weather_matched_pct": 100.0,
    },
    "samples": {
        "rows": 1_427_200,
        "vessels": 640,
        "segments": 6_055,
        "coverage_pct": {"p900": 84.3, "p1800": 77.0, "p3600": 65.9},
        "rows_without_future": {
            "p900": 224_240, "p1800": 327_878, "p3600": 486_638,
        },
        "all_horizons_present_pct": 61.0,
    },
}

# ---------------------------------------------------------------------------
# Pure helper functions (unit-tested without Spark or large artifacts)
# ---------------------------------------------------------------------------


def haversine_km(lat1, lon1, lat2, lon2):
    """Great-circle distance in km using the mean Earth radius 6371.0088 km."""
    lat1 = np.asarray(lat1, dtype=float)
    lon1 = np.asarray(lon1, dtype=float)
    lat2 = np.asarray(lat2, dtype=float)
    lon2 = np.asarray(lon2, dtype=float)
    p1 = np.radians(lat1)
    p2 = np.radians(lat2)
    dp = p2 - p1
    dl = np.radians(lon2 - lon1)
    a = np.sin(dp / 2.0) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2.0) ** 2
    return 2.0 * R_KM * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def in_bbox(lon, lat, bbox: dict | None = None):
    """True where (lon, lat) is finite and inside the inclusive study bbox."""
    bbox = BBOX if bbox is None else bbox
    lon_arr = np.asarray(lon, dtype=float)
    lat_arr = np.asarray(lat, dtype=float)
    lon_min, lon_max = bbox["lon"]
    lat_min, lat_max = bbox["lat"]
    return (
        np.isfinite(lon_arr)
        & np.isfinite(lat_arr)
        & (lon_arr >= lon_min)
        & (lon_arr <= lon_max)
        & (lat_arr >= lat_min)
        & (lat_arr <= lat_max)
    )


def segment_start_flags(t_ms, gap_s: float = SEGMENT_GAP_S):
    """Flag first message and each message after a gap strictly > ``gap_s``.

    Input timestamps are expected in ascending order for one vessel (ms).
    A gap of exactly ``gap_s`` seconds stays in the same segment.
    """
    t = np.asarray(t_ms, dtype=np.int64)
    if t.size == 0:
        return np.zeros(0, dtype=bool)
    flags = np.empty(t.shape, dtype=bool)
    flags[0] = True
    if t.size > 1:
        flags[1:] = np.diff(t) > int(round(float(gap_s) * 1000.0))
    return flags


def dead_reckoning(lat, lon, speed, course, horizon_s):
    """Extrapolate position after ``horizon_s`` from speed (kn) and course (deg).

    Missing/null speed or course means no drift (treated as 0).  Uses the same
    flat-earth approximation as the project specification:

        dist_m = speed_kn * (1852/3600) * horizon_s
        north_m = dist_m * cos(radians(course))
        east_m  = dist_m * sin(radians(course))
        dr_lat  = lat + north_m / 111320
        dr_lon  = lon + east_m / (111320 * cos(radians(lat)))
    """
    lat_a = np.asarray(lat, dtype=float)
    lon_a = np.asarray(lon, dtype=float)
    speed_a = np.asarray(speed, dtype=float)
    course_a = np.asarray(course, dtype=float)
    speed_a = np.where(np.isnan(speed_a), 0.0, speed_a)
    course_a = np.where(np.isnan(course_a), 0.0, course_a)

    dist_m = speed_a * KN_TO_MS * float(horizon_s)
    theta = np.radians(course_a)
    north_m = dist_m * np.cos(theta)
    east_m = dist_m * np.sin(theta)
    dr_lat = lat_a + north_m / M_PER_DEG
    dr_lon = lon_a + east_m / (M_PER_DEG * np.cos(np.radians(lat_a)))
    return dr_lat, dr_lon


def residual_km(future_lat, future_lon, dr_lat, dr_lon, lat):
    """Dead-reckoning correction target in km (north, east).

    res_north_km = (future_lat - dr_lat) * 111.32
    res_east_km  = (future_lon - dr_lon) * 111.32 * cos(radians(lat))
    """
    north_km = (np.asarray(future_lat, dtype=float) - np.asarray(dr_lat, dtype=float)) * KM_PER_DEG
    east_km = (
        (np.asarray(future_lon, dtype=float) - np.asarray(dr_lon, dtype=float))
        * KM_PER_DEG
        * np.cos(np.radians(np.asarray(lat, dtype=float)))
    )
    return north_km, east_km


def target_offset_within_tolerance(dt_ms, tolerance_ms: int = TARGET_TOLERANCE_MS):
    """True where a target match offset is a forward match within tolerance."""
    dt = np.asarray(dt_ms, dtype=float)
    return np.isfinite(dt) & (dt >= 0.0) & (dt <= float(tolerance_ms))


def shiptype_codes(shiptype) -> pd.Series:
    """Stable integer shiptype code kept alongside the float shiptype column.

    Uses the AIS shiptype number itself as an int32 code and maps missing
    values to ``-1``.  This mapping is stable across subsets/months because it
    never depends on the set of observed values.
    """
    values = pd.to_numeric(pd.Series(shiptype), errors="coerce")
    return values.fillna(-1).round().astype("int32")


def match_forward_targets(df: pd.DataFrame, horizon_ms: int, label: str):
    """Match the first future message at/after ``t + horizon_ms`` in-segment.

    Forward-only matching with a 60 s tolerance: a match must satisfy
    ``t + horizon_ms <= matched_t <= t + horizon_ms + 60 000 ms`` and belong to
    the same ``segment_id`` (so targets never cross a segment gap).  Returns
    ``(label_lat, label_lon, dt_ms)`` aligned to the original ``df`` row order,
    where ``dt_ms = matched_t - t - horizon_ms`` and unmatched rows are NaN.
    """
    n = len(df)
    if n == 0:
        return (
            np.array([], dtype=float),
            np.array([], dtype=float),
            np.array([], dtype=float),
        )

    t = df["t"].to_numpy(dtype=np.int64)
    seg = df["segment_id"].to_numpy()
    lat = df["lat"].to_numpy(dtype=float)
    lon = df["lon"].to_numpy(dtype=float)
    offset = int(horizon_ms)

    left = pd.DataFrame(
        {
            "row_id": np.arange(n, dtype=np.int64),
            "segment_id": seg,
            "t_target": t + np.int64(offset),
        }
    )
    right = pd.DataFrame(
        {
            "segment_id": seg,
            "t_target": t,
            "t_matched": t,
            f"{label}_lat": lat,
            f"{label}_lon": lon,
        }
    )
    merged = pd.merge_asof(
        left.sort_values("t_target", kind="mergesort"),
        right.sort_values("t_target", kind="mergesort"),
        on="t_target",
        by="segment_id",
        direction="forward",
        tolerance=int(TARGET_TOLERANCE_MS),
    )
    merged = merged.sort_values("row_id", kind="mergesort").reset_index(drop=True)

    matched_lat = merged[f"{label}_lat"].to_numpy(dtype=float)
    matched_lon = merged[f"{label}_lon"].to_numpy(dtype=float)
    dt_ms = (
        merged["t_matched"].to_numpy(dtype=float)
        - merged["t_target"].to_numpy(dtype=float)
    )
    return matched_lat, matched_lon, dt_ms


def _unit_xyz(lon_deg, lat_deg):
    lon = np.radians(np.asarray(lon_deg, dtype=float))
    lat = np.radians(np.asarray(lat_deg, dtype=float))
    return np.column_stack(
        [np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)]
    )


def parquet_num_rows(path: Path) -> int:
    """Read a parquet file's row count from metadata without loading columns."""
    return int(pq.ParquetFile(str(path)).metadata.num_rows)


def md5_file(path: Path, chunk_size: int = 1 << 20) -> str:
    """Stream MD5 hex digest of a file."""
    digest = hashlib.md5()
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


# ---------------------------------------------------------------------------
# Spark session helper
# ---------------------------------------------------------------------------


def get_spark(app_name: str):
    """Create the project's constrained local Spark session.

    local[4], 3 GB driver, 8 shuffle partitions, UI disabled.  Set the
    environment before the JVM starts so local workers inherit the src path.
    """
    os.environ.setdefault("SPARK_LOCAL_IP", "127.0.0.1")
    src_dir = str(ROOT / "src")
    existing_pythonpath = os.environ.get("PYTHONPATH", "")
    parts = [p for p in existing_pythonpath.split(os.pathsep) if p]
    if src_dir not in parts:
        os.environ["PYTHONPATH"] = os.pathsep.join([src_dir, *parts]) if parts else src_dir
    local_dir = ROOT / "tmp" / "spark-local"
    local_dir.mkdir(parents=True, exist_ok=True)

    from pyspark.sql import SparkSession

    spark = (
        SparkSession.builder
        .master("local[4]")
        .appName(app_name)
        .config("spark.driver.memory", "3g")
        .config("spark.sql.shuffle.partitions", "8")
        .config("spark.ui.enabled", "false")
        .config("spark.sql.execution.arrow.pyspark.enabled", "true")
        .config("spark.sql.execution.arrow.maxRecordsPerBatch", "10000")
        .config("spark.ui.showConsoleProgress", "false")
        .config("spark.local.dir", str(local_dir))
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")
    return spark


# ---------------------------------------------------------------------------
# Stage 1: verify raw zip checksums against cached Zenodo manifest
# ---------------------------------------------------------------------------


def run_verify() -> dict:
    """MD5-check all seven raw zips against the cached offline manifest."""
    started = time.perf_counter()
    if not MANIFEST_PATH.is_file():
        raise FileNotFoundError(f"manifest not found: {MANIFEST_PATH}")
    manifest = json.loads(MANIFEST_PATH.read_text())
    by_key = {f["key"]: f for f in manifest.get("files", [])}

    files = []
    for key in RAW_ZIP_NAMES:
        path = RAW / key
        entry = by_key.get(key)
        expected_checksum = entry.get("checksum") if entry else None
        expected_md5 = None
        if isinstance(expected_checksum, str) and expected_checksum.startswith("md5:"):
            expected_md5 = expected_checksum.split("md5:", 1)[1].strip().lower()
        expected_size = int(entry["size"]) if entry and entry.get("size") is not None else None

        exists = path.is_file()
        size_bytes = int(path.stat().st_size) if exists else None
        md5 = md5_file(path) if exists else None
        md5_ok = bool(exists and expected_md5 is not None and md5 == expected_md5)
        size_ok = bool(exists and expected_size is not None and size_bytes == expected_size)
        files.append(
            {
                "key": key,
                "path": str(path),
                "exists": exists,
                "size_bytes": size_bytes,
                "expected_size": expected_size,
                "size_ok": size_ok,
                "md5": md5,
                "expected_md5": expected_md5,
                "md5_ok": md5_ok,
            }
        )

    all_md5_match = bool(files) and all(f["md5_ok"] for f in files)
    all_ok = bool(files) and all(f["md5_ok"] and f["size_ok"] for f in files)
    return {
        "stage": "verify",
        "manifest": str(MANIFEST_PATH),
        "manifest_record_id": manifest.get("id"),
        "manifest_doi": manifest.get("doi"),
        "expected_files": len(RAW_ZIP_NAMES),
        "checked": len(files),
        "files": files,
        "all_md5_match": all_md5_match,
        "all_ok": all_ok,
        "checks": {
            "count": len(files),
            "all_present": bool(files) and all(f["exists"] for f in files),
            "all_md5_match": all_md5_match,
            "all_size_match": bool(files) and all(f["size_ok"] for f in files),
            "offline_cached_manifest": True,
        },
        "elapsed_s": round(time.perf_counter() - started, 3),
    }


# ---------------------------------------------------------------------------
# Stage 2: subset whole consecutive days with DuckDB from raw zip
# ---------------------------------------------------------------------------


def _utc_ms(year: int, month: int, day: int) -> int:
    return int(datetime(year, month, day, tzinfo=timezone.utc).timestamp() * 1000)


def _sql_str(value) -> str:
    return "'" + str(value).replace("'", "''") + "'"


def _detect_time_column(csv_path: Path) -> str:
    with open(csv_path, "r", encoding="utf-8-sig", newline="") as handle:
        header = handle.readline().strip()
    columns = [c.strip() for c in header.split(",")]
    if "t" in columns:
        return "t"
    if "timestamp" in columns:
        return "timestamp"
    raise ValueError(f"no t/timestamp column in header of {csv_path}: {columns}")


def run_subset() -> dict:
    """Build the whole-day 2017 subset from raw year zip via DuckDB.

    Only May, June and July 2017 monthly CSVs are extracted from the zip
    (into a temporary directory under data/work/raw), so no pre-extracted file
    is trusted and no other months are touched.
    """
    started = time.perf_counter()
    year = int(YEAR)
    days = GUIDE_DAYS
    out = SUBSET_PATH
    out.parent.mkdir(parents=True, exist_ok=True)
    zip_path = RAW / f"unipi_ais_dynamic_{year}.zip"
    if not zip_path.is_file():
        raise FileNotFoundError(f"raw year zip not found: {zip_path}")

    con = duckdb.connect()
    per_month = []
    try:
        con.execute(
            "CREATE TABLE subset ("
            "t BIGINT, vessel_id VARCHAR, lon DOUBLE, lat DOUBLE, "
            "heading DOUBLE, speed DOUBLE, course DOUBLE, month INTEGER)"
        )
        with tempfile.TemporaryDirectory(prefix=".extract_", dir=str(out.parent)) as tmpdir:
            tmp = Path(tmpdir)
            with zipfile.ZipFile(zip_path) as zf:
                member_names = set(zf.namelist())
                for month, (d0, d1) in sorted(days.items()):
                    member = f"unipi_ais_dynamic_{MONTH_ABBR[int(month)]}{year}.csv"
                    if member not in member_names:
                        raise FileNotFoundError(f"zip member missing: {member} in {zip_path}")
                    csv_path = tmp / member
                    with zf.open(member) as src, open(csv_path, "wb") as dst:
                        shutil.copyfileobj(src, dst, 1 << 20)

                    time_col = _detect_time_column(csv_path)
                    lo = _utc_ms(year, int(month), int(d0))
                    hi = _utc_ms(year, int(month), int(d1) + 1)
                    columns = {
                        time_col: "VARCHAR",
                        "vessel_id": "VARCHAR",
                        "lon": "VARCHAR",
                        "lat": "VARCHAR",
                        "heading": "VARCHAR",
                        "speed": "VARCHAR",
                        "course": "VARCHAR",
                    }
                    col_struct = ", ".join(f"{_sql_str(k)}: {_sql_str(v)}" for k, v in columns.items())
                    read_expr = (
                        f"read_csv({_sql_str(csv_path)}, header=true, "
                        f"columns={{{col_struct}}}, nullstr='')"
                    )

                    full_rows = int(
                        con.execute(f"SELECT count(*) FROM {read_expr}").fetchone()[0]
                    )
                    select_sql = f"""
                        SELECT
                            {time_col}::BIGINT AS t,
                            vessel_id,
                            lon::DOUBLE AS lon,
                            lat::DOUBLE AS lat,
                            heading::DOUBLE AS heading,
                            speed::DOUBLE AS speed,
                            course::DOUBLE AS course,
                            {int(month)}::INTEGER AS month
                        FROM {read_expr}
                        WHERE {time_col}::BIGINT >= {lo}
                          AND {time_col}::BIGINT < {hi}
                    """
                    con.execute(f"INSERT INTO subset {select_sql}")
                    n, nv = con.execute(
                        "SELECT count(*), count(DISTINCT vessel_id) FROM subset WHERE month = ?",
                        [int(month)],
                    ).fetchone()
                    per_month.append(
                        {
                            "month": f"{year}-{int(month):02d}",
                            "days": [int(d0), int(d1)],
                            "raw_file_rows": full_rows,
                            "raw_rows": int(n),
                            "vessels": int(nv),
                            "day_window_ms": [int(lo), int(hi)],
                        }
                    )
                    print(
                        f"subset {year}-{int(month):02d} days {d0}-{d1}: "
                        f"{n:,} selected rows ({full_rows:,} rows in monthly file), "
                        f"{nv:,} vessels",
                        flush=True,
                    )

        total_full_file_rows = int(sum(m["raw_file_rows"] for m in per_month))
        total_rows = int(con.execute("SELECT count(*) FROM subset").fetchone()[0])
        total_vessels = int(con.execute("SELECT count(DISTINCT vessel_id) FROM subset").fetchone()[0])
        con.execute(
            f"COPY subset TO {_sql_str(out)} (FORMAT parquet, COMPRESSION zstd)"
        )
    finally:
        con.close()

    expected_total = EXPECTED_OLD["subset"]["raw_rows_total"]
    drift = {m["month"]: m["raw_rows"] - EXPECTED_OLD["subset"]["per_month"][m["month"]]["raw_rows"]
             for m in per_month if m["month"] in EXPECTED_OLD["subset"]["per_month"]}
    return {
        "stage": "subset",
        "year": year,
        "days": {str(k): list(v) for k, v in days.items()},
        "per_month": per_month,
        "rows_in": total_full_file_rows,
        "rows_out": total_rows,
        "raw_rows_total": total_rows,
        "vessels": total_vessels,
        "reconciliation": [
            {
                "step": "monthly 2017 CSVs extracted from raw zip and scanned",
                "rows_in": total_full_file_rows,
                "rows_out": total_full_file_rows,
                "delta": 0,
                "reason": "raw file row count before day filter (May, Jun, Jul 2017)",
            },
            {
                "step": "filter to whole consecutive days (UTC)",
                "rows_in": total_full_file_rows,
                "rows_out": total_rows,
                "delta": total_rows - total_full_file_rows,
                "reason": "kept 2017-05-10..11, 2017-06-05..06, 2017-07-05..06",
            },
        ],
        "expected": EXPECTED_OLD["subset"],
        "comparison": {
            "expected_rows_total": expected_total,
            "actual_rows_total": total_rows,
            "drift_rows_total": total_rows - expected_total,
            "drift_by_month": drift,
        },
        "checks": {
            "rows_match_expected": total_rows == expected_total,
            "months": sorted(int(m["month"].split("-")[1]) for m in per_month),
            "columns": SUBSET_COLUMNS,
            "compression": "zstd",
            "output_exists": out.is_file(),
            "output_bytes": int(out.stat().st_size) if out.is_file() else None,
        },
        "output": str(out),
        "elapsed_s": round(time.perf_counter() - started, 3),
    }


# ---------------------------------------------------------------------------
# Stage 3: clean + segment in PySpark
# ---------------------------------------------------------------------------


def run_clean() -> dict:
    """Deduplicate, enforce bbox, cap speed and segment per vessel in Spark."""
    started = time.perf_counter()
    from pyspark import StorageLevel
    from pyspark.sql import Window
    from pyspark.sql import functions as F

    if not SUBSET_PATH.is_file():
        raise FileNotFoundError(f"subset artifact not found: {SUBSET_PATH}")
    out = CLEAN_PATH
    out.parent.mkdir(parents=True, exist_ok=True)

    spark = get_spark("ais-pipeline-clean")
    try:
        df = spark.read.parquet(str(SUBSET_PATH))
        n_raw = parquet_num_rows(SUBSET_PATH)

        # Rule 1: one row per (t, vessel_id).  Deterministic tie-break over the
        # payload columns makes reruns reproducible when duplicate messages
        # carry slightly different receiver-decoded values.
        w_dupe = Window.partitionBy("t", "vessel_id").orderBy(
            F.col("lon").asc_nulls_last(),
            F.col("lat").asc_nulls_last(),
            F.col("heading").asc_nulls_last(),
            F.col("speed").asc_nulls_last(),
            F.col("course").asc_nulls_last(),
        )
        ded = (
            df.withColumn("_rn", F.row_number().over(w_dupe))
            .filter(F.col("_rn") == 1)
            .drop("_rn")
            .persist(StorageLevel.MEMORY_AND_DISK)
        )
        n_deduped = int(ded.count())
        n_dupe = int(n_raw - n_deduped)

        # Rules 2 and 3: bbox enforcement and speed cap counting on deduped rows.
        lon_min, lon_max = BBOX["lon"]
        lat_min, lat_max = BBOX["lat"]
        bad_pos = (
            F.col("lat").isNull()
            | F.col("lon").isNull()
            | (F.col("lat") < F.lit(lat_min))
            | (F.col("lat") > F.lit(lat_max))
            | (F.col("lon") < F.lit(lon_min))
            | (F.col("lon") > F.lit(lon_max))
        )
        agg = ded.agg(
            F.sum(F.when(bad_pos, F.lit(1)).otherwise(F.lit(0))).alias("bad"),
            F.sum(
                F.when((~bad_pos) & (F.col("speed") > F.lit(SPEED_CAP_KN)), F.lit(1))
                .otherwise(F.lit(0))
            ).alias("capped"),
        ).collect()[0]
        n_bad = int(agg["bad"] or 0)
        n_capped = int(agg["capped"] or 0)

        capped = (
            ded.filter(~bad_pos)
            .withColumn("speed", F.least(F.col("speed"), F.lit(SPEED_CAP_KN)))
        )

        # Rule 4: segment per vessel on gaps strictly > 600 s; drop < 5 msgs.
        w_ord = Window.partitionBy("vessel_id").orderBy("t")
        seg = capped.withColumn("_t_prev", F.lag("t").over(w_ord))
        seg = seg.withColumn(
            "_seg_start",
            (
                F.col("_t_prev").isNull()
                | ((F.col("t") - F.col("_t_prev")) > F.lit(SEGMENT_GAP_S * 1000))
            ).cast("int"),
        )
        seg = seg.withColumn("_seg_no", F.sum(F.col("_seg_start")).over(w_ord))
        w_seg = Window.partitionBy("vessel_id", "_seg_no")
        seg = seg.withColumn("_seg_msgs", F.count(F.lit(1)).over(w_seg))
        seg = seg.persist(StorageLevel.MEMORY_AND_DISK)
        n_short = int(seg.filter(F.col("_seg_msgs") < MIN_SEGMENT_MSGS).count())

        final = (
            seg.filter(F.col("_seg_msgs") >= MIN_SEGMENT_MSGS)
            .drop("_seg_msgs", "_t_prev", "_seg_start")
            .withColumn(
                "segment_id",
                F.concat_ws(
                    "-",
                    F.col("month").cast("string"),
                    F.substring("vessel_id", 1, 8),
                    F.lpad(F.col("_seg_no").cast("string"), 5, "0"),
                ),
            )
            .drop("_seg_no")
            .select(*CLEAN_COLUMNS)
        )
        pdf = final.toPandas()
        if len(pdf) > 0:
            pdf = pdf.sort_values(["t", "vessel_id"], kind="mergesort").reset_index(drop=True)
        n_final = int(len(pdf))
        n_valid = int(n_deduped - n_bad)
        origin_counts = n_valid - n_short
        if n_final != origin_counts:
            raise RuntimeError(
                f"clean reconciliation failed: final {n_final} != "
                f"valid {n_valid} - short {n_short}"
            )

        # Realised-artifact checks on the collected cleaned table.
        no_duplicate_keys = not bool(pdf.duplicated(["t", "vessel_id"]).any())
        bbox_ok = bool(
            in_bbox(pdf["lon"].to_numpy(), pdf["lat"].to_numpy()).all()
        ) if len(pdf) else True
        speed_ok = bool(
            (pdf["speed"].dropna() <= SPEED_CAP_KN).all()
        ) if len(pdf) else True
        if not (no_duplicate_keys and bbox_ok and speed_ok):
            raise RuntimeError(
                "clean post-checks failed: "
                f"no_duplicate_keys={no_duplicate_keys}, bbox_ok={bbox_ok}, "
                f"speed_ok={speed_ok}"
            )

        # Normalise dtypes before writing for a clean, predictable parquet schema.
        pdf["t"] = pdf["t"].astype("int64")
        pdf["month"] = pdf["month"].astype("int32")
        for col in ("lon", "lat", "heading", "speed", "course"):
            pdf[col] = pdf[col].astype("float64")
        pdf.to_parquet(out, index=False, compression="zstd")
    finally:
        try:
            spark.catalog.clearCache()
        finally:
            spark.stop()

    expected = EXPECTED_OLD["clean"]
    actual = {
        "rows_raw": n_raw,
        "duplicate_removed": n_dupe,
        "invalid_position_removed": n_bad,
        "speed_capped": n_capped,
        "short_segment_removed": n_short,
        "rows_final": n_final,
    }
    drift = {k: int(actual[k] - expected[k]) for k in expected}
    rules = [
        {"rule": "duplicate (t, vessel_id)", "removed": n_dupe},
        {"rule": "invalid position (null/out of bbox)", "removed": n_bad},
        {
            "rule": f"speed > {SPEED_CAP_KN} kn (capped, not removed)",
            "affected": n_capped,
        },
        {"rule": f"segment < {MIN_SEGMENT_MSGS} messages", "removed": n_short},
    ]
    return {
        "stage": "clean",
        "rules": rules,
        "rows_in": n_raw,
        "rows_out": n_final,
        "rows_raw": n_raw,
        "rows_final": n_final,
        "removal_pct": round(100.0 * (n_raw - n_final) / n_raw, 2) if n_raw else 0.0,
        "reconciliation": [
            {
                "step": "raw subset -> deduplicate (t, vessel_id)",
                "rows_in": n_raw,
                "rows_out": n_deduped,
                "delta": -n_dupe,
                "reason": "duplicate messages relayed by multiple receivers; kept one",
            },
            {
                "step": "dedup -> bbox filter",
                "rows_in": n_deduped,
                "rows_out": n_valid,
                "delta": -n_bad,
                "reason": "drop null/out-of-bbox positions (lon 22.99-24.03, lat 37.44-38.05)",
            },
            {
                "step": "bbox -> speed cap",
                "rows_in": n_valid,
                "rows_out": n_valid,
                "delta": 0,
                "reason": f"speed > {SPEED_CAP_KN} kn capped in place ({n_capped} rows affected)",
            },
            {
                "step": "speed cap -> drop short segments",
                "rows_in": n_valid,
                "rows_out": n_final,
                "delta": -n_short,
                "reason": f"drop segments with < {MIN_SEGMENT_MSGS} messages",
            },
        ],
        "expected": expected,
        "comparison": {"actual": actual, "expected": expected, "drift": drift},
        "checks": {
            "reconciles": n_final == n_valid - n_short,
            "rows_match_expected": n_final == expected["rows_final"],
            "all_rules_match_expected": all(v == 0 for v in drift.values()),
            "zero_duplicate_keys": no_duplicate_keys,
            "all_rows_in_bbox": bbox_ok,
            "all_speeds_capped": speed_ok,
            "bbox": BBOX,
            "segment_gap_s": SEGMENT_GAP_S,
            "min_segment_msgs": MIN_SEGMENT_MSGS,
            "speed_cap_kn": SPEED_CAP_KN,
            "dedup_tiebreak": "ascending (lon, lat, heading, speed, course), nulls last",
            "output_exists": out.is_file(),
            "output_bytes": int(out.stat().st_size) if out.is_file() else None,
        },
        "output": str(out),
        "elapsed_s": round(time.perf_counter() - started, 3),
    }


# ---------------------------------------------------------------------------
# Stage 4: fuse static metadata, geography, weather in PySpark
# ---------------------------------------------------------------------------


def weather_path(year: int, month: int) -> Path:
    """Path of the monthly GFS shapefile under data/external/weather."""
    abbr = MONTH_ABBR[int(month)]
    return (
        EXTERNAL / "weather" / "noaa_weather" / str(int(year)) / abbr
        / f"noaa_weather_{abbr}{int(year)}_v2.shp"
    )


def _record_dicts(reader) -> list[dict]:
    fields = [f[0] for f in reader.fields[1:]]
    out = []
    for rec in reader.records():
        if hasattr(rec, "as_dict"):
            out.append(rec.as_dict())
        else:
            out.append(dict(zip(fields, rec)))
    return out


def load_weather_frame(year: int, month: int):
    """Load one monthly GFS shapefile into normalised records and grid points.

    Returns ``(weather_df, points_df)``.  ``point_id`` comes from rounded
    (lon, lat) pairs exactly as in the old guide, and ``t_ms`` is the epoch
    millisecond timestamp from the shapefile's ``timestamp_`` seconds field.
    """
    import shapefile

    path = weather_path(year, month)
    reader = shapefile.Reader(str(path))
    wt = pd.DataFrame(_record_dicts(reader))
    if wt.empty:
        raise ValueError(f"empty weather shapefile: {path}")

    wt["t_ms"] = wt["timestamp_"].astype("int64") * 1000
    keep = ["lon", "lat", "TMP", "WSPD", "UGRD", "VGRD", "RH", "PRMSL", "APCP"]
    missing = [c for c in keep if c not in wt.columns]
    if missing:
        raise ValueError(f"weather shapefile {path} missing columns {missing}")
    for col in keep:
        wt[col] = wt[col].astype(float)

    wt["lon_r"] = wt["lon"].round(4)
    wt["lat_r"] = wt["lat"].round(4)
    codes, _ = pd.factorize(pd.MultiIndex.from_frame(wt[["lon_r", "lat_r"]]))
    wt["point_id"] = codes.astype("int64")
    points = (
        wt[["point_id", "lon_r", "lat_r"]]
        .drop_duplicates("point_id")
        .reset_index(drop=True)
    )
    if wt.duplicated(["point_id", "t_ms"]).any():
        raise ValueError(f"duplicate (point_id, t_ms) rows in weather file {path}")

    return wt, points


def load_harbours_and_waters():
    """Load 21 harbour points and the territorial-waters polygon."""
    import shapefile
    import shapely
    from shapely.geometry import shape

    harbour_reader = shapefile.Reader(
        str(EXTERNAL / "geodata" / "harbours" / "harbours.shp")
    )
    recs = _record_dicts(harbour_reader)
    hlon = np.array([float(r["Lon"]) for r in recs], dtype=float)
    hlat = np.array([float(r["Lat"]) for r in recs], dtype=float)
    hnames = [str(r["Port Name"]) for r in recs]

    tw_reader = shapefile.Reader(
        str(
            EXTERNAL / "geodata" / "territorial_waters"
            / "saronic_territorial_waters.shp"
        )
    )
    shapes = tw_reader.shapes()
    if not shapes:
        raise ValueError("territorial waters shapefile has no shapes")
    poly = shape(shapes[0].__geo_interface__)
    poly_wkb = shapely.to_wkb(poly)
    return hlon, hlat, hnames, poly_wkb


def _make_enrich_fn(
    point_lon,
    point_lat,
    point_ids,
    global_ts_ms,
    harbour_lon,
    harbour_lat,
    harbour_names,
    poly_wkb,
    tolerance_ms,
):
    """Build the ``mapInPandas`` callable enriching message partitions.

    For each message chunk it computes:
      * nearest harbour by haversine km and its name;
      * inside-territorial-waters boolean via the polygon;
      * nearest weather grid point via a 3-D unit-sphere KDTree;
      * the latest global weather timestamp at or before the message time,
        or -1 when none lies within the 3h backward tolerance.

    Helper math is defined inside the worker callable so local Spark Python
    workers do not depend on importing this module by path.
    """
    pts_lon = np.asarray(point_lon, dtype=float)
    pts_lat = np.asarray(point_lat, dtype=float)
    pts_ids = np.asarray(point_ids, dtype=np.int64)
    ts_ms = np.asarray(global_ts_ms, dtype=np.int64)
    h_lon = np.asarray(harbour_lon, dtype=float)
    h_lat = np.asarray(harbour_lat, dtype=float)
    h_names = list(harbour_names)
    tol_ms = int(tolerance_ms)
    r_km = R_KM
    in_cols = [
        "t", "vessel_id", "lon", "lat", "heading", "speed", "course", "month",
        "segment_id",
    ]
    new_cols = [
        "dist_nearest_harbour_km", "nearest_harbour", "in_territorial_waters",
        "_point_id", "_wx_slot",
    ]

    def enrich(iterator):
        import shapely
        from sklearn.neighbors import KDTree

        def xyz(lon_deg, lat_deg):
            lon = np.radians(np.asarray(lon_deg, dtype=float))
            lat = np.radians(np.asarray(lat_deg, dtype=float))
            return np.column_stack(
                [np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)]
            )

        tree = KDTree(xyz(pts_lon, pts_lat))
        poly = shapely.from_wkb(poly_wkb)

        for pdf in iterator:
            n = len(pdf)
            out = pdf.copy()
            if n == 0:
                out["dist_nearest_harbour_km"] = np.array([], dtype=float)
                out["nearest_harbour"] = np.array([], dtype=object)
                out["in_territorial_waters"] = np.array([], dtype=bool)
                out["_point_id"] = np.array([], dtype=np.int64)
                out["_wx_slot"] = np.array([], dtype=np.int64)
                yield out[in_cols + new_cols]
                continue

            lon = pdf["lon"].to_numpy(dtype=float)
            lat = pdf["lat"].to_numpy(dtype=float)
            t = pdf["t"].to_numpy(dtype=np.int64)

            # Geography: nearest harbour (haversine) + territorial waters.
            p1 = np.radians(lat)
            best = np.full(n, np.inf, dtype=float)
            best_i = np.zeros(n, dtype=np.int16)
            for i in range(len(h_lon)):
                p2 = np.radians(h_lat[i])
                dp = p2 - p1
                dl = np.radians(h_lon[i] - lon)
                a = np.sin(dp / 2.0) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2.0) ** 2
                d = 2.0 * r_km * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))
                closer = d < best
                best[closer] = d[closer]
                best_i[closer] = i
            inside = shapely.contains_xy(poly, lon, lat)

            # Nearest weather grid point (3-D unit-sphere KDTree).
            _, idx = tree.query(xyz(lon, lat), k=1)
            point_idx = idx[:, 0]
            weather_point_id = pts_ids[point_idx]

            # As-of timestamp: latest global weather timestamp <= message time,
            # backward only and within tolerance; -1 means no usable record.
            slot = np.full(n, -1, dtype=np.int64)
            pos = np.searchsorted(ts_ms, t, side="right") - 1
            valid_pos = pos >= 0
            if np.any(valid_pos):
                candidates = ts_ms[pos[valid_pos]]
                ages = t[valid_pos] - candidates
                ok = (ages >= 0) & (ages <= tol_ms)
                chosen_slot = candidates
                temp = np.full(int(valid_pos.sum()), -1, dtype=np.int64)
                temp[ok] = chosen_slot[ok]
                slot[valid_pos] = temp

            out["dist_nearest_harbour_km"] = best
            out["nearest_harbour"] = [h_names[int(i)] for i in best_i]
            out["in_territorial_waters"] = np.asarray(inside, dtype=bool)
            out["_point_id"] = weather_point_id.astype(np.int64)
            out["_wx_slot"] = slot
            yield out[in_cols + new_cols]

    return enrich


def _load_static_records():
    """Read static metadata CSV, deduplicate on vessel_id keeping first row."""
    path = EXTERNAL / "ais_static" / "unipi_ais_static.csv"
    static = pd.read_csv(path)
    if "vessel_id" not in static.columns:
        raise ValueError(f"static metadata missing vessel_id: {path}")
    static = static.drop_duplicates("vessel_id")
    records = []
    for row in static.itertuples(index=False):
        vessel_id = str(row.vessel_id)
        country = None if pd.isna(row.country) else str(row.country)
        shiptype = None if pd.isna(row.shiptype) else float(row.shiptype)
        records.append((vessel_id, country, shiptype))
    return records


def run_fuse() -> dict:
    """Fuse static metadata, geography and GFS weather while preserving rows."""
    started = time.perf_counter()
    from pyspark import StorageLevel
    from pyspark.sql import functions as F
    from pyspark.sql.types import (
        BooleanType,
        DoubleType,
        IntegerType,
        LongType,
        StringType,
        StructField,
        StructType,
    )

    if not CLEAN_PATH.is_file():
        raise FileNotFoundError(f"clean artifact not found: {CLEAN_PATH}")
    out = FUSED_PATH
    out.parent.mkdir(parents=True, exist_ok=True)
    n_in = parquet_num_rows(CLEAN_PATH)

    hlon, hlat, hnames, poly_wkb = load_harbours_and_waters()

    enrich_schema = StructType(
        [
            StructField("t", LongType(), True),
            StructField("vessel_id", StringType(), True),
            StructField("lon", DoubleType(), True),
            StructField("lat", DoubleType(), True),
            StructField("heading", DoubleType(), True),
            StructField("speed", DoubleType(), True),
            StructField("course", DoubleType(), True),
            StructField("month", IntegerType(), True),
            StructField("segment_id", StringType(), True),
            StructField("dist_nearest_harbour_km", DoubleType(), True),
            StructField("nearest_harbour", StringType(), True),
            StructField("in_territorial_waters", BooleanType(), True),
            StructField("_point_id", LongType(), True),
            StructField("_wx_slot", LongType(), True),
        ]
    )
    static_schema = StructType(
        [
            StructField("vessel_id", StringType(), False),
            StructField("country", StringType(), True),
            StructField("shiptype", DoubleType(), True),
        ]
    )

    spark = get_spark("ais-pipeline-fuse")
    clean = None
    try:
        clean = spark.read.parquet(str(CLEAN_PATH)).persist(StorageLevel.MEMORY_AND_DISK)
        months = sorted(int(r["month"]) for r in clean.select("month").distinct().collect())
        parts = []
        month_sources = []
        for month in months:
            wt, points = load_weather_frame(YEAR, month)
            global_ts = np.sort(wt["t_ms"].unique().astype(np.int64))
            enrich = _make_enrich_fn(
                points["lon_r"].to_numpy(),
                points["lat_r"].to_numpy(),
                points["point_id"].to_numpy(),
                global_ts,
                hlon,
                hlat,
                hnames,
                poly_wkb,
                GFS_TOLERANCE_MS,
            )
            enriched = (
                clean.filter(F.col("month") == int(month))
                .mapInPandas(enrich, schema=enrich_schema)
            )
            wx_cols = ["point_id", "t_ms", "TMP", "WSPD", "UGRD", "VGRD", "RH", "PRMSL", "APCP"]
            wx_sdf = spark.createDataFrame(wt[wx_cols]).withColumnRenamed("t_ms", "_wx_t_ms")
            joined = (
                enriched.join(
                    F.broadcast(wx_sdf),
                    (F.col("_point_id") == F.col("point_id"))
                    & (F.col("_wx_slot") == F.col("_wx_t_ms")),
                    "left",
                )
                .select(
                    F.col("t"),
                    F.col("vessel_id"),
                    F.col("lon"),
                    F.col("lat"),
                    F.col("heading"),
                    F.col("speed"),
                    F.col("course"),
                    F.col("month"),
                    F.col("segment_id"),
                    F.col("dist_nearest_harbour_km"),
                    F.col("nearest_harbour"),
                    F.col("in_territorial_waters"),
                    (F.col("TMP") - F.lit(273.15)).alias("tmp_c"),
                    F.col("WSPD").alias("wspd"),
                    F.col("UGRD").alias("ugrd"),
                    F.col("VGRD").alias("vgrd"),
                    F.col("RH").alias("rh"),
                    F.col("PRMSL").alias("prmsl"),
                    F.col("APCP").alias("apcp"),
                    F.col("_wx_t_ms").alias("_wx_t_ms"),
                )
            )
            parts.append(joined)
            month_sources.append(
                {
                    "month": f"{int(YEAR)}-{month:02d}",
                    "weather_file": str(weather_path(YEAR, month)),
                    "weather_records": int(len(wt)),
                    "weather_points": int(len(points)),
                    "weather_timestamps": int(len(global_ts)),
                }
            )

        if not parts:
            raise RuntimeError("clean artifact has no month partitions to fuse")
        merged = parts[0]
        for part in parts[1:]:
            merged = merged.unionByName(part)

        static_sdf = spark.createDataFrame(_load_static_records(), schema=static_schema)
        fused = merged.join(F.broadcast(static_sdf), on="vessel_id", how="left")
        final = fused.select(*FUSED_COLUMNS, F.col("_wx_t_ms").alias("_wx_t_ms"))
        pdf = final.toPandas()
        n_out = int(len(pdf))
        if n_out != n_in:
            raise RuntimeError(
                f"fuse row count changed: in={n_in}, out={n_out}; "
                "joins must be row-preserving left joins"
            )
    finally:
        try:
            if clean is not None:
                clean.unpersist()
        finally:
            try:
                spark.catalog.clearCache()
            finally:
                spark.stop()

    # Deterministic output order, independent of Spark partition scheduling.
    pdf = pdf.sort_values(["t", "vessel_id"], kind="mergesort").reset_index(drop=True)

    for col in ("t",):
        pdf[col] = pdf[col].astype("int64")
    pdf["month"] = pdf["month"].astype("int32")
    for col in (
        "lon", "lat", "heading", "speed", "course", "shiptype",
        "dist_nearest_harbour_km", "tmp_c", "wspd", "ugrd", "vgrd", "rh",
        "prmsl", "apcp",
    ):
        pdf[col] = pdf[col].astype("float64")
    pdf["in_territorial_waters"] = pdf["in_territorial_waters"].astype(bool)

    # Weather backward-as-of invariants and match statistics.
    wx_t = pd.to_numeric(pdf["_wx_t_ms"], errors="coerce")
    matched_wx = wx_t.notna()
    ages = pdf["t"].astype("float64") - wx_t
    matched_ages = ages[matched_wx]
    if len(matched_ages) and (
        float(matched_ages.min()) < 0.0 or float(matched_ages.max()) > GFS_TOLERANCE_MS
    ):
        raise RuntimeError(
            "weather as-of join violated backward/tolerance invariant: "
            f"min_age={matched_ages.min()}, max_age={matched_ages.max()}"
        )

    static_matched_pct = 100.0 * float(pdf["shiptype"].notna().mean())
    country_matched_pct = 100.0 * float(pdf["country"].notna().mean())
    geo_series = [
        pdf["dist_nearest_harbour_km"].notna(),
        pdf["nearest_harbour"].notna(),
        pdf["in_territorial_waters"].notna(),
    ]
    geo_matched = np.logical_and.reduce([s.to_numpy() for s in geo_series])
    geo_matched_pct = 100.0 * float(geo_matched.mean())
    weather_matched_pct = 100.0 * float(pdf["wspd"].notna().mean())
    dist = pdf["dist_nearest_harbour_km"].dropna().to_numpy(dtype=float)

    per_month_weather = []
    for month in months:
        sub = pdf[pdf["month"] == int(month)]
        sub_wx_t = pd.to_numeric(sub["_wx_t_ms"], errors="coerce")
        sub_matched = sub_wx_t.notna()
        sub_ages = sub["t"].astype("float64") - sub_wx_t
        sub_matched_ages = sub_ages[sub_matched]
        per_month_weather.append(
            {
                "month": f"{int(YEAR)}-{month:02d}",
                "rows": int(len(sub)),
                "weather_match_pct": round(100.0 * float(sub["wspd"].notna().mean()), 1),
                "weather_direction": "backward (at or before)",
                "min_age_ms": int(sub_matched_ages.min()) if len(sub_matched_ages) else None,
                "max_age_ms": int(sub_matched_ages.max()) if len(sub_matched_ages) else None,
            }
        )

    join_checks = [
        {
            "join": "vessel metadata (left join on vessel_id)",
            "rows": n_out,
            "rows_ok": n_out == n_in,
            "matched_pct": round(static_matched_pct, 1),
            "country_matched_pct": round(country_matched_pct, 1),
        },
        {
            "join": "geography (nearest harbour + territorial waters)",
            "rows": n_out,
            "rows_ok": n_out == n_in,
            "matched_pct": round(geo_matched_pct, 1),
            "harbour_median_km": round(float(np.median(dist)), 2) if len(dist) else None,
            "harbour_p95_km": round(float(np.percentile(dist, 95)), 2) if len(dist) else None,
            "in_waters_pct": round(100.0 * float(pdf["in_territorial_waters"].mean()), 1),
        },
        {
            "join": "weather (latest record at or before message)",
            "rows": n_out,
            "rows_ok": n_out == n_in,
            "matched_pct": round(weather_matched_pct, 1),
            "direction": "backward (at or before)",
            "tolerance_ms": GFS_TOLERANCE_MS,
            "unmatched_rows": int((~matched_wx).sum()),
            "min_age_ms": int(matched_ages.min()) if len(matched_ages) else None,
            "max_age_ms": int(matched_ages.max()) if len(matched_ages) else None,
            "per_month": per_month_weather,
            "weather_sources": month_sources,
        },
    ]

    pdf = pdf[FUSED_COLUMNS]
    pdf.to_parquet(out, index=False, compression="zstd")

    expected = EXPECTED_OLD["fuse"]
    actual = {
        "rows": n_out,
        "vessels": int(pdf["vessel_id"].nunique()),
        "static_matched_pct": round(static_matched_pct, 1),
        "geo_matched_pct": round(geo_matched_pct, 1),
        "weather_matched_pct": round(weather_matched_pct, 1),
    }
    drift = {
        "rows": actual["rows"] - expected["rows"],
        "vessels": actual["vessels"] - expected["vessels"],
        "static_matched_pct": round(actual["static_matched_pct"] - expected["static_matched_pct"], 1),
        "geo_matched_pct": round(actual["geo_matched_pct"] - expected["geo_matched_pct"], 1),
        "weather_matched_pct": round(actual["weather_matched_pct"] - expected["weather_matched_pct"], 1),
    }
    return {
        "stage": "fuse",
        "joins": join_checks,
        "rows_in": n_in,
        "rows_out": n_out,
        "rows_preserved": n_out == n_in,
        "reconciliation": [
            {
                "step": "clean -> fused (static + geography + weather left joins)",
                "rows_in": n_in,
                "rows_out": n_out,
                "delta": n_out - n_in,
                "reason": "left joins only; every clean message retained exactly once",
            }
        ],
        "weather": {
            "direction": "backward (at or before)",
            "tolerance_ms": GFS_TOLERANCE_MS,
            "tolerance_hours": GFS_TOLERANCE_S / 3600.0,
            "matched_pct": round(weather_matched_pct, 1),
            "monthly_grid_source": True,
            "nearest_grid_point": "3-D unit-sphere KDTree on rounded (lon,lat) weather points",
        },
        "expected": expected,
        "comparison": {"actual": actual, "expected": expected, "drift": drift},
        "checks": {
            "rows_preserved": n_out == n_in,
            "weather_matched_100pct": abs(weather_matched_pct - 100.0) < 1e-9,
            "weather_never_future": bool(
                len(matched_ages) == 0 or float(matched_ages.min()) >= 0.0
            ),
            "weather_within_tolerance": bool(
                len(matched_ages) == 0 or float(matched_ages.max()) <= GFS_TOLERANCE_MS
            ),
            "geo_matched_100pct": abs(geo_matched_pct - 100.0) < 1e-9,
            "static_matched_pct": round(static_matched_pct, 1),
            "output_exists": out.is_file(),
            "output_bytes": int(out.stat().st_size) if out.is_file() else None,
        },
        "output": str(out),
        "elapsed_s": round(time.perf_counter() - started, 3),
    }


# ---------------------------------------------------------------------------
# Stage 5: features + targets (pandas/numpy)
# ---------------------------------------------------------------------------


def run_samples() -> dict:
    """Build trailing features and dead-reckoning residual targets."""
    started = time.perf_counter()
    if not FUSED_PATH.is_file():
        raise FileNotFoundError(f"fused artifact not found: {FUSED_PATH}")
    out = samples_path()
    out.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(FUSED_PATH)
    n_in = int(len(df))
    expected_cols = FUSED_COLUMNS
    missing = [c for c in expected_cols if c not in df.columns]
    if missing:
        raise ValueError(f"fused parquet missing columns: {missing}")

    df = df.sort_values(["segment_id", "t"], kind="mergesort").reset_index(drop=True)

    # Trailing-only per-segment features (no feature reads a later message).
    g = df.groupby("segment_id", sort=False)
    df["dt_prev"] = g["t"].diff() / 1000.0
    df["dlat"] = g["lat"].diff()
    df["dlon"] = g["lon"].diff()
    df["dspeed"] = g["speed"].diff()
    df["dcourse"] = g["course"].diff()
    df["speed_roll5"] = g["speed"].transform(
        lambda s: s.rolling(5, min_periods=1).mean()
    )
    df["msg_idx"] = g.cumcount().astype("int64")
    df["hour"] = ((df["t"] // 3_600_000) % 24).astype("int32")
    df["in_territorial_waters"] = df["in_territorial_waters"].astype(bool)
    df["shiptype"] = pd.to_numeric(df["shiptype"], errors="coerce").astype("float64")
    df["shiptype_code"] = shiptype_codes(df["shiptype"]).to_numpy()

    coverage = []
    leakage = []
    for horizon_s, label in HORIZON_LIST:
        horizon_ms = int(horizon_s) * 1000
        target_lat, target_lon, dt_ms = match_forward_targets(df, horizon_ms, label)
        df[f"{label}_lat"] = target_lat
        df[f"{label}_lon"] = target_lon
        df[f"{label}_dt"] = dt_ms

        dr_lat, dr_lon = dead_reckoning(
            df["lat"].to_numpy(),
            df["lon"].to_numpy(),
            df["speed"].to_numpy(),
            df["course"].to_numpy(),
            horizon_s,
        )
        df[f"dr_{label}_lat"] = dr_lat
        df[f"dr_{label}_lon"] = dr_lon
        north_km, east_km = residual_km(
            target_lat, target_lon, dr_lat, dr_lon, df["lat"].to_numpy()
        )
        df[f"res_{label}_north_km"] = north_km
        df[f"res_{label}_east_km"] = east_km

        n_target = int(df[f"{label}_lat"].notna().sum())
        n_without = int(df[f"{label}_lat"].isna().sum())
        cov_pct = 100.0 * float(df[f"{label}_lat"].notna().mean())
        dt_series = pd.to_numeric(df[f"{label}_dt"], errors="coerce")
        dt_valid = dt_series.dropna()
        dt_min = float(dt_valid.min()) if len(dt_valid) else None
        dt_max = float(dt_valid.max()) if len(dt_valid) else None
        target_null_consistent = bool(
            (df[f"{label}_lat"].isna() == df[f"{label}_lon"].isna()).all()
            and (df[f"{label}_lat"].isna() == dt_series.isna()).all()
        )
        leakage_ok = bool(
            len(dt_valid) > 0
            and dt_min is not None
            and dt_max is not None
            and dt_min >= 0.0
            and dt_max <= float(TARGET_TOLERANCE_MS)
            and bool(target_offset_within_tolerance(dt_valid, TARGET_TOLERANCE_MS).all())
            and target_null_consistent
        )
        coverage.append(
            {
                "horizon": label,
                "horizon_s": int(horizon_s),
                "horizon_min": int(horizon_s // 60),
                "coverage_pct": round(cov_pct, 1),
                "rows_with_target": n_target,
                "rows_without_future": n_without,
            }
        )
        leakage.append(
            {
                "horizon": label,
                "horizon_s": int(horizon_s),
                "direction": "forward",
                "tolerance_ms": TARGET_TOLERANCE_MS,
                "dt_min_ms": dt_min,
                "dt_max_ms": dt_max,
                "dt_min_s": None if dt_min is None else dt_min / 1000.0,
                "dt_max_s": None if dt_max is None else dt_max / 1000.0,
                "target_null_consistent": target_null_consistent,
                "leakage_ok": leakage_ok,
            }
        )

    all_present = (
        df["p900_lat"].notna() & df["p1800_lat"].notna() & df["p3600_lat"].notna()
    )
    all_horizons_present_pct = 100.0 * float(all_present.mean())

    # Trailing-feature leakage checks on the realised table.
    first = df["msg_idx"] == 0
    first_null_cols = ["dt_prev", "dlat", "dlon", "dspeed", "dcourse"]
    first_nulls_ok = all(bool(df.loc[first, c].isna().all()) for c in first_null_cols)
    roll_first = df.loc[first, "speed_roll5"].to_numpy(dtype=float)
    speed_first = df.loc[first, "speed"].to_numpy(dtype=float)
    roll_first_ok = bool(
        np.all(
            (np.isnan(roll_first) & np.isnan(speed_first))
            | np.isclose(roll_first, speed_first, equal_nan=True)
        )
    )
    hour_ok = bool(
        (
            ((df["t"] // 3_600_000) % 24).astype("int32").to_numpy()
            == df["hour"].to_numpy()
        ).all()
    )
    feature_checks = {
        "trailing_only_by_construction": True,
        "first_row_null_features": first_null_cols,
        "first_row_nulls_ok": first_nulls_ok,
        "first_row_speed_roll5_ok": roll_first_ok,
        "msg_idx_min": int(df["msg_idx"].min()) if len(df) else None,
        "hour_utc_ok": hour_ok,
        "shiptype_code_missing_sentinel": -1,
        "shiptype_code_present": "shiptype_code" in df.columns,
        "in_territorial_waters_bool": str(df["in_territorial_waters"].dtype) == "bool",
    }

    missing_out = [c for c in SAMPLES_COLUMNS if c not in df.columns]
    if missing_out:
        raise RuntimeError(f"samples missing columns: {missing_out}")
    df = df[SAMPLES_COLUMNS]
    n_out = int(len(df))
    if n_out != n_in:
        raise RuntimeError(f"samples row count changed: in={n_in}, out={n_out}")

    df.to_parquet(out, index=False, compression="zstd")

    expected = EXPECTED_OLD["samples"]
    actual_cov = {c["horizon"]: c["coverage_pct"] for c in coverage}
    cov_drift = {
        label: round(actual_cov[label] - expected["coverage_pct"][label], 1)
        for label in expected["coverage_pct"]
    }
    actual = {
        "rows": n_out,
        "vessels": int(df["vessel_id"].nunique()),
        "segments": int(df["segment_id"].nunique()),
        "coverage_pct": actual_cov,
        "all_horizons_present_pct": round(all_horizons_present_pct, 1),
    }
    return {
        "stage": "samples",
        "rows_in": n_in,
        "rows_out": n_out,
        "vessels": actual["vessels"],
        "segments": actual["segments"],
        "coverage": coverage,
        "leakage_checks": leakage,
        "all_horizons_present_pct": round(all_horizons_present_pct, 1),
        "feature_leakage_checks": feature_checks,
        "target_policy": "rows lacking a future target are kept with null target columns",
        "dead_reckoning": {
            "units": "speed kn -> m/s factor 1852/3600; flat-earth 111320 m/deg",
            "null_speed_or_course": "treated as 0 (no drift)",
            "residual_km_per_deg": KM_PER_DEG,
        },
        "dt_units": "milliseconds (matched_t - t - horizon_ms); old guide stored seconds",
        "reconciliation": [
            {
                "step": "fused -> samples (features + targets)",
                "rows_in": n_in,
                "rows_out": n_out,
                "delta": n_out - n_in,
                "reason": "no rows dropped; rows without future targets retained with nulls",
            }
        ],
        "expected": expected,
        "comparison": {"actual": actual, "expected": expected, "drift": {
            "rows": actual["rows"] - expected["rows"],
            "vessels": actual["vessels"] - expected["vessels"],
            "segments": actual["segments"] - expected["segments"],
            "all_horizons_present_pct": round(
                actual["all_horizons_present_pct"] - expected["all_horizons_present_pct"], 1
            ),
            "coverage_pct": cov_drift,
        }},
        "checks": {
            "rows_preserved": n_out == n_in,
            "rows_match_expected": n_out == expected["rows"],
            "all_target_leakage_checks_ok": all(x["leakage_ok"] for x in leakage),
            "all_rows_kept_with_nulls": True,
            "sample_columns": SAMPLES_COLUMNS,
            "output_exists": out.is_file(),
            "output_bytes": int(out.stat().st_size) if out.is_file() else None,
        },
        "output": str(out),
        "elapsed_s": round(time.perf_counter() - started, 3),
    }
