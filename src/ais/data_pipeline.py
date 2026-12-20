"""v2 out-of-core per-month Apache Spark AIS ETL pipeline.

Per month: extract raw CSV from year zip -> Spark cleaning (bbox, dedup,
null-safe speed < 50 kn, empirical teleport filter < 50 kn, full 64-hex
segment_id) -> Spark fusion (GFS weather with previous-month tail, vectorized
harbour/island/port geography, vessel static metadata) -> Spark applyInPandas
3-minute uniform resampling -> ZSTD Parquet under
``data/work_v2/resampled/year=YYYY/month=MM/``.
"""

from __future__ import annotations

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

from ais.config import (
    BBOX,
    EXTERNAL,
    GFS_TOLERANCE_MS,
    GFS_TOLERANCE_S,
    RAW,
    ROOT,
)

R_KM = 6371.0088
GFS_TOLERANCE_MS = int(GFS_TOLERANCE_MS)
MONTH_ABBR = {
    1: "jan", 2: "feb", 3: "mar", 4: "apr", 5: "may", 6: "jun",
    7: "jul", 8: "aug", 9: "sep", 10: "oct", 11: "nov", 12: "dec",
}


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


def _detect_time_column(csv_path: Path) -> str:
    with open(csv_path, "r", encoding="utf-8-sig", newline="") as handle:
        header = handle.readline().strip()
    columns = [c.strip() for c in header.split(",")]
    if "t" in columns:
        return "t"
    if "timestamp" in columns:
        return "timestamp"
    raise ValueError(f"no t/timestamp column in header of {csv_path}: {columns}")


# v2: Null-Safe Cleaning + Out-of-Core Per-Month Spark ETL
# ===========================================================================


def clean_speed_values(speed, max_valid_kn: float = 50.0) -> np.ndarray:
    """Validate AIS reported speed (kn): preserve NaN, reject <0 or >max_valid_kn.

    Fixes the v1 PySpark ``F.least(NULL, 60.0) -> 60.0`` corruption bug and
    rejects AIS 102.2/102.3 overflow sentinels by mapping them to NaN.
    """
    arr = np.asarray(speed, dtype=np.float64).copy()
    bad = (~np.isfinite(arr)) | (arr < 0.0) | (arr > float(max_valid_kn))
    arr[bad] = np.nan
    return arr


def empirical_speed_kn(lat, lon, t_ms) -> np.ndarray:
    """Compute empirical speed (kn) between consecutive positions of one vessel."""
    lat_a = np.asarray(lat, dtype=np.float64)
    lon_a = np.asarray(lon, dtype=np.float64)
    t_a = np.asarray(t_ms, dtype=np.int64)
    n = len(lat_a)
    out = np.full(n, np.nan, dtype=np.float64)
    if n < 2:
        return out
    d_km = haversine_km(lat_a[:-1], lon_a[:-1], lat_a[1:], lon_a[1:])
    dt_s = (t_a[1:] - t_a[:-1]) / 1000.0
    valid = dt_s > 0.0
    vals = np.full(n - 1, np.nan, dtype=np.float64)
    vals[valid] = (d_km[valid] * 1000.0 / dt_s[valid]) * 3600.0 / 1852.0
    out[1:] = vals
    return out


def filter_teleport_mask(emp_kn, dt_s, max_kn: float = 50.0, min_dt_s: float = 5.0) -> np.ndarray:
    """Boolean keep-mask rejecting GPS teleport jumps (>max_kn over >=min_dt_s)."""
    e = np.asarray(emp_kn, dtype=np.float64)
    d = np.asarray(dt_s, dtype=np.float64)
    teleport = np.isfinite(e) & np.isfinite(d) & (d >= float(min_dt_s)) & (e > float(max_kn))
    return ~teleport


def get_spark_v2(app_name: str = "ais-v2-etl", master: str = "local[8]", driver_memory: str = "4g"):
    """Out-of-core local Spark session tuned for 14 GB RAM / 16-thread laptop."""
    os.environ.setdefault("SPARK_LOCAL_IP", "127.0.0.1")
    src_dir = str(ROOT / "src")
    existing_pp = os.environ.get("PYTHONPATH", "")
    parts = [p for p in existing_pp.split(os.pathsep) if p]
    if src_dir not in parts:
        os.environ["PYTHONPATH"] = os.pathsep.join([src_dir, *parts]) if parts else src_dir
    local_dir = ROOT / "tmp" / "spark-local"
    local_dir.mkdir(parents=True, exist_ok=True)

    from pyspark.sql import SparkSession

    spark = (
        SparkSession.builder
        .master(master)
        .appName(app_name)
        .config("spark.driver.memory", driver_memory)
        .config("spark.sql.shuffle.partitions", "32")
        .config("spark.ui.enabled", "false")
        .config("spark.sql.execution.arrow.pyspark.enabled", "true")
        .config("spark.sql.execution.arrow.maxRecordsPerBatch", "10000")
        .config("spark.ui.showConsoleProgress", "false")
        .config("spark.local.dir", str(local_dir))
        .config("spark.driver.host", "127.0.0.1")
        .config("spark.driver.bindAddress", "127.0.0.1")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")
    return spark


def _spark_schema_from_dtypes(dtypes_map: dict[str, str]):
    from pyspark.sql.types import (
        DoubleType, IntegerType, LongType, ShortType, ByteType,
        StringType, StructField, StructType,
    )
    mapping = {
        "int64": LongType(),
        "int32": IntegerType(),
        "int16": ShortType(),
        "int8": ByteType(),
        "float64": DoubleType(),
        "string": StringType(),
    }
    return StructType([StructField(col, mapping[dt], True) for col, dt in dtypes_map.items()])


def _load_static_v2_records():
    """Load static vessel metadata with clean shiptype_group and is_greek_flag."""
    from ais.config import map_shiptype_group

    path = EXTERNAL / "ais_static" / "unipi_ais_static.csv"
    static = pd.read_csv(path)
    static = static.drop_duplicates("vessel_id")
    rows = []
    for row in static.itertuples(index=False):
        vid = str(row.vessel_id)
        raw_c = "" if pd.isna(row.country) else str(row.country).strip().upper()
        is_gr = 1 if raw_c in ("GREECE", "GR", "GRC") else 0
        st = None if pd.isna(row.shiptype) else float(row.shiptype)
        st_grp = int(map_shiptype_group(st))
        rows.append((vid, st, st_grp, is_gr))
    return rows, int(len(rows))


def _make_v2_enrich_fn(geo_bundle, point_lon, point_lat, point_ids, global_ts_ms, tol_ms):
    """Build mapInPandas callable enriching cleaned rows with geo + weather keys."""
    pts_lon = np.asarray(point_lon, dtype=np.float64)
    pts_lat = np.asarray(point_lat, dtype=np.float64)
    pts_ids = np.asarray(point_ids, dtype=np.int64)
    ts_ms = np.asarray(global_ts_ms, dtype=np.int64)
    tol = int(tol_ms)

    def enrich(iterator):
        from sklearn.neighbors import KDTree
        from ais.geo_features import GeoEnricher

        geo = GeoEnricher(bundle=geo_bundle)

        def xyz(lon_deg, lat_deg):
            lon_r = np.radians(np.asarray(lon_deg, dtype=np.float64))
            lat_r = np.radians(np.asarray(lat_deg, dtype=np.float64))
            return np.column_stack(
                [np.cos(lat_r) * np.cos(lon_r), np.cos(lat_r) * np.sin(lon_r), np.sin(lat_r)]
            )

        tree = KDTree(xyz(pts_lon, pts_lat))
        for pdf in iterator:
            n = len(pdf)
            out = pdf.copy()
            if n == 0:
                out["dist_nearest_harbour_km"] = np.array([], dtype=np.float64)
                out["nearest_harbour"] = np.array([], dtype=object)
                out["nearest_harbour_type"] = np.array([], dtype=np.int8)
                out["harbour_rel_sin"] = np.array([], dtype=np.float64)
                out["harbour_rel_cos"] = np.array([], dtype=np.float64)
                out["in_piraeus_port"] = np.array([], dtype=np.int8)
                out["dist_nearest_island_km"] = np.array([], dtype=np.float64)
                out["island_rel_sin"] = np.array([], dtype=np.float64)
                out["island_rel_cos"] = np.array([], dtype=np.float64)
                out["_point_id"] = np.array([], dtype=np.int64)
                out["_wx_slot"] = np.array([], dtype=np.int64)
                yield out
                continue

            lat = pdf["lat"].to_numpy(dtype=np.float64)
            lon = pdf["lon"].to_numpy(dtype=np.float64)
            course = pdf["course"].to_numpy(dtype=np.float64)
            t = pdf["t"].to_numpy(dtype=np.int64)

            g = geo.enrich(lat, lon, course)
            for k, v in g.items():
                out[k] = v

            _, idx = tree.query(xyz(lon, lat), k=1)
            out["_point_id"] = pts_ids[idx[:, 0]].astype(np.int64)

            # Backward-only weather timestamp lookup within tol (3 h)
            slot = np.full(n, -1, dtype=np.int64)
            pos = np.searchsorted(ts_ms, t, side="right") - 1
            valid_pos = pos >= 0
            if np.any(valid_pos):
                cand = ts_ms[pos[valid_pos]]
                ages = t[valid_pos] - cand
                ok = (ages >= 0) & (ages <= tol)
                tmp = np.full(int(valid_pos.sum()), -1, dtype=np.int64)
                tmp[ok] = cand[ok]
                slot[valid_pos] = tmp
            out["_wx_slot"] = slot
            yield out

    return enrich


def _make_v2_resample_udf():
    def _fn(pdf: pd.DataFrame) -> pd.DataFrame:
        from ais.resample import resample_segment_pdf
        return resample_segment_pdf(pdf)
    return _fn


def _audit_resampled_partition(part_dir: Path) -> dict:
    """Fast DuckDB/PyArrow invariant audit on a single written month partition."""
    con = duckdb.connect()
    try:
        glob_path = str(part_dir / "*.parquet").replace("'", "''")
        q = f"""
            SELECT
                COUNT(*) AS rows,
                COUNT(DISTINCT vessel_id) AS vessels,
                COUNT(DISTINCT segment_id) AS segments,
                MAX(speed) AS max_speed,
                MIN(speed) AS min_speed,
                SUM(CASE WHEN speed = 60.0 THEN 1 ELSE 0 END) AS n_speed_60,
                SUM(CASE WHEN speed IS NULL THEN 1 ELSE 0 END) AS n_speed_null,
                MAX(ABS(dcourse_deg_wrapped)) AS max_abs_dcourse,
                STDDEV(dist_nearest_island_km) AS std_island_km,
                STDDEV(dist_nearest_harbour_km) AS std_harbour_km,
                AVG(in_piraeus_port) AS pct_piraeus_port,
                AVG(CASE WHEN vis_km IS NOT NULL THEN 1.0 ELSE 0.0 END) AS vis_cov,
                AVG(CASE WHEN gust IS NOT NULL THEN 1.0 ELSE 0.0 END) AS gust_cov,
                MIN(t - _wx_t_ms) AS min_wx_age_ms,
                MAX(t - _wx_t_ms) AS max_wx_age_ms,
                SUM(valid_hist) AS n_valid_hist,
                SUM(valid_p900) AS n_valid_p900,
                SUM(valid_p1800) AS n_valid_p1800,
                SUM(valid_p3600) AS n_valid_p3600,
                SUM(CASE WHEN valid_p3600 = 1 AND speed > 0.5 THEN 1 ELSE 0 END) AS n_p3600_underway,
                SUM(is_maneuver) AS n_maneuver
            FROM read_parquet('{glob_path}')
        """
        row = con.execute(q).fetchone()
        cols = [d[0] for d in con.description]
        d = dict(zip(cols, row))
        for k, v in list(d.items()):
            if isinstance(v, (np.generic,)):
                d[k] = v.item()
            elif isinstance(v, float) and not np.isfinite(v):
                d[k] = None
        return d
    finally:
        con.close()


def run_v2_etl_month(
    spark,
    year: int,
    month: int,
    geo_bundle,
    static_sdf,
    out_base: Path,
    clean_out_base: Path | None = None,
    save_clean_sample: bool = False,
) -> dict:
    """Process one (year, month) end-to-end out-of-core in Spark and delete temp CSV."""
    from pyspark import StorageLevel
    from pyspark.sql import Window
    from pyspark.sql import functions as F
    from pyspark.sql.types import (
        ByteType, DoubleType, IntegerType, LongType, ShortType,
        StringType, StructField, StructType,
    )
    from ais.config import (
        EMPIRICAL_SPEED_MAX_KN,
        EMPIRICAL_SPEED_MIN_DT_S,
        FUSED_V2_COLUMNS,
        MIN_SEGMENT_MSGS_V2,
        RESAMPLED_DTYPES,
        SEGMENT_GAP_S_V2,
        SPEED_MAX_VALID_KN,
    )
    from ais.weather import load_weather_with_prev_tail

    t_start = time.perf_counter()
    zip_path = RAW / f"unipi_ais_dynamic_{int(year)}.zip"
    if not zip_path.is_file():
        raise FileNotFoundError(f"raw year zip not found: {zip_path}")
    abbr = MONTH_ABBR[int(month)]
    member = f"unipi_ais_dynamic_{abbr}{int(year)}.csv"
    extract_root = ROOT / "tmp" / "extract"
    extract_root.mkdir(parents=True, exist_ok=True)
    part_dir = out_base / f"year={int(year)}" / f"month={int(month):02d}"
    part_dir.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix=f"m_{year}_{month:02d}_", dir=str(extract_root)) as tmpdir:
        csv_path = Path(tmpdir) / member
        t_ext = time.perf_counter()
        with zipfile.ZipFile(zip_path) as zf:
            if member not in zf.namelist():
                raise FileNotFoundError(f"zip member missing: {member} in {zip_path}")
            with zf.open(member) as src, open(csv_path, "wb") as dst:
                shutil.copyfileobj(src, dst, 1 << 22)
        time_col = _detect_time_column(csv_path)
        ext_s = time.perf_counter() - t_ext

        t_clean = time.perf_counter()
        raw_df = (
            spark.read
            .option("header", "true")
            .option("inferSchema", "false")
            .csv(str(csv_path))
            .select(
                F.col(time_col).cast("long").alias("t"),
                F.col("vessel_id").cast("string").alias("vessel_id"),
                F.col("lon").cast("double").alias("lon"),
                F.col("lat").cast("double").alias("lat"),
                F.col("heading").cast("double").alias("heading"),
                F.col("speed").cast("double").alias("speed"),
                F.col("course").cast("double").alias("course"),
            )
            .filter(F.col("t").isNotNull() & F.col("vessel_id").isNotNull())
        )
        n_raw = int(raw_df.count())

        # Step 1: dedup (t, vessel_id)
        w_dupe = Window.partitionBy("t", "vessel_id").orderBy(
            F.col("lon").asc_nulls_last(),
            F.col("lat").asc_nulls_last(),
            F.col("heading").asc_nulls_last(),
            F.col("speed").asc_nulls_last(),
            F.col("course").asc_nulls_last(),
        )
        ded = (
            raw_df.withColumn("_rn", F.row_number().over(w_dupe))
            .filter(F.col("_rn") == 1)
            .drop("_rn")
        )

        # Step 2: bbox + NULL-SAFE speed/course/heading validation (NO F.least!)
        lon_min, lon_max = BBOX["lon"]
        lat_min, lat_max = BBOX["lat"]
        clean = (
            ded.filter(
                F.col("lat").isNotNull() & F.col("lon").isNotNull()
                & (F.col("lat") >= lat_min) & (F.col("lat") <= lat_max)
                & (F.col("lon") >= lon_min) & (F.col("lon") <= lon_max)
            )
            .withColumn(
                "speed",
                F.when(F.col("speed").isNull(), F.lit(None).cast("double"))
                .when(
                    (F.col("speed") < 0.0) | (F.col("speed") > F.lit(SPEED_MAX_VALID_KN)),
                    F.lit(None).cast("double"),
                )
                .otherwise(F.col("speed")),
            )
            .withColumn(
                "course",
                F.when(
                    F.col("course").isNull() | (F.col("course") < 0.0) | (F.col("course") >= 360.0),
                    F.lit(None).cast("double"),
                ).otherwise(F.col("course")),
            )
            .withColumn(
                "heading",
                F.when(
                    F.col("heading").isNull()
                    | (F.col("heading") < 0.0)
                    | (F.col("heading") >= 360.0)
                    | (F.col("heading") == 511.0),
                    F.lit(None).cast("double"),
                ).otherwise(F.col("heading")),
            )
        )

        # Step 3: empirical speed teleport filter (Spark SQL Haversine)
        w_v = Window.partitionBy("vessel_id").orderBy("t")
        p_lat = F.radians(F.lag("lat").over(w_v))
        c_lat = F.radians(F.col("lat"))
        dphi = c_lat - p_lat
        dlam = F.radians(F.col("lon") - F.lag("lon").over(w_v))
        a_expr = F.pow(F.sin(dphi * 0.5), 2) + F.cos(p_lat) * F.cos(c_lat) * F.pow(F.sin(dlam * 0.5), 2)
        dist_km_expr = 2.0 * F.lit(R_KM) * F.asin(F.sqrt(F.least(F.lit(1.0), F.greatest(F.lit(0.0), a_expr))))
        dt_s_expr = (F.col("t") - F.lag("t").over(w_v)) / F.lit(1000.0)
        emp_kn_expr = F.when(dt_s_expr >= F.lit(EMPIRICAL_SPEED_MIN_DT_S), (dist_km_expr * 1000.0 / dt_s_expr) * (3600.0 / 1852.0))

        clean = (
            clean.withColumn("_emp_kn", emp_kn_expr)
            .filter(F.col("_emp_kn").isNull() | (F.col("_emp_kn") <= F.lit(EMPIRICAL_SPEED_MAX_KN)))
            .drop("_emp_kn")
        )

        # Step 4: per-month segmentation with FULL 64-char vessel_id (gap > 1800 s)
        seg = (
            clean.withColumn("_t_prev", F.lag("t").over(w_v))
            .withColumn(
                "_seg_start",
                (
                    F.col("_t_prev").isNull()
                    | ((F.col("t") - F.col("_t_prev")) > F.lit(SEGMENT_GAP_S_V2 * 1000))
                ).cast("int"),
            )
            .withColumn("_seg_no", F.sum("_seg_start").over(w_v))
        )
        w_seg = Window.partitionBy("vessel_id", "_seg_no")
        seg = (
            seg.withColumn("_seg_msgs", F.count(F.lit(1)).over(w_seg))
            .filter(F.col("_seg_msgs") >= int(MIN_SEGMENT_MSGS_V2))
            .withColumn(
                "segment_id",
                F.concat_ws(
                    "-",
                    F.lit(f"{int(year)}-{int(month):02d}"),
                    F.col("vessel_id"),
                    F.lpad(F.col("_seg_no").cast("string"), 5, "0"),
                ),
            )
            .withColumn("year", F.lit(int(year)).cast("int"))
            .withColumn("month", F.lit(int(month)).cast("int"))
            .drop("_t_prev", "_seg_start", "_seg_no", "_seg_msgs")
            .persist(StorageLevel.MEMORY_AND_DISK)
        )
        n_clean = int(seg.count())
        clean_s = time.perf_counter() - t_clean

        # Optionally save a clean month partition for scaling benchmark
        if save_clean_sample and clean_out_base is not None:
            cp = clean_out_base / f"year={int(year)}" / f"month={int(month):02d}"
            seg.select("t", "vessel_id", "lon", "lat", "heading", "speed", "course", "year", "month", "segment_id").write.mode("overwrite").option("compression", "zstd").parquet(str(cp))

        # Step 5: fuse static + geo + cross-month backward weather
        t_fuse = time.perf_counter()
        wx_df, pts_df = load_weather_with_prev_tail(year, month)
        global_ts = np.sort(wx_df["t_ms"].unique().astype(np.int64))
        enrich_schema = StructType([
            StructField("t", LongType(), True),
            StructField("vessel_id", StringType(), True),
            StructField("lon", DoubleType(), True),
            StructField("lat", DoubleType(), True),
            StructField("heading", DoubleType(), True),
            StructField("speed", DoubleType(), True),
            StructField("course", DoubleType(), True),
            StructField("segment_id", StringType(), True),
            StructField("year", IntegerType(), True),
            StructField("month", IntegerType(), True),
            StructField("dist_nearest_harbour_km", DoubleType(), True),
            StructField("nearest_harbour", StringType(), True),
            StructField("nearest_harbour_type", ByteType(), True),
            StructField("harbour_rel_sin", DoubleType(), True),
            StructField("harbour_rel_cos", DoubleType(), True),
            StructField("in_piraeus_port", ByteType(), True),
            StructField("dist_nearest_island_km", DoubleType(), True),
            StructField("island_rel_sin", DoubleType(), True),
            StructField("island_rel_cos", DoubleType(), True),
            StructField("_point_id", LongType(), True),
            StructField("_wx_slot", LongType(), True),
        ])
        enrich_fn = _make_v2_enrich_fn(
            geo_bundle,
            pts_df["lon_r"].to_numpy(),
            pts_df["lat_r"].to_numpy(),
            pts_df["point_id"].to_numpy(),
            global_ts,
            GFS_TOLERANCE_MS,
        )
        wx_cols = ["point_id", "t_ms", "tmp_c", "wspd", "ugrd", "vgrd", "gust", "prmsl", "dprmsl_3h", "rh", "apcp", "vis_km"]
        wx_sdf = spark.createDataFrame(wx_df[wx_cols]).withColumnRenamed("t_ms", "_wx_t_ms")

        fused = (
            seg.select("t", "vessel_id", "lon", "lat", "heading", "speed", "course", "segment_id", "year", "month")
            .mapInPandas(enrich_fn, schema=enrich_schema)
            .join(F.broadcast(static_sdf), on="vessel_id", how="left")
            .withColumn("shiptype_group", F.coalesce(F.col("shiptype_group"), F.lit(0).cast("short")))
            .withColumn("is_greek_flag", F.coalesce(F.col("is_greek_flag"), F.lit(0).cast("byte")))
            .join(
                F.broadcast(wx_sdf),
                (F.col("_point_id") == F.col("point_id")) & (F.col("_wx_slot") == F.col("_wx_t_ms")),
                "left",
            )
            .withColumn(
                "_theta", F.radians(F.col("course"))
            )
            .withColumn(
                "headwind_ms",
                F.when(F.col("course").isNotNull(), -(F.col("ugrd") * F.sin("_theta") + F.col("vgrd") * F.cos("_theta"))),
            )
            .withColumn(
                "crosswind_ms",
                F.when(F.col("course").isNotNull(), F.col("ugrd") * F.cos("_theta") - F.col("vgrd") * F.sin("_theta")),
            )
            .select(*FUSED_V2_COLUMNS)
        )

        # Step 6: uniform 3-min resampling directly to partitioned Parquet
        resampled_schema = _spark_schema_from_dtypes(RESAMPLED_DTYPES)
        resampled = fused.groupby("segment_id").applyInPandas(
            _make_v2_resample_udf(), schema=resampled_schema
        )
        resampled.write.mode("overwrite").option("compression", "zstd").parquet(str(part_dir))
        seg.unpersist()
        fuse_resamp_s = time.perf_counter() - t_fuse

    audit = _audit_resampled_partition(part_dir)
    total_s = time.perf_counter() - t_start
    parq_bytes = sum(p.stat().st_size for p in part_dir.glob("*.parquet"))
    ok_speed60 = int(audit.get("n_speed_60") or 0) == 0
    ok_max_spd = (audit.get("max_speed") is None) or (float(audit["max_speed"]) <= 50.0 + 1e-6)
    ok_dc = (audit.get("max_abs_dcourse") is None) or (float(audit["max_abs_dcourse"]) <= 180.0 + 1e-6)
    from ais.config import MAX_INTERP_GAP_S
    ok_wx = (audit.get("min_wx_age_ms") is None) or (
        int(audit["min_wx_age_ms"]) >= 0
        and int(audit["max_wx_age_ms"]) <= (GFS_TOLERANCE_MS + int(MAX_INTERP_GAP_S) * 1000)
    )
    ok_geo = (audit.get("std_island_km") or 0.0) > 0.0 and (audit.get("std_harbour_km") or 0.0) > 0.0

    result = {
        "year": int(year),
        "month": int(month),
        "label": f"{int(year)}-{int(month):02d}",
        "raw_rows": n_raw,
        "clean_rows": n_clean,
        "resampled_rows": int(audit.get("rows") or 0),
        "compression_vs_raw": round(n_raw / max(int(audit.get("rows") or 1), 1), 2),
        "parquet_bytes": int(parq_bytes),
        "parquet_mb": round(parq_bytes / (1024 ** 2), 2),
        "extract_s": round(ext_s, 2),
        "clean_s": round(clean_s, 2),
        "fuse_resample_s": round(fuse_resamp_s, 2),
        "total_s": round(total_s, 2),
        "audit": audit,
        "checks": {
            "zero_fake_speed_60": ok_speed60,
            "max_speed_le_50": ok_max_spd,
            "max_abs_dcourse_le_180": ok_dc,
            "weather_backward_valid": ok_wx,
            "geo_non_constant": ok_geo,
        },
        "all_checks_ok": bool(ok_speed60 and ok_max_spd and ok_dc and ok_wx and ok_geo),
        "output_dir": str(part_dir),
    }
    print(
        f"[etl_v2] {result['label']}: raw={n_raw:,} -> clean={n_clean:,} -> "
        f"3m={result['resampled_rows']:,} ({result['compression_vs_raw']}x, {result['parquet_mb']} MB) | "
        f"p3600_underway={audit.get('n_p3600_underway', 0):,} | "
        f"ok={result['all_checks_ok']} ({result['total_s']:.1f}s)",
        flush=True,
    )
    return result


def run_v2_pipeline(profile: str = "dev_local", resume: bool = True, master: str = "local[8]", driver_memory: str = "4g") -> dict:
    """Run out-of-core per-month Spark ETL for a named profile and write reports/pipeline.json."""
    from pyspark.sql.types import ByteType, DoubleType, ShortType, StringType, StructField, StructType
    from ais.config import (
        EMPIRICAL_SPEED_MAX_KN, HISTORY_STEPS, HORIZON_STEPS, LOCAL_TZ,
        MAX_INTERP_GAP_S, PROFILES, RESAMPLE_STEP_S, SEGMENT_GAP_S_V2,
        SPEED_MAX_VALID_KN, STATIC_UNIQUE_VESSELS, WORK_V2_CLEAN,
        WORK_V2_RESAMPLED, profile_months,
    )
    from ais.geo_features import load_geo_bundle

    t_all = time.perf_counter()
    months = profile_months(profile)
    out_base = WORK_V2_RESAMPLED
    clean_base = WORK_V2_CLEAN
    out_base.mkdir(parents=True, exist_ok=True)
    clean_base.mkdir(parents=True, exist_ok=True)
    report_path = ROOT / "reports" / "pipeline.json"

    prev_report = {}
    if report_path.is_file():
        try:
            prev_report = json.loads(report_path.read_text())
        except Exception:
            prev_report = {}
    by_label = {m["label"]: m for m in prev_report.get("months_v2", []) if isinstance(m, dict) and "label" in m}

    # Check which months actually need running
    pending = []
    for yr, mo in months:
        lbl = f"{yr}-{mo:02d}"
        part_dir = out_base / f"year={yr}" / f"month={mo:02d}"
        has_parq = part_dir.is_dir() and any(part_dir.glob("*.parquet"))
        if resume and lbl in by_label and by_label[lbl].get("all_checks_ok") and has_parq:
            print(f"[etl_v2] {lbl}: complete, skipped (--resume)", flush=True)
            continue
        pending.append((yr, mo))

    if pending:
        geo_bundle = load_geo_bundle()
        static_rows, n_static = _load_static_v2_records()
        static_schema = StructType([
            StructField("vessel_id", StringType(), False),
            StructField("shiptype", DoubleType(), True),
            StructField("shiptype_group", ShortType(), False),
            StructField("is_greek_flag", ByteType(), False),
        ])
        spark = get_spark_v2("ais-v2-etl", master=master, driver_memory=driver_memory)
        try:
            static_sdf = spark.createDataFrame(static_rows, schema=static_schema).persist()
            # Keep clean Parquet for 3 representative months (for Spark vs DuckDB scaling benchmark)
            clean_keep = {(2018, 1), (2018, 6), (2018, 7)}
            for yr, mo in pending:
                res = run_v2_etl_month(
                    spark, yr, mo, geo_bundle, static_sdf, out_base,
                    clean_out_base=clean_base,
                    save_clean_sample=((yr, mo) in clean_keep),
                )
                by_label[res["label"]] = res
                # Persist progress immediately after each month!
                _save_v2_pipeline_report(
                    report_path, profile, months, by_label, n_static, time.perf_counter() - t_all
                )
            static_sdf.unpersist()
        finally:
            try:
                spark.catalog.clearCache()
            finally:
                spark.stop()
    else:
        n_static = STATIC_UNIQUE_VESSELS

    final = _save_v2_pipeline_report(
        report_path, profile, months, by_label, n_static, time.perf_counter() - t_all
    )
    return final


def _save_v2_pipeline_report(report_path: Path, profile: str, months: list[tuple[int, int]], by_label: dict, n_static: int, elapsed_s: float) -> dict:
    from ais.config import (
        EMPIRICAL_SPEED_MAX_KN, HISTORY_STEPS, HORIZON_STEPS, LOCAL_TZ,
        MAX_INTERP_GAP_S, PROFILES, RESAMPLE_STEP_S, SEGMENT_GAP_S_V2,
        SPEED_MAX_VALID_KN, STATIC_UNIQUE_VESSELS, WORK_V2_RESAMPLED,
    )
    ordered = [by_label[f"{y}-{m:02d}"] for y, m in months if f"{y}-{m:02d}" in by_label]
    tot_raw = sum(m["raw_rows"] for m in ordered)
    tot_clean = sum(m["clean_rows"] for m in ordered)
    tot_res = sum(m["resampled_rows"] for m in ordered)
    tot_mb = round(sum(m["parquet_mb"] for m in ordered), 2)
    report = {
        "version": "v2",
        "profile": profile,
        "split": {k: [f"{y}-{m:02d}" for y, m in v] for k, v in PROFILES[profile].items()},
        "config": {
            "bbox": BBOX,
            "segment_gap_s": SEGMENT_GAP_S_V2,
            "resample_step_s": RESAMPLE_STEP_S,
            "max_interp_gap_s": MAX_INTERP_GAP_S,
            "history_steps": HISTORY_STEPS,
            "horizon_steps": HORIZON_STEPS,
            "speed_max_valid_kn": SPEED_MAX_VALID_KN,
            "empirical_speed_max_kn": EMPIRICAL_SPEED_MAX_KN,
            "local_tz": LOCAL_TZ,
            "gfs_tolerance_s": GFS_TOLERANCE_S,
            "static_unique_vessels": STATIC_UNIQUE_VESSELS,
        },
        "months_completed": len(ordered),
        "months_expected": len(months),
        "totals": {
            "raw_rows": int(tot_raw),
            "clean_rows": int(tot_clean),
            "resampled_rows": int(tot_res),
            "parquet_mb": tot_mb,
            "compression_vs_raw": round(tot_raw / max(tot_res, 1), 2),
            "all_checks_ok": bool(ordered) and all(m["all_checks_ok"] for m in ordered),
        },
        "static_registry_unique_vessels": int(n_static),
        "months_v2": ordered,
        "outage_note": "June 2019 (486,325 rows, ~93% collection shortfall) explicitly excluded from full_16m.",
        "output_base": str(WORK_V2_RESAMPLED),
        "elapsed_s": round(elapsed_s, 2),
        "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = report_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(report, indent=2) + "\n")
    tmp.replace(report_path)
    return report
