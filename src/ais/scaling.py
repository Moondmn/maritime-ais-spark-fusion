"""Real per-month Spark ETL scaling + Spark SQL vs DuckDB Parquet benchmark.

Combines:
1. Per-month Spark ETL timings from ``reports/pipeline.json`` (extract + clean +
   fuse + 3-min resample across the 16-month corpus).
2. Identical SQL queries (``count``, ``filter``, ``groupby``) on materialized v2
   Parquet tables comparing DuckDB (``threads=8``) and Spark SQL (``local[8]``).
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from ais import config
from ais.metrics import utc_now_iso

STAGES: tuple[str, ...] = ("count", "filter", "groupby")
REPS = 3

WORKLOAD_DESCRIPTION = (
    "Parquet scan on clean/resampled AIS messages: count (full scan), filter "
    "(COUNT(*) WHERE speed > 5.0 AND lat > 37.8) and groupby "
    "(vessel_id, month -> COUNT(*), AVG(speed)). Same SQL semantics in "
    "DuckDB and Spark SQL; wall time includes execution and result collection."
)


def _sql(stage: str, source: str) -> str:
    if stage == "count":
        return f"SELECT COUNT(*) AS n FROM {source}"
    if stage == "filter":
        return f"SELECT COUNT(*) AS n FROM {source} WHERE speed > 5.0 AND lat > 37.8"
    if stage == "groupby":
        return (
            f"SELECT vessel_id, month, COUNT(*) AS n, AVG(speed) AS avg_speed "
            f"FROM {source} GROUP BY vessel_id, month"
        )
    raise ValueError(f"unknown scaling stage: {stage}")


def run_scaling_v2(root: str | Path | None = None, reps: int = REPS) -> dict[str, Any]:
    """Combine real per-month Spark ETL timings with Spark vs DuckDB query bench."""
    import duckdb
    import pyarrow.parquet as pq
    from pyspark.sql import SparkSession

    root_path = Path(root) if root is not None else config.ROOT
    t_total = time.perf_counter()

    # 1. Pull real per-month Spark ETL scaling from reports/pipeline.json
    p_path = root_path / "reports" / "pipeline.json"
    etl_months: list[dict[str, Any]] = []
    if p_path.is_file():
        pj = json.loads(p_path.read_text())
        for m in pj.get("months_v2", []):
            etl_months.append({
                "label": m["label"],
                "raw_rows": int(m["raw_rows"]),
                "clean_rows": int(m["clean_rows"]),
                "resampled_rows": int(m["resampled_rows"]),
                "parquet_mb": float(m["parquet_mb"]),
                "extract_s": float(m["extract_s"]),
                "clean_s": float(m["clean_s"]),
                "fuse_resample_s": float(m["fuse_resample_s"]),
                "total_s": float(m["total_s"]),
                "rows_per_sec_raw": round(m["raw_rows"] / max(m["total_s"], 0.1), 0),
            })
    etl_months.sort(key=lambda r: r["raw_rows"])

    # 2. Benchmark Spark SQL vs DuckDB on available v2 clean & resampled Parquet
    clean_base = root_path / "data" / "work_v2" / "clean"
    resamp_base = root_path / "data" / "work_v2" / "resampled"
    bench_sources: list[tuple[str, str, int]] = []

    if resamp_base.is_dir():
        res_files = sorted(str(p) for p in resamp_base.rglob("*.parquet"))
        if res_files:
            n_res = sum(int(pq.ParquetFile(p).metadata.num_rows) for p in res_files)
            bench_sources.append(("resampled_all", str(resamp_base), n_res))

    if clean_base.is_dir():
        clean_parts = sorted(
            p for p in clean_base.glob("year=*/month=*")
            if p.is_dir() and any(p.glob("*.parquet"))
        )
        if clean_parts:
            p0 = clean_parts[0]
            n0 = sum(int(pq.ParquetFile(str(f)).metadata.num_rows) for f in p0.glob("*.parquet"))
            bench_sources.append((f"clean_{p0.parent.name}_{p0.name}", str(p0), n0))
            if len(clean_parts) >= 2:
                n_all = sum(int(pq.ParquetFile(str(f)).metadata.num_rows) for f in clean_base.rglob("*.parquet"))
                bench_sources.append(("clean_all_saved", str(clean_base), n_all))

    results: list[dict[str, Any]] = []
    duck_ver = duckdb.__version__
    for tag, src_dir, n_rows in bench_sources:
        glob_str = (
            str(Path(src_dir) / "**" / "*.parquet")
            if tag.endswith("_all") or tag.endswith("_saved")
            else str(Path(src_dir) / "*.parquet")
        )
        glob_esc = glob_str.replace("'", "''")
        con = duckdb.connect()
        con.execute("SET threads=8")
        try:
            for stage in STAGES:
                sql = _sql(stage, f"read_parquet('{glob_esc}') AS v")
                con.execute(sql).fetchall()  # warm-up
                ts = []
                for _ in range(reps):
                    t0 = time.perf_counter()
                    con.execute(sql).fetchall()
                    ts.append(time.perf_counter() - t0)
                results.append({
                    "dataset": tag,
                    "rows": int(n_rows),
                    "engine": "duckdb",
                    "cores": 8,
                    "stage": stage,
                    "seconds": round(float(np.median(ts)), 4),
                    "min_seconds": round(min(ts), 4),
                    "max_seconds": round(max(ts), 4),
                    "reps": int(reps),
                })
        finally:
            con.close()

    spark_ver = None
    sess_start = None
    if bench_sources:
        t_s = time.perf_counter()
        spark = (
            SparkSession.builder
            .master("local[8]")
            .appName("ais-v2-scaling")
            .config("spark.sql.shuffle.partitions", "32")
            .config("spark.ui.enabled", "false")
            .config("spark.driver.memory", "4g")
            .config("spark.driver.host", "127.0.0.1")
            .config("spark.driver.bindAddress", "127.0.0.1")
            .getOrCreate()
        )
        spark.sparkContext.setLogLevel("ERROR")
        sess_start = round(time.perf_counter() - t_s, 2)
        spark_ver = spark.version
        try:
            for tag, src_dir, n_rows in bench_sources:
                sdf = spark.read.parquet(src_dir)
                sdf.createOrReplaceTempView("v")
                for stage in STAGES:
                    sql = _sql(stage, "v")
                    spark.sql(sql).collect()  # warm-up
                    ts = []
                    for _ in range(reps):
                        t0 = time.perf_counter()
                        spark.sql(sql).collect()
                        ts.append(time.perf_counter() - t0)
                    results.append({
                        "dataset": tag,
                        "rows": int(n_rows),
                        "engine": "spark",
                        "cores": 8,
                        "stage": stage,
                        "seconds": round(float(np.median(ts)), 4),
                        "min_seconds": round(min(ts), 4),
                        "max_seconds": round(max(ts), 4),
                        "reps": int(reps),
                    })
                spark.catalog.dropTempView("v")
        finally:
            spark.stop()

    results.sort(key=lambda r: (r["rows"], r["stage"], r["engine"]))
    return {
        "version": "v2",
        "workload": WORKLOAD_DESCRIPTION,
        "etl_monthly_scaling": etl_months,
        "query_benchmarks": results,
        "duckdb_version": duck_ver,
        "spark_version": spark_ver,
        "spark_session_start_seconds": sess_start,
        "repetitions": int(reps),
        "notes": (
            "Real per-month Spark ETL scaling (extract + clean + fuse + 3-min resample) "
            "combined with Spark SQL (local[8], 4g) vs DuckDB (threads=8) on identical "
            "Parquet files, median of 3 runs after warm-up. Reported honestly as measured: "
            "single-node DuckDB is typically faster on scan/filter/groupby, while Spark "
            "executes the out-of-core multi-month windowing, joins, and MLlib training."
        ),
        "generated_at": utc_now_iso(),
        "total_seconds": round(time.perf_counter() - t_total, 1),
    }
