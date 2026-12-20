"""Spark vs DuckDB workload scaling on the same Parquet message table.

Workload (identical SQL semantics in both engines over the clean messages):
* ``count``   - SELECT COUNT(*) over all rows;
* ``filter``  - SELECT COUNT(*) WHERE speed > 5.0 AND lat > 37.8;
* ``groupby`` - SELECT vessel_id, month, COUNT(*), AVG(speed) GROUP BY vessel_id, month.

Sweep: data size in {250k, 500k, 1.427M} rows x cores/threads in {1,2,4,8}
x engine in {duckdb, spark local[N]}. Each timing is the median of 3
repetitions after an untimed warm-up; result collection is included, query
setup is not. Spark session startup overhead is measured and reported
separately (session_start_seconds). Fixed-size Parquet subsets are written
once ahead of the timed runs so both engines scan exactly M rows.

Spark runs sequentially (one local[N] session at a time, driver 2g, shuffle
partitions 16, UI off) to respect the 14 GB shared laptop; Spark local[8] is
used only in this dedicated stage.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from ais.metrics import resolve_data_paths, r4, utc_now_iso, write_json

DEFAULT_SIZES: list[int] = [250_000, 500_000, 1_427_200]
DEFAULT_CORES: list[int] = [1, 2, 4, 8]
STAGES: tuple[str, ...] = ("count", "filter", "groupby")
REPS = 3

WORKLOAD_DESCRIPTION = (
    "Parquet scan on clean AIS messages: count (full scan), filter "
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
        return (f"SELECT vessel_id, month, COUNT(*) AS n, AVG(speed) AS avg_speed "
                f"FROM {source} GROUP BY vessel_id, month")
    raise ValueError(f"unknown scaling stage: {stage}")


def _prepare_subsets(clean_path: Path, sizes: Sequence[int], subset_dir: Path,
                     file_rows: int) -> dict[int, Path]:
    """Create fixed-row Parquet subsets once; full size reuses the source file."""
    import duckdb

    subset_dir.mkdir(parents=True, exist_ok=True)
    out: dict[int, Path] = {}
    src_escaped = str(clean_path).replace("'", "''")
    con = duckdb.connect()
    try:
        con.execute("SET threads=4")
        for m in sizes:
            if m >= file_rows:
                out[int(m)] = clean_path
                continue
            dst = subset_dir / f"clean_{int(m)}.parquet"
            if not dst.exists():
                dst_escaped = str(dst).replace("'", "''")
                con.execute(
                    f"COPY (SELECT * FROM read_parquet('{src_escaped}') LIMIT {int(m)}) "
                    f"TO '{dst_escaped}' (FORMAT PARQUET)")
            out[int(m)] = dst
    finally:
        con.close()
    return out


def _time_duckdb(clean_subsets: dict[int, Path], sizes: Sequence[int],
                 cores_list: Sequence[int], stages: Sequence[str],
                 reps: int) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """DuckDB timings for every (threads, rows, stage) combination."""
    import duckdb

    rows_out: list[dict[str, Any]] = []
    meta: dict[str, Any] = {"version": duckdb.__version__, "timings": {}}
    for cores in cores_list:
        con = duckdb.connect()
        con.execute(f"SET threads={int(cores)}")
        try:
            for m in sizes:
                path = clean_subsets[int(m)]
                src = "read_parquet('" + str(path).replace("'", "''") + "') AS v"
                for stage in stages:
                    sql = _sql(stage, src)
                    # untimed warm-up
                    con.execute(sql).fetchall()
                    times = []
                    for _ in range(reps):
                        t0 = time.perf_counter()
                        con.execute(sql).fetchall()
                        times.append(time.perf_counter() - t0)
                    times.sort()
                    median = float(np.median(times))
                    rows_out.append({
                        "engine": "duckdb",
                        "cores": int(cores),
                        "rows": int(m),
                        "stage": stage,
                        "seconds": round(median, 4),
                        "reps": int(reps),
                        "min_seconds": round(min(times), 4),
                        "max_seconds": round(max(times), 4),
                    })
        finally:
            con.close()
    return rows_out, meta


def _time_spark(clean_subsets: dict[int, Path], sizes: Sequence[int],
                cores_list: Sequence[int], stages: Sequence[str],
                reps: int, root: Path) -> tuple[list[dict[str, Any]], dict[str, float]]:
    """Spark local[N] timings, one sequential session per core count."""
    from pyspark.sql import SparkSession

    rows_out: list[dict[str, Any]] = []
    session_start: dict[str, float] = {}
    for cores in cores_list:
        t_sess = time.perf_counter()
        spark = (SparkSession.builder
                 .master(f"local[{int(cores)}]")
                 .appName("ais-scaling")
                 .config("spark.sql.shuffle.partitions", "16")
                 .config("spark.ui.enabled", "false")
                 .config("spark.driver.memory", "2g")
                 .config("spark.driver.host", "127.0.0.1")
                 .config("spark.driver.bindAddress", "127.0.0.1")
                 .getOrCreate())
        session_start[f"local[{int(cores)}]"] = round(time.perf_counter() - t_sess, 2)
        try:
            for m in sizes:
                path = clean_subsets[int(m)]
                sdf = spark.read.parquet(str(path))
                sdf.createOrReplaceTempView("v")
                for stage in stages:
                    sql = _sql(stage, "v")
                    # untimed warm-up + force execution
                    spark.sql(sql).collect()
                    times = []
                    for _ in range(reps):
                        t0 = time.perf_counter()
                        spark.sql(sql).collect()
                        times.append(time.perf_counter() - t0)
                    times.sort()
                    median = float(np.median(times))
                    rows_out.append({
                        "engine": "spark",
                        "cores": int(cores),
                        "rows": int(m),
                        "stage": stage,
                        "seconds": round(median, 4),
                        "reps": int(reps),
                        "min_seconds": round(min(times), 4),
                        "max_seconds": round(max(times), 4),
                    })
                spark.catalog.dropTempView("v")
        finally:
            spark.stop()
    return rows_out, session_start


def run_scaling_stage(
    root: str | Path | None = None,
    sizes: Sequence[int] | None = None,
    cores_list: Sequence[int] | None = None,
    stages: Sequence[str] = STAGES,
    reps: int = REPS,
    clean_path: str | Path | None = None,
    subset_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Run the full Spark-vs-DuckDB core/size sweep and return the report."""
    import pyarrow.parquet as pq

    t_total = time.perf_counter()
    paths = resolve_data_paths(root)
    root_path = Path(root) if root is not None else paths["root"]
    src = Path(clean_path) if clean_path is not None else paths["clean"]
    if not src.exists():
        raise FileNotFoundError(f"clean messages table not found: {src}")
    file_rows = int(pq.ParquetFile(src).metadata.num_rows)
    if sizes is None:
        sizes = [m for m in DEFAULT_SIZES if m <= file_rows]
        if file_rows not in sizes:
            sizes.append(file_rows)
    sizes = sorted(set(int(m) for m in sizes if int(m) <= file_rows))
    if cores_list is None:
        cores_list = list(DEFAULT_CORES)
    sub_dir = Path(subset_dir) if subset_dir is not None else root_path / "tmp/modeling/scaling_data"
    print(f"[scaling] source: {src} rows={file_rows}; sizes={sizes}; "
          f"cores={list(cores_list)}; stages={list(stages)}")
    subsets = _prepare_subsets(src, sizes, sub_dir, file_rows)
    print(f"[scaling] subsets ready: { {k: str(v) for k, v in subsets.items()} }")

    t0 = time.perf_counter()
    duck_rows, duck_meta = _time_duckdb(subsets, sizes, cores_list, stages, reps)
    duck_seconds = time.perf_counter() - t0
    print(f"[scaling] duckdb done in {duck_seconds:.1f}s")
    t0 = time.perf_counter()
    spark_rows, session_start = _time_spark(
        subsets, sizes, cores_list, stages, reps, root_path)
    spark_seconds = time.perf_counter() - t0
    print(f"[scaling] spark done in {spark_seconds:.1f}s "
          f"(session start {session_start})")

    results = duck_rows + spark_rows
    results.sort(key=lambda r: (r["rows"], r["stage"], r["engine"], r["cores"]))
    total = time.perf_counter() - t_total
    report = {
        "workload": WORKLOAD_DESCRIPTION,
        "dataset_rows": [int(m) for m in sizes],
        "results": results,
        "source": str(src),
        "source_rows": file_rows,
        "subsets": {str(k): str(v) for k, v in subsets.items()},
        "engines": {"duckdb": duck_meta, "spark": "local[N] driver 2g"},
        "duckdb_version": duck_meta.get("version"),
        "spark_version": __import__("pyspark").__version__,
        "session_start_seconds": session_start,
        "engine_total_seconds": {"duckdb": round(duck_seconds, 1),
                                 "spark": round(spark_seconds, 1)},
        "repetitions": int(reps),
        "notes": (
            "Wall time = query execution + result collection, median of "
            f"{reps} repetitions after an untimed warm-up; Parquet subset "
            "creation and engine/session startup excluded (Spark session "
            "startup reported separately in session_start_seconds). Both "
            "engines read the same fixed-row Parquet files from OS page cache; "
            "Spark runs sequentially at local[1/2/4/8] with 16 shuffle "
            "partitions and 2g driver, DuckDB with threads=1/2/4/8; measured "
            "on a 14 GB shared laptop."
        ),
        "generated_at": utc_now_iso(),
        "total_seconds": round(total, 1),
    }
    return report
