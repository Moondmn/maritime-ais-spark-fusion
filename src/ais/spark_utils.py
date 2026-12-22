"""Shared PySpark session construction and Parquet staging helpers."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import pandas as pd

from ais.config import ROOT

_JAVA_OPENS = (
    "--add-opens=java.base/java.lang=ALL-UNNAMED",
    "--add-opens=java.base/java.lang.invoke=ALL-UNNAMED",
    "--add-opens=java.base/java.io=ALL-UNNAMED",
    "--add-opens=java.base/java.net=ALL-UNNAMED",
    "--add-opens=java.base/java.nio=ALL-UNNAMED",
    "--add-opens=java.base/java.util=ALL-UNNAMED",
    "--add-opens=java.base/java.util.concurrent=ALL-UNNAMED",
    "--add-opens=java.base/java.util.concurrent.atomic=ALL-UNNAMED",
    "--add-opens=java.base/sun.nio.ch=ALL-UNNAMED",
    "--add-opens=java.base/sun.nio.cs=ALL-UNNAMED",
    "--add-opens=java.base/sun.security.action=ALL-UNNAMED",
    "--add-opens=java.base/sun.util.calendar=ALL-UNNAMED",
)
_JAVA_OPTS = " ".join(("-XX:+IgnoreUnrecognizedVMOptions", *_JAVA_OPENS))


def get_spark_v2(
    app_name: str = "ais-etl",
    master: str | None = None,
    driver_memory: str | None = None,
    shuffle_partitions: int | None = None,
) -> Any:
    """Create or reuse the local Spark session with Java 17-safe defaults.

    Resolution order is explicit argument, then ``AIS_SPARK_MASTER`` /
    ``AIS_SPARK_DRIVER_MEMORY`` / ``AIS_SPARK_SHUFFLE_PARTITIONS``, then the
    local defaults (``local[8]``, ``4g``, ``32``).  Callers that sweep a
    pinned master (e.g. ``scaling.py``) pass it explicitly so environment
    overrides cannot collapse the sweep.
    """
    master = master or os.environ.get("AIS_SPARK_MASTER", "local[8]")
    driver_memory = driver_memory or os.environ.get("AIS_SPARK_DRIVER_MEMORY", "4g")
    if shuffle_partitions is None:
        shuffle_partitions = int(os.environ.get("AIS_SPARK_SHUFFLE_PARTITIONS", "32"))

    os.environ.setdefault("SPARK_LOCAL_IP", "127.0.0.1")
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)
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
        .config("spark.driver.extraJavaOptions", _JAVA_OPTS)
        .config("spark.sql.shuffle.partitions", str(shuffle_partitions))
        .config("spark.sql.adaptive.enabled", "true")
        .config("spark.ui.enabled", "false")
        .config("spark.sql.execution.arrow.pyspark.enabled", "true")
        .config("spark.sql.execution.arrow.pyspark.fallback.enabled", "true")
        .config("spark.sql.execution.arrow.maxRecordsPerBatch", "10000")
        .config("spark.pyspark.python", sys.executable)
        .config("spark.pyspark.driver.python", sys.executable)
        .config("spark.ui.showConsoleProgress", "false")
        .config("spark.local.dir", str(local_dir))
        .config("spark.driver.host", "127.0.0.1")
        .config("spark.driver.bindAddress", "127.0.0.1")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")
    return spark


def write_parquet_chunks(
    df: pd.DataFrame,
    out_dir: Path,
    chunk_rows: int = 100_000,
) -> None:
    """Write a pandas DataFrame in bounded row chunks for Spark Parquet reads."""
    out_dir.mkdir(parents=True, exist_ok=True)
    n = len(df)
    if n == 0:
        df.to_parquet(out_dir / "part-00000.parquet", index=False)
        return
    for idx, start in enumerate(range(0, n, chunk_rows)):
        df.iloc[start : start + chunk_rows].to_parquet(
            out_dir / f"part-{idx:05d}.parquet", index=False
        )
