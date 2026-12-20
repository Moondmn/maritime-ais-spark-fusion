# %% [markdown]
# # 01 — Environment, GPU, and machine benchmark
#
# Verifies the Linux setup on the Piraeus AIS data and puts the machine under
# load, first without Spark (pandas + DuckDB + NumPy/Torch) and then with
# PySpark local mode on the same file:
#
# - dataset load and basic integrity checks on `data/guide/fused/fused.parquet`
# - CPU / RAM stress without Spark (NumPy matmul, RAM fill)
# - DuckDB aggregation vs pandas load timing
# - GPU stress: matmul across dtypes, VRAM fill/drain, small GRU train step
# - PySpark local benchmark: read + count + monthly aggregation, reconciled
#   against the DuckDB answer
#
# Run headless: `uv run jupyter nbconvert --to notebook --execute --inplace notebooks/01-setup-benchmark.ipynb`

# %%
import gc
import json
import os
import platform
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq


def find_root() -> Path:
    for p in [Path.cwd(), *Path.cwd().parents]:
        if (p / "pyproject.toml").exists():
            return p
    raise RuntimeError("project root not found")


ROOT = find_root()
DATA = ROOT / "data"
FUSED = DATA / "guide" / "fused" / "fused.parquet"
RESULTS = {}

print("python  :", platform.python_version(), platform.platform())
print("cpu     :", os.cpu_count(), "threads")
try:
    for line in Path("/proc/meminfo").read_text().splitlines()[:3]:
        print("mem     :", line)
except OSError:
    pass
print("dataset :", FUSED, f"({FUSED.stat().st_size / 1e6:.1f} MB)")
assert FUSED.exists(), FUSED

import torch  # noqa: E402

GPU_OK = torch.cuda.is_available()
if GPU_OK:
    props = torch.cuda.get_device_properties(0)
    free_b, total_b = torch.cuda.mem_get_info()
    print(f"gpu     : {props.name} {total_b / 1e9:.1f} GB, "
          f"free {free_b / 1e9:.1f} GB, cuda {torch.version.cuda}")
else:
    print("gpu     : NOT AVAILABLE")
print("torch   :", torch.__version__)
print("duckdb  :", duckdb.__version__)
print("pandas  :", pd.__version__)

# %% [markdown]
# ## 1. Dataset load and integrity (no Spark)

# %%
pf = pq.ParquetFile(FUSED)
print(f"rows={pf.metadata.num_rows:,}  row_groups={pf.metadata.num_row_groups}  "
      f"cols={len(pf.schema_arrow.names)}")
print("columns:", pf.schema_arrow.names)

t0 = time.perf_counter()
df = pd.read_parquet(FUSED)
t_pandas_load = time.perf_counter() - t0
print(f"pandas load: {t_pandas_load:.2f}s, memory={df.memory_usage(deep=True).sum() / 1e6:.0f} MB")

assert len(df) == pf.metadata.num_rows
assert df[["t", "lat", "lon", "speed"]].notna().all().all()
checks = {
    "rows": int(len(df)),
    "vessels": int(df.vessel_id.nunique()),
    "segments": int(df.segment_id.nunique()),
    "months": sorted(int(m) for m in df.month.unique()),
    "lat_range": [float(df.lat.min()), float(df.lat.max())],
    "lon_range": [float(df.lon.min()), float(df.lon.max())],
    "weather_non_null_pct": round(100 * float(df.wspd.notna().mean()), 1),
}
print(json.dumps(checks, indent=1))
RESULTS["dataset"] = checks
RESULTS["pandas_load_s"] = round(t_pandas_load, 3)

# %% [markdown]
# ## 2. RAM + CPU stress, no Spark
#
# Allocate ~2 GB in NumPy (fits in 14 GB RAM with headroom), touch every page,
# then run a multithreaded FP32 matmul to measure sustained CPU throughput.

# %%
t0 = time.perf_counter()
big = np.ones((512, 1024, 1024), dtype=np.float32)  # 2 GiB
big *= 2.0
ram_checksum = float(big.sum())
t_ram = time.perf_counter() - t0
assert ram_checksum == big.size * 2.0
del big
gc.collect()
print(f"RAM stress: 2 GiB write+read in {t_ram:.2f}s  (checksum ok)")

n = 2048
a = np.random.default_rng(0).random((n, n), dtype=np.float32)
b = np.random.default_rng(1).random((n, n), dtype=np.float32)
a @ b  # warmup
reps = 3
t0 = time.perf_counter()
for _ in range(reps):
    c = a @ b
t_cpu = time.perf_counter() - t0
cpu_gflops = 2 * n**3 * reps / t_cpu / 1e9
print(f"CPU matmul {n}x{n} x{reps}: {t_cpu:.2f}s  ({cpu_gflops:.0f} GFLOP/s, "
      f"threads={torch.get_num_threads()})")
del a, b, c
gc.collect()
RESULTS["ram_stress_s"] = round(t_ram, 3)
RESULTS["cpu_gflops"] = round(cpu_gflops, 1)

# %% [markdown]
# ## 3. DuckDB aggregation on the same Parquet file

# %%
query = """
SELECT month, count(*) AS n, avg(speed) AS avg_speed, avg(tmp_c) AS avg_tmp_c
FROM read_parquet(?)
GROUP BY month
ORDER BY month
"""
con = duckdb.connect()
con.execute("PRAGMA threads=8")
t0 = time.perf_counter()
duck_rows = con.execute(query, [str(FUSED)]).fetchall()
t_duck = time.perf_counter() - t0
print(f"DuckDB group-by month: {t_duck:.3f}s")
for r in duck_rows:
    print(" ", r)
assert sum(r[1] for r in duck_rows) == len(df)
RESULTS["duckdb_groupby_s"] = round(t_duck, 3)

# %% [markdown]
# ## 4. GPU stress and benchmark
#
# - FP32 / TF32 / BF16 / FP16 matmul throughput + correctness check
# - allocate ~60% of free VRAM, touch it, release it cleanly
# - a project-shaped GRU forward+backward step (batch 2048, seq 10, hidden 128)

# %%
if GPU_OK:
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    # correctness: compare GPU result against CPU
    torch.manual_seed(0)
    chk_a = torch.randn(128, 128, device=dev)
    chk_b = torch.randn(128, 128, device=dev)
    ref = (chk_a.cpu() @ chk_b.cpu())
    assert torch.allclose((chk_a @ chk_b).cpu(), ref, atol=2e-2, rtol=2e-3)
    print("GPU correctness: allclose vs CPU OK")

    gpu_bench = {}
    for label, dtype in [("fp32/tf32", torch.float32), ("bf16", torch.bfloat16),
                         ("fp16", torch.float16)]:
        m = 4096
        x = torch.randn(m, m, device=dev, dtype=dtype)
        y = torch.randn(m, m, device=dev, dtype=dtype)
        for _ in range(2):
            z = x @ y
        torch.cuda.synchronize()
        iters = 5
        t0 = time.perf_counter()
        for _ in range(iters):
            z = x @ y
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        gflops = 2 * m**3 * iters / dt / 1e9
        print(f"GPU matmul {label:9s} {m}: {dt / iters * 1000:.1f} ms/iter  ({gflops:.0f} GFLOP/s)")
        gpu_bench[label] = {"ms": round(dt / iters * 1000, 2), "gflops": round(gflops, 1)}
        del x, y, z
        torch.cuda.empty_cache()

    # VRAM fill: 60% of currently free memory, page it, sum it, free it
    free_b, total_b = torch.cuda.mem_get_info()
    n_bytes = int(free_b * 0.6)
    t0 = time.perf_counter()
    blob = torch.ones(n_bytes, dtype=torch.uint8, device=dev)
    blob.mul_(2)
    touch = int(blob[::4096].sum().item())
    torch.cuda.synchronize()
    t_vram = time.perf_counter() - t0
    del blob
    torch.cuda.empty_cache()
    free_after, _ = torch.cuda.mem_get_info()
    print(f"VRAM fill: {n_bytes / 1e9:.2f} GB touched in {t_vram:.2f}s, "
          f"free after release {free_after / 1e9:.2f} GB")
    gpu_bench["vram_fill"] = {"gb": round(n_bytes / 1e9, 2), "s": round(t_vram, 3)}

    # project-shaped GRU training step: batch 2048, seq 10, input 10, hidden 128
    gru = torch.nn.GRU(10, 128, num_layers=2, batch_first=True, dropout=0.1).to(dev)
    head = torch.nn.Linear(128, 2).to(dev)
    opt = torch.optim.AdamW(list(gru.parameters()) + list(head.parameters()), lr=1e-3)
    xb = torch.randn(2048, 10, 10, device=dev)
    yb = torch.randn(2048, 2, device=dev)
    lossf = torch.nn.MSELoss()
    for _ in range(3):  # warmup
        opt.zero_grad(); loss = lossf(head(gru(xb)[0][:, -1]), yb); loss.backward(); opt.step()
    torch.cuda.synchronize()
    iters = 10
    t0 = time.perf_counter()
    for _ in range(iters):
        opt.zero_grad(); loss = lossf(head(gru(xb)[0][:, -1]), yb); loss.backward(); opt.step()
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    print(f"GPU GRU train step (B=2048,T=10,H=128,2 layers): {dt / iters * 1000:.1f} ms/iter")
    gpu_bench["gru_train_ms"] = round(dt / iters * 1000, 2)
    print(f"GPU peak allocated: {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")
    del gru, head, opt, xb, yb
    torch.cuda.empty_cache()
    RESULTS["gpu"] = gpu_bench
else:
    print("skipped: CUDA unavailable")

# %% [markdown]
# ## 5. PySpark local mode on the same file
#
# `local[8]` leaves the laptop 8 threads; driver memory capped at 6 GB.
# Verifies row count and monthly aggregation match DuckDB exactly.

# %%
from pyspark.sql import SparkSession, functions as F  # noqa: E402

tmp = ROOT / "tmp"
tmp.mkdir(exist_ok=True)
spark = (
    SparkSession.builder
    .appName("ais-setup-benchmark")
    .master("local[8]")
    .config("spark.driver.memory", "6g")
    .config("spark.driver.maxResultSize", "2g")
    .config("spark.sql.shuffle.partitions", "16")
    .config("spark.ui.enabled", "false")
    .config("spark.sql.warehouse.dir", str(tmp / "spark-warehouse"))
    .getOrCreate()
)
spark.sparkContext.setLogLevel("WARN")
print("spark   :", spark.version, "master:", spark.sparkContext.master)

t0 = time.perf_counter()
sdf = spark.read.parquet(str(FUSED))
spark_count = sdf.count()
t_spark_read = time.perf_counter() - t0
print(f"Spark read+count: {spark_count:,} rows in {t_spark_read:.2f}s")
assert spark_count == len(df), (spark_count, len(df))

t0 = time.perf_counter()
spark_rows = (
    sdf.groupBy("month")
       .agg(F.count("*").alias("n"),
            F.avg("speed").alias("avg_speed"),
            F.avg("tmp_c").alias("avg_tmp_c"))
       .orderBy("month")
       .collect()
)
t_spark_agg = time.perf_counter() - t0
print(f"Spark group-by month: {t_spark_agg:.2f}s")
for r in spark_rows:
    print(" ", (r["month"], r["n"], round(r["avg_speed"], 5), round(r["avg_tmp_c"], 5)))

# reconcile against DuckDB
duck_map = {int(m): n for m, n, *_ in duck_rows}
spark_map = {int(r["month"]): int(r["n"]) for r in spark_rows}
assert duck_map == spark_map, (duck_map, spark_map)
print("Spark vs DuckDB monthly counts: MATCH")

spark.stop()
RESULTS["spark"] = {
    "read_count_s": round(t_spark_read, 3),
    "groupby_s": round(t_spark_agg, 3),
    "rows": int(spark_count),
}

# %% [markdown]
# ## 6. Summary

# %%
summary = {
    "python": platform.python_version(),
    "pandas_load_s": RESULTS["pandas_load_s"],
    "duckdb_groupby_s": RESULTS["duckdb_groupby_s"],
    "spark_read_count_s": RESULTS["spark"]["read_count_s"],
    "spark_groupby_s": RESULTS["spark"]["groupby_s"],
    "ram_stress_s": RESULTS["ram_stress_s"],
    "cpu_gflops": RESULTS["cpu_gflops"],
    "gpu": RESULTS.get("gpu", {}),
}
print(json.dumps(summary, indent=1))
out = ROOT / "reports" / "setup-benchmark.json"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps({"summary": summary, "dataset": RESULTS["dataset"]}, indent=1))
print("saved:", out)
