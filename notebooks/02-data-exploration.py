# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.1
#   kernelspec:
#     display_name: Python 3 (bigData-AIS)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # 02 — Exploratory data analysis of the fused maritime dataset
#
# Opens the fused Parquet table (the fresh pipeline output under
# `data/work/fused/` when present, otherwise the prebuilt 2017 subset under
# `data/guide/fused/`), and describes it with light pandas/matplotlib only:
#
# - schema and row counts (rows, vessels, segments, time span)
# - monthly message volume (the June 2019 outage appears when present)
# - speed distribution
# - missingness / weather coverage
# - distance-to-nearest-harbour distribution
# - vessel-type mix
# - a subsampled position map
#
# Figures are written to `docs/figures/eda-*.png`.
#
# Run headless:
# `uv run jupyter nbconvert --to notebook --execute --inplace notebooks/02-data-exploration.ipynb`

# %%
import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq


def find_root() -> Path:
    for p in [Path.cwd(), *Path.cwd().parents]:
        if (p / "pyproject.toml").exists():
            return p
    raise RuntimeError("project root not found")


ROOT = find_root()
FIG = ROOT / "docs" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

candidates = [
    ROOT / "data" / "work" / "fused" / "fused.parquet",
    ROOT / "data" / "guide" / "fused" / "fused.parquet",
]
FUSED = next((p for p in candidates if p.exists()), None)
assert FUSED is not None, f"no fused parquet found in {candidates}"
print("source:", FUSED.relative_to(ROOT), f"({FUSED.stat().st_size / 1e6:.1f} MB)")

pf = pq.ParquetFile(FUSED)
SCHEMA = pf.schema_arrow
print(f"rows={pf.metadata.num_rows:,}  row_groups={pf.metadata.num_row_groups}  cols={len(SCHEMA.names)}")
print("columns:", SCHEMA.names)

# %% [markdown]
# ## 1. Load the columns needed for EDA

# %%
wanted = [
    "t", "vessel_id", "lon", "lat", "heading", "speed", "course", "month",
    "segment_id", "country", "shiptype", "dist_nearest_harbour_km",
    "nearest_harbour", "in_territorial_waters", "tmp_c", "wspd", "ugrd",
    "vgrd", "rh", "prmsl", "apcp",
]
cols = [c for c in wanted if c in SCHEMA.names]
df = pd.read_parquet(FUSED, columns=cols)
print(f"loaded {len(df):,} rows x {len(cols)} cols, memory={df.memory_usage(deep=True).sum() / 1e6:.0f} MB")

summary = {
    "source": str(FUSED.relative_to(ROOT)),
    "rows": int(len(df)),
    "columns": int(len(cols)),
    "vessels": int(df["vessel_id"].nunique()) if "vessel_id" in df else None,
    "segments": int(df["segment_id"].nunique()) if "segment_id" in df else None,
}
if "t" in df:
    tmin, tmax = int(df["t"].min()), int(df["t"].max())
    # Timestamps are UNIX epoch; the raw corpus uses milliseconds, some
    # derived tables store seconds — detect the unit from magnitude.
    T_UNIT = "ms" if tmax > 10**11 else "s"
    summary["t_unit"] = T_UNIT
    summary["start"] = str(pd.to_datetime(tmin, unit=T_UNIT))
    summary["end"] = str(pd.to_datetime(tmax, unit=T_UNIT))
    print(f"time span: {summary['start']} -> {summary['end']} (unit={T_UNIT})")
print({k: summary[k] for k in ["rows", "vessels", "segments"]})

# %% [markdown]
# ## 2. Monthly message volume

# %%
if "month" in df:
    if "t" in df:
        ym = pd.to_datetime(df["t"], unit=T_UNIT).dt.strftime("%Y-%m")
        monthly = df.groupby(ym).size()
    else:
        monthly = df.groupby(df["month"].astype(int)).size()
    monthly = monthly.sort_index()
    print("monthly message counts:")
    print(monthly.to_string())

    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.bar(monthly.index.astype(str), monthly.values, color="#2b6cb0")
    ax.set_title("Monthly AIS message volume (fused dataset)")
    ax.set_ylabel("messages")
    ax.tick_params(axis="x", rotation=45)
    for i, v in enumerate(monthly.values):
        ax.text(i, v, f"{v:,}", ha="center", va="bottom", fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "eda-monthly-volume.png", dpi=120)
    plt.close(fig)
else:
    print("no month column; monthly volume skipped")

# %% [markdown]
# ## 3. Speed distribution

# %%
if "speed" in df:
    s = df["speed"].dropna()
    print(f"speed: n={len(s):,} min={s.min():.3f} median={s.median():.3f} "
          f"p95={s.quantile(0.95):.3f} p99={s.quantile(0.99):.3f} max={s.max():.3f}")
    print(f"share > 60 kn (cap): {(s > 60).mean() * 100:.4f}%   share == 0: {(s == 0).mean() * 100:.2f}%")
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.hist(s.clip(0, 30), bins=120, color="#38a169", edgecolor="none")
    ax.set_xlabel("speed (kn, clipped at 30 for display)")
    ax.set_ylabel("messages")
    ax.set_title("Speed distribution")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / "eda-speed-distribution.png", dpi=120)
    plt.close(fig)

# %% [markdown]
# ## 4. Missingness and weather coverage

# %%
miss = (df.isna().mean() * 100).sort_values(ascending=False)
print("missingness (% of rows):")
print(miss.round(2).to_string())
weather_cols = [c for c in ["tmp_c", "wspd", "ugrd", "vgrd", "rh", "prmsl", "apcp"] if c in df]
if weather_cols:
    print("\nweather non-null %:")
    print((df[weather_cols].notna().mean() * 100).round(2).to_string())
    if "month" in df:
        cov = df.groupby(df["month"].astype(int))[weather_cols].apply(lambda g: g.notna().mean() * 100)
        print("\nweather coverage by month (%):")
        print(cov.round(1).to_string())

fig, ax = plt.subplots(figsize=(7, 3.8))
m = miss[miss > 0]
if len(m):
    ax.barh(m.index[::-1], m.values[::-1], color="#dd6b20")
    ax.set_xlabel("% missing")
else:
    ax.text(0.5, 0.5, "no missing values", ha="center", va="center")
ax.set_title("Missingness by column")
ax.set_xlim(0, 100)
fig.tight_layout()
fig.savefig(FIG / "eda-missingness.png", dpi=120)
plt.close(fig)

# %% [markdown]
# ## 5. Harbour distance and vessel-type mix

# %%
if "dist_nearest_harbour_km" in df:
    d = df["dist_nearest_harbour_km"].dropna()
    print(f"distance to nearest harbour (km): median={d.median():.3f} p90={d.quantile(0.9):.3f} "
          f"max={d.max():.3f}")
    for th in [1, 3, 6]:
        print(f"  share within {th} km: {(d <= th).mean() * 100:.1f}%")
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.hist(d.clip(0, 40), bins=100, color="#805ad5", edgecolor="none")
    ax.set_xlabel("distance to nearest harbour (km, clipped at 40)")
    ax.set_ylabel("messages")
    ax.set_title("Distance to nearest harbour")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / "eda-harbour-distance.png", dpi=120)
    plt.close(fig)

if "shiptype" in df:
    st = df["shiptype"].fillna(-1).value_counts().head(12)
    print("\ntop shiptype codes (rows):")
    print(st.to_string())
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.bar(st.index.astype(str), st.values, color="#3182ce")
    ax.set_xlabel("shiptype code (-1 = missing)")
    ax.set_ylabel("messages")
    ax.set_title("Message count by vessel type (top 12)")
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    fig.savefig(FIG / "eda-shiptype.png", dpi=120)
    plt.close(fig)

if "in_territorial_waters" in df:
    print(f"\nin territorial waters: {df['in_territorial_waters'].mean() * 100:.1f}%")
if "country" in df:
    print(f"country non-null: {df['country'].notna().mean() * 100:.1f}%  "
          f"distinct: {df['country'].nunique()}")

# %% [markdown]
# ## 6. Sampled map

# %%
if {"lon", "lat"}.issubset(df.columns):
    sample = df.sample(n=min(20000, len(df)), random_state=42)
    fig, ax = plt.subplots(figsize=(6, 5))
    sc = ax.scatter(
        sample["lon"], sample["lat"],
        c=sample["speed"].clip(0, 20) if "speed" in sample else None,
        s=2, alpha=0.4, cmap="viridis", linewidths=0,
    )
    if "speed" in sample:
        cb = fig.colorbar(sc, ax=ax, shrink=0.8)
        cb.set_label("speed (kn, clipped at 20)")
    ax.set_xlabel("longitude")
    ax.set_ylabel("latitude")
    ax.set_title(f"Sampled positions (n={len(sample):,})")
    ax.set_aspect(1 / np.cos(np.deg2rad(sample["lat"].mean())))
    fig.tight_layout()
    fig.savefig(FIG / "eda-map.png", dpi=120)
    plt.close(fig)
    print("saved figures:", sorted(p.name for p in FIG.glob("eda-*.png")))

# %%
print("EDA complete.")
summary
