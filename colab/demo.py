# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.8
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Presentation Demo (v2) — Piraeus AIS Trajectory Prediction & Behaviour Analytics
#
# **Read-only presentation notebook.** Reads ONLY frozen artifacts from
# `reports/` (`pipeline.json`, `metrics_trajectory.json`, `events.json`,
# `anomalies.json`, `scaling.json`, `model-summary.md`, plus `reports/v1_6day/`
# when present) and figures in `docs/figures/`. Nothing is trained or recomputed.

# %%
import json
import os
from pathlib import Path
from typing import Any

from IPython.display import Image, Markdown, display
import pandas as pd


def find_root() -> Path:
    env_root = os.environ.get("AIS_ROOT")
    if env_root and (Path(env_root) / "pyproject.toml").exists():
        return Path(env_root).expanduser().resolve()
    for p in [Path.cwd(), *Path.cwd().parents]:
        if (p / "pyproject.toml").exists():
            return p
    return Path.cwd()


ROOT = find_root()
REPORTS = ROOT / "reports"
V1_REPORTS = REPORTS / "v1_6day"
FIGURES = ROOT / "docs" / "figures"


def load_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception as exc:
        print(f"[unreadable] {path.name}: {exc}")
        return None


def show_table(rows: list[Any], columns: list[str] | None = None) -> None:
    if rows:
        display(pd.DataFrame(rows, columns=columns))
    else:
        print("(pending — no rows available)")


def show_figure(name: str, width: int = 820) -> None:
    path = FIGURES / name
    if path.exists():
        display(Image(filename=str(path), width=width))
    else:
        print(f"[pending figure] docs/figures/{name}")


def find_list_of_dicts(obj: Any, key_hint: str | None = None) -> list[dict[str, Any]] | None:
    """Locate the first non-empty list of dicts, optionally matching key_hint."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            if (
                (key_hint is None or key_hint in str(k).lower())
                and isinstance(v, list)
                and v
                and isinstance(v[0], dict)
            ):
                return v
        for v in obj.values():
            hit = find_list_of_dicts(v, key_hint)
            if hit is not None:
                return hit
    elif isinstance(obj, list):
        for v in obj:
            hit = find_list_of_dicts(v, key_hint)
            if hit is not None:
                return hit
    return None


# %%
REPORT_FILES = [
    "pipeline.json",
    "metrics_trajectory.json",
    "events.json",
    "anomalies.json",
    "scaling.json",
    "model-summary.md",
]
present = [f for f in REPORT_FILES if (REPORTS / f).exists()]
missing = [f for f in REPORT_FILES if not (REPORTS / f).exists()]
print("project root :", ROOT)
print("present      :", present)
print("missing      :", missing or "none")

pipeline = load_json(REPORTS / "pipeline.json")
traj = load_json(REPORTS / "metrics_trajectory.json")
events = load_json(REPORTS / "events.json")
anomalies = load_json(REPORTS / "anomalies.json")
scaling = load_json(REPORTS / "scaling.json")

v1_pipeline = load_json(V1_REPORTS / "pipeline.json")
v1_traj = load_json(V1_REPORTS / "metrics_trajectory.json")

# %% [markdown]
# ## 1. v1 (6-Day) vs v2 (16-Month) Summary
#
# v2 audits and fixes the silent failure modes discovered in the v1 6-day pilot
# before scaling to the 16-month multi-season corpus (`full_16m`).

# %%
v1_rows = (v1_pipeline or {}).get("rows", {}).get("clean", "1,427,200 (6 days)")
v2_rows = (pipeline or {}).get("rows", {}).get("resampled") or (pipeline or {}).get("rows", {}).get("clean") or "pending (full_16m)"

v1_vs_v2 = [
    {
        "Dimension": "Temporal scope",
        "v1 (6-day pilot)": "6 days in May-Jul 2017 (summer only)",
        "v2 (full_16m)": "16 months across 2018-2019 (Train 2018-01..10, Val 2018-11..12, Test 2019-01/04/07/10)",
    },
    {
        "Dimension": "Cleaned/resampled rows",
        "v1 (6-day pilot)": str(v1_rows),
        "v2 (full_16m)": str(v2_rows),
    },
    {
        "Dimension": "Speed & teleport cleaning",
        "v1 (6-day pilot)": "NULL/invalid speed mapped to 60 kn cap; no teleport filter",
        "v2 (full_16m)": "Reject NULL/negative/>50 kn (incl. 102.2 sentinel); empirical GPS teleport filter (>50 kn)",
    },
    {
        "Dimension": "Time grid & history",
        "v1 (6-day pilot)": "Irregular raw message intervals; fixed step count != fixed time",
        "v2 (full_16m)": "Uniform 3-min UTC grid (180 s), circular course interp, max 10-min gap, 30-min history",
    },
    {
        "Dimension": "Sampling & leakage guards",
        "v1 (6-day pilot)": "msg_idx in features; overlapping test rows",
        "v2 (full_16m)": "No msg_idx/doy; Europe/Athens cyclical time; train-only adaptive vs non-overlapping 30-min test",
    },
    {
        "Dimension": "Geography (Set C)",
        "v1 (6-day pilot)": "harbour distance + constant in_territorial_waters (100% True)",
        "v2 (full_16m)": "Harbour/island distances + relative sin/cos bearings + harbour type + in_piraeus_port",
    },
    {
        "Dimension": "Weather (Set D)",
        "v1 (6-day pilot)": "Summer-only GFS; month-boundary gaps",
        "v2 (full_16m)": "4-season GFS + prev-month tail + vis_km, gust, dprmsl_3h, headwind_ms, crosswind_ms",
    },
    {
        "Dimension": "Sequence DL & Events",
        "v1 (6-day pilot)": "lat/90 scaling, bf16/4 km clamp; event window included t_hit == t",
        "v2 (full_16m)": "fp64 Haversine loss, local km deltas; strict future event window (60 s, 600 s]",
    },
]
show_table(v1_vs_v2)

if v1_traj and traj:
    v1_proto = (v1_traj.get("protocol") or {}).get("data_source", "v1_6day")
    v2_proto = (traj.get("protocol") or {}).get("profile") or (traj.get("protocol") or {}).get("data_source", "v2")
    print(f"Loaded trajectories: v1={v1_proto} | v2={v2_proto}")

# %% [markdown]
# ## 2. NIST NBDRA Architecture

# %%
show_figure("architecture-nist.png", width=840)

roles = [
    ("Data Provider", "UniPi Piraeus bundle (Zenodo 6323416): 244M AIS, 6,228 static vessels, synopses, GFS weather, geodata"),
    ("Application: Collection", "MD5-verified download + per-month streaming extraction"),
    ("Application: Preparation", "Spark per-month clean -> fuse (geo + cross-month weather) -> 3-min uniform resample Parquet"),
    ("Application: Analytics", "A..E_nowx/E ablation, LightGBM/Spark GBT/GRU, vessel bootstrap, events, anomalies, scaling"),
    ("Application: Visualization", "ais.report figures, docs/report.md, docs/dashboard.html, colab/demo.ipynb, slides"),
    ("Framework Provider", "JDK 17 / PySpark, LightGBM, PyTorch (fp64 Haversine on GPU), DuckDB"),
    ("System Orchestrator", "ais.pipeline / ais.run_experiments / ais.report, config.py contracts, leakage guards"),
    ("Mgmt & Security fabrics", "uv.lock, test_v2_contracts.py, anonymised 64-hex vessel_id, CC BY-NC-SA 4.0"),
]
show_table(roles, ["NBDRA Role", "v2 Instantiation"])

# %% [markdown]
# ## 3. Data & Spark ETL Pipeline (`pipeline.json`)

# %%
if pipeline:
    rows_summary = pipeline.get("rows")
    if isinstance(rows_summary, dict):
        display(Markdown("**Pipeline Row Counts**"))
        show_table(list(rows_summary.items()), ["stage", "rows"])
    per_month = find_list_of_dicts(pipeline, "month")
    if per_month:
        display(Markdown("**Per-Month Pipeline Breakdown**"))
        show_table(per_month)
else:
    display(Markdown("_`reports/pipeline.json` pending._"))

show_figure("pipeline-monthly.png", width=800)

# %% [markdown]
# ## 4. RQ1 — Trajectory Ablation (`A..E_nowx`, `E`) & Baselines

# %%
V2_SET_DESC = [
    ("A", "14", "Pure AIS kinematics (lat, lon, speed, emp_speed_kn, sin/cos course & heading, deltas, roll5)"),
    ("A_T", "18", "A + Europe/Athens cyclical time (sin/cos hour_local, dow_local; no doy)"),
    ("B", "16", "A + vessel static metadata (shiptype_group, is_greek_flag)"),
    ("C", "22", "A + domain-engineered geography (harbour/island dist & rel bearings, harbour type, port flag)"),
    ("D", "24", "A + full-year GFS weather + vessel-relative headwind/crosswind + gust/vis/dprmsl_3h"),
    ("E_nowx", "28", "A + T + B + C (all non-weather context)"),
    ("E", "38", "A + T + B + C + D (full context)"),
]
show_table(V2_SET_DESC, ["Set", "Features", "Description"])

if traj:
    baselines = traj.get("baselines")
    if isinstance(baselines, list) and baselines:
        display(Markdown("**Kinematic Baselines (Stay-Put & Dead Reckoning)**"))
        show_table(baselines)

    ablation = traj.get("ablation")
    if isinstance(ablation, dict):
        for family, rows in ablation.items():
            if isinstance(rows, list) and rows:
                display(Markdown(f"**Tabular Ablation — `{family}`**"))
                show_table(rows)
    elif isinstance(ablation, list) and ablation:
        display(Markdown("**Trajectory Ablation**"))
        show_table(ablation)

    for key, title in [("gru", "GRU Sequence Results"), ("dl", "Deep Learning Results")]:
        block = traj.get(key)
        if isinstance(block, list) and block:
            display(Markdown(f"**{title}**"))
            show_table(block)
else:
    display(Markdown("_`reports/metrics_trajectory.json` pending._"))

for fig_name in [
    "baselines.png",
    "ablation.png",
    "validation-vs-test.png",
    "dl-comparison.png",
    "gru-comparison.png",
    "feature-importance.png",
]:
    show_figure(fig_name, width=800)

# %% [markdown]
# ## 5. Paired Vessel-Level Bootstrap CIs & Subgroups

# %%
if traj:
    for key, title in [
        ("bootstrap", "Paired Bootstrap CIs (Ablation Contrasts)"),
        ("dl_vs_lgb_bootstrap", "DL (GRU) vs LightGBM Bootstrap CIs"),
        ("family_bootstrap", "Model Family Bootstrap CIs"),
        ("dl_bootstrap", "DL vs Tabular Bootstrap CIs"),
        ("subgroups", "Subgroup Breakdown (Underway, Berthed, Port, Shiptype, Wind)"),
        ("regime_matrix", "Error-Regime Matrix (Slaughter Fig. 9 Style)"),
    ]:
        rows = traj.get(key)
        if isinstance(rows, list) and rows:
            display(Markdown(f"**{title}**"))
            show_table(rows)
else:
    display(Markdown("_Bootstrap and subgroup tables pending `metrics_trajectory.json`._"))

# %% [markdown]
# ## 6. Adaptive-vs-Uniform Training Sampling Ablation

# %%
adaptive_rows = None
if traj:
    for key in ["adaptive_vs_uniform", "adaptive_ablation", "sampling_ablation", "sampling"]:
        val = traj.get(key)
        if isinstance(val, list) and val and isinstance(val[0], dict):
            adaptive_rows = val
            break
    if adaptive_rows is None:
        adaptive_rows = find_list_of_dicts(traj, "adaptive")

if adaptive_rows:
    show_table(adaptive_rows)
else:
    display(
        Markdown(
            "_Adaptive-vs-uniform ablation pending in `reports/metrics_trajectory.json` "
            "(training retention: maneuver=1.0, straight_moving=0.5, berthed=0.1 vs uniform test stride=10)._"
        )
    )

# %% [markdown]
# ## 7. RQ2 — Movement-Event Classification & Anomalies

# %%
if events:
    ev_rows = find_list_of_dicts(events)
    if ev_rows:
        display(Markdown("**Movement-Event Start Classification (`events.json`)**"))
        show_table(ev_rows)
    if events.get("gap_note"):
        display(Markdown(f"> {events['gap_note']}"))
else:
    display(Markdown("_`reports/events.json` pending._"))

show_figure("events-pr-auc.png", width=800)

if anomalies:
    display(Markdown("**Anomaly Detection & Stop-Point Clustering (`anomalies.json`)**"))
    det_rows = find_list_of_dicts(anomalies)
    if det_rows:
        show_table(det_rows)
    else:
        display(Markdown(f"```json\n{json.dumps(anomalies, indent=2)[:2500]}\n```"))
else:
    display(Markdown("_`reports/anomalies.json` pending._"))

show_figure("anomalies.png", width=800)

# %% [markdown]
# ## 8. RQ3 — Big-Data Scalability (`scaling.json`)

# %%
if scaling:
    for key, title in [
        ("etl_monthly", "Per-Month Spark ETL Timings"),
        ("results", "Spark vs DuckDB Query Scaling"),
    ]:
        rows = scaling.get(key)
        if isinstance(rows, list) and rows:
            display(Markdown(f"**{title}**"))
            show_table(rows)
    if not scaling.get("results"):
        sc_rows = find_list_of_dicts(scaling)
        if sc_rows:
            show_table(sc_rows)
else:
    display(Markdown("_`reports/scaling.json` pending._"))

show_figure("scaling.png", width=800)

# %% [markdown]
# ## 9. Frozen Model Summary (`reports/model-summary.md`)

# %%
summary_path = REPORTS / "model-summary.md"
if summary_path.exists():
    display(Markdown(summary_path.read_text(encoding="utf-8")))
else:
    display(Markdown("_`reports/model-summary.md` pending._"))
