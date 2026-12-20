# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.1
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Demo — Scalable Maritime Data Fusion, Trajectory Prediction and Behaviour Analytics
#
# Presentation notebook. It **only reads frozen artifacts** from `reports/`
# (`pipeline.json`, `metrics_trajectory.json`, `events.json`, `anomalies.json`,
# `scaling.json`, `model-summary.md`) and the figures in `docs/figures/`.
# Nothing is trained or recomputed here. Missing artifacts are reported in a
# banner and skipped, so the notebook runs on a fresh clone.
#
# Run on Colab after `colab/setup.ipynb`; locally:
# `uv run jupyter nbconvert --to notebook --execute notebooks/...` is not needed
# for the demo — open it in JupyterLab.

# %%
import json
from pathlib import Path

from IPython.display import Image, Markdown, display

import pandas as pd


def find_root() -> Path:
    for p in [Path.cwd(), *Path.cwd().parents]:
        if (p / "pyproject.toml").exists():
            return p
    return Path.cwd()


ROOT = find_root()
REPORTS = ROOT / "reports"
FIGURES = ROOT / "docs" / "figures"


def load(name: str):
    """Load a JSON report, or None when it has not been generated yet."""
    p = REPORTS / name
    if not p.exists():
        print(f"[missing] reports/{name} — run the pipeline / experiments first")
        return None
    try:
        return json.loads(p.read_text())
    except Exception as exc:  # corrupt/partial file
        print(f"[unreadable] reports/{name}: {exc}")
        return None


def show_table(rows, columns=None):
    if rows:
        display(pd.DataFrame(rows, columns=columns))
    else:
        print("(no rows)")


def find_dict(obj, predicate):
    """Depth-first search for the first dict satisfying predicate."""
    if isinstance(obj, dict):
        if predicate(obj):
            return obj
        for v in obj.values():
            hit = find_dict(v, predicate)
            if hit is not None:
                return hit
    elif isinstance(obj, list):
        for v in obj:
            hit = find_dict(v, predicate)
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

pipeline = load("pipeline.json")
traj = load("metrics_trajectory.json")
events = load("events.json")
anomalies = load("anomalies.json")
scaling = load("scaling.json")

# %% [markdown]
# ## 1. Architecture in one picture (NIST NBDRA)
#
# Five roles (Data Provider, Big Data Application Provider, Big Data Framework
# Provider, System Orchestrator, Data Consumer) crossed by the Management and
# Security/Privacy fabrics. Full mapping: `docs/nist-mapping.md`.

# %%
fig = FIGURES / "architecture-nist.png"
if fig.exists():
    display(Image(filename=str(fig), width=820))
else:
    print("architecture figure not generated yet — run `PYTHONPATH=src uv run python -m ais.report`")

roles = [
    ("Data Provider", "UniPi Piraeus bundle (Zenodo 6323416): AIS, static, synopses, GFS weather, geodata"),
    ("Application: Collection", "checksummed download + unzip -> data/raw, data/external"),
    ("Application: Preparation", "Spark clean + segment + fuse -> data/work/{raw,clean,fused,samples} Parquet"),
    ("Application: Analytics", "ablation A-E, GRU, events, anomalies, Spark vs DuckDB scaling -> reports/*.json"),
    ("Application: Visualization", "report.py figures, docs/report.md, docs/dashboard.html, notebooks"),
    ("Application: Access", "README, docs/nist-mapping.md, colab/"),
    ("Framework Provider", "Linux + uv venv + JDK17/Spark 4.3 + LightGBM + PyTorch (GPU optional)"),
    ("System Orchestrator", "ais.pipeline / ais.run_experiments / ais.report, config.py, leakage & row checks"),
    ("Data Consumer", "instructor, class, future students"),
    ("Mgmt / Security fabrics", "uv.lock, per-stage JSON, checksums, anonymised IDs, CC BY-NC-SA"),
]
show_table(roles, ["NBDRA role", "instantiation in this project"])

# %% [markdown]
# ## 2. Data and pipeline (Preparation)

# %%
if pipeline:
    for key in ["data", "clean", "fusion", "targets", "samples"]:
        block = pipeline.get(key) if isinstance(pipeline, dict) else None
        if isinstance(block, dict):
            display(Markdown(f"**{key}**"))
            show_table(
                [(k, json.dumps(v) if isinstance(v, (dict, list)) else v) for k, v in block.items()],
                ["metric", "value"],
            )
    if not any(isinstance(pipeline.get(k), dict) for k in ["data", "clean", "fusion", "targets", "samples"] if isinstance(pipeline, dict)):
        display(Markdown("**pipeline.json (top level)**"))
        show_table(
            [(k, json.dumps(v) if isinstance(v, (dict, list)) else v) for k, v in pipeline.items()],
            ["metric", "value"],
        )
else:
    display(Markdown("_pipeline.json pending — generated by `ais.pipeline`._"))

# %% [markdown]
# ## 3. Trajectory prediction and context ablation (RQ1)

# %%
if traj:
    # Look for the ablation / comparison tables regardless of their exact nesting.
    for title, pred in [
        ("Ablation (feature sets A–E)", lambda d: "ablation" in json.dumps(d).lower() and any(
            isinstance(v, list) and v and isinstance(v[0], dict) for v in d.values())),
        ("Baselines", lambda d: "baseline" in json.dumps(d).lower() and any(
            isinstance(v, list) and v and isinstance(v[0], dict) for v in d.values())),
    ]:
        hit = find_dict(traj, pred)
        if hit:
            list_keys = [k for k, v in hit.items() if isinstance(v, list) and v and isinstance(v[0], dict)]
            if list_keys:
                display(Markdown(f"**{title}**"))
                show_table(hit[list_keys[0]])
    if not (find_dict(traj, lambda d: "ablation" in json.dumps(d).lower()) or True):
        pass
for name in ["ablation-lightgbm", "ablation-spark", "baselines", "gru-comparison"]:
    pass
for fig_name in ["ablation.png", "baselines.png", "gru-comparison.png"]:
    f = FIGURES / fig_name
    if f.exists():
        display(Image(filename=str(f), width=780))
if not traj:
    display(Markdown("_metrics_trajectory.json pending — generated by `ais.run_experiments`._"))

# %% [markdown]
# ## 4. Movement events from synopses labels (RQ2)

# %%
if events:
    hit = find_dict(
        events,
        lambda d: any(isinstance(v, list) and v and isinstance(v[0], dict) for v in d.values()),
    )
    if hit:
        key = next(k for k, v in hit.items() if isinstance(v, list) and v and isinstance(v[0], dict))
        show_table(hit[key])
    for fig_name in ["events-pr-auc.png"]:
        f = FIGURES / fig_name
        if f.exists():
            display(Image(filename=str(f), width=780))
else:
    display(Markdown("_events.json pending — generated by `ais.run_experiments`._"))

# %% [markdown]
# ## 5. Anomaly detection (error tail vs Isolation Forest) and stop clusters

# %%
if anomalies:
    display(Markdown(f"```json\n{json.dumps(anomalies, indent=1)[:4000]}\n```"))
    for fig_name in ["anomalies.png"]:
        f = FIGURES / fig_name
        if f.exists():
            display(Image(filename=str(f), width=780))
else:
    display(Markdown("_anomalies.json pending — generated by `ais.run_experiments`._"))

# %% [markdown]
# ## 6. Scaling: Spark vs pandas/DuckDB

# %%
if scaling:
    display(Markdown(f"```json\n{json.dumps(scaling, indent=1)[:4000]}\n```"))
    f = FIGURES / "scaling.png"
    if f.exists():
        display(Image(filename=str(f), width=780))
else:
    display(Markdown("_scaling.json pending — generated by `ais.run_experiments`._"))

# %% [markdown]
# ## 7. Model summary and conclusions

# %%
summary = REPORTS / "model-summary.md"
if summary.exists():
    display(Markdown(summary.read_text()))
else:
    display(Markdown("_model-summary.md pending._"))

display(Markdown(
    "Full write-up: `docs/report.md` · interactive dashboard: `docs/dashboard.html` · "
    "NIST mapping: `docs/nist-mapping.md`."
))
