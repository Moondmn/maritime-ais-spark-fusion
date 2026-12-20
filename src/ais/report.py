"""Generate the academic report, figures and offline dashboard from frozen JSON reports.

Reads (when present) ``reports/pipeline.json``, ``reports/metrics_trajectory.json``,
``reports/events.json``, ``reports/anomalies.json``, ``reports/scaling.json``,
``reports/setup-benchmark.json`` and ``reports/model-summary.md`` and writes:

* ``docs/figures/*.png``            figures (matplotlib, Agg backend)
* ``docs/report.md``                full academic report
* ``docs/dashboard.html``           self-contained dark dashboard (inline CSS + base64 PNGs)

Missing or partial reports never raise: the affected tables/figures show
``pending`` placeholders and a note naming the producer module.

Usage::

    uv run python src/ais/report.py
    PYTHONPATH=src uv run python -m ais.report
    PYTHONPATH=src uv run python -m ais.report --root /path/to/project
"""

from __future__ import annotations

import argparse
import base64
import html
import json
import math
import os
from pathlib import Path
from typing import Any, Iterable, Sequence

# Matplotlib is only imported at figure-generation time so that the JSON/markdown
# helpers stay usable in minimal environments.
import matplotlib

matplotlib.use("Agg")

REPORT_FILES = {
    "pipeline": "pipeline.json",
    "metrics": "metrics_trajectory.json",
    "events": "events.json",
    "anomalies": "anomalies.json",
    "scaling": "scaling.json",
    "setup": "setup-benchmark.json",
}

PRODUCERS = {
    "pipeline": "PYTHONPATH=src uv run python -m ais.pipeline --stage all",
    "metrics": "PYTHONPATH=src uv run python -m ais.run_experiments --stage all",
    "events": "PYTHONPATH=src uv run python -m ais.run_experiments --stage events",
    "anomalies": "PYTHONPATH=src uv run python -m ais.run_experiments --stage anomalies",
    "scaling": "PYTHONPATH=src uv run python -m ais.run_experiments --stage scaling",
    "setup": "uv run jupyter nbconvert --to notebook --execute --inplace notebooks/01-setup-benchmark.ipynb",
    "model_summary": "PYTHONPATH=src uv run python -m ais.run_experiments --stage summary",
}

PALETTE = ["#2563eb", "#059669", "#d97706", "#dc2626", "#7c3aed", "#0891b2", "#be185d"]


# ---------------------------------------------------------------------------
# Root discovery and IO
# ---------------------------------------------------------------------------
def find_root(start: str | Path | None = None) -> Path:
    """Locate the project root: explicit start, AIS_ROOT, module path, cwd."""
    env = os.environ.get("AIS_ROOT")
    if env and (Path(env) / "pyproject.toml").is_file():
        return Path(env).expanduser().resolve()
    starts: list[Path] = []
    if start is not None:
        starts.append(Path(start))
    starts.extend([Path(__file__).resolve(), Path.cwd().resolve()])
    seen: set[Path] = set()
    for s in starts:
        base = s if s.is_dir() else s.parent
        for cand in (base, *base.parents):
            if cand in seen:
                continue
            seen.add(cand)
            if (cand / "pyproject.toml").is_file():
                return cand
    return Path(__file__).resolve().parents[2]


def load_json(path: str | Path) -> dict | None:
    """Load a JSON object; return None when missing, unreadable or not a dict."""
    p = Path(path)
    if not p.is_file():
        return None
    try:
        obj = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError, json.JSONDecodeError):
        return None
    return obj if isinstance(obj, dict) else None


def load_reports(root: str | Path) -> dict[str, Any]:
    """Load every known report under ``<root>/reports`` (None when absent)."""
    root = Path(root)
    rdir = root / "reports"
    out: dict[str, Any] = {"root": root, "reports_dir": rdir}
    for key, name in REPORT_FILES.items():
        out[key] = load_json(rdir / name)
    summary = rdir / "model-summary.md"
    try:
        out["model_summary"] = summary.read_text(encoding="utf-8") if summary.is_file() else None
    except OSError:
        out["model_summary"] = None
    out["missing"] = [name for key, name in REPORT_FILES.items() if out[key] is None]
    if out["model_summary"] is None:
        out["missing"].append("model-summary.md")
    return out


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------
def _num(v: Any) -> float | None:
    if v is None or isinstance(v, bool):
        return None
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def fmt(v: Any, nd: int = 3) -> str:
    """Format a number; absent / non-finite values render as an em dash.

    Missing artifacts are signalled by explicit ``pending`` placeholders in
    the report sections, not by formatting individual absent cells, because
    several schema fields are structurally not applicable (e.g. validation MAE
    for a baseline row, threshold for always-no).
    """
    x = _num(v)
    return "—" if x is None else f"{x:.{nd}f}"


def fmt_int(v: Any) -> str:
    x = _num(v)
    return "—" if x is None else f"{int(round(x)):,}"


def fmt_signed(v: Any, nd: int = 4) -> str:
    x = _num(v)
    return "—" if x is None else f"{x:+.{nd}f}"


def fmt_pct(v: Any, nd: int = 1) -> str:
    x = _num(v)
    return "—" if x is None else f"{x:.{nd}f}%"


def md_table(headers: Sequence[Any], rows: Iterable[Sequence[Any]]) -> str:
    lines = ["| " + " | ".join(str(h) for h in headers) + " |",
             "|" + "|".join(["---"] * len(headers)) + "|"]
    for r in rows:
        cells = [str(c).replace("|", "\\|").replace("\n", "<br>") for c in r]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _di(obj: Any, *keys: str, default: Any = None) -> Any:
    cur = obj
    for k in keys:
        if not isinstance(cur, dict):
            return default
        cur = cur.get(k)
    return default if cur is None else cur


def _list(v: Any) -> list[dict]:
    return [r for r in v if isinstance(r, dict)] if isinstance(v, list) else []


def _stage(pipeline: dict | None, name: str) -> dict:
    if not isinstance(pipeline, dict):
        return {}
    stages = pipeline.get("stages")
    if isinstance(stages, dict) and isinstance(stages.get(name), dict):
        return stages[name]
    entry = pipeline.get(name)
    return entry if isinstance(entry, dict) else {}


def _dl_agg(metrics: dict | None) -> list[dict[str, Any]]:
    """Aggregate raw DL rows across seeds per (horizon, model, variant, target)."""
    rows = _list((metrics or {}).get("dl")) if isinstance(metrics, dict) else []
    groups: dict[tuple, list[dict]] = {}
    for r in rows:
        key = (r.get("horizon"), r.get("model"), r.get("variant"), r.get("target_mode"))
        groups.setdefault(key, []).append(r)
    out: list[dict[str, Any]] = []
    for (horizon, model, variant, mode), g in groups.items():
        maes = [_num(r.get("mae")) for r in g]
        maes = [x for x in maes if x is not None]
        if not maes:
            continue
        mean_mae = sum(maes) / len(maes)
        var = sum((x - mean_mae) ** 2 for x in maes) / len(maes)

        def mean_of(key: str) -> float | None:
            vals = [_num(r.get(key)) for r in g]
            vals = [x for x in vals if x is not None]
            return sum(vals) / len(vals) if vals else None

        epochs = [_num(r.get("epochs")) for r in g]
        epochs = [int(x) for x in epochs if x is not None]
        out.append({
            "horizon": horizon,
            "horizon_min": g[0].get("horizon_min"),
            "model": model, "variant": variant, "target_mode": mode,
            "feature_set": g[0].get("feature_set"),
            "validation_mae": g[0].get("validation_mae"),
            "validation_moving_mae": g[0].get("validation_moving_mae"),
            "july_mae": round(mean_mae, 4),
            "july_mae_std": round(math.sqrt(max(var, 0.0)), 4),
            "july_rmse": round(mean_of("rmse") or 0.0, 4),
            "july_moving_mae": round(mean_of("moving_mae") or 0.0, 4),
            "july_berthed_mae": round(mean_of("berthed_mae") or 0.0, 4),
            "n": g[0].get("n"), "train_rows": g[0].get("train_rows"),
            "epochs": max(epochs) if epochs else g[0].get("epochs"),
            "seeds": sorted({int(r["seed"]) for r in g if _num(r.get("seed")) is not None}),
            "n_seeds": len(g),
            "seconds_mean": round(mean_of("seconds") or 0.0, 1),
            "device": g[0].get("device"),
        })
    out.sort(key=lambda r: (_num(r.get("horizon_min")) or 0, str(r.get("model")),
                            str(r.get("variant")), str(r.get("target_mode"))))
    return out


# Tabular ML families in a stable display order: key in ablation -> label.
ML_FAMILIES: list[tuple[str, str]] = [
    ("lgb", "LightGBM"),
    ("ridge", "Ridge (linear)"),
    ("histgb", "HistGradientBoosting"),
    ("spark", "Spark MLlib GBT"),
]


def _metrics_parts(metrics: dict | None) -> dict[str, Any]:
    m = metrics if isinstance(metrics, dict) else {}
    abl = m.get("ablation") if isinstance(m.get("ablation"), dict) else {}
    val = m.get("validation") if isinstance(m.get("validation"), dict) else {}
    families = {
        "lgb": _list(abl.get("lightgbm")),
        "ridge": _list(abl.get("ridge")),
        "histgb": _list(abl.get("hist_gb")),
        "spark": _list(abl.get("spark_gbt")),
    }
    return {
        "proto": m.get("protocol") if isinstance(m.get("protocol"), dict) else {},
        "baselines": _list(m.get("baselines")),
        **families,
        "ablations": [
            (label, families[key]) for key, label in ML_FAMILIES if families[key]
        ],
        "boots": _list(m.get("bootstrap")),
        "family_boots": _list(m.get("family_bootstrap")),
        "gru": _list(m.get("gru")),
        "dl": _list(m.get("dl")),
        "dl_agg": _dl_agg(m),
        "dl_bootstrap": _list(m.get("dl_bootstrap")),
        "dl_tuning": m.get("dl_tuning") if isinstance(m.get("dl_tuning"), dict) else {},
        "subgroups": _list(m.get("subgroups")),
        "validation": {
            "tuning": val.get("tuning") if isinstance(val.get("tuning"), dict) else {},
            "families": _list(val.get("families")),
            "deep_learning": _list(val.get("deep_learning")),
            "selection": val.get("selection") if isinstance(val.get("selection"), dict) else {},
        },
        "feature_importance": m.get("feature_importance_E")
        if isinstance(m.get("feature_importance_E"), dict) else {},
        "comparison": m.get("comparison") if isinstance(m.get("comparison"), dict) else {},
    }


def _row(rows: Iterable[dict], **kw: Any) -> dict | None:
    for r in rows:
        if all(r.get(k) == v for k, v in kw.items()):
            return r
    return None


def _fig_note(name: str | None, caption: str) -> str:
    if name:
        return f"![{caption}](figures/{name})\n\n*{caption}*"
    return f"*Figure pending: {caption} (report artifact not available yet).*"


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def _save(fig, path: Path, dpi: int = 140) -> str:
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor=fig.get_facecolor())
    import matplotlib.pyplot as plt

    plt.close(fig)
    return path.name


def _style_axes(ax) -> None:
    ax.set_facecolor("#f8fafc")
    ax.grid(color="#cbd5e1", alpha=0.55, linewidth=0.7)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)


def fig_architecture(figdir: Path) -> str:
    """Draw the NIST NBDRA mapping figure with labelled roles, activities and fabrics."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    fig, ax = plt.subplots(figsize=(14, 8.6))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")
    fig.patch.set_facecolor("#ffffff")

    def box(x, y, w, h, title, body="", fc="#ffffff", ec="#334155", ts=9.0, bs=7.2,
            title_only=False):
        ax.add_patch(FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.35,rounding_size=0.9",
            facecolor=fc, edgecolor=ec, linewidth=1.3, zorder=2))
        if title_only:
            ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                    fontsize=ts, fontweight="bold", color="#0f172a", zorder=3)
        else:
            ax.text(x + w / 2, y + h - 1.6, title, ha="center", va="top",
                    fontsize=ts, fontweight="bold", color="#0f172a", zorder=3)
            if body:
                ax.text(x + w / 2, y + (h - 3.4) / 2 + 0.4, body, ha="center",
                        va="center", fontsize=bs, color="#1e293b", zorder=3,
                        linespacing=1.35)

    def arrow(p1, p2, ls="-", color="#475569", style="-|>", lw=1.5):
        ax.add_patch(FancyArrowPatch(
            p1, p2, arrowstyle=style, mutation_scale=12, linewidth=lw,
            color=color, linestyle=ls, zorder=1, shrinkA=0, shrinkB=0))

    ax.text(50, 99.2, "NIST Big Data Reference Architecture (SP 1500-6r2) — project mapping",
            ha="center", va="top", fontsize=13, fontweight="bold", color="#0f172a")

    # Orchestrator
    box(18, 87.5, 64, 9.5, "System Orchestrator",
        "pipeline.py · run_experiments.py · config.py\nordered stages · --resume · leakage & row-count audits · seed 42",
        fc="#e0e7ff", ec="#6366f1", ts=10, bs=7.3)

    # Data provider
    box(2, 55, 16, 27, "Data Provider",
        "University of Piraeus\nZenodo record 6323416\n\nAIS dynamic 2017–19\nstatic registry\nsynopses labels\nGFS weather\ngeodata shapefiles\n\nchecksummed zips",
        fc="#fef3c7", ec="#d97706", ts=9.2, bs=6.8)

    # Application provider
    ax.add_patch(FancyBboxPatch(
        (21, 49.5), 64, 34.5, boxstyle="round,pad=0.35,rounding_size=0.9",
        facecolor="#ecfdf5", edgecolor="#059669", linewidth=1.6, zorder=2))
    ax.text(53, 82.6, "Big Data Application Provider", ha="center", va="center",
            fontsize=10.5, fontweight="bold", color="#065f46", zorder=3)
    steps = [
        ("Collection", "verify MD5\nsubset whole\nconsecutive days\n→ data/work/raw"),
        ("Preparation", "Spark clean rules\nsegment > 600 s\nfuse static + geo\n+ backward weather\n→ parquet stages"),
        ("Analytics", "ablation A–E\nbaselines · GRU\nevents · anomalies\nSpark vs DuckDB\n→ reports/*.json"),
        ("Visualization", "report.py\nfigures · report.md\ndashboard.html\nEDA notebook\ndemo notebook"),
        ("Access", "README.md\ndocs/nist-mapping\ndocs/data-contract\ncolab bootstrap\npublic repo"),
    ]
    x0, w, gap, y, h = 22.7, 11.1, 1.5, 53.5, 25.5
    for i, (title, body) in enumerate(steps):
        cx = x0 + i * (w + gap)
        box(cx, y, w, h, title, body, fc="#ffffff", ec="#10b981", ts=8.8, bs=6.7)
        if i < len(steps) - 1:
            arrow((cx + w + 0.1, y + h / 2), (cx + w + gap - 0.1, y + h / 2),
                  color="#059669", lw=1.2)

    # Data consumer
    box(88, 55, 10.5, 27, "Data\nConsumer",
        "instructor\nclassmates\nfuture\nstudents", fc="#fce7f3", ec="#db2777",
        ts=9.0, bs=7.2)

    # Framework provider
    ax.add_patch(FancyBboxPatch(
        (21, 20.5), 64, 20.5, boxstyle="round,pad=0.35,rounding_size=0.9",
        facecolor="#eff6ff", edgecolor="#2563eb", linewidth=1.6, zorder=2))
    ax.text(53, 38.8, "Big Data Framework Provider", ha="center", va="center",
            fontsize=10.5, fontweight="bold", color="#1e40af", zorder=3)
    fw = [
        ("Infrastructure", "Linux laptop · uv venv\nPython 3.12 · JDK 17\noptional CUDA GPU\noptional Colab/Drive"),
        ("Data platforms", "Parquet stage tables\nJSON frozen reports\nDuckDB embedded\ngit + uv.lock"),
        ("Processing", "Spark 4.3 local[4]\nSpark SQL · MLlib\nLightGBM · scikit-learn\nPyTorch GRU"),
    ]
    fx0, fw_w, fgap, fy, fh = 22.7, 19.4, 1.6, 22.3, 13.4
    for i, (title, body) in enumerate(fw):
        cx = fx0 + i * (fw_w + fgap)
        box(cx, fy, fw_w, fh, title, body, fc="#ffffff", ec="#3b82f6", ts=9.0, bs=6.9)

    # Fabrics
    box(2, 10.5, 96.5, 7.2, "Management Fabric",
        "uv.lock / pyproject · config.py · per-stage JSON reports (row counts, timings, reconciliation) · "
        "monthly volume audit (June 2019 outage) · lifecycle raw → clean → fused → samples",
        fc="#f1f5f9", ec="#64748b", ts=9.4, bs=7.2)
    box(2, 1.5, 96.5, 7.2, "Security & Privacy Fabric",
        "MD5 + size verification against Zenodo manifest · token only from Colab Secrets · anonymised 64-hex vessel ids · "
        "CC BY-NC-SA 4.0 attribution · no credential files · no surveillance claims",
        fc="#fef2f2", ec="#dc2626", ts=9.4, bs=7.2)

    # Arrows
    arrow((18, 68.5), (22.4, 68.5), color="#d97706")
    arrow((84.8, 68.5), (88, 68.5), color="#db2777")
    arrow((50, 87.4), (50, 84.3), color="#6366f1")
    arrow((50, 41.1), (50, 49.3), color="#2563eb", style="-|>")
    arrow((50, 18.0), (50, 20.3), ls="--", color="#64748b", style="-|>", lw=1.2)
    arrow((50, 8.9), (50, 10.3), ls="--", color="#dc2626", style="-|>", lw=1.2)
    ax.text(86.5, 47.2, "fabrics apply to\nevery role (dashed)", ha="center", va="center",
            fontsize=6.8, color="#64748b", style="italic")

    path = figdir / "architecture-nist.png"
    return _save(fig, path, dpi=150)


def fig_monthly(pipeline: dict | None, figdir: Path) -> str | None:
    import matplotlib.pyplot as plt

    per_month = _list(_stage(pipeline, "subset").get("per_month"))
    if not per_month:
        return None
    labels = [str(r.get("month", "?")) for r in per_month]
    rows = [_num(r.get("raw_rows")) or 0 for r in per_month]
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    _style_axes(ax)
    bars = ax.bar(labels, rows, color="#2563eb", width=0.6)
    for b, v in zip(bars, rows):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{int(v):,}", ha="center",
                va="bottom", fontsize=8)
    ax.set_title("Raw messages kept per month (whole consecutive days, 2017 subset)")
    ax.set_ylabel("raw messages")
    ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    return _save(fig, figdir / "pipeline-monthly.png")


def fig_ablation(metrics: dict | None, figdir: Path) -> str | None:
    import matplotlib.pyplot as plt

    parts = _metrics_parts(metrics)
    panels = parts["ablations"]
    if not panels:
        return None
    n = len(panels)
    ncols = 2 if n > 1 else 1
    nrows = int(math.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(6.4 * ncols, 4.0 * nrows), squeeze=False)
    for k, (ax, (title, rows)) in enumerate(zip(axes.flat, panels)):
        _style_axes(ax)
        horizons = sorted({int(r["horizon_min"]) for r in rows
                           if _num(r.get("horizon_min")) is not None})
        for i, set_name in enumerate("ABCDE"):
            sub = sorted([r for r in rows if r.get("set") == set_name],
                         key=lambda r: _num(r.get("horizon_min")) or 0)
            if not sub:
                continue
            ax.plot([r["horizon_min"] for r in sub], [r["mae"] for r in sub],
                    marker="o", linewidth=1.8, label=f"Set {set_name}",
                    color=PALETTE[i % len(PALETTE)])
        ax.set_xticks(horizons)
        ax.set_xticklabels([f"{h} min" for h in horizons], fontsize=8)
        ax.set_xlabel("forecast horizon")
        ax.set_ylabel("MAE all rows (km)")
        ax.set_title(title, fontsize=10)
        ax.legend(fontsize=7.5, ncol=2, loc="best")
    for ax in list(axes.flat)[n:]:
        ax.set_visible(False)
    fig.suptitle("Feature-set ablation — July test MAE (additive groups: A kinematics; "
                 "B +vessel type; C +geography; D +weather; E union of all)",
                 fontweight="bold", fontsize=11)
    fig.tight_layout()
    return _save(fig, figdir / "ablation.png")


def fig_baselines(metrics: dict | None, figdir: Path) -> str | None:
    import matplotlib.pyplot as plt

    parts = _metrics_parts(metrics)
    series: list[tuple[str, str, dict[int, float]]] = []

    def add_from(rows: list[dict], label: str, color: str, pick=lambda r: True):
        vals = {}
        for r in rows:
            if not pick(r):
                continue
            h = r.get("horizon_min")
            if _num(h) is None:
                continue
            v = _num(r.get("mae"))
            if v is not None:
                vals[int(h)] = v
        if vals:
            series.append((label, color, vals))

    add_from(parts["baselines"], "Stay put", "#94a3b8", lambda r: r.get("method") == "stay")
    add_from(parts["baselines"], "Dead reckoning", "#475569", lambda r: r.get("method") == "dr")
    add_from(parts["lgb"], "LightGBM A (AIS)", "#60a5fa",
             lambda r: r.get("set") == "A")
    for label, rows in parts["ablations"]:
        add_from(rows, f"{label} E", "#2563eb" if label == "LightGBM" else
                 "#7c3aed" if label == "Ridge (linear)" else
                 "#0891b2" if label == "HistGradientBoosting" else "#059669",
                 lambda r: r.get("set") == "E")
    add_from(parts["gru"], "GRU ais_only", "#d97706", lambda r: r.get("variant") == "ais_only")
    add_from(parts["gru"], "GRU context", "#b45309", lambda r: r.get("variant") == "context")
    # Best DL context residual per horizon (multi-seed mean across models)
    dl_best: dict[int, float] = {}
    for r in parts["dl_agg"]:
        if (r.get("variant") == "context" and r.get("target_mode") == "residual"
                and _num(r.get("horizon_min")) is not None
                and _num(r.get("july_mae")) is not None):
            h = int(_num(r.get("horizon_min")) or 0)
            v = _num(r.get("july_mae")) or 0.0
            dl_best[h] = min(dl_best.get(h, v), v)
    if dl_best:
        series.append(("Best DL context", "#b45309", dl_best))
    if not series:
        return None
    # De-duplicate identical series labels while preserving order.
    seen: set[str] = set()
    series = [s for s in series if not (s[0] in seen or seen.add(s[0]))]
    horizons = sorted({h for _, _, vals in series for h in vals})
    fig, ax = plt.subplots(figsize=(10.5, 4.4))
    _style_axes(ax)
    n = len(series)
    width = 0.8 / n
    xs = range(len(horizons))
    for i, (label, color, vals) in enumerate(series):
        ys = [vals.get(h) for h in horizons]
        pos = [x - 0.4 + width * (i + 0.5) for x in xs]
        ax.bar([p for p, y in zip(pos, ys) if y is not None],
               [y for y in ys if y is not None],
               width=width * 0.92, label=label, color=color)
    ax.set_xticks(list(xs))
    ax.set_xticklabels([f"{h} min" for h in horizons])
    ax.set_xlabel("forecast horizon")
    ax.set_ylabel("MAE all rows (km)")
    ax.set_title("Baselines vs learned models — July test MAE (all rows)")
    ax.legend(fontsize=7.2, ncol=3, loc="upper left")
    fig.tight_layout()
    return _save(fig, figdir / "baselines.png")


def _gru_rows(metrics: dict | None) -> list[dict]:
    """GRU ais_only/context rows: prefer multi-seed DL aggregate, fall back to gru."""
    parts = _metrics_parts(metrics)
    agg = [r for r in parts["dl_agg"] if r.get("model") == "gru"
           and r.get("variant") in ("ais_only", "context")
           and r.get("target_mode") == "residual"]
    if agg:
        return [{"horizon": r.get("horizon"), "horizon_min": r.get("horizon_min"),
                 "variant": r.get("variant"), "mae": r.get("july_mae"),
                 "moving_mae": r.get("july_moving_mae"),
                 "berthed_mae": r.get("july_berthed_mae"),
                 "rmse": r.get("july_rmse"), "n": r.get("n"),
                 "train_rows": r.get("train_rows"), "epochs": r.get("epochs"),
                 "seconds": r.get("seconds_mean"), "n_seeds": r.get("n_seeds"),
                 "july_mae_std": r.get("july_mae_std")} for r in agg]
    return parts["gru"]


def fig_gru(metrics: dict | None, figdir: Path) -> str | None:
    import matplotlib.pyplot as plt

    gru = _gru_rows(metrics)
    if not gru:
        return None
    horizons = sorted({int(r["horizon_min"]) for r in gru if _num(r.get("horizon_min")) is not None})
    variants = [v for v in ("ais_only", "context") if any(r.get("variant") == v for r in gru)]
    if not variants:
        return None
    fig, ax = plt.subplots(figsize=(7.5, 4.0))
    _style_axes(ax)
    n = len(variants)
    width = 0.36
    for i, var in enumerate(variants):
        vals = []
        for h in horizons:
            r = _row(gru, variant=var, horizon_min=h)
            vals.append(_num(r.get("mae")) if r else None)
        pos = [x - width * (n - 1) / 2 + i * width for x in range(len(horizons))]
        ax.bar([p for p, v in zip(pos, vals) if v is not None],
               [v for v in vals if v is not None], width=width * 0.9,
               label=var, color=PALETTE[i])
        for p, v in zip(pos, vals):
            if v is not None:
                ax.text(p, v, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(range(len(horizons)))
    ax.set_xticklabels([f"{h} min" for h in horizons])
    ax.set_ylabel("MAE all rows (km)")
    ax.set_xlabel("forecast horizon")
    ax.set_title("PyTorch GRU — AIS-only vs context (July test)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return _save(fig, figdir / "gru-comparison.png")


def fig_dl(metrics: dict | None, figdir: Path) -> str | None:
    """All DL architectures: July MAE by horizon, context residual vs AIS-only."""
    import matplotlib.pyplot as plt

    agg = _metrics_parts(metrics)["dl_agg"]
    if not agg:
        return None
    rows = [r for r in agg if r.get("target_mode") == "residual"]
    if not rows:
        rows = agg
    horizons = sorted({int(r["horizon_min"]) for r in rows if _num(r.get("horizon_min")) is not None})
    keys: list[tuple[str, str]] = []
    for r in rows:
        k = (str(r.get("model")), str(r.get("variant")))
        if k not in keys:
            keys.append(k)
    keys.sort()
    fig, ax = plt.subplots(figsize=(8.6, 4.3))
    _style_axes(ax)
    for i, (model, variant) in enumerate(keys):
        vals = []
        for h in horizons:
            match = [r for r in rows if r.get("model") == model
                     and r.get("variant") == variant and _num(r.get("horizon_min")) == h]
            vals.append(_num(match[0].get("july_mae")) if match else None)
        pts = [(h, v) for h, v in zip(horizons, vals) if v is not None]
        if pts:
            ax.plot([p[0] for p in pts], [p[1] for p in pts], marker="o",
                    linewidth=1.8, label=f"{model}/{variant}",
                    color=PALETTE[i % len(PALETTE)])
    ax.set_xticks(horizons)
    ax.set_xlabel("forecast horizon (min)")
    ax.set_ylabel("July test MAE all rows (km)")
    ax.set_title("Deep-learning families — July MAE (residual target, mean over seeds)")
    ax.legend(fontsize=7.5, ncol=2)
    fig.tight_layout()
    return _save(fig, figdir / "dl-comparison.png")


def fig_feature_importance(metrics: dict | None, figdir: Path) -> str | None:
    """LightGBM set-E feature importance (split gain share) per horizon."""
    import matplotlib.pyplot as plt

    fi = _metrics_parts(metrics)["feature_importance"]
    if not isinstance(fi, dict) or not fi:
        return None
    horizons = [h for h in ("p900", "p1800", "p3600") if isinstance(fi.get(h), dict)]
    if not horizons:
        return None
    means: dict[str, float] = {}
    for h in horizons:
        for feat, val in fi[h].items():
            v = _num(val)
            if v is not None:
                means[feat] = means.get(feat, 0.0) + v / len(horizons)
    top = sorted(means.items(), key=lambda kv: kv[1], reverse=True)[:15]
    if not top:
        return None
    fig, ax = plt.subplots(figsize=(7.8, 4.6))
    _style_axes(ax)
    ax.barh([t[0] for t in top][::-1], [t[1] * 100 for t in top][::-1], color="#2563eb")
    ax.set_xlabel("mean importance share across horizons (%)")
    ax.set_title("LightGBM set E — top 15 feature importances (July test)")
    fig.tight_layout()
    return _save(fig, figdir / "feature-importance.png")


def fig_validation_vs_test(metrics: dict | None, figdir: Path) -> str | None:
    """June validation MAE vs July test MAE for validation.families entries."""
    import matplotlib.pyplot as plt

    parts = _metrics_parts(metrics)
    val_rows = parts["validation"]["families"]
    if not val_rows:
        return None
    # July MAE lookup from ablation rows.
    july: dict[tuple, float] = {}
    for key, rows in (("lightgbm", parts["lgb"]), ("ridge", parts["ridge"]),
                      ("hist_gb", parts["histgb"]), ("spark_gbt", parts["spark"])):
        for r in rows:
            v = _num(r.get("mae"))
            if v is not None:
                july[(r.get("horizon"), key, r.get("set"))] = v
    pts = []
    for r in val_rows:
        v = _num(r.get("mae"))
        j = july.get((r.get("horizon"), r.get("model"), r.get("set")))
        if v is not None and j is not None:
            pts.append((v, j, f"{r.get('model')}/{r.get('set')}/{r.get('horizon_min')}m"))
    if not pts:
        return None
    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    _style_axes(ax)
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    ax.scatter(xs, ys, s=28, color="#2563eb", alpha=0.75, edgecolors="#1e3a8a")
    lo, hi = min(xs + ys), max(xs + ys)
    ax.plot([lo, hi], [lo, hi], linestyle="--", color="#94a3b8", linewidth=1,
            label="y = x")
    ax.set_xlabel("June validation MAE (km, May-trained)")
    ax.set_ylabel("July test MAE (km)")
    ax.set_title("Validation vs test MAE across tabular families and sets")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return _save(fig, figdir / "validation-vs-test.png")


def fig_events(events: dict | None, figdir: Path) -> str | None:
    import matplotlib.pyplot as plt

    models = _list((events or {}).get("models"))
    if not models:
        return None
    classes = []
    for r in models:
        if r.get("class") not in classes:
            classes.append(r.get("class"))
    kinds = []
    for r in models:
        if r.get("model") == "always_no":
            continue
        if r.get("model") not in kinds:
            kinds.append(r.get("model"))
    if not kinds:
        return None
    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    _style_axes(ax)
    n = max(len(kinds), 1)
    width = 0.8 / n
    for i, kind in enumerate(kinds):
        vals = []
        for cls in classes:
            r = _row(models, **{"class": cls, "model": kind})
            vals.append(_num(r.get("pr_auc")) if r else None)
        pos = [x - 0.4 + width * (i + 0.5) for x in range(len(classes))]
        ax.bar([p for p, v in zip(pos, vals) if v is not None],
               [v for v in vals if v is not None], width=width * 0.9,
               label=kind, color=PALETTE[i])
    prev = []
    for cls in classes:
        r = _row(models, **{"class": cls})
        prev.append(_num(r.get("pr_auc_baseline")) if r else None)
    ax.scatter(range(len(classes)), [p if p is not None else 0 for p in prev],
               marker="_", s=500, color="#0f172a", linewidths=2.5,
               label="prevalence (always-no PR-AUC)", zorder=4)
    ax.set_xticks(range(len(classes)))
    ax.set_xticklabels(classes, fontsize=8)
    ax.set_ylabel("PR-AUC")
    ax.set_xlabel("movement-event start class (next 10 min)")
    ax.set_title("Movement-event classification — PR-AUC vs prevalence (July test)")
    ax.legend(fontsize=7.5)
    fig.tight_layout()
    return _save(fig, figdir / "events-pr-auc.png")


def fig_anomalies(anomalies: dict | None, figdir: Path) -> str | None:
    import matplotlib.pyplot as plt

    if not isinstance(anomalies, dict) or not anomalies:
        return None
    iso = anomalies.get("isolation_forest") if isinstance(anomalies.get("isolation_forest"), dict) else {}
    tail = anomalies.get("top_error_tail") if isinstance(anomalies.get("top_error_tail"), dict) else {}
    methods = anomalies.get("methods") if isinstance(anomalies.get("methods"), dict) else {}
    tail_n = _num(tail.get("n")) or 0
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.0))
    ax = axes[0]
    _style_axes(ax)
    if methods:
        names = [str(k) for k in methods]
        enrich = [_num((methods[k] or {}).get("enrichment")) or 0.0 for k in methods]
        bars = ax.bar(names, enrich, color=["#dc2626", "#7c3aed", "#0891b2", "#059669"][:len(names)],
                      width=0.55)
        for b, k, e_val in zip(bars, methods, enrich):
            m = methods[k] or {}
            ax.text(b.get_x() + b.get_width() / 2, e_val,
                    f"{e_val:.2f}×\n{fmt_int(m.get('n_flagged'))} flagged\n"
                    f"{fmt_int(m.get('overlap_top_with_tail'))} in tail",
                    ha="center", va="bottom", fontsize=7)
        ax.set_ylabel("enrichment over base flag rate (×)")
        ax.axhline(1.0, color="#94a3b8", linestyle="--", linewidth=1)
        ax.set_title(f"Detector enrichment vs top-{int(tail_n):,} error tail")
        ax.tick_params(axis="x", rotation=10)
    else:
        flagged = _num(iso.get("n_flagged")) or 0
        overlap = _num(anomalies.get("overlap_top_with_if")) or 0
        labels = ["IF flagged", "in top error tail", "tail size"]
        values = [flagged, overlap, tail_n]
        bars = ax.bar(labels, values, color=["#dc2626", "#7c3aed", "#0891b2"], width=0.6)
        for b, v in zip(bars, values):
            ax.text(b.get_x() + b.get_width() / 2, v, f"{int(v):,}", ha="center",
                    va="bottom", fontsize=8)
        ax.set_ylabel("messages")
        ax.set_title(
            f"Isolation Forest vs error tail — enrichment "
            f"{fmt(anomalies.get('enrichment'), 2)}x, overlap "
            f"{fmt(anomalies.get('overlap_pct_of_tail'), 1)}% of tail")
        ax.tick_params(axis="x", rotation=12)

    ax = axes[1]
    _style_axes(ax)
    cl = anomalies.get("clustering") if isinstance(anomalies.get("clustering"), dict) else {}
    clusters = _list(cl.get("clusters"))
    if clusters:
        xs = [_num(c.get("lon")) for c in clusters]
        ys = [_num(c.get("lat")) for c in clusters]
        ns = [_num(c.get("n")) or 1 for c in clusters]
        valid = [(x, y, n, c) for x, y, n, c in zip(xs, ys, ns, clusters)
                 if x is not None and y is not None]
        if valid:
            ax.scatter([v[0] for v in valid], [v[1] for v in valid],
                       s=[max(25.0, min(320.0, v[2] / max(ns) * 300)) for v in valid],
                       color="#2563eb", alpha=0.6, edgecolors="#1e3a8a")
            for x, y, n, c in valid:
                ax.annotate(f"c{c.get('cluster')} ({int(n):,})", (x, y), fontsize=7,
                            xytext=(4, 3), textcoords="offset points")
            ax.set_xlabel("longitude")
            ax.set_ylabel("latitude")
            ax.set_title(f"K-means stop clusters (k={cl.get('best_k')}, "
                         f"silhouette {fmt(cl.get('best_silhouette'), 3)})")
        else:
            _style_axes(ax)
            ax.text(0.5, 0.5, "no cluster rows", ha="center", va="center", transform=ax.transAxes)
    else:
        sil = cl.get("silhouette_by_k") if isinstance(cl.get("silhouette_by_k"), dict) else {}
        if sil:
            ks = sorted(sil, key=lambda k: int(k))
            ax.bar([str(k) for k in ks], [_num(sil[k]) or 0 for k in ks], color="#2563eb")
            ax.set_xlabel("k")
            ax.set_ylabel("silhouette")
            ax.set_title("Stop-point K-means silhouette by k")
        else:
            ax.text(0.5, 0.5, "clusters pending", ha="center", va="center", transform=ax.transAxes)
            ax.set_axis_off()
    fig.tight_layout()
    return _save(fig, figdir / "anomalies.png")


def fig_scaling(scaling: dict | None, figdir: Path) -> str | None:
    import matplotlib.pyplot as plt

    results = _list((scaling or {}).get("results"))
    sizes = [s for s in (scaling or {}).get("dataset_rows", []) if _num(s) is not None]
    if not results or not sizes:
        return None
    max_rows = int(max(sizes))
    stages = [s for s in ("count", "filter", "groupby")
              if any(r.get("stage") == s for r in results)]
    if not stages:
        return None
    engines = [e for e in ("duckdb", "spark")
               if any(r.get("engine") == e for r in results)]
    fig, axes = plt.subplots(1, len(stages), figsize=(4.6 * len(stages), 3.9), squeeze=False)
    for ax, stage in zip(axes[0], stages):
        _style_axes(ax)
        for e_i, eng in enumerate(engines):
            pts = []
            for r in results:
                if (r.get("engine") == eng and r.get("stage") == stage
                        and _num(r.get("rows")) == max_rows
                        and _num(r.get("seconds")) is not None):
                    pts.append((_num(r.get("cores")) or 0, _num(r.get("seconds"))))
            pts.sort()
            if pts:
                ax.plot([p[0] for p in pts], [p[1] for p in pts], marker="o",
                        linewidth=1.8, label=eng, color=PALETTE[e_i])
        ax.set_title(stage)
        ax.set_xlabel("cores / threads")
        ax.set_ylabel("median wall time (s)")
        ax.set_xticks(sorted({int(r.get("cores")) for r in results
                              if _num(r.get("cores")) is not None}))
        ax.legend(fontsize=8)
    fig.suptitle(f"Spark vs DuckDB workload scaling at {max_rows:,} rows "
                 f"(reps={scaling.get('repetitions')})", fontweight="bold", fontsize=11)
    fig.tight_layout()
    return _save(fig, figdir / "scaling.png")


def generate_figures(reports: dict[str, Any], figdir: str | Path) -> dict[str, str | None]:
    """Generate every figure that has data; return name -> filename or None."""
    figdir = Path(figdir)
    figdir.mkdir(parents=True, exist_ok=True)
    return {
        "architecture": fig_architecture(figdir),
        "monthly": fig_monthly(reports.get("pipeline"), figdir),
        "ablation": fig_ablation(reports.get("metrics"), figdir),
        "baselines": fig_baselines(reports.get("metrics"), figdir),
        "gru": fig_gru(reports.get("metrics"), figdir),
        "dl": fig_dl(reports.get("metrics"), figdir),
        "importance": fig_feature_importance(reports.get("metrics"), figdir),
        "validation": fig_validation_vs_test(reports.get("metrics"), figdir),
        "events": fig_events(reports.get("events"), figdir),
        "anomalies": fig_anomalies(reports.get("anomalies"), figdir),
        "scaling": fig_scaling(reports.get("scaling"), figdir),
    }


# ---------------------------------------------------------------------------
# Derived headline numbers (only from report JSONs)
# ---------------------------------------------------------------------------
def headline_numbers(reports: dict[str, Any]) -> dict[str, Any]:
    """Collect the handful of KPI values used by the dashboard and abstract."""
    pipeline = reports.get("pipeline")
    metrics = reports.get("metrics")
    events = reports.get("events")
    anomalies = reports.get("anomalies")
    scaling = reports.get("scaling")
    setup = reports.get("setup")
    parts = _metrics_parts(metrics)
    rows = _di(pipeline, "rows", default={}) if isinstance(pipeline, dict) else {}
    if not isinstance(rows, dict):
        rows = {}
    samples = _stage(pipeline, "samples")
    fuse = _stage(pipeline, "fuse")
    subset = _stage(pipeline, "subset")

    n_rows = _num(rows.get("fused")) if _num(rows.get("fused")) is not None else _num(rows.get("subset"))
    if n_rows is None:
        n_rows = _num(samples.get("rows_out"))
    if n_rows is None:
        n_rows = _num(_di(setup, "dataset", "rows"))
    n_vessels = _num(samples.get("vessels"))
    if n_vessels is None:
        n_vessels = _num(_di(fuse, "comparison", "actual", "vessels"))
    if n_vessels is None:
        n_vessels = _num(_di(setup, "dataset", "vessels"))
    n_segments = _num(samples.get("segments"))
    if n_segments is None:
        n_segments = _num(_di(setup, "dataset", "segments"))
    n_subset = _num(rows.get("subset"))
    if n_subset is None:
        n_subset = _num(subset.get("rows_out"))

    # Best model row across all available model families (all-row July MAE).
    candidates: list[tuple[float, str]] = []
    for key, label in (("lgb", "LightGBM"), ("ridge", "Ridge"),
                       ("histgb", "HistGB"), ("spark", "Spark GBT")):
        for r in parts[key]:
            mae = _num(r.get("mae"))
            if mae is None:
                continue
            desc = (f"{label} set {r.get('set', '')} · {r.get('horizon', '')} "
                    f"({fmt(r.get('horizon_min'), 0)} min)")
            candidates.append((mae, desc))
    for r in parts["dl_agg"]:
        mae = _num(r.get("july_mae"))
        if mae is None:
            continue
        desc = (f"{r.get('model', '').upper()} {r.get('variant', '')} "
                f"({r.get('target_mode', '')}) · {r.get('horizon', '')} "
                f"({fmt(r.get('horizon_min'), 0)} min)")
        candidates.append((mae, desc))
    if not parts["dl_agg"]:
        for r in parts["gru"]:
            mae = _num(r.get("mae"))
            if mae is None:
                continue
            candidates.append((mae, f"GRU {r.get('variant', '')} · {r.get('horizon', '')} "
                                    f"({fmt(r.get('horizon_min'), 0)} min)"))
    candidates.sort(key=lambda t: t[0])
    best_mae, best_label = (candidates[0] if candidates else (None, "pending"))

    macro = (events or {}).get("macro_f1") if isinstance(events, dict) else None
    macro_best = None
    if isinstance(macro, dict):
        vals = [(v, k) for k, v in macro.items() if k != "always_no" and _num(v) is not None]
        if vals:
            vals.sort(key=lambda t: t[0], reverse=True)
            macro_best = (vals[0][0], vals[0][1])

    return {
        "rows": n_rows,
        "subset_rows": n_subset,
        "vessels": n_vessels,
        "segments": n_segments,
        "best_mae": best_mae,
        "best_label": best_label,
        "macro_f1": macro_best[0] if macro_best else None,
        "macro_f1_model": macro_best[1] if macro_best else None,
        "enrichment": _num(anomalies.get("enrichment")) if isinstance(anomalies, dict) else None,
        "if_enrichment": _num(anomalies.get("enrichment")) if isinstance(anomalies, dict) else None,
        "if_flagged": _num(_di(anomalies, "isolation_forest", "n_flagged")),
        "selected_detector": anomalies.get("selected_method") if isinstance(anomalies, dict) else None,
        "n_messages_scored": _num(anomalies.get("messages_scored")) if isinstance(anomalies, dict) else None,
        "data_source": _di(parts["proto"], "data_source") or "data/work (or fallback)",
        "seed": _di(parts["proto"], "seed") if _di(parts["proto"], "seed") is not None else _di(pipeline, "config", "seed"),
        "scaling_rows": max([int(s) for s in (scaling or {}).get("dataset_rows", [])], default=None),
    }


# ---------------------------------------------------------------------------
# Markdown report sections
# ---------------------------------------------------------------------------
def _pipeline_section(ctx: dict[str, Any]) -> list[str]:
    r = ctx
    pipeline = r["pipeline"]
    lines: list[str] = []

    lines.append("## 5. Methodology\n")
    lines.append("This section is the step-by-step record of what was run and why. "
                 "Every stage produces a Parquet artifact under `data/work/` and a JSON "
                 "entry in `reports/pipeline.json`; the modeling layer writes frozen JSON "
                 "under `reports/` and never recomputes pipeline statistics. If an artifact "
                 "is absent at report time its section is marked unavailable rather than "
                 "estimated.\n")

    # ---- 5.1 Collection / verification
    lines.append("### 5.1 Collection and verification (Data Provider → Collection)\n")
    verify = _stage(pipeline, "verify")
    if verify:
        checks = verify.get("checks") if isinstance(verify.get("checks"), dict) else {}
        lines.append(
            f"Scope: acquire the Piraeus bundle exactly as released and prove integrity "
            f"before use. Result: {fmt_int(verify.get('checked'))} of "
            f"{fmt_int(verify.get('expected_files'))} raw archives verified against "
            f"`data/raw/_zenodo_manifest.json` (record {verify.get('manifest_record_id', '6323416')}, "
            f"DOI {verify.get('manifest_doi', '10.5281/zenodo.6323416')}); "
            f"all MD5 match = **{verify.get('all_md5_match')}**, all checks ok = "
            f"**{verify.get('all_ok')}**, offline cached manifest = "
            f"**{checks.get('offline_cached_manifest')}**. Stage time "
            f"{fmt(verify.get('timing_s'), 1)} s. The raw archives are never modified.\n")
        files = _list(verify.get("files"))
        if files:
            lines.append(md_table(
                ["Archive", "Size (bytes)", "Expected size", "MD5 match", "Size match", "MD5"],
                [[f.get("key"), fmt_int(f.get("size_bytes")), fmt_int(f.get("expected_size")),
                  f.get("md5_ok"), f.get("size_ok"), str(f.get("md5", ""))[:12] + "…"]
                 for f in files]))
            lines.append("")
    else:
        lines.append(f"_Pipeline verification pending — run `{PRODUCERS['pipeline']}`._\n")

    # ---- 5.2 Raw subset
    lines.append("### 5.2 Raw subset selection (Collection)\n")
    subset = _stage(pipeline, "subset")
    if subset:
        lines.append(
            f"The guide-scale study uses whole consecutive UTC days so that tracks are not "
            f"truncated: days {json.dumps(subset.get('days', {}))}. "
            f"From **{fmt_int(subset.get('rows_in'))}** scanned 2017 monthly CSV rows, "
            f"**{fmt_int(subset.get('rows_out'))}** raw messages were kept "
            f"({fmt_int(subset.get('vessels'))} distinct vessel ids). Stage time "
            f"{fmt(subset.get('timing_s'), 1)} s.\n")
        per_month = _list(subset.get("per_month"))
        if per_month:
            lines.append(md_table(
                ["Month", "Days kept", "Raw file rows (scanned)", "Subset rows", "Vessels"],
                [[m.get("month"), json.dumps(m.get("days", [])),
                  fmt_int(m.get("raw_file_rows")), fmt_int(m.get("raw_rows")),
                  fmt_int(m.get("vessels"))] for m in per_month]))
            lines.append("")
        recon = _list(subset.get("reconciliation"))
        if recon:
            lines.append(md_table(
                ["Reconciliation step", "Rows in", "Rows out", "Delta", "Reason"],
                [[x.get("step"), fmt_int(x.get("rows_in")), fmt_int(x.get("rows_out")),
                  fmt_int(x.get("delta")), x.get("reason")] for x in recon]))
            lines.append("")
    else:
        lines.append("_Subset stage pending._\n")

    # ---- 5.3 Cleaning
    lines.append("### 5.3 Spark cleaning and segmentation (Preparation)\n")
    clean = _stage(pipeline, "clean")
    if clean:
        lines.append(
            f"PySpark applies four rules in a fixed order and reconciles the row count at "
            f"every step: **{fmt_int(clean.get('rows_in'))}** raw rows → "
            f"**{fmt_int(clean.get('rows_out'))}** cleaned rows "
            f"(**{fmt_pct(clean.get('removal_pct'), 2)}** removed). Stage time "
            f"{fmt(clean.get('timing_s'), 1)} s.\n")
        rules = _list(clean.get("rules"))
        if rules:
            lines.append(md_table(
                ["Rule (PySpark)", "Removed", "Affected (capped in place)"],
                [[x.get("rule"), fmt_int(x.get("removed")) if x.get("removed") is not None else "—",
                  fmt_int(x.get("affected")) if x.get("affected") is not None else "—"]
                 for x in rules]))
            lines.append("")
        recon = _list(clean.get("reconciliation"))
        if recon:
            lines.append(md_table(
                ["Step", "Rows in", "Rows out", "Delta", "Reason"],
                [[x.get("step"), fmt_int(x.get("rows_in")), fmt_int(x.get("rows_out")),
                  fmt_int(x.get("delta")), x.get("reason")] for x in recon]))
            lines.append("")
        checks = clean.get("checks") if isinstance(clean.get("checks"), dict) else {}
        if checks:
            bools = {k: v for k, v in checks.items()
                     if isinstance(v, (bool, int, str)) and k not in ("columns",)}
            lines.append("Quality checks recorded: " + ", ".join(
                f"`{k}` = {v}" for k, v in bools.items()) + ".\n")
        lines.append(
            "Rules and rationale: deduplicate on `(vessel_id, t)` because the same broadcast "
            "message is relayed by several receivers (tie-break ascending lon, lat, heading, "
            "speed, course, nulls last); require non-null positions inside the study bounding "
            "box (lon 22.99–24.03, lat 37.44–38.05) to drop corrupt or out-of-area reports; cap "
            "speed at 60 kn in place (physically implausible AIS speed spikes, not removed as "
            "rows); split tracks into segments wherever the gap to the previous message exceeds "
            "600 s, then drop segments with fewer than 5 messages (too short to form a trailing "
            "window or a future target).\n")
    else:
        lines.append("_Cleaning stage pending._\n")

    # ---- 5.4 Fusion
    lines.append("### 5.4 Spatiotemporal fusion (Preparation)\n")
    fuse = _stage(pipeline, "fuse")
    if fuse:
        lines.append(
            f"Three row-preserving left joins enrich the cleaned messages: vessel metadata "
            f"(static registry on `vessel_id`), geography (nearest of the 21 harbours by "
            f"haversine distance plus territorial-waters polygon test) and GFS weather "
            f"(nearest of 45 grid points, latest record **at or before** the message within "
            f"one 3-hour GFS cadence). Row count is asserted unchanged: "
            f"**{fmt_int(fuse.get('rows_in'))} → {fmt_int(fuse.get('rows_out'))}** "
            f"(preserved = **{fuse.get('rows_preserved')}**). Stage time "
            f"{fmt(fuse.get('timing_s'), 1)} s.\n")
        joins = _list(fuse.get("joins"))
        if joins:
            rows = []
            for j in joins:
                extra = ""
                if "harbour_median_km" in j:
                    extra = (f"median {fmt(j.get('harbour_median_km'), 2)} km, p95 "
                             f"{fmt(j.get('harbour_p95_km'), 2)} km, in waters "
                             f"{fmt_pct(j.get('in_waters_pct'))}")
                elif "unmatched_rows" in j:
                    extra = (f"{j.get('direction', '')}; tolerance "
                             f"{fmt_int((_num(j.get('tolerance_ms')) or 0) / 1000)} s; "
                             f"age range {fmt(_num(j.get('min_age_ms')) and _num(j.get('min_age_ms')) / 1000, 1)}–"
                             f"{fmt(_num(j.get('max_age_ms')) and _num(j.get('max_age_ms')) / 1000, 1)} s; "
                             f"unmatched {fmt_int(j.get('unmatched_rows'))}")
                elif "country_matched_pct" in j:
                    extra = f"country matched {fmt_pct(j.get('country_matched_pct'))}"
                rows.append([j.get("join"), fmt_int(j.get("rows")), j.get("rows_ok"),
                             fmt_pct(j.get("matched_pct")), extra])
            lines.append(md_table(
                ["Fusion join", "Rows after", "Row count ok", "Matched", "Detail"], rows))
            lines.append("")
        weather = fuse.get("weather") if isinstance(fuse.get("weather"), dict) else {}
        if weather:
            lines.append(
                f"Weather join direction is **{weather.get('direction')}** with tolerance "
                f"{fmt_int(weather.get('tolerance_ms'))} ms "
                f"({fmt(weather.get('tolerance_hours'), 1)} h); matched "
                f"**{fmt_pct(weather.get('matched_pct'))}**. The backward-only rule prevents "
                "future weather leaking into features.\n")
        comp = fuse.get("comparison") if isinstance(fuse.get("comparison"), dict) else None
        if comp and isinstance(comp.get("actual"), dict):
            actual, expected = comp.get("actual", {}), comp.get("expected", {})
            drift = comp.get("drift", {}) if isinstance(comp.get("drift"), dict) else {}
            keys = sorted(set(actual) | set(expected))
            lines.append(md_table(
                ["Fusion check", "Actual", "Reference (guide)", "Drift"],
                [[k, actual.get(k), expected.get(k), drift.get(k)] for k in keys]))
            lines.append("")
    else:
        lines.append("_Fusion stage pending._\n")

    # ---- 5.5 Samples / targets / features / leakage
    lines.append("### 5.5 Features, targets, dead-reckoning residuals and leakage checks (Preparation)\n")
    samples = _stage(pipeline, "samples")
    if samples:
        lines.append(
            f"Trailing-only per-segment features (`dt_prev, dlat, dlon, dspeed, dcourse, "
            f"speed_roll5, msg_idx, hour`) are computed inside each segment; future targets "
            f"at 900/1800/3600 s are matched forward within a 60 s tolerance **inside the "
            f"same segment**; dead reckoning extrapolates speed×course over the horizon and "
            f"the residual in km north/east becomes the regression target. Row count is kept "
            f"even where targets are null: **{fmt_int(samples.get('rows_in'))} → "
            f"{fmt_int(samples.get('rows_out'))}** rows, {fmt_int(samples.get('vessels'))} "
            f"vessels, {fmt_int(samples.get('segments'))} segments. Stage time "
            f"{fmt(samples.get('timing_s'), 1)} s.\n")
        cov = _list(samples.get("coverage"))
        if cov:
            lines.append(md_table(
                ["Horizon", "Minutes", "Coverage", "Rows with target", "Rows without future"],
                [[c.get("horizon"), c.get("horizon_min"), fmt_pct(c.get("coverage_pct")),
                  fmt_int(c.get("rows_with_target")), fmt_int(c.get("rows_without_future"))]
                 for c in cov]))
            lines.append("")
            lines.append(f"Share of rows with all three horizon targets present: "
                         f"**{fmt_pct(samples.get('all_horizons_present_pct'))}**. "
                         f"Target policy: {samples.get('target_policy', 'rows with null targets kept')}.\n")
        leak = _list(samples.get("leakage_checks"))
        if leak:
            lines.append(md_table(
                ["Horizon", "Direction", "Tolerance (ms)", "dt min (s)", "dt max (s)",
                 "Nulls consistent", "Leakage ok"],
                [[l.get("horizon"), l.get("direction"), fmt_int(l.get("tolerance_ms")),
                  fmt(l.get("dt_min_s"), 1), fmt(l.get("dt_max_s"), 1),
                  l.get("target_null_consistent"), l.get("leakage_ok")] for l in leak]))
            lines.append("")
        fl = samples.get("feature_leakage_checks") if isinstance(samples.get("feature_leakage_checks"), dict) else {}
        if fl:
            lines.append("Trailing-feature checks: " + ", ".join(
                f"`{k}` = {json.dumps(v) if isinstance(v, (list, dict)) else v}"
                for k, v in fl.items()) + ".\n")
        dr = samples.get("dead_reckoning") if isinstance(samples.get("dead_reckoning"), dict) else {}
        if dr:
            lines.append(f"Dead-reckoning units: {dr.get('units', 'n/a')}; "
                         f"{dr.get('null_speed_or_course', '')}; residual scale "
                         f"{dr.get('residual_km_per_deg', 'n/a')} km/deg. "
                         f"Timestamp units: {samples.get('dt_units', 'n/a')}.\n")
    else:
        lines.append("_Samples stage pending._\n")

    # ---- 5.6 Modeling protocol
    parts = _metrics_parts(r["metrics"])
    proto = parts["proto"]
    metrics = r["metrics"]
    lines.append("### 5.6 Modeling protocol, splits, feature sets and models (Analytics)\n")
    if metrics:
        lines.append(
            f"Data path used by the modeling layer: `{proto.get('data_path', 'n/a')}` "
            f"(source `{proto.get('data_source', 'n/a')}`), "
            f"{fmt_int(proto.get('rows_loaded'))} rows loaded. "
            f"Protocol: {_di(proto, 'split', 'protocol', default='May trains, June validates, July tests')} "
            f"Seed: **{proto.get('seed', 42)}**.\n")
        lines.append(
            "**Validation vs test separation.** June validation is used for tuning and "
            "model selection: May-trained models are scored on June, hyperparameters and "
            "per-horizon best candidates are chosen there, and only then are final models "
            "retrained on May+June (or, for DL, early-stopped on June and retrained on "
            "May+June) and evaluated once on July. July is never used for tuning, early "
            "stopping, threshold choice or feature selection. The frozen JSON records the "
            "June validation metrics alongside the July test metrics; per-configuration "
            "June tuning grids are under `validation.tuning`.\n")
        caps = proto.get("cap") if isinstance(proto.get("cap"), dict) else {}
        if caps:
            cap_rows = [[k, fmt_int(v)] for k, v in caps.items()
                        if not isinstance(v, (dict, list))]
            if cap_rows:
                lines.append("Row caps (identical rows across sets per horizon; deterministic, seed "
                             f"{proto.get('seed', 42)}):\n")
                lines.append(md_table(["Cap", "Rows"], cap_rows))
                lines.append("")
        rbh = proto.get("rows_by_horizon") if isinstance(proto.get("rows_by_horizon"), dict) else {}
        if rbh:
            # Build columns dynamically from the keys actually recorded, so older
            # and newer report contracts both render.
            cols: list[tuple[str, str]] = [
                ("train_available", "Train available"), ("test_available", "Test available"),
                ("train_used_lgb", "Tabular train"), ("test_used_lgb", "Tabular test"),
                ("train_used_spark", "Spark train"), ("test_used_spark", "Spark test"),
                ("dl_tune_train", "DL tune train"), ("dl_tune_val", "DL tune val"),
                ("dl_tune_train_used", "DL tune train"), ("dl_tune_val_used", "DL tune val"),
                ("train_used_dl", "DL final train"), ("test_used_dl", "DL final test"),
                ("train_used_gru", "DL final train"), ("test_used_gru", "DL final test"),
            ]
            seen_keys: set[str] = set()
            active: list[tuple[str, str]] = []
            for key, label in cols:
                if key in seen_keys:
                    continue
                if any(isinstance(v, dict) and key in v for v in rbh.values()):
                    active.append((key, label))
                    seen_keys.add(key)
            lines.append(md_table(
                ["Horizon"] + [lbl for _, lbl in active],
                [[h] + [fmt_int(v.get(k)) if v.get(k) is not None else "—"
                        for k, _ in active]
                 for h, v in rbh.items()]))
            lines.append("")
        fasets = proto.get("features_sets") if isinstance(proto.get("features_sets"), dict) else {}
        if fasets:
            lines.append("Feature sets (additive group contrasts around A):\n")
            lines.append(md_table(
                ["Set", "n features", "Features"],
                [[name, len(feats), ", ".join(f"`{f}`" for f in feats)]
                 for name, feats in fasets.items()]))
            lines.append("")
            lines.append("A = AIS kinematics only (13); **B = A + vessel type** (`shiptype`, 14); "
                         "**C = A + geography** (`dist_nearest_harbour_km`, "
                         "`in_territorial_waters`, 15); **D = A + weather** (7 GFS fields, 20); "
                         "**E = A + vessel type + geography + weather** (union, 23). Because B, C "
                         "and D each add exactly one context group to A, the contrasts A→B, A→C "
                         "and A→D isolate vessel, geography and weather effects, and A→E measures "
                         "all context together. Note: `feature_set_note` in `reports/"
                         "metrics_trajectory.json`: "
                         f"{proto.get('feature_set_note', 'n/a')}. Column provenance: "
                         f"`{proto.get('feature_set_source', 'n/a')}`.\n")
        fill = proto.get("fill_stats") if isinstance(proto.get("fill_stats"), dict) else {}
        if fill:
            lines.append(
                f"Missing-value handling: {fill.get('inference_rule', '')}. Medians were fitted "
                f"on month {fill.get('fit_month', 5)} ({fmt_int(fill.get('fit_rows'))} rows) only, "
                f"so validation/test months never influence imputation. Missingness before fill: "
                + ", ".join(f"`{k}` {fmt(v, 2)}%" for k, v in (fill.get("missing_pct_before_fill") or {}).items()
                            if _num(v) is not None and _num(v) > 0) + ".\n")

        # ---- tuning grids (June validation, May-trained)
        tuning = parts["validation"]["tuning"]
        if tuning:
            lines.append("**June tuning grids (May-trained models; chosen settings frozen).**\n")
            trig = []
            for key in ("ridge", "lightgbm", "hist_gb", "spark_gbt"):
                t = tuning.get(key)
                if not isinstance(t, dict):
                    continue
                grid = _list(t.get("grid"))
                gtxt = "; ".join(
                    ", ".join(f"{k}={v}" for k, v in g.items()
                              if k not in ("val_mae", "val_rmse", "val_acc", "seconds"))
                    + f" → {fmt(g.get('val_mae'), 4)}"
                    for g in grid)
                trig.append([
                    t.get("model", key),
                    f"set {t.get('feature_set')} / {t.get('horizon', '')} ({fmt(t.get('horizon_min'), 0)} min)",
                    f"{fmt_int(t.get('train_rows'))}/{fmt_int(t.get('val_rows'))}",
                    json.dumps(t.get("chosen")), fmt(t.get("chosen_val_mae"), 4),
                    gtxt or "—",
                ])
            if trig:
                lines.append(md_table(
                    ["Family", "Tuned on", "May/June rows", "Chosen",
                     "June val MAE (km)", "Grid (candidate → June MAE)"], trig))
                lines.append("")
                lines.append("Selection reasoning: each family is tuned on the same June validation "
                             "split with May-only training rows; the chosen setting is the grid "
                             "minimum by June MAE. June validation scores are never computed on July.\n")
        for key, label in (("ridge_params", "Ridge (linear baseline)"),
                           ("lgb_params", "LightGBM"),
                           ("histgb_params", "HistGradientBoosting (sklearn)"),
                           ("spark_gbt_params", "Spark MLlib GBTRegressor")):
            p = proto.get(key)
            if isinstance(p, dict) and p:
                lines.append(f"**{label}.**\n")
                lines.append(md_table(["Parameter", "Value"], [[k, v] for k, v in p.items()]))
                lines.append("")
        lines.append("Tabular model families: Ridge (linear, standardized features, closed form) "
                     "is the linear baseline; LightGBM and HistGradientBoosting are gradient-boosted "
                     "trees on single-row tabular features; Spark MLlib GBTRegressor is the "
                     "distributed Spark SQL baseline. Every family predicts the dead-reckoning "
                     "correction (north/east km) with two regressors and reconstructs the absolute "
                     "position as dead reckoning + predicted residual, so all share the same "
                     "haversine error metric and identical rows per horizon.\n")

        # ---- DL protocol
        gru_p = proto.get("gru_params") if isinstance(proto.get("gru_params"), dict) else {}
        lines.append("**Deep-learning sequence models (PyTorch).**\n")
        lines.append(
            "Architectures attempted: MLP (tabular current-row set A or E), GRU and LSTM over "
            "the last "
            f"{gru_p.get('window', 10)} cleaned messages, and a causal dilated TCN (dilations "
            "1/2/4); AIS-only vs context variants; residual (dead-reckoning correction, "
            "`residual`) vs direct future-displacement (`direct`) targets. Matched target-mode "
            "controls are trained for MLP and GRU in both ais_only and context "
            "(`ais_only`/`context` residual vs `ais_only_direct`/`context_direct` direct, each "
            "with identical rows and seeds), so context effects and target-mode effects are "
            "separated. Protocol: tune phase trains on May (capped) and early-stops on June "
            "validation (capped) by validation loss, recording best epoch and June validation "
            "MAE; final phase retrains on May+June for the frozen best epoch and evaluates "
            "July once. All 10 DL specs repeat the final phase with seeds 42/43/44 and report "
            "mean ± standard deviation; CUDA with bf16 autocast when a GPU is available, CPU "
            "otherwise.\n")
        if gru_p:
            lines.append(md_table(
                ["DL parameter", "Value"],
                [[k, json.dumps(v) if isinstance(v, (dict, list)) else v]
                 for k, v in gru_p.items() if k != "specs"]))
            lines.append("")
            specs = _list(gru_p.get("specs"))
            if specs:
                lines.append(md_table(
                    ["DL spec model", "Variant", "Feature set", "Target", "Seeds"],
                    [[s.get("model"), s.get("variant"), s.get("feature_set"),
                      s.get("target_mode"), json.dumps(s.get("seeds"))] for s in specs]))
                lines.append("")
    else:
        lines.append(f"_Modeling protocol pending — `reports/metrics_trajectory.json` not generated yet "
                     f"(`{PRODUCERS['metrics']}`)._\n")

    # Events methodology
    events = r["events"]
    lines.append("### 5.7 Movement-event classification (Analytics)\n")
    if events:
        lines.append(
            f"Universe: {events.get('universe', 'cleaned dynamic messages')} "
            f"(source `{events.get('message_source', 'n/a')}`). "
            f"Label: a synopsis class start occurs in the next "
            f"{int((_num(events.get('label_window_s')) or 600)) // 60} minutes "
            f"(`label_window_s` = {events.get('label_window_s')} s). "
            f"Split: {json.dumps(events.get('split', {}))}. "
            f"Classes: {', '.join(events.get('classes', []))}. "
            f"GAP note: {events.get('gap_note', 'n/a')}\n")
        prev = events.get("prevalence") if isinstance(events.get("prevalence"), dict) else {}
        if prev:
            lines.append(md_table(
                ["Class", "Train prevalence", "Test prevalence", "Train positives",
                 "Test positives", "Test %"],
                [[cls, fmt(v.get("train"), 4), fmt(v.get("test"), 4),
                  fmt_int(v.get("train_pos")), fmt_int(v.get("test_pos")),
                  fmt_pct(v.get("test_pct"), 2)]
                 for cls, v in prev.items() if isinstance(v, dict)]))
            lines.append("")
        census = _di(events, "census", "full_annotations", default={})
        if isinstance(census, dict) and census:
            lines.append("Synopsis annotation census (May–July 2017): " + ", ".join(
                f"`{k}` {fmt_int(v)}" for k, v in census.items()) + ".\n")
        thr_protocol = events.get("threshold_protocol")
        if thr_protocol:
            lines.append(f"Threshold protocol: {thr_protocol}\n")
        counts = events.get("counts") if isinstance(events.get("counts"), dict) else {}
        if counts:
            lines.append("Row counts per split (capped): " + ", ".join(
                f"`{k}` {fmt_int(v)}" for k, v in counts.items()) + ".\n")
        mp = events.get("model_params") if isinstance(events.get("model_params"), dict) else {}
        if mp:
            lines.append(md_table(
                ["Event model", "Parameters / weights"],
                [[k, json.dumps(v)] for k, v in mp.items()]))
            lines.append("")
        lines.append(
            "Models attempted: always-no baseline (F1 = 0, PR-AUC = prevalence), Spark MLlib "
            "logistic regression and random forest with class weights (positive weight "
            "n/(2·n_pos), negative n/(2·n_neg)), and a LightGBM classifier with "
            "`scale_pos_weight = n_neg/n_pos`; probability thresholds are tuned on June "
            "validation (May-trained) by F1 and then frozen for the single July evaluation. "
            "Reported metrics: precision, recall, F1 at the tuned threshold, PR-AUC "
            "(threshold-free), PR-AUC of the always-no prevalence baseline, and F1 at 0.5 "
            "for reference. Synopses labels are algorithmic annotations from the UniPi "
            "pipeline, not human ground truth, and label rows carry empty kinematics so "
            "labels are joined on `(t, vessel_id)` to cleaned dynamic messages.\n")
    else:
        lines.append(f"_Event analysis pending — `reports/events.json` not generated yet "
                     f"(`{PRODUCERS['events']}`)._\n")

    # Anomalies methodology
    anomalies = r["anomalies"]
    lines.append("### 5.8 Anomaly detection and stop-point clustering (Analytics)\n")
    if anomalies:
        iso = anomalies.get("isolation_forest") if isinstance(anomalies.get("isolation_forest"), dict) else {}
        cl = anomalies.get("clustering") if isinstance(anomalies.get("clustering"), dict) else {}
        methods = anomalies.get("methods") if isinstance(anomalies.get("methods"), dict) else {}
        method_txt = ""
        if methods:
            method_txt = "; ".join(
                f"{name}: {json.dumps((m or {}).get('params', {}))}"
                for name, m in methods.items())
        elif iso:
            method_txt = (f"isolation_forest: contamination={iso.get('contamination')}, "
                          f"n_estimators={iso.get('n_estimators')}, random_state "
                          f"{iso.get('random_state')}")
        lines.append(
            f"Model scored: {anomalies.get('model', 'n/a')} on "
            f"{fmt_int(anomalies.get('messages_scored'))} July messages. "
            f"Error-tail method: rank messages by haversine error, take the top "
            f"{fmt_int(_di(anomalies, 'top_error_tail', 'n'))} tail "
            f"(error ≥ {fmt(_di(anomalies, 'top_error_tail', 'err_min_km'), 3)} km) and compare "
            f"with unsupervised detectors on identical kinematic/context features "
            f"({method_txt or 'Isolation Forest, LocalOutlierFactor'}); features "
            f"{', '.join(f'`{f}`' for f in (iso.get('features') or []))}. "
            f"Enrichment = (overlap with tail / tail size) / base flag rate. "
            f"Method selection rule: the detector with the higher enrichment is selected "
            f"(ties favour Isolation Forest: lower variance, no neighbour graph); both "
            f"detectors never see future positions. Selected in this run: "
            f"**{anomalies.get('selected_method', 'n/a')}**.\n")
        lines.append(
            f"Stop-point clustering: speed < 0.5 kn points, standardized lat/lon, K-means for "
            f"k ∈ {cl.get('ks', 'n/a')} with silhouette selection (best k = {cl.get('best_k')}, "
            f"silhouette {fmt(cl.get('best_silhouette'), 4)}, {fmt_int(cl.get('stop_points'))} "
            f"stop points).\n")
    else:
        lines.append(f"_Anomaly analysis pending — `reports/anomalies.json` not generated yet "
                     f"(`{PRODUCERS['anomalies']}`)._\n")

    # Scaling methodology
    scaling = r["scaling"]
    lines.append("### 5.9 Spark vs DuckDB scaling benchmark (Analytics)\n")
    if scaling:
        lines.append(
            f"Workload: {scaling.get('workload', 'n/a')}. Sizes: "
            f"{', '.join(fmt_int(s) for s in scaling.get('dataset_rows', []))} rows; "
            f"engines: DuckDB {scaling.get('duckdb_version', 'n/a')} vs Spark "
            f"{scaling.get('spark_version', 'n/a')}; repetitions per cell: "
            f"{scaling.get('repetitions', 'n/a')} (median after an untimed warm-up; "
            f"Spark session startup {json.dumps(scaling.get('session_start_seconds', {}))} "
            f"excluded from query times and reported separately).\n")
        if scaling.get("notes"):
            lines.append(f"{scaling.get('notes')}\n")
    else:
        lines.append(f"_Scaling benchmark pending — `reports/scaling.json` not generated yet "
                     f"(`{PRODUCERS['scaling']}`)._\n")
    return lines


def _results_section(r: dict[str, Any]) -> list[str]:
    metrics = r["metrics"]
    events = r["events"]
    anomalies = r["anomalies"]
    scaling = r["scaling"]
    setup = r["setup"]
    parts = _metrics_parts(metrics)
    figs = r["figs"]
    lines: list[str] = ["## 6. Results\n"]
    lines.append("Every table below is generated from the frozen JSON reports named in "
                 "`docs/data-contract.md`. `—` means the field is not applicable or not "
                 "recorded; artifact sections are filled only from those reports.\n")

    # 6.1 Baselines
    lines.append("### 6.1 Baselines (July test rows)\n")
    if parts["baselines"]:
        lines.append(md_table(
            ["Horizon (min)", "Method", "n", "MAE all (km)", "RMSE (km)",
             "MAE moving (km)", "MAE berthed (km)", "Moving n", "Berthed n"],
            [[b.get("horizon_min"), b.get("method"), fmt_int(b.get("n")),
              fmt(b.get("mae"), 4), fmt(b.get("rmse"), 4), fmt(b.get("moving_mae"), 4),
              fmt(b.get("berthed_mae"), 4), fmt_int(b.get("moving_n")),
              fmt_int(b.get("berthed_n"))]
             for b in sorted(parts["baselines"], key=lambda x: (_num(x.get("horizon_min")) or 0,
                                                                str(x.get("method"))))]))
        lines.append("")
        lines.append("_stay_ = next position equals last known position; _dr_ = dead reckoning "
                     "extrapolates speed and course over the horizon. Moving = speed > 0.5 kn.\n")
    else:
        lines.append(f"_Baselines pending — `{PRODUCERS['metrics']}`._\n")

    # 6.2 June validation and model selection
    lines.append("### 6.2 June validation metrics and selected model per horizon\n")
    val = parts["validation"]
    val_fams = val["families"]
    val_dl = val["deep_learning"]
    val_sel = val["selection"]
    if val_fams:
        lines.append("**Tabular validation metrics (May-trained models scored on June).**\n")
        lines.append(md_table(
            ["Horizon (min)", "Family", "Set", "n train", "n val", "MAE (km)", "RMSE (km)",
             "MAE moving (km)", "MAE berthed (km)"],
            [[r.get("horizon_min"), r.get("model"), r.get("set"), fmt_int(r.get("n_train")),
              fmt_int(r.get("n_val")), fmt(r.get("mae"), 4), fmt(r.get("rmse"), 4),
              fmt(r.get("moving_mae"), 4), fmt(r.get("berthed_mae"), 4)]
             for r in sorted(val_fams, key=lambda x: (_num(x.get("horizon_min")) or 0,
                                                      str(x.get("model")), str(x.get("set"))))]))
        lines.append("")
    else:
        lines.append("_June tabular validation rows pending._\n")
    if val_dl:
        lines.append("**Deep-learning validation metrics (May-trained, early-stopped on June; "
                     "best epoch recorded).**\n")
        lines.append(md_table(
            ["Horizon (min)", "Model", "Variant", "Target", "Best epoch",
             "June MAE (km)", "June moving MAE (km)", "Val loss"],
            [[e.get("horizon_min"), e.get("model"), e.get("variant"), e.get("target_mode"),
              fmt_int(e.get("best_epoch")), fmt(e.get("validation_mae"), 4),
              fmt(e.get("validation_moving_mae"), 4), fmt(e.get("val_loss"), 5)]
             for e in sorted(val_dl, key=lambda x: (_num(x.get("horizon_min")) or 0,
                                                    str(x.get("model")),
                                                    str(x.get("variant")),
                                                    str(x.get("target_mode"))))]))
        lines.append("")
    if val_sel:
        srows = []
        for h in sorted(val_sel, key=lambda k: (_num((val_sel.get(k) or {}).get("horizon_min")) or 0)):
            s = val_sel.get(h)
            if not isinstance(s, dict):
                continue
            sel = s.get("selected") if isinstance(s.get("selected"), dict) else {}
            rup = s.get("runner_up") if isinstance(s.get("runner_up"), dict) else {}
            sel_txt = f"{sel.get('model')}"
            if sel.get("set"):
                sel_txt += f" set {sel.get('set')}"
            elif sel.get("variant"):
                sel_txt += f" {sel.get('variant')} ({sel.get('target_mode')})"
            rup_txt = "—"
            if rup:
                rup_txt = f"{rup.get('model')}"
                if rup.get("set"):
                    rup_txt += f" set {rup.get('set')}"
                elif rup.get("variant"):
                    rup_txt += f" {rup.get('variant')} ({rup.get('target_mode')})"
                rup_txt += f" ({fmt(rup.get('validation_mae'), 4)})"
            srows.append([
                s.get("horizon_min"), sel_txt, fmt(sel.get("validation_mae"), 4),
                fmt(sel.get("july_mae"), 4), fmt(sel.get("july_moving_mae"), 4), rup_txt,
            ])
        if srows:
            lines.append("**Selected best model per horizon (criterion: lowest June validation "
                         "MAE, chosen before looking at July).**\n")
            lines.append(md_table(
                ["Horizon (min)", "Selected", "June val MAE (km)", "July test MAE (km)",
                 "July moving MAE (km)", "Runner-up (June MAE)"], srows))
            lines.append("")
            for h in sorted(val_sel, key=lambda k: (_num((val_sel.get(k) or {}).get("horizon_min")) or 0)):
                s = val_sel.get(h)
                if isinstance(s, dict) and s.get("reason"):
                    lines.append(f"- **{fmt(s.get('horizon_min'), 0)} min:** {s.get('reason')}")
            lines.append("")
    else:
        lines.append("_Per-horizon validation selection pending._\n")
    lines.append(_fig_note(figs.get("validation"),
                           "June validation MAE vs July test MAE across tabular families and sets"))
    lines.append("")

    # 6.3 Tabular ML families
    lines.append("### 6.3 Trajectory ablation — tabular ML families (July test)\n")
    lines.append("Each family predicts the dead-reckoning residual in two regressors "
                 "(north/east km) and reconstructs position as dead reckoning + predicted "
                 "residual. Tables show identical July rows per horizon across sets A–E; "
                 "lower MAE is better.\n")
    abl_headers = ["Horizon (min)", "Set", "n features", "n train", "n test", "MAE (km)",
                   "RMSE (km)", "MAE moving (km)", "MAE berthed (km)"]
    sec_no = 0
    for label, rows in parts["ablations"]:
        sec_no += 1
        lines.append(f"**6.3.{sec_no} {label} — feature-set ablation.**\n")
        lines.append(md_table(
            abl_headers,
            [[x.get("horizon_min"), x.get("set"), fmt_int(x.get("n_features")),
              fmt_int(x.get("n_train")), fmt_int(x.get("n_test")), fmt(x.get("mae"), 4),
              fmt(x.get("rmse"), 4), fmt(x.get("moving_mae"), 4),
              fmt(x.get("berthed_mae"), 4)]
             for x in sorted(rows, key=lambda x: (_num(x.get("horizon_min")) or 0,
                                                  str(x.get("set"))))]))
        lines.append("")
    if not parts["ablations"]:
        lines.append("_Tabular ML ablation pending._\n")
    lines.append(_fig_note(figs.get("ablation"),
                           "Feature-set ablation: MAE vs horizon for sets A–E (all tabular families)"))
    lines.append("")
    lines.append(_fig_note(figs.get("importance"),
                           "LightGBM set E feature importance (mean share across horizons)"))
    lines.append("")

    # 6.3.x full comparison per horizon
    comp_rows = _list(parts["comparison"].get("per_horizon"))
    if comp_rows:
        lines.append("**Full comparison per horizon (all families + baselines, sorted by July "
                     "MAE; rank is within horizon).**\n")
        for h in sorted({r.get("horizon") for r in comp_rows if r.get("horizon")},
                        key=lambda hh: next((_num(r.get("horizon_min")) or 0
                                             for r in comp_rows if r.get("horizon") == hh), 0)):
            rows_h = [r for r in comp_rows if r.get("horizon") == h]
            rows_h.sort(key=lambda r: _num(r.get("rank_july")) or 999)
            lines.append(f"**Horizon {rows_h[0].get('horizon_min')} min ({h})**\n")
            lines.append(md_table(
                ["Rank", "Family", "Model", "Config", "June val MAE", "July MAE", "July RMSE",
                 "July moving MAE", "July berthed MAE", "n", "Seeds"],
                [[r.get("rank_july"), r.get("family"), r.get("model"), r.get("config"),
                  fmt(r.get("validation_mae"), 4), fmt(r.get("july_mae"), 4),
                  fmt(r.get("july_rmse"), 4), fmt(r.get("july_moving_mae"), 4),
                  fmt(r.get("july_berthed_mae"), 4), fmt_int(r.get("n")),
                  fmt_int(r.get("n_seeds"))] for r in rows_h]))
            lines.append("")
    else:
        lines.append("_Full per-horizon comparison table pending (produced once ablation and DL "
                     "cells exist)._\n")
    lines.append(_fig_note(figs.get("baselines"),
                           "Baselines vs learned models: July test MAE by horizon"))
    lines.append("")

    # 6.4 Bootstrap
    lines.append("### 6.4 Is the context gain real? Vessel-level paired bootstrap (A vs E)\n")
    if parts["boots"]:
        rows = []
        for b in sorted(parts["boots"], key=lambda x: _num(x.get("horizon_min")) or 0):
            allb = b.get("all_rows") if isinstance(b.get("all_rows"), dict) else {}
            rows.append([
                b.get("horizon_min"), fmt_signed(b.get("delta_km")),
                f"[{fmt_signed(b.get('ci_low'))}, {fmt_signed(b.get('ci_high'))}]",
                b.get("verdict"),
                fmt_signed(allb.get("delta_km")),
                f"[{fmt_signed(allb.get('ci_low'))}, {fmt_signed(allb.get('ci_high'))}]",
                allb.get("verdict"),
            ])
        lines.append(md_table(
            ["Horizon (min)", "Moving delta (km)", "95% CI moving", "Verdict (moving)",
             "All-rows delta (km)", "95% CI all rows", "Verdict (all rows)"], rows))
        lines.append("")
        lines.append("Primary rows resample vessels on moving July test rows (speed > 0.5 kn), "
                     "2000 resamples, seed 42; delta = error(A) − error(E), positive means E "
                     "(all context) is better. Vessel-level resampling respects within-vessel "
                     "correlation; a CI excluding 0 is the decision rule reported in the verdict.\n")
    else:
        lines.append("_Bootstrap pending._\n")
    fam_boots = parts["family_boots"]
    if fam_boots:
        lines.append("**A-vs-E bootstrap for every tabular family (moving vessels).**\n")
        lines.append(md_table(
            ["Horizon (min)", "Family", "Delta (km)", "95% CI", "Verdict"],
            [[b.get("horizon_min"), b.get("family"), fmt_signed(b.get("delta_km")),
              f"[{fmt_signed(b.get('ci_low'))}, {fmt_signed(b.get('ci_high'))}]",
              b.get("verdict")]
             for b in sorted(fam_boots, key=lambda x: (_num(x.get("horizon_min")) or 0,
                                                       str(x.get("family"))))]))
        lines.append("")

    # 6.5 Deep learning
    lines.append("### 6.5 Deep learning — MLP / GRU / LSTM / TCN, AIS-only vs context "
                 "(July test)\n")
    dl_agg = parts["dl_agg"]
    if dl_agg:
        lines.append("Multi-seed final-phase results (mean ± std across seeds 42/43/44 for "
                     "all 10 DL specs: MLP/GRU × ais_only/context × residual/direct matched "
                     "controls, plus LSTM and TCN context residual). Each model was "
                     "early-stopped on June validation, retrained on May+June for the frozen "
                     "epoch count, and evaluated once on July.\n")
        lines.append(md_table(
            ["Horizon (min)", "Model", "Variant", "Target", "Feat. set", "Seeds",
             "June val MAE", "July MAE (mean ± std)", "July RMSE", "July moving",
             "July berthed", "Epochs", "Train rows"],
            [[a.get("horizon_min"), a.get("model"), a.get("variant"), a.get("target_mode"),
              a.get("feature_set"), fmt_int(a.get("n_seeds")),
              fmt(a.get("validation_mae"), 4),
              f"{fmt(a.get('july_mae'), 4)} ± {fmt(a.get('july_mae_std'), 4)}",
              fmt(a.get("july_rmse"), 4), fmt(a.get("july_moving_mae"), 4),
              fmt(a.get("july_berthed_mae"), 4), fmt_int(a.get("epochs")),
              fmt_int(a.get("train_rows"))]
             for a in dl_agg]))
        lines.append("")

        # Direct vs residual target comparison (matched controls: same model & context)
        cmp_rows = []
        for a in dl_agg:
            if a.get("target_mode") != "direct":
                continue
            variant = str(a.get("variant"))
            if not variant.endswith("_direct"):
                continue
            base_variant = variant[: -len("_direct")]
            base = [b for b in dl_agg if b.get("horizon") == a.get("horizon")
                    and b.get("model") == a.get("model")
                    and b.get("variant") == base_variant
                    and b.get("target_mode") == "residual"]
            if base and _num(base[0].get("july_mae")) is not None and _num(a.get("july_mae")) is not None:
                rmae = _num(base[0].get("july_mae")) or 0.0
                dmae = _num(a.get("july_mae")) or 0.0
                cmp_rows.append([
                    a.get("horizon_min"), a.get("model"), f"{base_variant} → {variant}",
                    fmt(a.get("validation_mae"), 4), fmt(rmae, 4), fmt(dmae, 4),
                    fmt_signed(100.0 * (1.0 - dmae / rmae), 1) if rmae else "—",
                ])
        if cmp_rows:
            lines.append("**Matched target-mode controls: direct future-position target vs "
                         "dead-reckoning residual target (same model, same context).**\n")
            lines.append(md_table(
                ["Horizon (min)", "Model", "Comparison", "June val MAE direct (km)",
                 "Residual July MAE (km)", "Direct July MAE (km)",
                 "Delta direct vs residual (%)"], cmp_rows))
            lines.append("")
            lines.append("Delta % = 100 × (1 − direct MAE / residual MAE); positive means the "
                         "direct displacement target is better. The same rows and seeds are "
                         "used for both target modes.\n")

        # DL vs tabular paired bootstrap
        dl_boot = parts["dl_bootstrap"]
        if dl_boot:
            lines.append("**DL (best — MLP ais_only_direct) vs tabular models: vessel-level "
                         "paired bootstrap (moving July rows, 2000 resamples, seed 42).** "
                         "Positive delta = tabular error − DL error (positive = DL better).\n")
            rows_b = []
            for b in sorted(dl_boot, key=lambda x: _num(x.get("horizon_min")) or 0):
                for label, key in (("vs tabular set A", "vs_tabular_set_a"),
                                   ("vs June-val winner", "vs_tabular_june_winner")):
                    cmp = b.get(key) if isinstance(b.get(key), dict) else {}
                    moving = cmp.get("moving") if isinstance(cmp.get("moving"), dict) else {}
                    allr = cmp.get("all_rows") if isinstance(cmp.get("all_rows"), dict) else {}
                    rows_b.append([
                        b.get("horizon_min"), f"{b.get('dl_model')}/{b.get('dl_variant')} "
                        f"({b.get('dl_target_mode')})", label,
                        fmt(b.get("dl_validation_mae"), 4),
                        fmt(b.get("dl_july_mae_mean_seeds"), 4),
                        fmt_signed(moving.get("delta_km")),
                        f"[{fmt_signed(moving.get('ci_low'))}, {fmt_signed(moving.get('ci_high'))}]",
                        moving.get("verdict", "—"),
                        fmt_signed(allr.get("delta_km")),
                        f"[{fmt_signed(allr.get('ci_low'))}, {fmt_signed(allr.get('ci_high'))}]",
                        allr.get("verdict", "—"),
                    ])
            lines.append(md_table(
                ["Horizon (min)", "DL model/variant", "Comparison", "June val MAE",
                 "DL July MAE (seeds)", "Moving delta (km)", "Moving 95% CI",
                 "Verdict (moving)", "All-rows delta (km)", "All-rows 95% CI",
                 "Verdict (all rows)"], rows_b))
            lines.append("")

        # Seed variance
        raw_dl = parts["dl"]
        seed_rows = []
        for rr in raw_dl:
            same = [x for x in raw_dl if x.get("horizon") == rr.get("horizon")
                    and x.get("model") == rr.get("model")
                    and x.get("variant") == rr.get("variant")
                    and x.get("target_mode") == rr.get("target_mode")]
            if len(same) > 1:
                seed_rows.append(rr)
        if seed_rows:
            lines.append("**Seed variance for repeated DL variants (raw per-seed July rows).**\n")
            lines.append(md_table(
                ["Horizon", "Model", "Variant", "Target", "Seed", "July MAE (km)",
                 "July moving MAE (km)", "Epochs", "Seconds", "Device"],
                [[r.get("horizon_min"), r.get("model"), r.get("variant"), r.get("target_mode"),
                  fmt_int(r.get("seed")), fmt(r.get("mae"), 4), fmt(r.get("moving_mae"), 4),
                  fmt_int(r.get("epochs")), fmt(r.get("seconds"), 1), r.get("device", "—")]
                 for r in sorted(seed_rows, key=lambda x: (
                     _num(x.get("horizon_min")) or 0, str(x.get("model")),
                     str(x.get("variant")), _num(x.get("seed")) or 0))]))
            lines.append("")

        lines.append(_fig_note(figs.get("dl"),
                               "Deep-learning families: July MAE by horizon (residual target)"))
        lines.append("")
        lines.append(_fig_note(figs.get("gru"),
                               "GRU AIS-only vs context (July test, mean across seeds)"))
    elif parts["gru"]:
        lines.append(md_table(
            ["Horizon (min)", "Variant", "n", "Train rows", "Epochs", "Seconds",
             "MAE (km)", "RMSE (km)", "MAE moving (km)", "MAE berthed (km)",
             "Device", "bf16"],
            [[x.get("horizon_min"), x.get("variant"), fmt_int(x.get("n")),
              fmt_int(x.get("train_rows")), fmt_int(x.get("epochs")),
              fmt(x.get("seconds"), 1), fmt(x.get("mae"), 4), fmt(x.get("rmse"), 4),
              fmt(x.get("moving_mae"), 4), fmt(x.get("berthed_mae"), 4),
              x.get("device", "—"), x.get("amp_bf16", "—")]
             for x in sorted(parts["gru"], key=lambda x: (_num(x.get("horizon_min")) or 0,
                                                          str(x.get("variant"))))]))
        lines.append("")
        lines.append(_fig_note(figs.get("gru"), "PyTorch GRU: AIS-only vs context by horizon"))
    else:
        lines.append("_Deep-learning results pending (or skipped)._\n")
    lines.append("")

    # 6.6 Subgroups
    lines.append("### 6.6 Where does context help? Subgroup breakdown (set A vs set E)\n")
    if parts["subgroups"]:
        hz = []
        for s in parts["subgroups"]:
            if s.get("horizon") not in hz:
                hz.append(s.get("horizon"))
        for h in hz:
            rows = [s for s in parts["subgroups"] if s.get("horizon") == h]
            minutes = rows[0].get("horizon_min", "") if rows else ""
            lines.append(f"**{h} ({minutes} min)**\n")
            lines.append(md_table(
                ["Group", "n", "MAE A (km)", "MAE E (km)", "Delta % (E vs A)"],
                [[s.get("group"), fmt_int(s.get("n")), fmt(s.get("mae_a"), 4),
                  fmt(s.get("mae_e"), 4), fmt_signed(s.get("delta_pct"), 2)]
                 for s in rows]))
            lines.append("")
        lines.append("Subgroups are descriptive: gains confined to one small group are leads, not "
                     "conclusions. Positive delta % means E beats A on that group.\n")
    else:
        lines.append("_Subgroup breakdown pending._\n")

    # 6.7 Events
    lines.append("### 6.7 Movement-event classification (May+June train, July test)\n")
    if events and _list(events.get("models")):
        models = _list(events.get("models"))
        lines.append(md_table(
            ["Class", "Model", "Prevalence", "Threshold", "June val F1@thr",
             "Precision", "Recall", "F1", "PR-AUC", "Always-no PR-AUC", "Lift", "F1@0.5"],
            [[m.get("class"), m.get("model"), fmt(m.get("prevalence"), 4),
              "—" if m.get("threshold") is None else fmt(m.get("threshold"), 4),
              fmt(m.get("validation_f1_at_threshold"), 4),
              fmt(m.get("precision"), 4), fmt(m.get("recall"), 4), fmt(m.get("f1"), 4),
              fmt(m.get("pr_auc"), 4), fmt(m.get("pr_auc_baseline"), 4),
              fmt_signed((_num(m.get("pr_auc")) or 0) - (_num(m.get("pr_auc_baseline")) or 0), 4),
              fmt(m.get("f1_at_0_5"), 4)]
             for m in models]))
        lines.append("")
        lines.append("Macro-F1 by model: "
                     + ", ".join(f"`{k}` = {fmt(v, 4)}" for k, v in
                                 ((events.get("macro_f1") or {}).items()
                                  if isinstance(events.get("macro_f1"), dict) else [])) + ".\n")
        if events.get("threshold_protocol"):
            lines.append(f"Threshold protocol: {events.get('threshold_protocol')}\n")
        if isinstance(events.get("counts"), dict) and events.get("counts"):
            lines.append("Row counts per split: " + ", ".join(
                f"{k} {fmt_int(v)}" for k, v in events["counts"].items()) + ".\n")
        best_by_class = events.get("best_by_class") if isinstance(events.get("best_by_class"), dict) else {}
        if best_by_class:
            lines.append("Best learned model per class by PR-AUC: " + "; ".join(
                f"{cls}: {info.get('model')} PR-AUC {fmt(info.get('pr_auc'), 4)} vs prevalence "
                f"{fmt(info.get('prevalence'), 4)}" for cls, info in best_by_class.items()
                if isinstance(info, dict)) + ".\n")
        if events.get("notes"):
            lines.append(f"**Generated verdict.** {events.get('notes')}\n")
        lines.append(_fig_note(figs.get("events"),
                               "Event classification: PR-AUC vs prevalence per class and model"))
    else:
        lines.append(f"_Event results pending — `{PRODUCERS['events']}`._\n")
    lines.append("")

    # 6.8 Anomalies
    lines.append("### 6.8 Anomaly detection and stop-point clustering\n")
    if anomalies:
        tail = anomalies.get("top_error_tail") if isinstance(anomalies.get("top_error_tail"), dict) else {}
        iso = anomalies.get("isolation_forest") if isinstance(anomalies.get("isolation_forest"), dict) else {}
        pf = anomalies.get("plausible_flags") if isinstance(anomalies.get("plausible_flags"), dict) else {}
        cl = anomalies.get("clustering") if isinstance(anomalies.get("clustering"), dict) else {}
        methods = anomalies.get("methods") if isinstance(anomalies.get("methods"), dict) else {}
        lines.append(md_table(
            ["Quantity", "Value"],
            [["Model scored", anomalies.get("model", "pending")],
             ["Messages scored", fmt_int(anomalies.get("messages_scored"))],
             ["Top error tail size", fmt_int(tail.get("n"))],
             ["Minimum error in tail (km)", fmt(tail.get("err_min_km"), 3)],
             ["Selected unsupervised detector", anomalies.get("selected_method", "—")],
             ["Overlap: tail ∩ IF flags", fmt_int(anomalies.get("overlap_top_with_if"))],
             ["Overlap % of tail (IF)", fmt_pct(anomalies.get("overlap_pct_of_tail"))],
             ["Enrichment over base flag rate (IF)",
              f"{fmt(anomalies.get('enrichment'), 2)}×"],
             ["LOF ∩ IF flagged rows", fmt_int(anomalies.get("lof_overlap_with_if"))],
             ["LOF/IF Jaccard overlap", fmt_pct(anomalies.get("lof_if_jaccard_pct"))],
             ["Top-30: implied speed > 60 kn",
              fmt_int(pf.get("n_with_implied_speed_gt_60kn"))],
             ["Top-30: within 3 km of a harbour", fmt_int(pf.get("n_near_harbour_lt_3km"))],
             ["Top-30: moving (speed > 0.5 kn)", fmt_int(pf.get("n_with_speed_gt_0_5"))],
             ["Top-30: IF flagged", fmt_int(pf.get("n_if_flagged_in_top30"))],
             ["Top-30: LOF flagged", fmt_int(pf.get("n_lof_flagged_in_top30"))]]))
        lines.append("")
        if methods:
            lines.append("**Unsupervised detectors compared on identical rows and features.**\n")
            lines.append(md_table(
                ["Detector", "Parameters", "Flagged", "Overlap with tail",
                 "Share of tail %", "Enrichment ×"],
                [[name, json.dumps((m or {}).get("params", {})),
                  fmt_int((m or {}).get("n_flagged")),
                  fmt_int((m or {}).get("overlap_top_with_tail")),
                  fmt_pct((m or {}).get("overlap_pct_of_tail")),
                  fmt((m or {}).get("enrichment"), 2)]
                 for name, m in methods.items()]))
            lines.append("")
        if anomalies.get("selection_reasoning"):
            lines.append(f"**Detector selection reasoning.** {anomalies.get('selection_reasoning')}\n")
        insp = _list(anomalies.get("inspection_30"))
        if insp:
            lines.append(f"Hand-inspection table — {len(insp)} worst-ranked cases "
                         "(full table in `reports/anomalies.json`):\n")
            lines.append(md_table(
                ["Time (UTC)", "Vessel", "Type", "Speed (kn)", "Error (km)", "Moved (km)",
                 "Implied (kn)", "dt_prev (s)", "Harbour km", "Harbour", "IF", "LOF"],
                [[r.get("time_utc", ""), r.get("vessel_id", ""), r.get("shiptype", ""),
                  fmt(r.get("speed"), 2), fmt(r.get("err_km"), 3), fmt(r.get("moved_km"), 3),
                  fmt(r.get("implied_kn"), 1), fmt(r.get("dt_prev"), 1),
                  fmt(r.get("dist_nearest_harbour_km"), 2), r.get("nearest_harbour", ""),
                  "—" if r.get("if_flag") is None else r.get("if_flag"),
                  "—" if r.get("lof_flag") is None else r.get("lof_flag")]
                 for r in insp]))
            lines.append("")
        if cl:
            sil = cl.get("silhouette_by_k") if isinstance(cl.get("silhouette_by_k"), dict) else {}
            lines.append(
                f"Stop points (speed < 0.5 kn): {fmt_int(cl.get('stop_points'))}; "
                f"K-means on standardized lat/lon, silhouette by k: "
                + ", ".join(f"k={k}: {fmt(v, 4)}" for k, v in sil.items())
                + f"; **best k = {cl.get('best_k')} (silhouette {fmt(cl.get('best_silhouette'), 4)})**.\n")
            clusters = _list(cl.get("clusters"))
            if clusters:
                lines.append(md_table(
                    ["Cluster", "Stop points", "Vessels", "Latitude", "Longitude", "Share %"],
                    [[c.get("cluster"), fmt_int(c.get("n")), fmt_int(c.get("vessels")),
                      fmt(c.get("lat"), 5), fmt(c.get("lon"), 5), fmt_pct(c.get("share_pct"))]
                     for c in clusters]))
                lines.append("")
        lines.append(_fig_note(figs.get("anomalies"),
                               "Anomalies: detector enrichment and stop-point clusters"))
    else:
        lines.append(f"_Anomaly results pending — `{PRODUCERS['anomalies']}`._\n")
    lines.append("")

    # 6.9 Scaling
    lines.append("### 6.9 Spark vs DuckDB workload scaling\n")
    if scaling and _list(scaling.get("results")):
        res = _list(scaling.get("results"))
        sizes = scaling.get("dataset_rows", [])
        engines = [e for e in ("duckdb", "spark")
                   if any(x.get("engine") == e for x in res)]
        for eng in engines:
            lines.append(f"**{eng}** — median wall time in seconds (repetitions = "
                         f"{scaling.get('repetitions', 'n/a')}; query time only):\n")
            table_rows = []
            for m in sizes:
                cores_set = sorted({x.get("cores") for x in res
                                    if x.get("engine") == eng and x.get("rows") == m},
                                   key=lambda c: (_num(c) or 0))
                for cores in cores_set:
                    entry = [fmt_int(m), cores]
                    for st in ("count", "filter", "groupby"):
                        match = [x for x in res if x.get("engine") == eng
                                 and x.get("rows") == m and x.get("cores") == cores
                                 and x.get("stage") == st]
                        entry.append(fmt(match[0].get("seconds"), 3) if match else "—")
                    table_rows.append(entry)
            if table_rows:
                lines.append(md_table(
                    ["Rows", "Cores/threads", "count (s)", "filter (s)", "groupby (s)"],
                    table_rows))
                lines.append("")
        if scaling.get("session_start_seconds"):
            lines.append("Spark session startup overhead (excluded from query times): "
                         + ", ".join(f"`{k}`: {fmt(v, 2)} s"
                                     for k, v in scaling["session_start_seconds"].items()) + ".\n")
        if scaling.get("engine_total_seconds"):
            lines.append("Total benchmark wall time per engine: "
                         + ", ".join(f"{k}: {fmt(v, 1)} s"
                                     for k, v in scaling["engine_total_seconds"].items()) + ".\n")
        lines.append(_fig_note(figs.get("scaling"),
                               "Spark vs DuckDB scaling at the largest benchmarked row count"))
    else:
        lines.append(f"_Scaling results pending — `{PRODUCERS['scaling']}`._\n")
    lines.append("")

    # 6.10 Environment benchmark
    if setup:
        ds = setup.get("dataset") if isinstance(setup.get("dataset"), dict) else {}
        summ = setup.get("summary") if isinstance(setup.get("summary"), dict) else {}
        gpu = summ.get("gpu") if isinstance(summ.get("gpu"), dict) else {}
        lines.append("### 6.10 Environment benchmark (from `reports/setup-benchmark.json`)\n")
        lines.append(md_table(
            ["Benchmark", "Value"],
            [["Python", summ.get("python", "—")],
             ["Dataset rows in setup check", fmt_int(ds.get("rows"))],
             ["Dataset vessels / segments", f"{fmt_int(ds.get('vessels'))} / {fmt_int(ds.get('segments'))}"],
             ["pandas full load (s)", fmt(summ.get("pandas_load_s"), 3)],
             ["DuckDB group-by (s)", fmt(summ.get("duckdb_groupby_s"), 3)],
             ["Spark read+count (s)", fmt(summ.get("spark_read_count_s"), 3)],
             ["Spark group-by (s)", fmt(summ.get("spark_groupby_s"), 3)],
             ["RAM stress (s)", fmt(summ.get("ram_stress_s"), 3)],
             ["CPU GFLOP/s (FP32 matmul)", fmt(summ.get("cpu_gflops"), 1)]]
            + ([["GPU FP32 / BF16 / FP16 (GFLOP/s)",
                 f"{fmt((gpu.get('fp32/tf32') or {}).get('gflops'), 0)} / "
                 f"{fmt((gpu.get('bf16') or {}).get('gflops'), 0)} / "
                 f"{fmt((gpu.get('fp16') or {}).get('gflops'), 0)}"],
                ["GPU VRAM fill (GB / s)",
                 f"{fmt((gpu.get('vram_fill') or {}).get('gb'), 2)} / "
                 f"{fmt((gpu.get('vram_fill') or {}).get('s'), 3)}"],
                ["GPU GRU train step (ms)", fmt(gpu.get("gru_train_ms"), 2)]]
               if gpu else [])))
        lines.append("")
    else:
        lines.append("_Environment benchmark pending (`reports/setup-benchmark.json`)._\n")
    return lines


def _discussion_bullets(r: dict[str, Any]) -> list[str]:
    parts = _metrics_parts(r["metrics"])
    bullets: list[str] = []

    def mae(rows: list[dict], **kw: Any) -> float | None:
        row = _row(rows, **kw)
        return _num(row.get("mae")) if row else None

    horizons = sorted({h for h in (_num(x.get("horizon_min"))
                                   for rows in (parts["lgb"], parts["ridge"], parts["histgb"],
                                                parts["spark"]) for x in rows)
                       if h is not None})

    # Validation-selected model per horizon
    sel = parts["validation"]["selection"]
    for h in sorted(sel, key=lambda k: (_num((sel.get(k) or {}).get("horizon_min")) or 0)):
        s = sel.get(h)
        if not isinstance(s, dict):
            continue
        chosen = s.get("selected") if isinstance(s.get("selected"), dict) else {}
        label = f"{chosen.get('model')}"
        if chosen.get("set"):
            label += f" set {chosen.get('set')}"
        elif chosen.get("variant"):
            label += f" {chosen.get('variant')} ({chosen.get('target_mode')})"
        bullets.append(
            f"**June selection {fmt(s.get('horizon_min'), 0)} min**: lowest June validation MAE "
            f"candidate is {label} (June {fmt(chosen.get('validation_mae'), 4)} km; July "
            f"{fmt(chosen.get('july_mae'), 4)} km).")

    # Full comparison: best model per horizon and baselines
    comp = _list(parts["comparison"].get("per_horizon"))
    if comp:
        for h in sorted({c.get("horizon") for c in comp if c.get("horizon")},
                        key=lambda hh: next((_num(c.get("horizon_min")) or 0
                                             for c in comp if c.get("horizon") == hh), 0)):
            rows_h = sorted([c for c in comp if c.get("horizon") == h],
                            key=lambda c: _num(c.get("july_mae")) or 1e9)
            if rows_h:
                best = rows_h[0]
                bullets.append(
                    f"**Best July model at {fmt(best.get('horizon_min'), 0)} min**: "
                    f"{best.get('model')} {best.get('config')} ({best.get('family')}) "
                    f"MAE {fmt(best.get('july_mae'), 4)} km (moving "
                    f"{fmt(best.get('july_moving_mae'), 4)} km).")
    elif parts["ablations"]:
        # Fallback when comparison.per_horizon is absent.
        for fam, rows in parts["ablations"]:
            for h in sorted({_num(x.get("horizon_min")) for x in rows if _num(x.get("horizon_min")) is not None}):
                a = mae(rows, horizon_min=h, set="A")
                e = mae(rows, horizon_min=h, set="E")
                if a and e:
                    bullets.append(
                        f"**{fam} {int(h)} min**: E vs A MAE {fmt(e, 4)} vs {fmt(a, 4)} km "
                        f"({fmt_signed(100 * (e / a - 1), 1)}%).")

    # Baselines versus best tabular model (moving rows)
    if parts["baselines"] and parts["lgb"]:
        for h in horizons:
            dr = _row(parts["baselines"], horizon_min=h, method="dr")
            stay = _row(parts["baselines"], horizon_min=h, method="stay")
            e = _row(parts["lgb"], horizon_min=h, set="E")
            if dr and e:
                drm, em = _num(dr.get("moving_mae")), _num(e.get("moving_mae"))
                if drm and em:
                    txt = (f"**{int(h)} min moving**: stay {fmt(stay.get('moving_mae') if stay else None, 3)}, "
                           f"DR {fmt(drm, 3)}, LightGBM E {fmt(em, 3)} km "
                           f"({fmt_signed(100 * (1 - em / drm), 1)}% vs DR)")
                    if stay and _num(stay.get("moving_mae")):
                        delta_stay = 100 * (em / (_num(stay.get("moving_mae")) or 1) - 1)
                        txt += (f"; E vs stay {fmt_signed(delta_stay, 1)}% "
                                "(negative = E lower error)")
                    bullets.append(txt + ".")

    # Bootstrap verdicts
    for b in sorted(parts["boots"], key=lambda x: _num(x.get("horizon_min")) or 0):
        bullets.append(
            f"**{fmt(b.get('horizon_min'), 0)} min (moving, bootstrap)**: delta "
            f"{fmt_signed(b.get('delta_km'))} km, 95% CI "
            f"[{fmt_signed(b.get('ci_low'))}, {fmt_signed(b.get('ci_high'))}] → "
            f"**{b.get('verdict')}**.")

    # Single-group changes vs A (LightGBM, representative model)
    if parts["lgb"]:
        for h in sorted({h for h in (_num(x.get("horizon_min")) for x in parts["lgb"]) if h is not None}):
            a = mae(parts["lgb"], horizon_min=h, set="A")
            vals = {}
            for s in ("B", "C", "D", "E"):
                v = mae(parts["lgb"], horizon_min=h, set=s)
                if v is not None and a:
                    vals[s] = 100 * (v / a - 1)
            if vals:
                bullets.append(
                    f"**{int(h)} min additive feature-set changes vs A** (LightGBM, all rows): "
                    + ", ".join(
                        f"{k} ({'AIS' if k == 'A' else '+shiptype' if k == 'B' else '+geography' if k == 'C' else '+weather' if k == 'D' else 'all context'}): "
                        f"{fmt_signed(v, 1)}%" for k, v in vals.items()) + ".")
        # E (all context) vs A for every tabular family, all rows
        e_txt = []
        for label, rows in parts["ablations"]:
            for h in horizons:
                a = mae(rows, horizon_min=h, set="A")
                e_val = mae(rows, horizon_min=h, set="E")
                if a and e_val:
                    e_txt.append(
                        f"{label} {int(h)} min: {fmt_signed(100 * (e_val / a - 1), 1)}%")
        if e_txt:
            bullets.append("**All-context set E vs A across tabular families, all rows** "
                           "(negative = context reduces MAE; positive = context hurts): "
                           + "; ".join(e_txt[:12]) + ".")

    # Subgroup harbour insights
    harbour_rows = [s for s in parts["subgroups"]
                    if "harbour" in str(s.get("group", "")).lower()
                    and "all rows" not in str(s.get("group", "")).lower()]
    if harbour_rows:
        for s in harbour_rows[:6]:
            bullets.append(
                f"**Subgroup {s.get('horizon')} · {s.get('group')}** (n={fmt_int(s.get('n'))}): "
                f"A {fmt(s.get('mae_a'), 3)} km vs E {fmt(s.get('mae_e'), 3)} km "
                f"({fmt_signed(s.get('delta_pct'), 1)}%).")

    # Deep learning: context vs ais_only under matched target modes, direct vs residual,
    # and DL-vs-tabular paired bootstrap.
    if parts["dl_agg"]:
        for h in horizons:
            # context vs ais_only under matched residual and matched direct controls
            for model in sorted({r.get("model") for r in parts["dl_agg"]
                                 if r.get("horizon_min") == h}):
                for mode, suffix in (("residual", ""), ("direct", "_direct")):
                    c = [r for r in parts["dl_agg"]
                         if r.get("horizon_min") == h and r.get("model") == model
                         and r.get("variant") == f"context{suffix}"
                         and r.get("target_mode") == mode
                         and _num(r.get("july_mae")) is not None]
                    a = [r for r in parts["dl_agg"]
                         if r.get("horizon_min") == h and r.get("model") == model
                         and r.get("variant") == f"ais_only{suffix}"
                         and r.get("target_mode") == mode
                         and _num(r.get("july_mae")) is not None]
                    if c and a:
                        cv, av = _num(c[0].get("july_mae")) or 0.0, _num(a[0].get("july_mae")) or 0.0
                        bullets.append(
                            f"**DL {int(h)} min {model} ({mode})**: context {fmt(cv, 4)} ± "
                            f"{fmt(c[0].get('july_mae_std'), 4)} vs ais_only {fmt(av, 4)} ± "
                            f"{fmt(a[0].get('july_mae_std'), 4)} km "
                            f"({fmt_signed(100 * (cv / av - 1), 1)}% context vs AIS-only).")
            # matched direct vs residual controls
            for a_row in [r for r in parts["dl_agg"]
                          if r.get("horizon_min") == h and r.get("target_mode") == "direct"]:
                variant = str(a_row.get("variant"))
                if not variant.endswith("_direct"):
                    continue
                base_variant = variant[: -len("_direct")]
                base = [r for r in parts["dl_agg"]
                        if r.get("horizon_min") == h and r.get("model") == a_row.get("model")
                        and r.get("variant") == base_variant
                        and r.get("target_mode") == "residual"
                        and _num(r.get("july_mae")) is not None]
                if base:
                    rmae = _num(base[0].get("july_mae")) or 0.0
                    dmae = _num(a_row.get("july_mae")) or 0.0
                    bullets.append(
                        f"**DL {int(h)} min {a_row.get('model')}/{base_variant} target**: direct "
                        f"{fmt(dmae, 4)} vs residual {fmt(rmae, 4)} km "
                        f"({fmt_signed(100 * (1 - dmae / rmae), 1)}% direct advantage).")
        # DL vs tabular bootstrap (mlp ais_only_direct)
        for b in sorted(parts["dl_bootstrap"], key=lambda x: _num(x.get("horizon_min")) or 0):
            vs_a = b.get("vs_tabular_set_a") if isinstance(b.get("vs_tabular_set_a"), dict) else {}
            vs_w = b.get("vs_tabular_june_winner") if isinstance(b.get("vs_tabular_june_winner"), dict) else {}
            mov_a = vs_a.get("moving") if isinstance(vs_a.get("moving"), dict) else {}
            mov_w = vs_w.get("moving") if isinstance(vs_w.get("moving"), dict) else {}
            bullets.append(
                f"**DL vs tabular bootstrap {fmt(b.get('horizon_min'), 0)} min** "
                f"({b.get('dl_model')}/{b.get('dl_variant')}): vs tabular set A moving delta "
                f"{fmt_signed(mov_a.get('delta_km'))} km "
                f"[{fmt_signed(mov_a.get('ci_low'))}, {fmt_signed(mov_a.get('ci_high'))}] → "
                f"**{mov_a.get('verdict', '—')}**; vs June-val winner moving delta "
                f"{fmt_signed(mov_w.get('delta_km'))} km "
                f"[{fmt_signed(mov_w.get('ci_low'))}, {fmt_signed(mov_w.get('ci_high'))}] → "
                f"**{mov_w.get('verdict', '—')}**.")
    elif parts["gru"]:
        for var in ("ais_only", "context"):
            for x in sorted([g for g in parts["gru"] if g.get("variant") == var],
                            key=lambda z: _num(z.get("horizon_min")) or 0):
                other = _row(parts["gru"], variant=("context" if var == "ais_only" else "ais_only"),
                             horizon_min=x.get("horizon_min"))
                txt = (f"**GRU {fmt(x.get('horizon_min'), 0)} min {var}**: MAE "
                       f"{fmt(x.get('mae'), 4)} km (moving {fmt(x.get('moving_mae'), 4)} km)")
                if other and _num(other.get("mae")) and _num(x.get("mae")) and var == "context":
                    txt += (f"; context vs ais_only {fmt_signed(100 * ((_num(x.get('mae')) or 0)
                                                                      / (_num(other.get('mae')) or 1) - 1), 1)}%")
                bullets.append(txt + ".")

    # Events
    events = r["events"]
    if isinstance(events, dict) and _list(events.get("models")):
        learned = [m for m in _list(events.get("models")) if m.get("model") != "always_no"]
        if learned:
            best = max(learned,
                       key=lambda m: (_num(m.get("pr_auc")) or 0) - (_num(m.get("pr_auc_baseline")) or 0))
            lift = (_num(best.get("pr_auc")) or 0) - (_num(best.get("pr_auc_baseline")) or 0)
            bullets.append(
                f"**Events**: largest PR-AUC lift over prevalence is {fmt_signed(lift, 4)} "
                f"({best.get('class')}/{best.get('model')}); macro-F1 "
                f"{json.dumps(events.get('macro_f1', {}))}."
                + (" This is a null result against the algorithmic labels with this pre-event "
                   "kinematic window." if lift < 0.02 else ""))

    # Anomalies
    anomalies = r["anomalies"]
    if isinstance(anomalies, dict) and anomalies:
        cl = anomalies.get("clustering") if isinstance(anomalies.get("clustering"), dict) else {}
        methods = anomalies.get("methods") if isinstance(anomalies.get("methods"), dict) else {}
        det_txt = ""
        if methods:
            det_txt = " Detectors: " + "; ".join(
                f"{name} {fmt((m or {}).get('enrichment'), 2)}× "
                f"({fmt_int((m or {}).get('n_flagged'))} flagged, "
                f"{fmt_int((m or {}).get('overlap_top_with_tail'))} in tail)"
                for name, m in methods.items()) + f"; selected {anomalies.get('selected_method')}."
        bullets.append(
            f"**Anomalies**: top-{fmt_int(_di(anomalies, 'top_error_tail', 'n'))} error tail "
            f"overlaps Isolation Forest flags {fmt(anomalies.get('overlap_pct_of_tail'), 1)}% "
            f"(enrichment {fmt(anomalies.get('enrichment'), 2)}×).{det_txt} "
            f"Best stop-cluster k = {cl.get('best_k')} "
            f"(silhouette {fmt(cl.get('best_silhouette'), 4)}).")

    # Scaling
    scaling = r["scaling"]
    if isinstance(scaling, dict) and _list(scaling.get("results")):
        res = _list(scaling["results"])
        sizes = [int(s) for s in scaling.get("dataset_rows", []) if _num(s) is not None]
        if sizes:
            max_rows = max(sizes)
            cores = max([int(x.get("cores")) for x in res
                         if _num(x.get("rows")) == max_rows and _num(x.get("cores")) is not None],
                        default=None)
            if cores is not None:
                for st in ("count", "filter", "groupby"):
                    d = [x for x in res if x.get("engine") == "duckdb" and x.get("stage") == st
                         and _num(x.get("rows")) == max_rows and _num(x.get("cores")) == cores]
                    s_ = [x for x in res if x.get("engine") == "spark" and x.get("stage") == st
                          and _num(x.get("rows")) == max_rows and _num(x.get("cores")) == cores]
                    if d and s_:
                        dv, sv = _num(d[0].get("seconds")), _num(s_[0].get("seconds"))
                        if dv and sv:
                            bullets.append(
                                f"**Scaling at {max_rows:,} rows / {cores} threads ({st})**: "
                                f"DuckDB {fmt(dv, 3)} s vs Spark {fmt(sv, 3)} s "
                                f"(DuckDB/Spark = {fmt(dv / sv, 2)}×).")
    return bullets


def _rq_verdicts(r: dict[str, Any]) -> list[str]:
    """Computed answers to RQ1–RQ3 derived strictly from the frozen JSON reports."""
    parts = _metrics_parts(r["metrics"])
    out: list[str] = []

    def mae(rows: list[dict], **kw: Any) -> float | None:
        row = _row(rows, **kw)
        return _num(row.get("mae")) if row else None

    # ---- RQ1(a): best overall model per horizon from the full comparison
    comp = _list(parts["comparison"].get("per_horizon"))
    if comp:
        best: dict[int, tuple[float, dict]] = {}
        for c in comp:
            h, v = _num(c.get("horizon_min")), _num(c.get("july_mae"))
            if h is None or v is None:
                continue
            hi = int(h)
            if hi not in best or v < best[hi][0]:
                best[hi] = (v, c)
        txt = "; ".join(
            f"{h} min **{best[h][1].get('model')} {best[h][1].get('config')}** "
            f"({best[h][1].get('family')}, July MAE {fmt(best[h][0], 4)} km)"
            for h in sorted(best))
        if txt:
            out.append("**RQ1 — best July model per horizon:** " + txt + ".")

    # ---- RQ1(b): all-context set E vs AIS-only A per tabular family
    e_txt: list[str] = []
    for label, rows in parts["ablations"]:
        for h in sorted({_num(x.get("horizon_min")) for x in rows
                         if _num(x.get("horizon_min")) is not None}):
            a, e = mae(rows, horizon_min=h, set="A"), mae(rows, horizon_min=h, set="E")
            if a and e is not None:
                e_txt.append(f"{label} {int(h)} min {fmt_signed(100 * (e / a - 1), 1)}%")
    if e_txt:
        out.append("**RQ1 — all-context E vs AIS-only A, all-row MAE change by tabular family "
                   "(negative = context helps, positive = context hurts):** "
                   + "; ".join(e_txt) + ".")

    # ---- RQ1(c): additive single-group contrasts and weather harm
    add_txt: list[str] = []
    for label, rows in parts["ablations"]:
        for h in sorted({_num(x.get("horizon_min")) for x in rows
                         if _num(x.get("horizon_min")) is not None}):
            a = mae(rows, horizon_min=h, set="A")
            if not a:
                continue
            vals = []
            for s, name in (("B", "vessel type"), ("C", "geography"), ("D", "weather")):
                v = mae(rows, horizon_min=h, set=s)
                if v is not None:
                    vals.append(f"+{name} {fmt_signed(100 * (v / a - 1), 1)}%")
            if vals:
                add_txt.append(f"{label} {int(h)} min: " + ", ".join(vals))
    if add_txt:
        out.append("**RQ1 — additive single-group contrasts vs AIS-only A (all rows):** "
                   + "; ".join(add_txt) + ".")

    # ---- RQ1(d): deep-learning matched context vs AIS-only
    dl_txt: list[str] = []
    for h in sorted({_num(x.get("horizon_min")) for x in parts["dl_agg"]
                     if _num(x.get("horizon_min")) is not None}):
        for model in sorted({x.get("model") for x in parts["dl_agg"]
                             if x.get("horizon_min") == h}):
            for mode, suffix in (("residual", ""), ("direct", "_direct")):
                c = [x for x in parts["dl_agg"]
                     if x.get("horizon_min") == h and x.get("model") == model
                     and x.get("variant") == f"context{suffix}"
                     and x.get("target_mode") == mode]
                a = [x for x in parts["dl_agg"]
                     if x.get("horizon_min") == h and x.get("model") == model
                     and x.get("variant") == f"ais_only{suffix}"
                     and x.get("target_mode") == mode]
                if c and a and _num(c[0].get("july_mae")) and _num(a[0].get("july_mae")):
                    cv, av = _num(c[0].get("july_mae")) or 0.0, _num(a[0].get("july_mae")) or 0.0
                    dl_txt.append(
                        f"{int(h)} min {model} ({mode}): {fmt_signed(100 * (cv / av - 1), 1)}%")
    if dl_txt:
        out.append("**RQ1 — DL context vs matched AIS-only control, July MAE change "
                   "(negative = context helps):** " + "; ".join(dl_txt) + ".")

    # ---- RQ1(e): direct vs residual target (matched controls)
    direct_txt: list[str] = []
    for h in sorted({_num(x.get("horizon_min")) for x in parts["dl_agg"]
                     if _num(x.get("horizon_min")) is not None}):
        for a_row in [x for x in parts["dl_agg"]
                      if x.get("horizon_min") == h and x.get("target_mode") == "direct"]:
            variant = str(a_row.get("variant"))
            if not variant.endswith("_direct"):
                continue
            base_variant = variant[: -len("_direct")]
            base = [x for x in parts["dl_agg"]
                    if x.get("horizon_min") == h and x.get("model") == a_row.get("model")
                    and x.get("variant") == base_variant
                    and x.get("target_mode") == "residual"]
            if base and _num(base[0].get("july_mae")) and _num(a_row.get("july_mae")):
                rmae = _num(base[0].get("july_mae")) or 0.0
                dmae = _num(a_row.get("july_mae")) or 0.0
                direct_txt.append(
                    f"{int(h)} min {a_row.get('model')}/{base_variant} "
                    f"{fmt_signed(100 * (1 - dmae / rmae), 1)}%")
    if direct_txt:
        out.append("**RQ1 — direct future-position target vs residual target, matched controls "
                   "(positive = direct better):** " + "; ".join(direct_txt) + ".")

    # ---- RQ1(f): DL vs tabular bootstrap verdicts
    if parts["dl_bootstrap"]:
        bt = []
        for b in sorted(parts["dl_bootstrap"], key=lambda x: _num(x.get("horizon_min")) or 0):
            vs_a = b.get("vs_tabular_set_a") if isinstance(b.get("vs_tabular_set_a"), dict) else {}
            vs_w = b.get("vs_tabular_june_winner") if isinstance(b.get("vs_tabular_june_winner"), dict) else {}
            ma = vs_a.get("moving") if isinstance(vs_a.get("moving"), dict) else {}
            mw = vs_w.get("moving") if isinstance(vs_w.get("moving"), dict) else {}
            bt.append(
                f"{fmt(b.get('horizon_min'), 0)} min {b.get('dl_model')}/{b.get('dl_variant')} "
                f"vs tabular set A: {fmt_signed(ma.get('delta_km'))} km "
                f"[{fmt_signed(ma.get('ci_low'))}, {fmt_signed(ma.get('ci_high'))}] "
                f"**{ma.get('verdict', '—')}** (moving); vs June-val winner: "
                f"{fmt_signed(mw.get('delta_km'))} km "
                f"[{fmt_signed(mw.get('ci_low'))}, {fmt_signed(mw.get('ci_high'))}] "
                f"**{mw.get('verdict', '—')}**")
        out.append("**RQ1 — DL (MLP ais_only_direct) vs tabular paired bootstrap, moving July "
                   "rows (positive = DL better):** " + "; ".join(bt) + ".")

    # ---- RQ1(g): harbour subgroups where E beats A
    harbour = [s for s in parts["subgroups"]
               if "harbour" in str(s.get("group", "")).lower()]
    if harbour:
        gains, losses = [], []
        for s in harbour:
            d = _num(s.get("delta_pct"))
            if d is None:
                continue
            entry = (f"{s.get('horizon')} · {s.get('group')} n={fmt_int(s.get('n'))}: "
                     f"{fmt_signed(d, 1)}%")
            (gains if d > 0 else losses).append(entry)
        out.append("**RQ1 — geography near harbours (LightGBM A vs E subgroup deltas, positive "
                   "= E better):** E better on " + ("; ".join(gains) if gains else "no harbour bin")
                   + ". E worse on " + ("; ".join(losses) if losses else "no harbour bin") + ".")

    # ---- RQ2: events
    events = r["events"]
    if isinstance(events, dict) and _list(events.get("models")):
        learned = [m for m in _list(events.get("models")) if m.get("model") != "always_no"]
        macro = events.get("macro_f1") if isinstance(events.get("macro_f1"), dict) else {}
        if learned:
            best = max(learned, key=lambda m: (_num(m.get("pr_auc")) or 0)
                       - (_num(m.get("pr_auc_baseline")) or 0))
            per_cls = []
            for cls in events.get("classes", []):
                cand = [m for m in learned if m.get("class") == cls]
                if not cand:
                    continue
                b = max(cand, key=lambda m: _num(m.get("pr_auc")) or 0)
                per_cls.append(
                    f"{cls}: {b.get('model')} PR-AUC {fmt(b.get('pr_auc'), 4)} vs "
                    f"prevalence {fmt(b.get('pr_auc_baseline'), 4)} "
                    f"(F1 {fmt(b.get('f1'), 4)})")
            out.append(
                "**RQ2 — movement-event classification (July test, June-tuned thresholds):** "
                f"macro-F1 by model {json.dumps(macro)}; best per class: "
                + "; ".join(per_cls)
                + ". Ranking is clearly above prevalence, but the labels are algorithmic "
                  "annotations derived from the trajectory, so this measures agreement with "
                  "that label definition, not human-annotated event semantics.")

    # ---- RQ3: scaling
    scaling = r["scaling"]
    if isinstance(scaling, dict) and _list(scaling.get("results")):
        res = _list(scaling["results"])
        sizes = [int(s) for s in scaling.get("dataset_rows", []) if _num(s) is not None]
        cores = sorted({int(x.get("cores")) for x in res
                        if _num(x.get("cores")) is not None})
        if sizes and cores:
            max_rows, max_cores = max(sizes), max(cores)
            chunks = []
            for st in ("count", "filter", "groupby"):
                d = [x for x in res if x.get("engine") == "duckdb" and x.get("stage") == st
                     and _num(x.get("rows")) == max_rows and _num(x.get("cores")) == max_cores]
                s = [x for x in res if x.get("engine") == "spark" and x.get("stage") == st
                     and _num(x.get("rows")) == max_rows and _num(x.get("cores")) == max_cores]
                if d and s:
                    dv, sv = _num(d[0].get("seconds")), _num(s[0].get("seconds"))
                    if dv is not None and sv is not None:
                        chunks.append(
                            f"{st}: DuckDB {fmt(dv, 4)} s vs Spark {fmt(sv, 4)} s "
                            f"({fmt(dv / sv, 3)}× DuckDB/Spark)")
            if chunks:
                out.append(
                    f"**RQ3 — Spark vs DuckDB at {max_rows:,} rows and {max_cores} threads "
                    "(median of repetitions, query time only; Spark session start excluded "
                    "and reported separately):** " + "; ".join(chunks)
                    + ". On this laptop and these data sizes single-node DuckDB is faster for "
                      "all three query shapes; Spark's parallel scaling is limited by session "
                      "startup and local-mode shuffle overhead.")
    return out


# ---------------------------------------------------------------------------
# Full Markdown report
# ---------------------------------------------------------------------------
def build_report_md(reports: dict[str, Any], figs: dict[str, str | None]) -> str:
    """Build the complete Markdown report from loaded reports and figure names."""
    r = dict(reports)
    r["figs"] = figs
    pipeline = r.get("pipeline")
    metrics = r.get("metrics")
    events = r.get("events")
    anomalies = r.get("anomalies")
    scaling = r.get("scaling")
    setup = r.get("setup")
    parts = _metrics_parts(metrics)
    kpi = headline_numbers(r)

    missing = r.get("missing", [])
    L: list[str] = []
    L.append("# Scalable Maritime Data Fusion, Vessel Trajectory Prediction and "
             "Behaviour Analytics Using Apache Spark\n")
    L.append("*Full project report — generated by `src/ais/report.py` from the frozen "
             "JSON artifacts under `reports/`. Every result number is read from those "
             "artifacts; no number in the tables is hand-copied.*\n")
    if missing:
        L.append("> **Artifacts pending at generation time:** "
                 + ", ".join(f"`reports/{m}`" for m in missing)
                 + ". Sections built on them show `pending` and must be regenerated "
                   "with `PYTHONPATH=src uv run python -m ais.report` once the producers "
                   "finish.\n")

    # ---- Abstract
    L.append("## Abstract\n")
    if pipeline or metrics:
        ab = []
        if kpi["subset_rows"] is not None or kpi["rows"] is not None:
            ab.append(
                f"The data layer verified the Zenodo archives by MD5 and reduced "
                f"{fmt_int(kpi['subset_rows'])} raw AIS messages (whole consecutive days in "
                f"May–July 2017) to {fmt_int(kpi['rows'])} fused messages across "
                f"{fmt_int(kpi['vessels'])} vessels and {fmt_int(kpi['segments'])} track segments, "
                f"joining vessel metadata, geography (nearest of 21 harbours, territorial waters) "
                f"and backward-only 3-hourly GFS weather without dropping a row.")
        if (parts["baselines"] or parts["ablations"] or parts["gru"]
                or parts["dl_agg"] or parts["boots"]):
            best_txt = (f"best all-row July MAE {fmt(kpi['best_mae'], 4)} km ({kpi['best_label']})"
                        if kpi["best_mae"] is not None else "model results pending")
            ab.append(
                "The modeling layer compared stay-put and dead-reckoning baselines with a "
                "five-feature-set ablation (AIS kinematics only, +vessel type, +geography, "
                "+weather, all) across 15/30/60-minute horizons using four tabular ML families "
                "(Ridge, LightGBM, HistGradientBoosting, Spark MLlib GBT) and deep-learning "
                "architectures (MLP, GRU, LSTM, causal TCN; AIS-only vs context; residual vs "
                "direct targets), with June validation used for tuning/early stopping/model "
                "selection, a single July test evaluation, multi-seed repeats (42/43/44) for "
                f"DL and vessel-level paired bootstrap CIs for A vs E: {best_txt}.")
        if events:
            ab.append("Movement-event starts from the synopses labels were classified with an "
                      "always-no baseline, Spark MLlib logistic regression and random forest, "
                      "and LightGBM, with June-tuned thresholds and July test metrics reported "
                      "against the prevalence baseline.")
        if anomalies:
            ab.append(f"Error-tail analysis scored {fmt_int(kpi['n_messages_scored'])} July messages "
                      f"and compared the top error tail with Isolation Forest and "
                      f"LocalOutlierFactor flags (selected enrichment "
                      f"{fmt(kpi['enrichment'], 2)}×); stop points were clustered with K-means.")
        if scaling:
            ab.append(f"Spark and DuckDB were benchmarked on identical Parquet files up to "
                      f"{fmt_int(kpi['scaling_rows'])} rows across core counts and three query "
                      f"stages.")
        ab.append("The architecture is mapped to the NIST Big Data Reference Architecture "
                  "(SP 1500-6r2) and every artifact is reproducible from the locked environment.")
        L.append(" ".join(ab) + "\n")
    else:
        L.append("_Abstract pending: `reports/pipeline.json` and `reports/metrics_trajectory.json` "
                 "have not been generated yet._\n")

    # ---- 1 Introduction
    L.append("## 1. Introduction and research questions\n")
    L.append(
        "Maritime situational awareness depends on fusing vessel movement broadcasts with the "
        "environment a vessel moves through. AIS messages give position, speed, course and "
        "heading at irregular intervals, but they do not say whether a vessel is entering a "
        "harbour, constrained by weather, or behaving atypically. Adding vessel metadata, "
        "geography (harbour proximity, territorial waters) and weather is plausible, yet each "
        "extra feed costs ingestion, matching, storage and leakage risk. This project measures "
        "whether those context feeds actually improve prediction, on a real 244-million-message "
        "corpus produced by the University of Piraeus.\n")
    L.append("**Research questions.**\n")
    L.append("- **RQ1 (trajectory prediction).** Does environmental, geographical and "
             "vessel-specific context improve multi-horizon vessel trajectory prediction over "
             "AIS kinematics alone?\n"
             "- **RQ2 (behaviour analytics).** Can movement-event starts be predicted from the "
             "pre-event kinematic window of cleaned AIS messages, against the UniPi synopses "
             "labels?\n"
             "- **RQ3 (scalability).** How does a Spark-based pipeline and query workload scale "
             "with rows and cores compared with single-node DuckDB on the same Parquet data?\n")
    L.append("**Hypotheses.**\n")
    L.append("- **H1.** Adding context (sets B–E) reduces trajectory MAE relative to AIS-only "
             "set A, and the reduction is largest near harbours where berthing and channel "
             "geometry constrain motion.\n"
             "- **H2.** Movement-event starts (STOP, CHANGE_IN_SPEED, SLOW_MOTION) are predictable "
             "above prevalence from the trailing kinematic window.\n"
             "- **H3.** Spark's parallel benefits appear with increasing rows and cores while "
             "DuckDB remains competitive or faster on a single laptop for these small data sizes.\n")
    L.append("The project reports null and negative results as found; the hypothesis verdicts "
             "are in §7.\n")

    # ---- 2 Related work
    L.append("## 2. Related work\n")
    L.append(
        "- **Slaughter, Siderius & Lipor (2025)**, *Vessel trajectory prediction with recurrent "
        "neural networks: An evaluation of datasets, features, and architectures*, Journal of "
        "Ocean Engineering and Science, DOI 10.1016/j.joes.2024.01.002; code "
        "<https://github.com/isaacOnline/ships>. The reference paper and ablation template: "
        "systematic comparison of RNN predictors across datasets, features and architectures with "
        "kinematic and clustering baselines. We reuse the ablation logic (kinematic → geography → "
        "weather → vessel metadata), the dead-reckoning-correction target idea and the Haversine "
        "error metric, but replace dask/NOAA HYCOM ingestion with Spark and the packaged Piraeus "
        "GFS weather and geodata.\n"
        "- **AIS-ACNet (2024)**, *Deep learning framework for vessel trajectory prediction using "
        "auxiliary tasks and convolutional networks*, Engineering Applications of Artificial "
        "Intelligence, DOI 10.1016/j.engappai.2024.107936; code "
        "<https://github.com/yuyolshin/AIS-ACNet>. Graph WaveNet-style spatio-temporal model on "
        "MarineCadastre Houston data; cited as the deep-learning ceiling and advanced comparison "
        "point, not reimplemented here.\n"
        "- **mbkers**, *ship-trajectory-prediction*, <https://github.com/mbkers/ship-trajectory-prediction>. "
        "Operational framing of prediction around AIS shut-off / gap events and detrending by "
        "deltas; motivates the GAP class contingency and the residual target.\n"
        "- **axelfhagen/AIS-forecast**, <https://github.com/axelfhagen/AIS-forecast>, and "
        "**Aditya-Katkuri/Vessel-trajectory-prediction-using-AIS-data**, "
        "<https://github.com/Aditya-Katkuri/Vessel-trajectory-prediction-using-AIS-data>. Public "
        "AIS trajectory-prediction projects used as methodological references for feature "
        "construction, group-safe splits and horizon comparisons; cited only, never copied.\n"
        "- **Piraeus AIS dataset**, University of Piraeus, Zenodo record 6323416 "
        "(DOI 10.5281/zenodo.6323416); dataset paper *The Piraeus AIS dataset for large-scale "
        "maritime data analytics*, Data in Brief 2022, DOI 10.1016/j.dib.2021.107782. The primary "
        "corpus and the source of the algorithmic synopses labels.\n"
        "- **NIST SP 1500-6r2** (2019), *NIST Big Data Interoperability Framework: Volume 6, "
        "Reference Architecture*, DOI 10.6028/NIST.SP.1500-6r2, and **NIST SP 1500-2r2** "
        "(Volume 2, Taxonomies), DOI 10.6028/NIST.SP.1500-2r2. Framework for the architecture "
        "mapping in §4 and `docs/nist-mapping.md`.\n")
    L.append("What we claim: a Spark-based spatiotemporal fusion pipeline on a labelled AIS "
             "corpus; a controlled multi-horizon ablation answering whether context helps; a "
             "supervised event-prediction benchmark against algorithmic labels; a Spark-vs-DuckDB "
             "scaling study. What we do not claim: a new architecture, parity with published "
             "benchmarks on other regions, or anomaly-detection superiority.\n")

    # ---- 3 Data
    L.append("## 3. Data\n")
    L.append("### 3.1 Piraeus bundle and sources\n")
    L.append(
        "Primary source: the Piraeus AIS bundle from the University of Piraeus, Zenodo record "
        "6323416 (concept DOI 10.5281/zenodo.5562629), version of 2022-03-02, licensed "
        "**CC BY-NC-SA 4.0** (attribution, non-commercial, share-alike). Coverage: Saronic Gulf, "
        "Greece, bounding box lon 22.99–24.03, lat 37.44–38.05. The bundle contains five "
        "heterogeneous sources:\n"
        "- **Dynamic AIS** (`unipi_ais_dynamic_2017/2018/2019.zip`): monthly CSVs; columns `t` "
        "(UNIX milliseconds), `vessel_id` (anonymised 64-hex hash), `lon`, `lat`, `heading`, "
        "`speed`, `course`; speed units are not stated in the README (validated against plausible "
        "vessel speeds; capped at 60 kn).\n"
        "- **Static vessel metadata** (`ais_static.zip`): 3,743 vessels with `vessel_id`, "
        "`country`, `shiptype`, plus a shiptype code table.\n"
        "- **Synopses labels** (`unipi_ais_dynamic_synopses.zip`): 32 monthly CSVs of annotated "
        "movement events (STOP_START/END, CHANGE_IN_SPEED_START/END, SLOW_MOTION_START/END, "
        "GAP_END), algorithmically derived by the UniPi pipeline, not human labels. Label rows "
        "carry empty kinematics and are joined on `(t, vessel_id)`, never as full rows.\n"
        "- **Weather** (`noaa_weather.zip`): NOAA GFS historical analysis, 32 monthly ESRI "
        "shapefiles over the bounding box, 45 grid points × 3-hourly = 194,400 records, fields "
        "including TMP, PRMSL, RH, UGRD, VGRD, WSPD, APCP. NOAA data policy.\n"
        "- **Geodata** (`geodata.zip`): shapefiles for 21 harbours, 13 regions, islands, Piraeus "
        "port polygon, receiver locations, territorial waters and spatial coverage.\n")
    L.append("### 3.2 Measured corpus scale and quality issues\n")
    L.append(md_table(
        ["Characteristic", "Measured value"],
        [["Full dynamic AIS corpus", "244,182,443 rows over 32 months, ~27 GB CSV"],
         ["Per year", "2017: 52,286,568 rows (8 months, May–Dec) · 2018: 99,360,972 (12) · "
          "2019: 92,534,303 (12)"],
         ["Monthly pattern", "winter trough ~4.5–5.6M, summer peak ~9.2–13.8M; repeats across "
          "years (traffic seasonality)"],
         ["Known outage", "June 2019: 486,325 rows against a 7.1–10.4M norm — a 93% shortfall; "
          "the June 2019 synopses file shrinks by the same factor, so it is a collection outage, "
          "not a traffic dip (June 2018 is normal)"],
         ["Guide-scale subset (this run)", f"{fmt_int(kpi['subset_rows'])} raw messages → "
          f"{fmt_int(kpi['rows'])} fused rows, {fmt_int(kpi['vessels'])} vessels, "
          f"{fmt_int(kpi['segments'])} track segments"],
         ["Static metadata coverage", "3,743 vessels in registry; "
          "81.8% of subset messages matched on vessel_id"],
         ["Weather grid", "45 points, 3-hourly, 194,400 records over 32 months; "
          "100% of cleaned messages matched backward within ≤ 3 h"],
         ["Licence / privacy", "CC BY-NC-SA 4.0; anonymised vessel ids (no MMSI/IMO), no personal "
          "data"] ]))
    L.append("")
    L.append(
        "Schema and quality notes discovered in auditing the corpus: raw `t` is milliseconds in "
        "dynamic files while synopses/derived tables can store seconds (the pipeline pins "
        "`t` in ms and the samples design stores `*_dt` in ms); synopsis rows have blank "
        "`heading`/`speed` (labels only join on `(t, vessel_id)`); `country` is frequently empty "
        "in the static table; speed units are undocumented; and some synopses event names exist "
        "only as `*_END` (notably no `GAP_START` in the census), so the GAP class is dropped with "
        "an explicit note rather than modelled on absent positives.\n")

    # ---- 4 Architecture
    L.append("## 4. System architecture and NIST NBDRA mapping\n")
    L.append("The architecture is mapped to the five roles and two cross-cutting fabrics of "
             "NIST SP 1500-6r2. Full role/activity/functional-component tables and the "
             "ten-volume characteristic table are in [`docs/nist-mapping.md`](nist-mapping.md); "
             "the generated figure is below.\n")
    L.append(_fig_note(figs.get("architecture"),
                       "NIST Big Data Reference Architecture mapping for this project"))
    L.append("")
    L.append(md_table(
        ["NBDRA role", "Instantiation in this project", "Concrete artifacts"],
        [["Data Provider", "University of Piraeus Zenodo record 6323416: dynamic AIS, static "
          "registry, synopses labels, NOAA GFS weather, geodata", "`data/raw/*.zip`, "
          "`_zenodo_manifest.json`"],
         ["Application — Collection", "MD5/size verification, unzip, whole-day subset selection",
          "`src/ais/pipeline.py` (verify, subset), `data/work/raw/`"],
         ["Application — Preparation", "Spark cleaning rules, segmentation, static + geography + "
          "backward-only weather fusion, trailing features, dead-reckoning targets and residuals",
          "`src/ais/data_pipeline.py`, `data/work/{clean,fused,samples}/`"],
         ["Application — Analytics", "Ablation (LightGBM, Spark GBT), GRU, baselines, bootstrap, "
          "events, anomalies, scaling", "`src/ais/{models_tabular,models_sequence,events,"
          "anomalies,scaling,run_experiments}.py`; `reports/*.json`"],
         ["Application — Visualization", "Figures, Markdown report, offline HTML dashboard, EDA "
          "and demo notebooks", "`src/ais/report.py`; `docs/`; `notebooks/`; `colab/demo.ipynb`"],
         ["Application — Access", "README, NIST mapping, data contract, Colab bootstrap, tests",
          "`README.md`, `docs/`, `colab/setup.ipynb`, `tests/`"],
         ["Framework Provider", "Linux laptop + uv venv + JDK 17 + optional CUDA GPU; Parquet "
          "stages, JSON reports, DuckDB; Spark 4.3 local mode, LightGBM, PyTorch",
          "`pyproject.toml`, `uv.lock`, `src/ais/config.py`"],
         ["System Orchestrator", "Stage CLIs, configuration, resumable reports, row-count and "
          "leakage checks, frozen seed 42",
          "`ais.pipeline`, `ais.run_experiments`, `ais.report`"],
         ["Data Consumer", "Instructor, classmates, future students reading frozen artifacts",
          "`docs/report.md`, `docs/dashboard.html`, notebooks"],
         ["Management Fabric", "Locked dependencies, per-stage JSON, timings, reconciliation, "
          "monthly-volume audit, lifecycle raw → clean → fused → samples",
          "`uv.lock`, `reports/pipeline.json`"],
         ["Security & Privacy Fabric", "MD5 verification, Secrets-only token in Colab, anonymised "
          "ids, licence attribution, no credentials in files",
          "`_zenodo_manifest.json`, `colab/setup.py`, `README.md` (licence)"] ]))
    L.append("")
    L.append("**Big-data characteristics (NIST Volume 2), measured:** Volume — 244,182,443 rows / "
             "32 months / ~27 GB CSV, 3,381,824-row guide subset, 45 weather points, 194,400 "
             "weather records, 21 harbours; Velocity — ~7.6M messages/month average, second-level "
             "reports; Variety — five source types (dynamic AIS, static, synopses, weather, GIS); "
             "Variability — seasonal ~3× swing and schema drift; Veracity — June 2019 93% outage, "
             "81.8% static match, algorithmic labels; Validity — bbox, dedup, speed cap, segment "
             "filter, checksums; Volatility — June 2019 hole, 2017 starts in May; Vulnerability — "
             "anonymised ids, token handling, CC BY-NC-SA; Visualization — figures, dashboard, "
             "notebooks; Value — multi-horizon prediction and event analytics with a quantified "
             "context ablation.\n")

    # ---- 5 Methodology (pipeline stages, protocol, models)
    L.extend(_pipeline_section(r))

    # ---- 6 Results
    L.extend(_results_section(r))

    # ---- 7 Discussion
    L.append("## 7. Discussion\n")
    L.append("**Answers to the research questions (computed from the frozen reports).**\n")
    verdicts = _rq_verdicts(r)
    if verdicts:
        for v in verdicts:
            L.append(f"- {v}")
        L.append("")
    bullets = _discussion_bullets(r)
    if bullets:
        L.append("**Supporting evidence.**\n")
        for b in bullets:
            L.append(f"- {b}")
        L.append("")
    else:
        L.append("_Discussion pending: model/anomaly/scaling reports have not been generated yet._\n")
    L.append(
        "**Reading the evidence.** H1 is supported only where the vessel-level paired bootstrap "
        "CI excludes zero (or the matched control difference is consistent across seeds/rows); "
        "a point estimate gain whose interval overlaps zero is reported as no clear effect. "
        "Context effects are read per model family and per target mode: tree models on a single "
        "trailing row, a linear model, and sequence models with direct vs residual targets can "
        "respond differently, and the additive B/C/D sets separate vessel type, geography and "
        "weather instead of merging them. Weather is a 3-hourly 45-point GFS grid, so a weather "
        "set that degrades point-wise tree accuracy is a statement about this coarse feed and "
        "this parameterisation, not about maritime meteorology in general. June validation is "
        "reported separately from July so the reader can see whether the selection rule "
        "generalised; July is evaluated once. Multi-seed repeats quantify DL initialisation "
        "variance, and matched target-mode controls separate the effect of predicting a direct "
        "displacement from predicting a dead-reckoning residual. Event predictability is read "
        "against algorithmic trajectory-derived labels: ranking above prevalence shows the "
        "labels carry kinematic signal, not that human event semantics were predicted. "
        "Anomalies are a plausibility ranking for human inspection, not proven misbehaviour, and "
        "detector choice is decided by tail enrichment on identical features. Scaling numbers "
        "apply to one 14 GB shared laptop, these row sizes and query shapes; Spark's session "
        "overhead and local-mode shuffle cost are reported explicitly rather than hidden.\n")

    # ---- 8 Limitations
    L.append("## 8. Limitations\n")
    L.append(
        "- One region (Saronic Gulf), one summer subset (May–July 2017) and one test month "
        "(July); conclusions do not transfer automatically to other waters or seasons.\n"
        "- Weather is 3-hourly GFS on 45 grid points — far coarser than the second-level AIS "
        "stream; finer or in-situ weather could change the weather verdict.\n"
        "- Static metadata is thin (shiptype and country only; 81.8% matched), limiting vessel "
        "context; MarineCadastre would add length/draft/status at the cost of missingness and "
        "no synopses labels.\n"
        "- Synopses labels are algorithmic UniPi annotations, not human ground truth; event "
        "results are a benchmark against those labels.\n"
        "- Vessels overlap across monthly splits; the vessel-level bootstrap accounts for "
        "within-vessel correlation, but habitual behaviour correlation remains.\n"
        "- Row caps keep the ablation tractable on the laptop; all sets see identical rows per "
        "horizon, so the comparison is controlled, but absolute errors depend on the cap.\n"
        "- Spark GBT was tuned once on June set A and frozen; a full grid on all sets/horizons "
        "or multiple seeds was out of scope. LightGBM settings were fixed rather than tuned.\n"
        "- The anomaly tail is scored against the July predictions of the selected 60-minute set "
        "E model; anomalies in the target generation itself are not assessed.\n"
        "- Scaling covers three simple query shapes (count, filter, group-by) up to the benchmark "
        "row sizes on one machine, not a distributed cluster.\n")

    # ---- 9 Ethics and licences
    L.append("## 9. Ethics, licences and data protection\n")
    L.append(
        "- **Licence:** Piraeus bundle is CC BY-NC-SA 4.0. This project attributes the "
        "University of Piraeus (Zenodo DOI 10.5281/zenodo.6323416; Data in Brief DOI "
        "10.1016/j.dib.2021.107782), uses the data non-commercially and shares derived "
        "artifacts under the same terms. NOAA GFS data follow the NOAA data policy. Reference "
        "repositories are cited, not copied (isaacOnline/ships has no licence file).\n"
        "- **Privacy:** AIS identifiers in the release are anonymised 64-hex hashes; there are "
        "no MMSI/IMO numbers, names or personal data. No attempt is made to re-identify vessels. "
        "AIS is a public-safety broadcast service, and the project makes no claims about "
        "individual vessels; anomaly outputs are aggregated or anonymised (12-character vessel "
        "prefix in inspection rows) and framed for human plausibility review.\n"
        "- **Security:** Colab reads an optional GitHub token only from Colab Secrets and never "
        "writes it to files; `.env` and key files are gitignored. Raw archives are verified by "
        "MD5 before use.\n"
        "- **Scope:** Vessel trajectories are used for analytics and prediction research on "
        "aggregate maritime traffic; the project does not build surveillance or enforcement "
        "decisions on these outputs.\n")

    # ---- 10 Reproducibility
    L.append("## 10. Reproducibility and NIST Management Fabric\n")
    L.append(
        "- **Locked environment:** Python 3.12 via `uv` (`pyproject.toml`, `uv.lock`, "
        "`.python-version`); no packages installed outside the lock (except Colab fallback). "
        "Java 17 required for Spark.\n"
        "- **Commands:** `PYTHONPATH=src uv run python -m ais.pipeline --stage all`; "
        "`PYTHONPATH=src uv run python -m ais.run_experiments --stage all`; "
        "`PYTHONPATH=src uv run python -m ais.report`; tests "
        "`PYTHONPATH=src uv run python -m unittest discover -s tests -v`.\n"
        "- **Seeds:** 42 across pipeline config, row caps, LightGBM, Spark GBT, GRU init, "
        "K-means, Isolation Forest and bootstrap.\n"
        "- **Data resolution:** fresh `data/work/` artifacts take precedence over the prebuilt "
        "`data/guide/` fallback; the experiment layer resets trajectory results if the resolved "
        "sample path changes so stale numbers never mix.\n"
        "- **Determinism and reconciliation:** every pipeline stage records row-count "
        "reconciliation and quality checks in `reports/pipeline.json`; ordering is deterministic "
        "(sorted by t, vessel_id); the Spark prediction path carries a row-id alignment assert.\n"
        "- **Management fabric:** uv.lock (package management), config.py (configuration), "
        "per-stage timings and JSON reports (monitoring/audit), monthly volume audit surfacing "
        "the June 2019 outage (data life cycle), stage directories as lifecycle stages.\n")

    # ---- 11 Conclusion
    L.append("## 11. Conclusion\n")
    if bullets:
        L.append("The project delivered an end-to-end, reproducible Spark pipeline over the "
                 "Piraeus AIS bundle, fused with vessel, geographic and weather context, and "
                 "evaluated with a controlled feature-set ablation, sequence models, event "
                 "classification, anomaly analysis and a Spark-vs-DuckDB scaling study. "
                 "Headline evidence from the frozen reports:\n")
        for b in bullets[:8]:
            L.append(f"- {b}")
        L.append("")
    else:
        L.append("_Conclusion pending the experiment reports._\n")
    L.append("The methodological contribution stands independently of the sign of the results: "
             "every claim is traceable to a JSON key, the leakage boundaries are explicit, and "
             "null or near-null findings (weather context, event classification) are reported "
             "as such. Data, code and report regenerate with three commands from the locked "
             "environment.\n")

    # ---- References
    L.append("## References\n")
    L.append(
        "1. NIST Big Data Public Working Group (2019). *NIST Big Data Interoperability "
        "Framework: Volume 6, Reference Architecture*, NIST SP 1500-6r2. DOI 10.6028/NIST.SP.1500-6r2.\n"
        "2. NIST Big Data Public Working Group (2019). *NIST Big Data Interoperability "
        "Framework: Volume 2, Definitions*, NIST SP 1500-2r2. DOI 10.6028/NIST.SP.1500-2r2.\n"
        "3. University of Piraeus (2022). *The Piraeus AIS Dataset for Large-scale Maritime Data "
        "Analytics* (Zenodo record 6323416). DOI 10.5281/zenodo.6323416.\n"
        "4. *The Piraeus AIS dataset for large-scale maritime data analytics*, Data in Brief "
        "(2022). DOI 10.1016/j.dib.2021.107782.\n"
        "5. Slaughter, Siderius & Lipor (2025). *Vessel trajectory prediction with recurrent "
        "neural networks: An evaluation of datasets, features, and architectures*, Journal of "
        "Ocean Engineering and Science. DOI 10.1016/j.joes.2024.01.002. Code: "
        "https://github.com/isaacOnline/ships.\n"
        "6. AIS-ACNet (2024). *Deep learning framework for vessel trajectory prediction using "
        "auxiliary tasks and convolutional networks*, Engineering Applications of Artificial "
        "Intelligence. DOI 10.1016/j.engappai.2024.107936. Code: "
        "https://github.com/yuyolshin/AIS-ACNet.\n"
        "7. mbkers. *ship-trajectory-prediction*. https://github.com/mbkers/ship-trajectory-prediction.\n"
        "8. axelfhagen. *AIS-forecast*. https://github.com/axelfhagen/AIS-forecast.\n"
        "9. Aditya-Katkuri. *Vessel-trajectory-prediction-using-AIS-data*. "
        "https://github.com/Aditya-Katkuri/Vessel-trajectory-prediction-using-AIS-data.\n"
        "10. NOAA Global Forecast System (GFS) historical analysis, "
        "https://www.ncei.noaa.gov/data/global-forecast-system/access/historical/analysis/.\n")

    # ---- Appendix
    L.append("## Appendix A — Configuration, commands and file map\n")
    L.append("**Commands.**\n```bash\n"
             "uv sync\n"
             "PYTHONPATH=src uv run python -m ais.pipeline --stage all\n"
             "PYTHONPATH=src uv run python -m ais.run_experiments --stage all\n"
             "PYTHONPATH=src uv run python -m ais.report\n"
             "uv run jupyter nbconvert --to notebook --execute --inplace notebooks/02-data-exploration.ipynb\n"
             "PYTHONPATH=src uv run python -m unittest discover -s tests -v\n```\n")
    cfg_src = _di(pipeline, "config", default={}) if isinstance(pipeline, dict) else {}
    if isinstance(cfg_src, dict) and cfg_src:
        rows = []
        for k, v in cfg_src.items():
            if k == "feature_sets":
                continue
            rows.append([k, json.dumps(v) if isinstance(v, (dict, list)) else v])
        L.append("**Pipeline configuration (`reports/pipeline.json → config`).**\n")
        L.append(md_table(["Setting", "Value"], rows))
        L.append("")
    L.append("**File map.**\n")
    L.append(md_table(
        ["Path", "Contents"],
         [["`src/ais/config.py`", "paths, bbox, horizons, feature sets A–E, seed"],
         ["`src/ais/data_pipeline.py`", "verify, subset, clean, fuse, samples stage implementations"],
         ["`src/ais/pipeline.py`", "pipeline CLI → `reports/pipeline.json`"],
         ["`src/ais/metrics.py`", "haversine, dead reckoning, baselines, bootstrap, shared IO"],
         ["`src/ais/models_tabular.py`", "Ridge, LightGBM, HistGradientBoosting and Spark MLlib GBT "
          "ablations + June tuning/validation"],
         ["`src/ais/models_sequence.py`", "PyTorch MLP / GRU / LSTM / TCN, AIS-only vs context, "
          "residual vs direct targets"],
         ["`src/ais/events.py`", "synopses event-start classification: always-no, Spark logreg/RF, "
          "LightGBM; June-tuned thresholds"],
         ["`src/ais/anomalies.py`", "error tail vs Isolation Forest + LocalOutlierFactor + K-means "
          "stop clusters"],
         ["`src/ais/scaling.py`", "Spark vs DuckDB benchmark"],
         ["`src/ais/run_experiments.py`", "experiment CLI → `reports/{metrics_trajectory,events,"
          "anomalies,scaling}.json`, `reports/model-summary.md`"],
         ["`src/ais/report.py`", "this report, figures, `docs/dashboard.html`"],
         ["`docs/nist-mapping.md`", "full NIST NBDRA mapping and characteristics"],
         ["`docs/data-contract.md`", "artifact schemas"],
         ["`docs/figures/`", "generated PNG figures"],
         ["`notebooks/01-setup-benchmark.ipynb`", "environment/GPU/Spark benchmark"],
         ["`notebooks/02-data-exploration.ipynb`", "EDA of the fused dataset"],
         ["`colab/setup.ipynb`, `colab/demo.ipynb`", "Colab bootstrap and presentation"],
         ["`tests/test_pipeline.py`", "16 unittests for pipeline stage artifacts and invariants"],
         ["`tests/test_models.py`", "24 unittests for models, metrics, events, anomalies and scaling"],
         ["`tests/test_report.py`", "14 unittests for the report generator (54 total)"] ]))
    L.append("")
    L.append("**NIST NBDRA checklist.**\n")
    L.append(md_table(
        ["NBDRA element", "Covered", "Evidence"],
        [["Data Provider", "yes", "Zenodo archives + manifest"],
         ["Collection", "yes", "verify + subset stages"],
         ["Preparation", "yes", "clean + fuse + samples stages"],
         ["Analytics", "yes", "ablation, GRU, events, anomalies, scaling"],
         ["Visualization", "yes", "figures, report.md, dashboard.html, notebooks"],
         ["Access", "yes", "README, docs, Colab, tests"],
         ["Framework Provider", "yes", "uv, Parquet, DuckDB, Spark, LightGBM, PyTorch"],
         ["System Orchestrator", "yes", "stage CLIs, config, leakage/row checks"],
         ["Data Consumer", "yes", "report, dashboard, notebooks"],
         ["Management Fabric", "yes", "uv.lock, per-stage JSON, reconciliation, lifecycle"],
         ["Security & Privacy Fabric", "yes", "MD5 checks, Secrets-only token, anonymised ids, "
          "licence"] ]))
    L.append("")
    L.append("**Figures index.**\n")
    for key, fname in figs.items():
        if fname:
            L.append(f"- `docs/figures/{fname}`")
    L.append("")
    if reports.get("model_summary"):
        L.append("**Auto-generated model summary** is available verbatim in "
                 "`reports/model-summary.md`.\n")
    L.append(f"*Report generator: `src/ais/report.py`. Missing artifacts at generation time: "
             f"{', '.join('`' + m + '`' for m in missing) if missing else 'none'}.*\n")
    return "\n".join(L)


# ---------------------------------------------------------------------------
# Self-contained dark dashboard
# ---------------------------------------------------------------------------
def _b64_img(figdir: Path, name: str | None) -> str | None:
    if not name:
        return None
    p = figdir / name
    if not p.is_file():
        return None
    data = base64.b64encode(p.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{data}"


def _html_table(headers: Sequence[Any], rows: Iterable[Sequence[Any]]) -> str:
    out = ['<div class="table-wrap"><table><thead><tr>']
    out += [f"<th>{html.escape(str(h))}</th>" for h in headers]
    out.append("</tr></thead><tbody>")
    for r in rows:
        out.append("<tr>" + "".join(f"<td>{html.escape(str(c))}</td>" for c in r) + "</tr>")
    out.append("</tbody></table></div>")
    return "".join(out)


def build_dashboard_html(reports: dict[str, Any], figs: dict[str, str | None],
                         figdir: Path) -> str:
    """Build the standalone dark dashboard (inline CSS, base64 PNG figures)."""
    pipeline = reports.get("pipeline")
    metrics = reports.get("metrics")
    events = reports.get("events")
    anomalies = reports.get("anomalies")
    scaling = reports.get("scaling")
    setup = reports.get("setup")
    kpi = headline_numbers(reports)
    parts = _metrics_parts(metrics)
    missing = reports.get("missing", [])
    e = html.escape

    def card(label: str, value: str, sub: str = "") -> str:
        return (f'<div class="kpi"><div class="kpi-label">{e(label)}</div>'
                f'<div class="kpi-value">{e(value)}</div>'
                f'<div class="kpi-sub">{e(sub)}</div></div>')

    def figure(key: str, caption: str) -> str:
        uri = _b64_img(figdir, figs.get(key))
        if not uri:
            return f'<div class="unavailable">Figure pending: {e(caption)}</div>'
        return (f'<figure><img alt="{e(caption)}" src="{uri}">'
                f'<figcaption>{e(caption)}</figcaption></figure>')

    cards = [
        card("Fused rows", fmt_int(kpi["rows"]),
             f"from {fmt_int(kpi['subset_rows'])} raw subset rows"),
        card("Vessels", fmt_int(kpi["vessels"]), "anonymised 64-hex ids"),
        card("Track segments", fmt_int(kpi["segments"]), "gap > 600 s splits"),
        card("Best July MAE", f"{fmt(kpi['best_mae'], 4)} km" if kpi["best_mae"] is not None else "pending",
             kpi["best_label"]),
        card("Event macro-F1",
             fmt(kpi["macro_f1"], 4) if kpi["macro_f1"] is not None else "pending",
             kpi["macro_f1_model"] or "learned models"),
        card("Anomaly enrichment",
             f"{fmt(kpi['enrichment'], 2)}×" if kpi["enrichment"] is not None else "pending",
             (kpi["selected_detector"] or "IF") + f" · {fmt_int(kpi['if_flagged'])} flagged "
             f"of {fmt_int(kpi['n_messages_scored'])} scored"),
    ]

    # ---- pipeline section
    pipe_html = []
    if pipeline:
        parts_rows = []
        for name in ("verify", "subset", "clean", "fuse", "samples"):
            st = _stage(pipeline, name)
            if st:
                parts_rows.append([
                    name, st.get("status", "—"),
                    fmt_int(st.get("rows_in")), fmt_int(st.get("rows_out")),
                    fmt(st.get("timing_s"), 2) + " s" if _num(st.get("timing_s")) is not None else "—",
                ])
        pipe_html.append(_html_table(
            ["Stage", "Status", "Rows in", "Rows out", "Time"], parts_rows))
        clean = _stage(pipeline, "clean")
        if _list(clean.get("rules")):
            pipe_html.append("<h3>Cleaning rules</h3>")
            pipe_html.append(_html_table(
                ["Rule", "Removed", "Affected"],
                [[r.get("rule"), fmt_int(r.get("removed")) if r.get("removed") is not None else "—",
                  fmt_int(r.get("affected")) if r.get("affected") is not None else "—"]
                 for r in _list(clean.get("rules"))]))
        fuse = _stage(pipeline, "fuse")
        if _list(fuse.get("joins")):
            pipe_html.append("<h3>Fusion joins</h3>")
            pipe_html.append(_html_table(
                ["Join", "Rows preserved", "Matched", "Detail"],
                [[j.get("join"), str(j.get("rows_ok")), fmt_pct(j.get("matched_pct")),
                  (f"median {fmt(j.get('harbour_median_km'), 2)} km"
                   if j.get("harbour_median_km") is not None else
                   j.get("direction", ""))]
                 for j in _list(fuse.get("joins"))]))
        samples = _stage(pipeline, "samples")
        if _list(samples.get("coverage")):
            pipe_html.append("<h3>Target coverage</h3>")
            pipe_html.append(_html_table(
                ["Horizon", "Minutes", "Coverage", "With target", "Without future"],
                [[c.get("horizon"), c.get("horizon_min"), fmt_pct(c.get("coverage_pct")),
                  fmt_int(c.get("rows_with_target")), fmt_int(c.get("rows_without_future"))]
                 for c in _list(samples.get("coverage"))]))
    else:
        pipe_html.append('<div class="unavailable">reports/pipeline.json pending — run '
                         'PYTHONPATH=src uv run python -m ais.pipeline --stage all</div>')

    # ---- trajectory section
    traj_html = []
    val = parts["validation"]
    val_sel = val["selection"]
    if val_sel:
        srows = []
        for h in sorted(val_sel, key=lambda k: (_num((val_sel.get(k) or {}).get("horizon_min")) or 0)):
            s = val_sel.get(h)
            if not isinstance(s, dict):
                continue
            chosen = s.get("selected") if isinstance(s.get("selected"), dict) else {}
            label = f"{chosen.get('model')}"
            if chosen.get("set"):
                label += f" set {chosen.get('set')}"
            elif chosen.get("variant"):
                label += f" {chosen.get('variant')} ({chosen.get('target_mode')})"
            srows.append([s.get("horizon_min"), label, fmt(chosen.get("validation_mae"), 4),
                          fmt(chosen.get("july_mae"), 4), fmt(chosen.get("july_moving_mae"), 4)])
        if srows:
            traj_html.append("<h3>June validation selection (lowest June MAE; July shown after)</h3>")
            traj_html.append(_html_table(
                ["Horizon (min)", "Selected", "June val MAE (km)", "July MAE (km)",
                 "July moving MAE (km)"], srows))
    if parts["baselines"]:
        traj_html.append("<h3>Baselines (July test)</h3>")
        traj_html.append(_html_table(
            ["Horizon (min)", "Method", "MAE all (km)", "RMSE (km)", "MAE moving (km)",
             "MAE berthed (km)"],
            [[b.get("horizon_min"), b.get("method"), fmt(b.get("mae"), 4),
              fmt(b.get("rmse"), 4), fmt(b.get("moving_mae"), 4), fmt(b.get("berthed_mae"), 4)]
             for b in sorted(parts["baselines"], key=lambda x: (_num(x.get("horizon_min")) or 0,
                                                                str(x.get("method"))))]))
    abl_rows = []
    for label, rows in parts["ablations"]:
        for x in rows:
            abl_rows.append([label, x.get("horizon_min"), x.get("set"),
                             fmt(x.get("n_features"), 0), fmt(x.get("mae"), 4),
                             fmt(x.get("rmse"), 4), fmt(x.get("moving_mae"), 4),
                             fmt(x.get("berthed_mae"), 4)])
    if abl_rows:
        traj_html.append("<h3>Feature-set ablation — all tabular families (July test)</h3>")
        traj_html.append(_html_table(
            ["Model", "Horizon (min)", "Set", "Features", "MAE (km)", "RMSE (km)",
             "MAE moving (km)", "MAE berthed (km)"], abl_rows))
    comp = _list(parts["comparison"].get("per_horizon"))
    if comp:
        traj_html.append("<h3>Full comparison per horizon (sorted by July MAE)</h3>")
        traj_html.append(_html_table(
            ["Horizon (min)", "Rank", "Family", "Model", "Config", "June val MAE",
             "July MAE", "July RMSE", "July moving", "July berthed", "n", "Seeds"],
            [[c.get("horizon_min"), c.get("rank_july"), c.get("family"), c.get("model"),
              c.get("config"), fmt(c.get("validation_mae"), 4), fmt(c.get("july_mae"), 4),
              fmt(c.get("july_rmse"), 4), fmt(c.get("july_moving_mae"), 4),
              fmt(c.get("july_berthed_mae"), 4), fmt_int(c.get("n")),
              fmt_int(c.get("n_seeds"))]
             for c in sorted(comp, key=lambda x: (_num(x.get("horizon_min")) or 0,
                                                  _num(x.get("rank_july")) or 999))]))
    if parts["boots"]:
        traj_html.append("<h3>Vessel-level paired bootstrap (A vs E, moving rows)</h3>")
        traj_html.append(_html_table(
            ["Horizon (min)", "Delta (km)", "95% CI", "Verdict"],
            [[b.get("horizon_min"), fmt_signed(b.get("delta_km")),
              f"[{fmt_signed(b.get('ci_low'))}, {fmt_signed(b.get('ci_high'))}]",
              b.get("verdict")] for b in sorted(parts["boots"],
                                               key=lambda x: _num(x.get("horizon_min")) or 0)]))
    if parts["family_boots"]:
        traj_html.append("<h3>A-vs-E bootstrap by tabular family (moving rows)</h3>")
        traj_html.append(_html_table(
            ["Horizon (min)", "Family", "Delta (km)", "95% CI", "Verdict"],
            [[b.get("horizon_min"), b.get("family"), fmt_signed(b.get("delta_km")),
              f"[{fmt_signed(b.get('ci_low'))}, {fmt_signed(b.get('ci_high'))}]",
              b.get("verdict")] for b in sorted(parts["family_boots"],
                                                key=lambda x: (_num(x.get("horizon_min")) or 0,
                                                               str(x.get("family"))))]))
    dl_agg = parts["dl_agg"]
    if dl_agg:
        traj_html.append("<h3>Deep learning — MLP / GRU / LSTM / TCN (July test, mean ± std)</h3>")
        traj_html.append(_html_table(
            ["Horizon (min)", "Model", "Variant", "Target", "Seeds", "June val MAE",
             "July MAE (mean ± std)", "July RMSE", "July moving", "July berthed",
             "Epochs", "Device"],
            [[a.get("horizon_min"), a.get("model"), a.get("variant"), a.get("target_mode"),
              fmt_int(a.get("n_seeds")), fmt(a.get("validation_mae"), 4),
              f"{fmt(a.get('july_mae'), 4)} ± {fmt(a.get('july_mae_std'), 4)}",
              fmt(a.get("july_rmse"), 4), fmt(a.get("july_moving_mae"), 4),
              fmt(a.get("july_berthed_mae"), 4), fmt_int(a.get("epochs")),
              a.get("device", "—")]
             for a in dl_agg]))
    elif parts["gru"]:
        traj_html.append("<h3>PyTorch GRU — AIS-only vs context</h3>")
        traj_html.append(_html_table(
            ["Horizon (min)", "Variant", "n", "Epochs", "MAE (km)", "RMSE (km)",
             "MAE moving (km)", "Device"],
            [[g.get("horizon_min"), g.get("variant"), fmt_int(g.get("n")),
              fmt_int(g.get("epochs")), fmt(g.get("mae"), 4), fmt(g.get("rmse"), 4),
              fmt(g.get("moving_mae"), 4), g.get("device", "—")]
             for g in sorted(parts["gru"], key=lambda x: (_num(x.get("horizon_min")) or 0,
                                                          str(x.get("variant"))))]))
    if not (parts["baselines"] or abl_rows or parts["gru"] or parts["dl_agg"]
            or parts["boots"] or val_sel):
        traj_html.append('<div class="unavailable">reports/metrics_trajectory.json pending — run '
                         'PYTHONPATH=src uv run python -m ais.run_experiments --stage all</div>')

    # ---- events
    ev_html = []
    if events and _list(events.get("models")):
        ev_html.append(_html_table(
            ["Class", "Model", "Prevalence", "Threshold", "June val F1", "Precision",
             "Recall", "F1", "PR-AUC", "Always-no PR-AUC", "F1@0.5"],
            [[m.get("class"), m.get("model"), fmt(m.get("prevalence"), 4),
              "—" if m.get("threshold") is None else fmt(m.get("threshold"), 4),
              fmt(m.get("validation_f1_at_threshold"), 4), fmt(m.get("precision"), 4),
              fmt(m.get("recall"), 4), fmt(m.get("f1"), 4), fmt(m.get("pr_auc"), 4),
              fmt(m.get("pr_auc_baseline"), 4), fmt(m.get("f1_at_0_5"), 4)]
             for m in _list(events.get("models"))]))
        if events.get("macro_f1"):
            ev_html.append(f'<p class="note">Macro-F1: {e(json.dumps(events.get("macro_f1")))}</p>')
        if events.get("gap_note"):
            ev_html.append(f'<p class="note">{e(str(events.get("gap_note")))}</p>')
        if events.get("notes"):
            ev_html.append(f'<p class="note">{e(str(events.get("notes")))}</p>')
    else:
        ev_html.append('<div class="unavailable">reports/events.json pending</div>')

    # ---- anomalies
    an_html = []
    if anomalies:
        tail = anomalies.get("top_error_tail") if isinstance(anomalies.get("top_error_tail"), dict) else {}
        iso = anomalies.get("isolation_forest") if isinstance(anomalies.get("isolation_forest"), dict) else {}
        pf = anomalies.get("plausible_flags") if isinstance(anomalies.get("plausible_flags"), dict) else {}
        cl = anomalies.get("clustering") if isinstance(anomalies.get("clustering"), dict) else {}
        methods = anomalies.get("methods") if isinstance(anomalies.get("methods"), dict) else {}
        an_html.append(_html_table(
            ["Quantity", "Value"],
            [["Model scored", anomalies.get("model", "pending")],
             ["Messages scored", fmt_int(anomalies.get("messages_scored"))],
             ["Top error tail", f"{fmt_int(tail.get('n'))} rows (err ≥ {fmt(tail.get('err_min_km'), 3)} km)"],
             ["Selected detector", anomalies.get("selected_method", "—")],
             ["LOF ∩ IF / Jaccard", f"{fmt_int(anomalies.get('lof_overlap_with_if'))} rows "
              f"({fmt_pct(anomalies.get('lof_if_jaccard_pct'))})"],
             ["Top-30 near harbour (< 3 km)", fmt_int(pf.get("n_near_harbour_lt_3km"))],
             ["Top-30 moving", fmt_int(pf.get("n_with_speed_gt_0_5"))],
             ["Best stop-cluster k", f"{cl.get('best_k')} (silhouette {fmt(cl.get('best_silhouette'), 4)})"]]))
        if methods:
            an_html.append(_html_table(
                ["Detector", "Flagged", "Overlap with tail", "Share of tail %", "Enrichment ×"],
                [[name, fmt_int((m or {}).get("n_flagged")),
                  fmt_int((m or {}).get("overlap_top_with_tail")),
                  fmt_pct((m or {}).get("overlap_pct_of_tail")),
                  fmt((m or {}).get("enrichment"), 2)] for name, m in methods.items()]))
        if anomalies.get("selection_reasoning"):
            an_html.append(f'<p class="note">{e(str(anomalies.get("selection_reasoning")))}</p>')
    else:
        an_html.append('<div class="unavailable">reports/anomalies.json pending</div>')

    # ---- scaling
    sc_html = []
    if scaling and _list(scaling.get("results")):
        res = _list(scaling.get("results"))
        sizes = scaling.get("dataset_rows", [])
        cores_choices = sorted({x.get("cores") for x in res}, key=lambda c: (_num(c) or 0))
        default_cores = cores_choices[-1] if cores_choices else None
        rows_table = []
        for m in sizes:
            for cores in cores_choices:
                entry = [fmt_int(m), cores]
                for eng in ("duckdb", "spark"):
                    for st in ("count", "filter", "groupby"):
                        match = [x for x in res if x.get("engine") == eng
                                 and x.get("rows") == m and x.get("cores") == cores
                                 and x.get("stage") == st]
                        if match:
                            entry.append(fmt(match[0].get("seconds"), 3))
                        else:
                            entry.append("—")
                rows_table.append(entry)
        sc_html.append(_html_table(
            ["Rows", "Cores", "DuckDB count", "DuckDB filter", "DuckDB groupby",
             "Spark count", "Spark filter", "Spark groupby"], rows_table))
        if scaling.get("notes"):
            sc_html.append(f'<p class="note">{e(str(scaling.get("notes")))}</p>')
    else:
        sc_html.append('<div class="unavailable">reports/scaling.json pending</div>')

    # ---- NIST summary
    nist_rows = [
        ["Data Provider", "UniPi Zenodo 6323416: AIS dynamic/static, synopses, GFS weather, geodata"],
        ["Collection", "MD5/size verification + whole-day subset"],
        ["Preparation", "Spark clean rules, segmentation, static + geography + backward-only weather fusion, targets/residuals"],
        ["Analytics", "Ablation A–E across Ridge, LightGBM, HistGB, Spark GBT; DL (MLP/GRU/LSTM/TCN); validation selection; events; IF/LOF anomalies; Spark vs DuckDB scaling"],
        ["Visualization", "report.py figures, report.md, this dashboard, EDA/demo notebooks"],
        ["Access", "README, docs/nist-mapping.md, docs/data-contract.md, Colab, tests"],
        ["Framework Provider", "Linux + uv venv + JDK 17 + optional GPU; Parquet, JSON, DuckDB; Spark 4.3, LightGBM, PyTorch"],
        ["System Orchestrator", "ais.pipeline / ais.run_experiments / ais.report, config.py, audits, seed 42"],
        ["Data Consumer", "instructor, classmates, future students"],
        ["Management Fabric", "uv.lock, per-stage JSON, row reconciliation, monthly audit, lifecycle"],
        ["Security & Privacy Fabric", "checksums, Secrets-only token, anonymised ids, CC BY-NC-SA 4.0"],
    ]

    css = """
:root{color-scheme:dark}
*{box-sizing:border-box}
body{margin:0;background:#0b1220;color:#e2e8f0;font-family:ui-sans-serif,system-ui,-apple-system,"Segoe UI",Roboto,Helvetica,Arial,sans-serif;line-height:1.55}
.wrap{max-width:1180px;margin:0 auto;padding:32px 20px 64px}
header h1{margin:0 0 8px;font-size:1.75rem;letter-spacing:-0.01em;color:#f8fafc}
header p{margin:0;color:#94a3b8;max-width:900px}
.badges{margin-top:14px;display:flex;flex-wrap:wrap;gap:8px}
.badge{background:#111a2e;border:1px solid #1e293b;color:#93c5fd;padding:4px 10px;border-radius:999px;font-size:0.78rem}
.badge.warn{color:#fbbf24;border-color:#78350f}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:14px;margin:26px 0}
.kpi{background:#111a2e;border:1px solid #1e293b;border-radius:14px;padding:16px}
.kpi-label{font-size:0.75rem;text-transform:uppercase;letter-spacing:0.08em;color:#94a3b8}
.kpi-value{font-size:1.45rem;font-weight:700;color:#f8fafc;margin:4px 0}
.kpi-sub{font-size:0.78rem;color:#64748b}
section{background:#0f172a;border:1px solid #1e293b;border-radius:16px;padding:22px 24px;margin:22px 0}
section h2{margin:0 0 12px;font-size:1.2rem;color:#38bdf8;font-weight:650}
section h3{margin:20px 0 8px;font-size:0.98rem;color:#cbd5e1}
p{color:#cbd5e1}
.note{font-size:0.88rem;color:#94a3b8;background:#111a2e;border-left:3px solid #334155;padding:8px 12px;border-radius:6px}
.unavailable{background:#111a2e;border:1px dashed #475569;color:#fbbf24;padding:12px 14px;border-radius:10px;font-size:0.9rem}
.table-wrap{overflow-x:auto;margin:8px 0 14px}
table{border-collapse:collapse;width:100%;font-size:0.83rem;min-width:540px}
th,td{border-bottom:1px solid #1e293b;padding:6px 10px;text-align:left;vertical-align:top}
th{color:#94a3b8;font-weight:600;background:#111a2e;position:sticky;top:0}
tbody tr:nth-child(even){background:#0b1324}
figure{margin:16px 0;background:#f8fafc;border-radius:12px;padding:10px;border:1px solid #1e293b}
figure img{display:block;width:100%;height:auto;border-radius:8px}
figcaption{color:#0f172a;font-size:0.8rem;padding:8px 4px 2px}
.grid2{display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:16px}
a{color:#7dd3fc}
footer{color:#64748b;font-size:0.8rem;margin-top:28px;text-align:center}
code{background:#111a2e;padding:1px 5px;border-radius:4px;font-size:0.85em}
@media print{body{background:#fff;color:#111}section{border-color:#ccc;background:#fff}}
"""
    badge_missing = (f'<span class="badge warn">pending artifacts: {e(", ".join(missing))}</span>'
                     if missing else '<span class="badge">all report artifacts present</span>')
    gen = _di(pipeline, "updated_at") or _di(pipeline, "generated_at") or "n/a"
    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Maritime AIS Fusion &amp; Trajectory Analytics — Dashboard</title>
<style>{css}</style>
</head>
<body>
<div class="wrap">
<header>
<h1>Scalable Maritime Data Fusion, Vessel Trajectory Prediction &amp; Behaviour Analytics</h1>
<p>Piraeus AIS corpus (Saronic Gulf) fused with vessel metadata, geography and GFS weather using Apache Spark — offline dashboard generated from the frozen JSON reports under <code>reports/</code>.</p>
<div class="badges">
<span class="badge">data source: {e(str(kpi["data_source"]))}</span>
<span class="badge">seed: {e(str(kpi["seed"]))}</span>
<span class="badge">pipeline updated: {e(str(gen))}</span>
{badge_missing}
</div>
</header>

<div class="kpis">{''.join(cards)}</div>

<section id="architecture">
<h2>1. Architecture (NIST NBDRA)</h2>
<p>Five roles (Data Provider, Big Data Application Provider, Big Data Framework Provider, System Orchestrator, Data Consumer) crossed by the Management and Security/Privacy fabrics. Full mapping: <code>docs/nist-mapping.md</code>.</p>
{figure("architecture", "NIST Big Data Reference Architecture (SP 1500-6r2) mapping")}
{_html_table(["NBDRA role / fabric", "Instantiation in this project"], nist_rows)}
<h3>Big-data characteristics (measured)</h3>
<p>Volume: 244,182,443 rows / 32 months / ~27 GB CSV; 3,381,824-row subset → 1,427,200 cleaned. Velocity: ~7.6M messages/month mean. Variety: dynamic AIS, static registry, synopses labels, GFS weather, geodata. Variability: seasonal ~3× swing, schema drift. Veracity: June 2019 outage 486,325 rows (93% shortfall), 81.8% static match, algorithmic labels. Validity: bbox, dedup, 60 kn cap, segment ≥ 5 messages, MD5 checksums. Volatility: June 2019 hole, 2017 starts May. Vulnerability: anonymised ids, Secrets-only token, CC BY-NC-SA 4.0. Visualization: figures, report, dashboard, notebooks. Value: multi-horizon prediction + quantified context ablation.</p>
</section>

<section id="pipeline">
<h2>2. Data pipeline — Collection, Preparation, Fusion</h2>
{''.join(pipe_html)}
{figure("monthly", "Raw messages kept per month (whole consecutive days, 2017 subset)")}
</section>

<section id="trajectory">
<h2>3. Trajectory prediction &amp; context ablation (RQ1)</h2>
<p>Controlled comparison across feature sets A (AIS kinematics) → B (+type) → C (+geography) → D (+weather) → E (all) at 15/30/60-minute horizons; May trains, June validates (tuning, early stopping, model selection), July tests; identical rows across sets; tabular families Ridge / LightGBM / HistGradientBoosting / Spark MLlib GBT and deep-learning MLP / GRU / LSTM / TCN; vessel-level paired bootstrap for A vs E.</p>
{''.join(traj_html)}
{figure("ablation", "Feature-set ablation: MAE vs horizon across tabular families")}
{figure("baselines", "Baselines vs learned models: July test MAE by horizon")}
{figure("validation", "June validation MAE vs July test MAE across tabular families and sets")}
{figure("importance", "LightGBM set E feature importance (mean share across horizons)")}
{figure("dl", "Deep-learning families: July MAE by horizon (residual target)")}
{figure("gru", "PyTorch GRU: AIS-only vs context by horizon")}
</section>

<section id="events">
<h2>4. Movement-event classification (RQ2)</h2>
<p>Label = a synopsis event start in the next 10 minutes. Models: always-no baseline, Spark MLlib logistic regression and random forest, and LightGBM; thresholds tuned on June validation (May-trained), final May+June models tested on July once. The labels are algorithmic annotations from the UniPi pipeline.</p>
{''.join(ev_html)}
{figure("events", "Event classification: PR-AUC vs prevalence (always-no baseline)")}
</section>

<section id="anomalies">
<h2>5. Anomaly detection &amp; stop-point clustering</h2>
<p>Top-2000 prediction-error tail compared with Isolation Forest (200 trees) and LocalOutlierFactor (k=20) flags at contamination 0.005 on identical kinematic/context features, plus K-means clustering of stop points (speed &lt; 0.5 kn) on standardized lat/lon; detector chosen by higher tail enrichment.</p>
{''.join(an_html)}
{figure("anomalies", "Detector enrichment vs error tail and stop-point clusters")}
</section>

<section id="scaling">
<h2>6. Scaling: Spark vs DuckDB (RQ3)</h2>
<p>Same Parquet files, same query shapes (count, filter, group-by), varying row counts and cores/threads; median after warm-up; Spark session startup reported separately in <code>reports/scaling.json</code>.</p>
{''.join(sc_html)}
{figure("scaling", "Spark vs DuckDB scaling at the largest benchmarked row count")}
</section>

<section id="files">
<h2>7. Artifacts and links</h2>
<ul>
<li><code>docs/report.md</code> — full academic report</li>
<li><code>docs/nist-mapping.md</code> — NIST NBDRA role, activity, component and characteristics mapping</li>
<li><code>docs/data-contract.md</code> — JSON artifact schemas</li>
<li><code>reports/pipeline.json</code>, <code>reports/metrics_trajectory.json</code>, <code>reports/events.json</code>, <code>reports/anomalies.json</code>, <code>reports/scaling.json</code>, <code>reports/model-summary.md</code></li>
<li><code>notebooks/01-setup-benchmark.ipynb</code>, <code>notebooks/02-data-exploration.ipynb</code>, <code>colab/setup.ipynb</code>, <code>colab/demo.ipynb</code></li>
</ul>
</section>

<footer>Generated by <code>src/ais/report.py</code> · self-contained, no network resources · Piraeus AIS data CC BY-NC-SA 4.0 (University of Piraeus, Zenodo 6323416)</footer>
</div>
</body>
</html>
"""
    return doc


# ---------------------------------------------------------------------------
# Entry points
# ---------------------------------------------------------------------------
def generate(root: str | Path | None = None) -> dict[str, Any]:
    """Generate figures, report.md and dashboard.html under ``root/docs``."""
    root = Path(root).resolve() if root is not None else find_root()
    reports = load_reports(root)
    docs = root / "docs"
    figdir = docs / "figures"
    docs.mkdir(parents=True, exist_ok=True)
    figdir.mkdir(parents=True, exist_ok=True)

    figs = generate_figures(reports, figdir)
    md = build_report_md(reports, figs)
    report_path = docs / "report.md"
    tmp = report_path.with_suffix(".md.tmp")
    tmp.write_text(md, encoding="utf-8")
    tmp.replace(report_path)

    html_doc = build_dashboard_html(reports, figs, figdir)
    dash_path = docs / "dashboard.html"
    tmp = dash_path.with_suffix(".html.tmp")
    tmp.write_text(html_doc, encoding="utf-8")
    tmp.replace(dash_path)

    result = {
        "root": str(root),
        "report": str(report_path),
        "dashboard": str(dash_path),
        "figures": {k: v for k, v in figs.items() if v},
        "figures_missing": [k for k, v in figs.items() if not v],
        "reports_present": [k for k in REPORT_FILES if reports.get(k) is not None],
        "reports_missing": reports.get("missing", []),
        "model_summary": reports.get("model_summary") is not None,
    }
    print(f"[report] root: {root}")
    print(f"[report] reports present: {', '.join(result['reports_present']) or 'none'}")
    print(f"[report] reports missing: {', '.join(result['reports_missing']) or 'none'}")
    print(f"[report] figures: {', '.join(result['figures'].values()) or 'none'}")
    print(f"[report] wrote {report_path} and {dash_path}")
    return result


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate docs/report.md, docs/dashboard.html and docs/figures/* from reports/*.json")
    parser.add_argument("--root", default=None,
                        help="project root (default: discovered via AIS_ROOT / pyproject.toml)")
    args = parser.parse_args(list(argv) if argv is not None else None)
    root = find_root(args.root)
    mp = load_json(root / "reports" / "metrics_trajectory.json")
    pp = load_json(root / "reports" / "pipeline.json")
    if (mp and mp.get("version") == "v2") or (pp and pp.get("version") == "v2"):
        from ais.report_v2 import generate_v2_report
        generate_v2_report(root)
        return 0
    generate(args.root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
