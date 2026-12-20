"""v2 Report, publication/slide figures, and offline dashboard generator.

Reads frozen JSON artifacts under ``reports/`` (plus ``reports/v1_6day/`` when
present for the v1->v2 audit comparison) and writes:
* ``docs/figures/v2-*.png``  (high-DPI slide-ready charts, Agg backend)
* ``docs/report.md``         (full v2 academic report)
* ``docs/dashboard.html``    (self-contained dark offline dashboard)

Every number is read directly from the frozen JSON artifacts.
"""

from __future__ import annotations

import base64
import html
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ais import config as C

# Clean presentation palette (high contrast for slides & dark dashboard)
GRP_COLORS = {
    "A": "#60a5fa",       # blue: AIS kinematics
    "T": "#a78bfa",       # violet: local time
    "B": "#fbbf24",       # amber: vessel static
    "C": "#34d399",       # emerald: geography
    "D": "#f87171",       # red: weather
    "E_nowx": "#2dd4bf",  # teal: full w/o weather
    "E": "#38bdf8",       # sky: full fusion
}
SET_ORDER = ["A", "A_T", "B", "C", "D", "E_nowx", "E"]
SET_LABELS = {
    "A": "A (AIS)",
    "A_T": "A+T (Time)",
    "B": "A+B (Vessel)",
    "C": "A+C (Geo)",
    "D": "A+D (Weather)",
    "E_nowx": "E-wx (No Wx)",
    "E": "E (All)",
}


def _load(path: Path) -> dict | None:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _style_ax(ax, title: str, xlabel: str = "", ylabel: str = "") -> None:
    ax.set_facecolor("#0f172a")
    ax.figure.patch.set_facecolor("#0b1120")
    ax.set_title(title, color="#f8fafc", fontsize=12, fontweight="bold", pad=10)
    if xlabel:
        ax.set_xlabel(xlabel, color="#cbd5e1", fontsize=10)
    if ylabel:
        ax.set_ylabel(ylabel, color="#cbd5e1", fontsize=10)
    ax.tick_params(colors="#cbd5e1", labelsize=9)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("bottom", "left"):
        ax.spines[sp].set_color("#334155")
    ax.grid(True, color="#1e293b", linewidth=0.8, alpha=0.8)


def _save_fig(fig, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=160, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)
    return path.name


def _feature_group(feat: str) -> str:
    for g in ("A", "T", "B", "C", "D"):
        if feat in C.SETS_V2[g]:
            return g
    return "A"


def plot_etl_monthly(pipeline: dict, fig_dir: Path) -> str | None:
    months = pipeline.get("months_v2", [])
    if not months:
        return None
    labels = [m["label"] for m in months]
    raw_m = [m["raw_rows"] / 1e6 for m in months]
    clean_m = [m["clean_rows"] / 1e6 for m in months]
    res_m = [m["resampled_rows"] / 1e6 for m in months]
    times = [m["total_s"] for m in months]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.6))
    x = np.arange(len(labels))
    w = 0.27
    ax1.bar(x - w, raw_m, w, label="Raw AIS", color="#64748b")
    ax1.bar(x, clean_m, w, label="Cleaned", color="#60a5fa")
    ax1.bar(x + w, res_m, w, label="3-min Resampled", color="#34d399")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=45, ha="right")
    _style_ax(ax1, "Per-Month Pipeline Reduction (Millions of Rows)", "Month", "Rows (M)")
    ax1.legend(facecolor="#1e293b", edgecolor="#334155", labelcolor="#f8fafc", fontsize=8)

    ax2.bar(x, times, color="#38bdf8", width=0.6)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=45, ha="right")
    _style_ax(ax2, "Out-of-Core Spark ETL Wall Time per Month", "Month", "Seconds")
    return _save_fig(fig, fig_dir / "v2-etl-monthly.png")


def plot_ablation(metrics: dict, fig_dir: Path) -> str | None:
    lgb = metrics.get("ablation", {}).get("lightgbm", [])
    dl = metrics.get("dl", [])
    bases = metrics.get("baselines", [])
    if not lgb:
        return None
    horizons = [("p900", "15 min"), ("p1800", "30 min"), ("p3600", "60 min")]
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.6), sharey=False)
    for ax, (h, h_lbl) in zip(axes, horizons):
        lgb_h = {r["set"]: r["moving_mae"] for r in lgb if r["horizon"] == h}
        gru_h: dict[str, float] = {}
        for s in SET_ORDER:
            vals = [r["moving_mae"] for r in dl if r["horizon"] == h and r["model"] == "gru" and r["set"] == s]
            if vals:
                gru_h[s] = float(np.mean(vals))
        present = [s for s in SET_ORDER if s in lgb_h or s in gru_h]
        x = np.arange(len(present))
        if gru_h:
            w = 0.36
            ax.bar(x - w / 2, [lgb_h.get(s, np.nan) for s in present], w, label="LightGBM L1", color="#60a5fa")
            ax.bar(x + w / 2, [gru_h.get(s, np.nan) for s in present], w, label="FusionGRU (Haversine)", color="#34d399")
        else:
            ax.bar(x, [lgb_h.get(s, np.nan) for s in present], 0.55, label="LightGBM L1", color="#60a5fa")
        for b in bases:
            if b["horizon"] == h and b["method"] == "dr":
                ax.axhline(b["moving_mae"], color="#f87171", linestyle="--", linewidth=1.2, label=f"DR ({b['moving_mae']:.2f})")
            if b["horizon"] == h and b["method"] == "stay":
                ax.axhline(b["moving_mae"], color="#fbbf24", linestyle=":", linewidth=1.2, label=f"Stay ({b['moving_mae']:.2f})")
        ax.set_xticks(x)
        ax.set_xticklabels([SET_LABELS.get(s, s) for s in present], rotation=35, ha="right", fontsize=8)
        _style_ax(ax, f"Horizon {h_lbl} — Underway MAE", ylabel="MAE (km)" if h == "p900" else "")
        ax.legend(facecolor="#1e293b", edgecolor="#334155", labelcolor="#f8fafc", fontsize=7.5)
    fig.suptitle("RQ1 Additive Context Ablation — Primary Metric: Underway Vessels (speed > 0.5 kn)",
                 color="#f8fafc", fontsize=13, fontweight="bold", y=1.02)
    return _save_fig(fig, fig_dir / "v2-ablation.png")


def plot_model_comparison(metrics: dict, fig_dir: Path) -> str | None:
    h = "p3600"
    items: list[tuple[str, float, float]] = []
    for b in metrics.get("baselines", []):
        if b["horizon"] == h:
            items.append((f"Baseline: {b['method'].upper()}", b["moving_mae"], b["mae"]))
    for r in metrics.get("ablation", {}).get("spark_gbt", []):
        if r["horizon"] == h:
            items.append((f"Spark GBT ({r['set']})", r["moving_mae"], r["mae"]))
    for r in metrics.get("ablation", {}).get("lightgbm", []):
        if r["horizon"] == h and r["set"] in ("A", "E"):
            items.append((f"LightGBM ({r['set']})", r["moving_mae"], r["mae"]))
    for model_name in ("mlp", "gru"):
        for s in ("A", "E"):
            rows = [r for r in metrics.get("dl", []) if r["horizon"] == h and r["model"] == model_name and r["set"] == s]
            if rows:
                lbl = "MLP Control" if model_name == "mlp" else "FusionGRU"
                items.append((f"{lbl} ({s})", float(np.mean([r["moving_mae"] for r in rows])), float(np.mean([r["mae"] for r in rows]))))
    if not items:
        return None
    items.sort(key=lambda t: t[1], reverse=True)
    labels = [t[0] for t in items]
    und = [t[1] for t in items]
    allr = [t[2] for t in items]
    y = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(10.5, 5.4))
    ax.barh(y + 0.18, und, 0.34, label="Underway MAE (Primary)", color="#34d399")
    ax.barh(y - 0.18, allr, 0.34, label="All-Rows MAE (incl. berthed)", color="#60a5fa", alpha=0.85)
    for yi, u in zip(y, und):
        ax.text(u + 0.03, yi + 0.18, f"{u:.3f}", va="center", color="#e2e8f0", fontsize=8)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    _style_ax(ax, "60-Minute Model Ladder: Underway vs All-Rows Haversine MAE", "MAE (km)")
    ax.legend(facecolor="#1e293b", edgecolor="#334155", labelcolor="#f8fafc", fontsize=9)
    return _save_fig(fig, fig_dir / "v2-model-comparison.png")


def plot_feature_importance_e(metrics: dict, fig_dir: Path) -> str | None:
    imp_all = metrics.get("feature_importance_E", {})
    if not imp_all:
        return None
    # Mean share across available horizons
    feats: dict[str, list[float]] = {}
    for _, d in imp_all.items():
        if isinstance(d, dict):
            for k, v in d.items():
                feats.setdefault(k, []).append(float(v))
    if not feats:
        return None
    ranked = sorted(((k, float(np.mean(vs))) for k, vs in feats.items()), key=lambda t: -t[1])[:20]
    ranked.reverse()
    names = [t[0] for t in ranked]
    vals = [t[1] * 100.0 for t in ranked]
    colors = [GRP_COLORS[_feature_group(n)] for n in names]

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(names, vals, color=colors)
    _style_ax(ax, "LightGBM Set E Feature Importance (Fixed — Mean Gain Share %)", "Gain Share (%)")
    from matplotlib.patches import Patch
    handles = [Patch(facecolor=GRP_COLORS[g], label=lbl) for g, lbl in [
        ("A", "A: AIS Kinematics"), ("T", "T: Local Time"), ("B", "B: Vessel Static"),
        ("C", "C: Geography (repr.)"), ("D", "D: Weather"),
    ]]
    ax.legend(handles=handles, facecolor="#1e293b", edgecolor="#334155", labelcolor="#f8fafc", fontsize=8.5, loc="lower right")
    return _save_fig(fig, fig_dir / "v2-feature-importance.png")


def plot_bootstrap(metrics: dict, fig_dir: Path) -> str | None:
    boots = metrics.get("bootstrap", [])
    if not boots:
        return None
    h60 = [b for b in boots if b["horizon"] == "p3600"]
    if not h60:
        h60 = boots
    labels = [f"{b['family']} ({b['contrast']})" for b in h60]
    deltas = [b["delta_km_underway"] for b in h60]
    lo = [b["delta_km_underway"] - b["ci_low_underway"] for b in h60]
    hi = [b["ci_high_underway"] - b["delta_km_underway"] for b in h60]
    y = np.arange(len(labels))
    colors = ["#34d399" if b["ci_low_underway"] > 0 else ("#f87171" if b["ci_high_underway"] < 0 else "#94a3b8") for b in h60]

    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    ax.axvline(0.0, color="#fbbf24", linestyle="--", linewidth=1.2)
    for yi, d, l, h_, c in zip(y, deltas, lo, hi, colors):
        ax.errorbar(d, yi, xerr=[[l], [h_]], fmt="o", color=c, ecolor=c, elinewidth=2.5, capsize=5, markersize=7)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    _style_ax(ax, "60-Min Vessel-Level Paired Bootstrap (95% CI, Underway Vessels)", "Δ MAE (km) — Positive = Context Better")
    return _save_fig(fig, fig_dir / "v2-bootstrap.png")


def plot_subgroups(metrics: dict, fig_dir: Path) -> str | None:
    sgs = [r for r in metrics.get("subgroups", []) if r.get("horizon") == "p3600"]
    if not sgs:
        return None
    # Pick informative subgroups
    keep_prefixes = ("shiptype ", "wind ", "harbour ", "island ", "month_", "vessel_", "maneuvering", "straight_moving", "in_piraeus")
    chosen = [r for r in sgs if r["group"].startswith(keep_prefixes)]
    chosen.sort(key=lambda r: r["delta_pct"])
    if not chosen:
        return None
    labels = [f"{r['group']} (n={r['n']:,})" for r in chosen]
    vals = [r["delta_pct"] for r in chosen]
    colors = ["#34d399" if v > 0 else "#f87171" for v in vals]

    fig, ax = plt.subplots(figsize=(10.5, max(4.8, len(chosen) * 0.28)))
    ax.axvline(0.0, color="#cbd5e1", linewidth=1.0)
    ax.barh(labels, vals, color=colors)
    _style_ax(ax, "60-Min LightGBM Context Lift (Set E vs Set A) by Subgroup", "MAE Reduction % (Positive = E Better)")
    return _save_fig(fig, fig_dir / "v2-subgroups.png")


def plot_regime_heatmap(metrics: dict, fig_dir: Path) -> str | None:
    mat = metrics.get("regime_matrix", [])
    if not mat:
        return None
    xb_pairs = sorted({(float(r.get("input_lo", 0.0)), r["input_bin"]) for r in mat})
    yb_pairs = sorted({(float(r.get("output_lo", 0.0)), r["output_bin"]) for r in mat})
    xb = [b for _, b in xb_pairs]
    yb = [b for _, b in yb_pairs]
    grid = np.full((len(yb), len(xb)), np.nan)
    counts = np.zeros((len(yb), len(xb)), dtype=int)
    for r in mat:
        i = yb.index(r["output_bin"])
        j = xb.index(r["input_bin"])
        grid[i, j] = float(r["mae"])
        counts[i, j] = int(r["n"])
    fig, ax = plt.subplots(figsize=(7.6, 5.8))
    im = ax.imshow(grid, origin="lower", cmap="magma", aspect="auto")
    ax.set_xticks(range(len(xb)))
    ax.set_xticklabels(xb, rotation=30, ha="right", fontsize=8)
    ax.set_yticks(range(len(yb)))
    ax.set_yticklabels(yb, fontsize=8)
    for i in range(len(yb)):
        for j in range(len(xb)):
            if np.isfinite(grid[i, j]):
                ax.text(j, i, f"{grid[i, j]:.1f}\n(n={counts[i, j]})", ha="center", va="center", color="white", fontsize=7)
    cbar = fig.colorbar(im, ax=ax)
    cbar.ax.yaxis.set_tick_params(color="#cbd5e1")
    plt.setp(plt.getp(cbar.ax.axes, "yticklabels"), color="#cbd5e1")
    cbar.set_label("Mean Haversine Error (km)", color="#cbd5e1")
    _style_ax(ax, "Error Regime Heatmap (Slaughter et al. Fig. 9 Style, 60 min)", "30-min Input Distance (km)", "60-min Output Distance (km)")
    ax.grid(False)
    return _save_fig(fig, fig_dir / "v2-regime-heatmap.png")


def plot_events(events: dict, fig_dir: Path) -> str | None:
    models = events.get("models", [])
    if not models:
        return None
    classes = events.get("classes", [])
    fig, axes = plt.subplots(1, len(classes), figsize=(13.5, 4.4), sharey=True)
    if len(classes) == 1:
        axes = [axes]
    for ax, cls in zip(axes, classes):
        rows = [r for r in models if r["class"] == cls and r["model"] != "always_no"]
        prev = next((r["prevalence"] for r in models if r["class"] == cls), 0.0)
        labels = [f"{r['model']}" + (f" ({r['feature_set']})" if r.get("feature_set") else "") for r in rows]
        aucs = [r["pr_auc"] for r in rows]
        ax.bar(labels, aucs, color="#38bdf8")
        ax.axhline(prev, color="#fbbf24", linestyle="--", label=f"Prevalence ({prev:.3f})")
        ax.tick_params(axis="x", rotation=30, labelsize=8)
        _style_ax(ax, f"{cls}", ylabel="PR-AUC" if cls == classes[0] else "")
        ax.set_ylim(0, 1.0)
        ax.legend(facecolor="#1e293b", edgecolor="#334155", labelcolor="#f8fafc", fontsize=8)
    fig.suptitle("RQ2 Event Prediction — Strict Future Window (t+60 s, t+600 s]", color="#f8fafc", fontsize=13, fontweight="bold", y=1.02)
    return _save_fig(fig, fig_dir / "v2-events-pr-auc.png")


def plot_scaling(scaling: dict, fig_dir: Path) -> str | None:
    etl = scaling.get("etl_monthly_scaling", [])
    qb = scaling.get("query_benchmarks", [])
    if not etl and not qb:
        return None
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.6))
    if etl:
        rx = [r["raw_rows"] / 1e6 for r in etl]
        ty = [r["total_s"] for r in etl]
        ax1.scatter(rx, ty, color="#34d399", s=70, zorder=3)
        z = np.polyfit(rx, ty, 1) if len(rx) >= 2 else None
        if z is not None:
            xs = np.linspace(min(rx), max(rx), 50)
            ax1.plot(xs, np.polyval(z, xs), color="#60a5fa", linestyle="--", label=f"Linear fit ({z[0]:.1f} s/M rows)")
            ax1.legend(facecolor="#1e293b", edgecolor="#334155", labelcolor="#f8fafc", fontsize=8.5)
        _style_ax(ax1, "Real Per-Month Spark ETL Scaling", "Monthly Raw AIS Rows (M)", "Total ETL Time (s)")
    if qb:
        # Compare largest benchmarked dataset
        max_rows = max(r["rows"] for r in qb)
        sub = [r for r in qb if r["rows"] == max_rows]
        stages = ["count", "filter", "groupby"]
        d_vals = [next((r["seconds"] for r in sub if r["engine"] == "duckdb" and r["stage"] == s), 0.0) for s in stages]
        s_vals = [next((r["seconds"] for r in sub if r["engine"] == "spark" and r["stage"] == s), 0.0) for s in stages]
        x = np.arange(len(stages))
        w = 0.35
        ax2.bar(x - w / 2, d_vals, w, label="DuckDB (8 thr)", color="#fbbf24")
        ax2.bar(x + w / 2, s_vals, w, label="Spark SQL (local[8])", color="#38bdf8")
        ax2.set_xticks(x)
        ax2.set_xticklabels(stages)
        _style_ax(ax2, f"Query Bench ({max_rows/1e6:.2f}M rows Parquet)", "Query Type", "Median Wall Time (s)")
        ax2.legend(facecolor="#1e293b", edgecolor="#334155", labelcolor="#f8fafc", fontsize=8.5)
    return _save_fig(fig, fig_dir / "v2-scaling.png")


def plot_v1_vs_v2(v1: dict | None, v2: dict | None, fig_dir: Path) -> str | None:
    if not v1 or not v2:
        return None
    # Compare 60-min DR, LightGBM A, LightGBM E underway MAE between v1 and v2
    def _pick(d, kind, key):
        if kind == "base":
            for b in d.get("baselines", []):
                if b["horizon"] == "p3600" and b["method"] == key:
                    return float(b["moving_mae"])
        else:
            for r in d.get("ablation", {}).get("lightgbm", []):
                if r["horizon"] == "p3600" and r["set"] == key:
                    return float(r["moving_mae"])
        return np.nan

    cats = ["Fixed DR\nBaseline", "LightGBM\nSet A (AIS)", "LightGBM\nSet E (All)"]
    v1_vals = [_pick(v1, "base", "dr"), _pick(v1, "lgb", "A"), _pick(v1, "lgb", "E")]
    v2_vals = [_pick(v2, "base", "dr"), _pick(v2, "lgb", "A"), _pick(v2, "lgb", "E")]
    if any(np.isnan(v1_vals)) or any(np.isnan(v2_vals)):
        return None
    fig, ax = plt.subplots(figsize=(8.8, 4.6))
    x = np.arange(len(cats))
    w = 0.35
    ax.bar(x - w / 2, v1_vals, w, label="v1 (6 summer days, speed bug)", color="#f87171")
    ax.bar(x + w / 2, v2_vals, w, label="v2 (multi-season, fixed)", color="#34d399")
    for xi, a, b in zip(x, v1_vals, v2_vals):
        ax.text(xi - w / 2, a + 0.25, f"{a:.2f}", ha="center", color="#fecaca", fontsize=9)
        ax.text(xi + w / 2, b + 0.25, f"{b:.2f}", ha="center", color="#bbf7d0", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(cats)
    _style_ax(ax, "Impact of v1 Audit Fixes & Multi-Season Scaling (60-min Underway MAE)", ylabel="Underway MAE (km)")
    ax.legend(facecolor="#1e293b", edgecolor="#334155", labelcolor="#f8fafc", fontsize=9)
    return _save_fig(fig, fig_dir / "v2-v1-vs-v2.png")


def generate_v2_report(root: str | Path | None = None) -> dict[str, Any]:
    root_path = Path(root) if root is not None else C.ROOT
    rdir = root_path / "reports"
    fig_dir = root_path / "docs" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    pipeline = _load(rdir / "pipeline.json")
    metrics = _load(rdir / "metrics_trajectory.json")
    events = _load(rdir / "events.json")
    scaling = _load(rdir / "scaling.json")
    v1_metrics = _load(rdir / "v1_6day" / "metrics_trajectory.json")

    figs: list[str] = []
    for fn, args in [
        (plot_etl_monthly, (pipeline, fig_dir)),
        (plot_ablation, (metrics, fig_dir)),
        (plot_model_comparison, (metrics, fig_dir)),
        (plot_feature_importance_e, (metrics, fig_dir)),
        (plot_bootstrap, (metrics, fig_dir)),
        (plot_subgroups, (metrics, fig_dir)),
        (plot_regime_heatmap, (metrics, fig_dir)),
        (plot_events, (events, fig_dir)),
        (plot_scaling, (scaling, fig_dir)),
        (plot_v1_vs_v2, (v1_metrics, metrics, fig_dir)),
    ]:
        if args[0] is not None:
            name = fn(*args)
            if name:
                figs.append(name)

    # Generate docs/report.md from frozen JSON
    summary_md = (rdir / "model-summary.md").read_text(encoding="utf-8") if (rdir / "model-summary.md").is_file() else ""
    tot = (pipeline or {}).get("totals", {})
    profile = (metrics or pipeline or {}).get("profile", "unknown")
    md_lines = [
        f"# Scalable Maritime Data Fusion & Vessel Trajectory Prediction — v2 Report (`{profile}`)",
        "",
        "*Generated automatically by `src/ais/report_v2.py` from frozen JSON artifacts under `reports/`.*",
        "",
        "## Executive Overview",
        "",
        f"- **Profile:** `{profile}` ({(pipeline or {}).get('months_completed', 0)}/{(pipeline or {}).get('months_expected', 0)} months processed)",
        f"- **Raw AIS → Cleaned → 3-min Resampled:** {tot.get('raw_rows', 0):,} → {tot.get('clean_rows', 0):,} → {tot.get('resampled_rows', 0):,} rows ({tot.get('compression_vs_raw', 0)}× compression, {tot.get('parquet_mb', 0)} MB ZSTD Parquet)",
        f"- **Static Vessel Registry:** {C.STATIC_UNIQUE_VESSELS:,} unique vessels (corrected from v1 doc typo)",
        f"- **All ETL Invariants Passed:** `{tot.get('all_checks_ok', False)}`",
        "",
        "## Generated Figures",
        "",
    ]
    for f in figs:
        md_lines.append(f"![{f}](figures/{f})")
        md_lines.append("")
    if summary_md:
        md_lines += ["---", "", summary_md]
    (root_path / "docs" / "report.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # Self-contained offline HTML dashboard
    img_blocks = []
    for f in figs:
        p = fig_dir / f
        b64 = base64.b64encode(p.read_bytes()).decode("ascii")
        img_blocks.append(
            f'<div class="card"><h3>{html.escape(f)}</h3>'
            f'<img src="data:image/png;base64,{b64}" alt="{html.escape(f)}"/></div>'
        )
    dash_html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"/>
<title>Piraeus AIS v2 Dashboard ({html.escape(str(profile))})</title>
<style>
  body {{ background:#0b1120; color:#e2e8f0; font-family:system-ui,sans-serif; margin:0; padding:24px; }}
  h1,h2,h3 {{ color:#f8fafc; }}
  .meta {{ display:flex; gap:16px; flex-wrap:wrap; margin:16px 0 24px; }}
  .kpi {{ background:#111827; border:1px solid #1e293b; border-radius:10px; padding:12px 18px; min-width:180px; }}
  .kpi .v {{ font-size:1.35rem; font-weight:700; color:#38bdf8; }}
  .card {{ background:#111827; border:1px solid #1e293b; border-radius:12px; padding:16px; margin-bottom:20px; }}
  .card img {{ max-width:100%; height:auto; border-radius:6px; }}
  pre {{ background:#0f172a; padding:14px; border-radius:8px; overflow-x:auto; font-size:0.85rem; }}
</style></head><body>
<h1>Piraeus AIS v2 — Spatiotemporal Fusion & Trajectory Prediction</h1>
<p>Profile: <b>{html.escape(str(profile))}</b> · Primary metric: <b>Underway (speed &gt; 0.5 kn) Haversine MAE (km)</b></p>
<div class="meta">
  <div class="kpi"><div>Raw AIS Rows</div><div class="v">{tot.get('raw_rows', 0):,}</div></div>
  <div class="kpi"><div>Cleaned Rows</div><div class="v">{tot.get('clean_rows', 0):,}</div></div>
  <div class="kpi"><div>3-min Resampled</div><div class="v">{tot.get('resampled_rows', 0):,}</div></div>
  <div class="kpi"><div>Compression</div><div class="v">{tot.get('compression_vs_raw', 0)}×</div></div>
  <div class="kpi"><div>Parquet Size</div><div class="v">{tot.get('parquet_mb', 0)} MB</div></div>
</div>
{''.join(img_blocks)}
<div class="card"><h2>Model Summary</h2><pre>{html.escape(summary_md)}</pre></div>
</body></html>
"""
    (root_path / "docs" / "dashboard.html").write_text(dash_html, encoding="utf-8")
    print(f"[report_v2] generated {len(figs)} figures: {figs}", flush=True)
    return {"figures": figs, "profile": profile}


if __name__ == "__main__":
    generate_v2_report()
