"""CLI orchestrator for the modeling & analytics layer.

Stages (resumable, JSON artifacts under reports/):
  baselines  - stay-put and dead-reckoning baselines on July test rows
  ml         - June tuning (Ridge, LightGBM, HistGB, Spark GBT) + validation
               metrics (May->June) + final ablation on July for four ML
               families: Ridge, LightGBM, HistGB (all A..E), Spark MLlib GBT
  bootstrap  - vessel-level paired bootstrap A vs E (+ all families) + subgroup table
  dl         - MLP / GRU / LSTM / TCN, AIS-only vs context, residual vs direct
               target; May->June early stopping, May+June final fit, July test;
               seeds 42/43/44 for the core comparisons
  events     - movement-event start classification: always-no, Spark logreg,
               Spark RF, LightGBM; thresholds tuned on June, July test once
  anomalies  - error-tail ranking vs Isolation Forest and LocalOutlierFactor;
               K-means stop clusters
  scaling    - Spark vs DuckDB workload scaling (cores x rows x stages)
  summary    - human-readable reports/model-summary.md from the JSON artifacts
  all        - every stage in order, then summary

Data resolution prefers ``data/work`` over the ``data/guide`` fallback and logs
the path used. If the resolved sample path changes between runs, trajectory
results are reset so stale numbers never mix with fresh ones.

Usage:
  uv run python src/ais/run_experiments.py --stage all
  uv run python src/ais/run_experiments.py --stage ml
  uv run python src/ais/run_experiments.py --smoke --stage ml --skip-spark
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

_SRC = Path(__file__).resolve().parents[1]
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from ais import metrics as M  # noqa: E402
from ais.metrics import (  # noqa: E402
    HORIZONS, SEED, feature_source, get_feature_sets, read_json,
    resolve_data_paths, utc_now_iso, write_json,
)
from ais import models_tabular as MT  # noqa: E402
from ais import models_sequence as MS  # noqa: E402
from ais import events as EV  # noqa: E402
from ais import anomalies as AN  # noqa: E402
from ais import scaling as SC  # noqa: E402

STAGES_ALL = ["baselines", "ml", "dl", "bootstrap", "events", "anomalies",
              "scaling", "summary"]
ML_FAMILIES = ("ridge", "lightgbm", "hist_gb", "spark_gbt")
FEATURE_SET_NAMES = ("A", "B", "C", "D", "E")


def _metrics_default(data_path: str | None = None) -> dict[str, Any]:
    return {
        "protocol": {"data_path": data_path, "generated_at": utc_now_iso()},
        "baselines": [],
        "ablation": {"lightgbm": [], "spark_gbt": [], "ridge": [], "hist_gb": []},
        "validation": {"tuning": {}, "families": [], "deep_learning": [],
                       "selection": {}},
        "bootstrap": [],
        "family_bootstrap": [],
        "dl_bootstrap": [],
        "gru": [],
        "dl": [],
        "dl_tuning": {},
        "subgroups": [],
        "comparison": {"note": "", "per_horizon": []},
    }


def _load_metrics(paths: dict[str, Any], fresh: bool = False) -> dict[str, Any]:
    path = paths["reports_dir"] / "metrics_trajectory.json"
    current = str(paths["samples"])
    if fresh and path.exists():
        print("[state] --fresh: resetting metrics_trajectory.json")
        return _metrics_default(current)
    if not path.exists():
        return _metrics_default(current)
    data = read_json(path)
    prev = (data.get("protocol") or {}).get("data_path")
    if prev != current:
        print(f"[state] dataset changed ({prev} -> {current}); resetting trajectory results")
        return _metrics_default(current)
    defaults = _metrics_default(current)
    for k, v in defaults.items():
        data.setdefault(k, v)
    for k, v in defaults["ablation"].items():
        data["ablation"].setdefault(k, [])
    for k, v in defaults["validation"].items():
        data["validation"].setdefault(k, v)
    data["comparison"].setdefault("per_horizon", [])
    data.setdefault("dl_bootstrap", [])
    data.setdefault("family_bootstrap", [])
    return data


def _effective_params(metrics: dict[str, Any]) -> dict[str, Any]:
    t = (metrics.get("validation") or {}).get("tuning", {}) or {}
    lgb = dict(t.get("lightgbm", {}).get("chosen_params") or MT.LGB_PARAMS)
    hist = dict(t.get("hist_gb", {}).get("chosen_params") or MT.HISTGB_PARAMS)
    ridge_alpha = float(
        t.get("ridge", {}).get("chosen", {}).get("alpha", MT.RIDGE_PARAMS["alpha"]))
    spark = dict(MT.SPARK_GBT_PARAMS)
    if t.get("spark_gbt", {}).get("chosen"):
        spark.update({k: int(v) for k, v in t["spark_gbt"]["chosen"].items()})
    spark["seed"] = SEED
    return {"lightgbm": lgb, "hist_gb": hist,
            "ridge_alpha": ridge_alpha, "spark_gbt": spark}


def _protocol_block(df, fill_stats: dict[str, Any], meta: dict[str, Any],
                    caps: dict[str, int], metrics: dict[str, Any]) -> dict[str, Any]:
    params = _effective_params(metrics)
    rows_by_h = {}
    for h, _ in HORIZONS:
        tr_avail = int((df["month"].isin([5, 6]) & df[f"{h}_lat"].notna()).sum())
        te_avail = int(((df["month"] == 7) & df[f"{h}_lat"].notna()).sum())
        rows_by_h[h] = {
            "train_available": tr_avail,
            "test_available": te_avail,
            "train_used_lgb": min(tr_avail, caps["lgb_train"]),
            "test_used_lgb": min(te_avail, caps["lgb_test"]),
            "train_used_spark": min(tr_avail, caps["spark_train"]),
            "test_used_spark": min(te_avail, caps["spark_test"]),
            "train_used_dl": min(tr_avail, caps["dl_train"]),
            "test_used_dl": min(te_avail, caps["dl_test"]),
            "dl_tune_train_used": min(
                int(((df["month"] == 5) & df[f"{h}_lat"].notna()).sum()),
                caps["dl_tune_train"]),
            "dl_tune_val_used": min(
                int(((df["month"] == 6) & df[f"{h}_lat"].notna()).sum()),
                caps["dl_tune_val"]),
        }
    return {
        "data_path": meta["data_path"],
        "data_source": meta["data_source"],
        "train_rows": int(caps["lgb_train"]),
        "test_rows": int(caps["lgb_test"]),
        "cap": dict(caps),
        "rows_by_horizon": rows_by_h,
        "rows_loaded": int(meta["rows_loaded"]),
        "month_counts": meta["month_counts"],
        "seed": int(SEED),
        "horizons": [{"name": h, "minutes": m} for h, m in HORIZONS],
        "split": {
            "train_months": [5, 6],
            "tune_train_month": 5,
            "tune_validation_month": 6,
            "test_month": 7,
            "protocol": (
                "May trains, June validates/tunes (hyperparameter grids for "
                "Ridge/LightGBM/HistGB/Spark GBT; early stopping for DL; "
                "threshold tuning for events); final models train May+June with "
                "frozen settings and evaluate July once. July is never used for "
                "tuning, threshold, epoch or feature choice."),
        },
        "features_sets": get_feature_sets(),
        "feature_set_source": feature_source(),
        "feature_set_note": (
            "Additive per-group ablation sets (ais.config.set_features "
            "semantics): A = kinematics (13); B = A+shiptype (14); "
            "C = A+geography (15); D = A+weather (20); E = A+shiptype+"
            "geography+weather (23, union). This gives clean contrasts A vs B "
            "(vessel), A vs C (geography), A vs D (weather), A vs E (all)."),
        "fill_stats": fill_stats,
        "lgb_params": params["lightgbm"],
        "ridge_params": {"alpha": params["ridge_alpha"]},
        "histgb_params": params["hist_gb"],
        "spark_gbt_params": {**params["spark_gbt"], "lossType": "absolute",
                             "master": "local[4]", "driver_memory": "3g",
                             "shuffle_partitions": 16},
        "gru_params": {
            "window": MS.CONTEXT_WINDOW,
            "hidden": MS.DL_HIDDEN,
            "layers": MS.DL_LAYERS,
            "batch_size": MS.DL_BATCH,
            "max_epochs": MS.DL_MAX_EPOCHS,
            "mlp_max_epochs": MS.MLP_MAX_EPOCHS,
            "early_stopping_patience": MS.DL_PATIENCE,
            "tuning": "train May, early-stop on June validation, retrain May+June",
            "seeded_variants": "final phase repeated with seeds 42/43/44",
            "seed": SEED,
            "sequence_features": list(MS.SEQ_FEATURES),
            "context_features": list(MS.CONTEXT_FEATURES),
            "specs": [{"model": s["model"], "variant": s["variant"],
                       "target_mode": s["target_mode"],
                       "feature_set": s["feature_set"],
                       "seeds": list(s.get("seeds", (SEED,)))}
                      for s in MS.DL_SPECS],
        },
        "generated_at": utc_now_iso(),
    }


def _write_metrics(metrics: dict[str, Any], paths: dict[str, Any]) -> None:
    metrics["protocol"]["generated_at"] = utc_now_iso()
    write_json(paths["reports_dir"] / "metrics_trajectory.json", metrics)


# ------------------------------------------------------ selection/comparison


def _dl_aggregate(metrics: dict[str, Any]) -> list[dict[str, Any]]:
    """Aggregate DL rows across seeds: one row per (model, variant, mode, horizon)."""
    groups: dict[tuple, list[dict[str, Any]]] = {}
    for r in metrics.get("dl", []):
        key = (r["horizon"], r["model"], r["variant"], r["target_mode"])
        groups.setdefault(key, []).append(r)
    out: list[dict[str, Any]] = []
    for (horizon, model, variant, mode), rows in groups.items():
        maes = [float(r["mae"]) for r in rows]
        out.append({
            "horizon": horizon,
            "horizon_min": rows[0]["horizon_min"],
            "model": model,
            "variant": variant,
            "target_mode": mode,
            "feature_set": rows[0].get("feature_set"),
            "validation_mae": rows[0].get("validation_mae"),
            "validation_moving_mae": rows[0].get("validation_moving_mae"),
            "july_mae": round(float(np.mean(maes)), 4),
            "july_mae_std": round(float(np.std(maes)), 4),
            "july_rmse": round(float(np.mean([r["rmse"] for r in rows])), 4),
            "july_moving_mae": round(float(np.mean([r["moving_mae"] for r in rows])), 4),
            "july_berthed_mae": round(float(np.mean([r["berthed_mae"] for r in rows])), 4),
            "n": int(rows[0]["n"]),
            "train_rows": int(rows[0]["train_rows"]),
            "epochs": int(rows[0]["epochs"]),
            "seeds": sorted(int(r["seed"]) for r in rows),
            "n_seeds": len(rows),
            "seconds_mean": round(float(np.mean([r["seconds"] for r in rows])), 1),
        })
    out.sort(key=lambda r: (r["horizon_min"], r["model"], r["variant"], r["target_mode"]))
    return out


def build_comparison_rows(metrics: dict[str, Any]) -> list[dict[str, Any]]:
    """Full model comparison table per horizon (validation + July metrics)."""
    val_lookup: dict[tuple[str, str, str], float] = {}
    for r in metrics.get("validation", {}).get("families", []):
        val_lookup[(r["horizon"], r["model"], r["set"])] = float(r["mae"])
    rows: list[dict[str, Any]] = []
    for h, minutes in HORIZONS:
        h_rows: list[dict[str, Any]] = []
        for b in metrics.get("baselines", []):
            if b["horizon"] == h:
                h_rows.append({
                    "horizon": h, "horizon_min": minutes,
                    "family": "baseline", "model": b["method"], "config": "naive",
                    "validation_mae": None, "july_mae": b["mae"],
                    "july_rmse": b["rmse"], "july_moving_mae": b["moving_mae"],
                    "july_berthed_mae": b["berthed_mae"], "n": b["n"],
                    "n_seeds": 0, "source": "baselines",
                })
        for fam in ML_FAMILIES:
            for r in metrics.get("ablation", {}).get(fam, []):
                if r["horizon"] != h:
                    continue
                h_rows.append({
                    "horizon": h, "horizon_min": minutes,
                    "family": "tabular_ml", "model": fam,
                    "config": f"set {r['set']}",
                    "validation_mae": val_lookup.get((h, fam, r["set"])),
                    "july_mae": r["mae"], "july_rmse": r["rmse"],
                    "july_moving_mae": r["moving_mae"],
                    "july_berthed_mae": r["berthed_mae"], "n": r["n_test"],
                    "n_seeds": 1, "source": f"ablation.{fam}",
                    "n_features": r.get("n_features"),
                })
        for agg in _dl_aggregate(metrics):
            if agg["horizon"] != h:
                continue
            h_rows.append({
                "horizon": h, "horizon_min": minutes,
                "family": "deep_learning",
                "model": agg["model"],
                "config": f"{agg['variant']} ({agg['target_mode']})",
                "validation_mae": agg["validation_mae"],
                "july_mae": agg["july_mae"], "july_rmse": agg["july_rmse"],
                "july_moving_mae": agg["july_moving_mae"],
                "july_berthed_mae": agg["july_berthed_mae"],
                "n": agg["n"], "n_seeds": agg["n_seeds"],
                "source": "dl", "july_mae_std": agg["july_mae_std"],
            })
        h_rows.sort(key=lambda r: float(r["july_mae"]))
        for i, r in enumerate(h_rows, 1):
            r["rank_july"] = i
        rows.extend(h_rows)
    return rows


def update_validation_selection(metrics: dict[str, Any]) -> None:
    """Select the best candidate per horizon by June validation MAE."""
    val = metrics.setdefault("validation", {})
    val.setdefault("tuning", {})
    val.setdefault("families", [])
    val.setdefault("deep_learning", [])
    dl_agg = _dl_aggregate(metrics)
    abl = metrics.get("ablation", {})

    def _july_for(c: dict[str, Any]) -> dict[str, Any]:
        if c["kind"] == "tabular":
            for r in abl.get(c["model"], []):
                if r["horizon"] == c["horizon"] and r["set"] == c["set"]:
                    return {"july_mae": r["mae"], "july_moving_mae": r["moving_mae"],
                            "july_berthed_mae": r["berthed_mae"], "n": r["n_test"],
                            "n_seeds": 1}
            return {}
        for r in dl_agg:
            if (r["horizon"] == c["horizon"] and r["model"] == c["model"]
                    and r["variant"] == c["variant"]
                    and r["target_mode"] == c["target_mode"]):
                return {"july_mae": r["july_mae"],
                        "july_moving_mae": r["july_moving_mae"],
                        "july_berthed_mae": r["july_berthed_mae"],
                        "n": r["n"], "n_seeds": r["n_seeds"],
                        "july_mae_std": r["july_mae_std"]}
        return {}

    selection: dict[str, Any] = {}
    for h, minutes in HORIZONS:
        cands: list[dict[str, Any]] = []
        for r in val.get("families", []):
            if r["horizon"] != h:
                continue
            cands.append({
                "kind": "tabular", "model": r["model"], "set": r["set"],
                "variant": None, "target_mode": "residual",
                "validation_mae": float(r["mae"]),
                "validation_moving_mae": float(r["moving_mae"]),
                "horizon": h,
            })
        for e in val.get("deep_learning", []):
            if e["horizon"] != h:
                continue
            cands.append({
                "kind": "deep_learning", "model": e["model"], "set": None,
                "variant": e["variant"], "target_mode": e["target_mode"],
                "validation_mae": float(e["validation_mae"]),
                "validation_moving_mae": float(e.get("validation_moving_mae", 0.0)),
                "horizon": h,
            })
        if not cands:
            continue
        cands.sort(key=lambda c: c["validation_mae"])
        sel = cands[0]
        rup = cands[1] if len(cands) > 1 else None
        sel_info = {**sel, **_july_for(sel)}
        rup_info = ({**rup, **_july_for(rup)} if rup else None)

        def _label(c: dict[str, Any]) -> str:
            if c["kind"] == "tabular":
                return f"{c['model']} set {c['set']}"
            return f"{c['model']}/{c['variant']} ({c['target_mode']})"

        jm = sel_info.get("july_mae")
        reason = (
            f"Lowest June validation MAE ({sel['validation_mae']:.4f} km) among "
            f"{len(cands)} tuned candidates; selected before looking at July. "
            + (f"July test MAE {jm:.4f} km "
               f"(moving {sel_info.get('july_moving_mae', 0.0):.4f} km). "
               if jm is not None else "July test result pending. ")
            + (f"Runner-up: {_label(rup)} June validation "
               f"{rup['validation_mae']:.4f} km"
               + (f", July {rup_info['july_mae']:.4f} km"
                  if rup_info and rup_info.get("july_mae") is not None else "")
               + "." if rup else ""))
        selection[h] = {
            "horizon": h,
            "horizon_min": minutes,
            "criterion": "minimum June validation MAE (km), models trained on May / early-stopped on June",
            "candidates_considered": len(cands),
            "selected": sel_info,
            "runner_up": rup_info,
            "reason": reason,
        }
    val["selection"] = selection
    metrics["comparison"]["per_horizon"] = build_comparison_rows(metrics)


# --------------------------------------------------------------- trajectory


def stage_baselines(paths, caps, metrics) -> None:
    print("\n=== stage: baselines ===")
    df, fill_stats, meta = MT.load_samples(root=paths["root"])
    metrics["protocol"] = _protocol_block(df, fill_stats, meta, caps, metrics)
    rows = MT.run_baselines(df, cap_test=caps["lgb_test"])
    metrics["baselines"] = rows
    _write_metrics(metrics, paths)
    for r in rows:
        print(f"  {r['horizon']} {r['method']:>4}: mae {r['mae']:.4f} "
              f"moving {r['moving_mae']:.4f} berthed {r['berthed_mae']:.4f} "
              f"(n={r['n']})")


def stage_ml(paths, caps, metrics, skip_spark: bool = False,
             smoke: bool = False) -> None:
    print("\n=== stage: ml (tuning, validation, 4 ML families) ===")
    df, fill_stats, meta = MT.load_samples(root=paths["root"])
    metrics["protocol"] = _protocol_block(df, fill_stats, meta, caps, metrics)
    mpath = paths["reports_dir"] / "metrics_trajectory.json"
    pred_dir = paths["predictions_dir"]
    tinfo = metrics["validation"].setdefault("tuning", {})
    families = metrics["validation"].setdefault("families", [])
    ablation = metrics["ablation"]
    tune_train = 20_000 if smoke else MT.TUNE_TRAIN_CAP
    tune_val = 5_000 if smoke else MT.TUNE_VAL_CAP

    # ---------- CPU tuning (May -> June) ----------
    if any(k not in tinfo for k in ("ridge", "lightgbm", "hist_gb")):
        if "ridge" not in tinfo:
            tinfo["ridge"] = MT.tune_ridge(df, cap_train=tune_train,
                                           cap_val=tune_val, seed=SEED)
        if "lightgbm" not in tinfo:
            tinfo["lightgbm"] = MT.tune_lightgbm(df, cap_train=tune_train,
                                                 cap_val=tune_val, seed=SEED)
        if "hist_gb" not in tinfo:
            tinfo["hist_gb"] = MT.tune_histgb(df, cap_train=tune_train,
                                              cap_val=tune_val, seed=SEED)
        metrics["protocol"] = _protocol_block(df, fill_stats, meta, caps, metrics)
        _write_metrics(metrics, paths)
    params = _effective_params(metrics)

    # ---------- CPU ablations (final May+June -> July) ----------
    lgb_rows = list(ablation.get("lightgbm", []))
    ablation["lightgbm"] = lgb_rows

    def on_lgb(row):
        lgb_rows.append(row)
        ablation["lightgbm"] = lgb_rows
        _write_metrics(metrics, paths)

    rows, importances = MT.run_lightgbm_ablation(
        df, horizons=HORIZONS, cap_train=caps["lgb_train"],
        cap_test=caps["lgb_test"], seed=SEED, predictions_dir=pred_dir,
        existing_rows=lgb_rows, on_row=on_lgb, params=params["lightgbm"])
    ablation["lightgbm"] = rows
    if importances:
        old = metrics.get("feature_importance_E", {})
        old.update(importances)
        metrics["feature_importance_E"] = old
    _write_metrics(metrics, paths)

    ridge_rows = list(ablation.get("ridge", []))
    ablation["ridge"] = ridge_rows

    def on_ridge(row):
        ridge_rows.append(row)
        ablation["ridge"] = ridge_rows
        _write_metrics(metrics, paths)

    rows_r = MT.run_ridge_ablation(
        df, horizons=HORIZONS, cap_train=caps["lgb_train"],
        cap_test=caps["lgb_test"], seed=SEED, alpha=params["ridge_alpha"],
        predictions_dir=pred_dir, existing_rows=ridge_rows, on_row=on_ridge)
    ablation["ridge"] = rows_r
    _write_metrics(metrics, paths)

    hist_rows = list(ablation.get("hist_gb", []))
    ablation["hist_gb"] = hist_rows

    def on_hist(row):
        hist_rows.append(row)
        ablation["hist_gb"] = hist_rows
        _write_metrics(metrics, paths)

    rows_h = MT.run_histgb_ablation(
        df, horizons=HORIZONS, cap_train=caps["lgb_train"],
        cap_test=caps["lgb_test"], seed=SEED, params=params["hist_gb"],
        predictions_dir=pred_dir, existing_rows=hist_rows, on_row=on_hist)
    ablation["hist_gb"] = rows_h
    _write_metrics(metrics, paths)

    # ---------- sklearn validation (May -> June for family selection) ----------
    done_val = {(r["horizon"], r["model"], r["set"]) for r in families}
    missing_sk_sets = [
        s for s in FEATURE_SET_NAMES
        if any((h, m, s) not in done_val for h, _ in HORIZONS
               for m in ("ridge", "lightgbm", "hist_gb"))]
    if missing_sk_sets:
        v_train = 20_000 if smoke else MT.VAL_TRAIN_CAP
        v_val = 5_000 if smoke else MT.VAL_VAL_CAP
        val_new = MT.run_sklearn_validation(
            df, params["lightgbm"], params["ridge_alpha"], params["hist_gb"],
            sets=missing_sk_sets, cap_train=v_train, cap_val=v_val, seed=SEED)
        families[:] = [
            r for r in families
            if not (r["model"] != "spark_gbt" and r["set"] in missing_sk_sets)
        ] + val_new
        metrics["validation"]["families"] = families
        _write_metrics(metrics, paths)

    # ---------- Spark: tune once, ablation, validation (one session) ----------
    if skip_spark:
        print("[spark] skipped (--skip-spark)")
    else:
        spark_rows = list(ablation.get("spark_gbt", []))
        done_val = {(r["horizon"], r["model"], r["set"]) for r in families}
        need_spark_tune = "spark_gbt" not in tinfo
        need_spark_abl = any(
            (h, s) not in {(r["horizon"], r["set"]) for r in spark_rows}
            for h, _ in HORIZONS for s in FEATURE_SET_NAMES)
        need_spark_val = any((h, "spark_gbt", s) not in done_val
                             for h, _ in HORIZONS for s in FEATURE_SET_NAMES)
        if not (need_spark_tune or need_spark_abl or need_spark_val):
            print("[spark] all Spark results already present; skipping session")
        else:
            spark = MT.get_spark(master="local[4]", app_name="ais-ml")
            try:
                if need_spark_tune:
                    st_train = 2_000 if smoke else MT.SPARK_TUNE_TRAIN_CAP
                    st_val = 1_000 if smoke else MT.SPARK_TUNE_VAL_CAP
                    tinfo["spark_gbt"] = MT.tune_spark_gbt(
                        df, cap_train=st_train, cap_val=st_val,
                        seed=SEED, spark=spark)
                    metrics["protocol"] = _protocol_block(
                        df, fill_stats, meta, caps, metrics)
                    _write_metrics(metrics, paths)
                    params = _effective_params(metrics)
                spark_rows = list(ablation.get("spark_gbt", []))
                ablation["spark_gbt"] = spark_rows

                def on_spark(row):
                    spark_rows.append(row)
                    ablation["spark_gbt"] = spark_rows
                    _write_metrics(metrics, paths)

                rows_s = MT.run_spark_ablation(
                    df, horizons=HORIZONS, cap_train=caps["spark_train"],
                    cap_test=caps["spark_test"], seed=SEED,
                    predictions_dir=pred_dir, existing_rows=spark_rows,
                    on_row=on_spark, spark=spark, params=params["spark_gbt"])
                ablation["spark_gbt"] = rows_s
                _write_metrics(metrics, paths)

                done_val = {(r["horizon"], r["model"], r["set"]) for r in families}
                missing_sp = [
                    s for s in FEATURE_SET_NAMES
                    if any((h, "spark_gbt", s) not in done_val
                           for h, _ in HORIZONS)]
                if missing_sp:
                    sv_train = 2_000 if smoke else MT.SPARK_VAL_TRAIN_CAP
                    sv_val = 1_000 if smoke else MT.SPARK_VAL_VAL_CAP
                    sv = MT.run_spark_validation(
                        df, params["spark_gbt"], sets=missing_sp, spark=spark,
                        cap_train=sv_train, cap_val=sv_val, seed=SEED)
                    families[:] = [
                        r for r in families
                        if not (r["model"] == "spark_gbt" and r["set"] in missing_sp)
                    ] + sv
                    metrics["validation"]["families"] = families
                    _write_metrics(metrics, paths)
            finally:
                spark.stop()

    metrics["protocol"] = _protocol_block(df, fill_stats, meta, caps, metrics)
    update_validation_selection(metrics)
    _write_metrics(metrics, paths)


def _bootstrap_pair(pa: pd.DataFrame, pe: pd.DataFrame, horizon: str,
                    minutes: int, family: str) -> dict[str, Any]:
    ea = M.haversine_km(pa["pred_lat"], pa["pred_lon"], pa["fut_lat"], pa["fut_lon"])
    ee = M.haversine_km(pe["pred_lat"], pe["pred_lon"], pe["fut_lat"], pe["fut_lon"])
    moving = (pa["speed"] > M.MOVING_THRESHOLD_KN).to_numpy()
    b_all = M.vessel_bootstrap(ea, ee, pa["vessel_id"].to_numpy(), reps=2000, seed=SEED)
    b_mov = M.vessel_bootstrap(ea[moving], ee[moving],
                               pa["vessel_id"].to_numpy()[moving],
                               reps=2000, seed=SEED)
    return {
        "horizon": horizon, "horizon_min": minutes, "family": family,
        "set_a": "A", "set_e": "E",
        "basis": "moving vessels (speed > 0.5 kn), vessel-level paired bootstrap",
        "delta_km": round(b_mov["delta_km"], 4),
        "ci_low": round(b_mov["ci_low"], 4),
        "ci_high": round(b_mov["ci_high"], 4),
        "verdict": b_mov["verdict"],
        "reps": 2000, "seed": SEED,
        "n_vessels": b_mov["n_vessels"], "n_rows": b_mov["n_rows"],
        "p_e_better": round(b_mov["p_e_better"], 4),
        "all_rows": {k: (round(v, 4) if isinstance(v, float) else v)
                     for k, v in b_all.items()},
        "moving": {k: (round(v, 4) if isinstance(v, float) else v)
                   for k, v in b_mov.items()},
    }


def stage_bootstrap(paths, metrics) -> None:
    print("\n=== stage: bootstrap + subgroups ===")
    pred_dir = paths["predictions_dir"]
    boots: list[dict[str, Any]] = []
    fam_boots: list[dict[str, Any]] = []
    subgroups: list[dict[str, Any]] = []
    for h, minutes in HORIZONS:
        pa = MT.load_predictions(pred_dir, "lgb", h, "A")
        pe = MT.load_predictions(pred_dir, "lgb", h, "E")
        if len(pa) != len(pe):
            raise RuntimeError(f"{h}: A/E prediction row counts differ")
        if not ((pa["t"].to_numpy() == pe["t"].to_numpy()).all()
                and (pa["vessel_id"].to_numpy() == pe["vessel_id"].to_numpy()).all()):
            raise RuntimeError(f"{h}: A/E prediction rows are not identical")
        b = _bootstrap_pair(pa, pe, h, minutes, "lightgbm")
        boots.append(b)
        ea = M.haversine_km(pa["pred_lat"], pa["pred_lon"], pa["fut_lat"], pa["fut_lon"])
        ee = M.haversine_km(pe["pred_lat"], pe["pred_lon"], pe["fut_lat"], pe["fut_lon"])
        subgroups.extend(M.subgroup_table(pa, ea, ee, h))
        print(f"  {h} lightgbm: moving delta {b['delta_km']:+.4f} km "
              f"[{b['ci_low']:+.4f}, {b['ci_high']:+.4f}] -> {b['verdict']} "
              f"(all rows {b['all_rows']['verdict']})")
        for tag, fam in (("ridge", "ridge"), ("histgb", "hist_gb"),
                         ("spark", "spark_gbt")):
            fa = MT.prediction_paths(pred_dir, tag, h, "A")
            fe = MT.prediction_paths(pred_dir, tag, h, "E")
            if fa.exists() and fe.exists():
                xa = pd.read_parquet(fa)
                xe = pd.read_parquet(fe)
                if len(xa) == len(xe):
                    fb = _bootstrap_pair(xa, xe, h, minutes, fam)
                    fam_boots.append(fb)
                    print(f"  {h} {fam}: moving delta {fb['delta_km']:+.4f} km "
                          f"-> {fb['verdict']}")
    metrics["bootstrap"] = boots
    metrics["family_bootstrap"] = fam_boots
    metrics["subgroups"] = subgroups

    # ---- Best DL model per horizon vs tabular references (paired bootstrap) ----
    dl_boot: list[dict[str, Any]] = []
    val_fams = metrics.get("validation", {}).get("families", [])
    dl_tun = (metrics.get("validation", {}).get("deep_learning", [])
              or list((metrics.get("dl_tuning") or {}).values()))
    tag_map = {"ridge": "ridge", "lightgbm": "lgb", "hist_gb": "histgb",
               "spark_gbt": "spark"}
    dl_all = metrics.get("dl", [])
    relabel = {"E better": "DL better", "A better": "tabular better",
               "no clear gain": "no clear gain"}

    def _clean_boot(d: dict[str, Any]) -> dict[str, Any]:
        out = {k: (round(v, 4) if isinstance(v, float) else v)
               for k, v in d.items() if k != "verdict"}
        out["verdict"] = relabel.get(d["verdict"], d["verdict"])
        return out

    def _pair_boot(ref_err, dl_err, vessels, moving) -> dict[str, Any]:
        b_all = M.vessel_bootstrap(ref_err, dl_err, vessels, reps=2000, seed=SEED)
        b_mov = M.vessel_bootstrap(ref_err[moving], dl_err[moving],
                                   vessels[moving], reps=2000, seed=SEED)
        return {
            "delta_km": round(b_mov["delta_km"], 4),
            "ci_low": round(b_mov["ci_low"], 4),
            "ci_high": round(b_mov["ci_high"], 4),
            "verdict": relabel[b_mov["verdict"]],
            "basis": ("moving (speed > 0.5 kn), vessel-level paired bootstrap, "
                      "2000 resamples, seed 42; positive delta = tabular error - "
                      "DL error (positive = DL better)"),
            "moving": _clean_boot(b_mov),
            "all_rows": _clean_boot(b_all),
        }

    for h, minutes in HORIZONS:
        cand = [e for e in dl_tun if e.get("horizon") == h]
        fams_h = [r for r in val_fams
                  if r.get("horizon") == h and r.get("model") in ML_FAMILIES]
        if not cand or not fams_h:
            continue
        best_dl = min(cand, key=lambda e: float(e["validation_mae"]))
        dl_path = pred_dir / (f"dl_{best_dl['model']}_{best_dl['variant']}_"
                              f"{h}_s{SEED}.parquet")
        if not dl_path.exists():
            print(f"  [dl-bootstrap] {h}: {dl_path.name} missing; skipped")
            continue
        dl_pred_df = pd.read_parquet(dl_path)
        dl_err = dl_pred_df["err_km"].to_numpy(dtype=np.float64)
        dl_keys = dl_pred_df["vessel_id"].astype(str).to_numpy()
        dl_vessels = dl_keys
        seta = min([r for r in fams_h if r["set"] == "A"],
                   key=lambda r: float(r["mae"]))
        june_win = min(fams_h, key=lambda r: float(r["mae"]))

        dl_rows = [r for r in dl_all if r["horizon"] == h
                   and r["model"] == best_dl["model"]
                   and r["variant"] == best_dl["variant"]
                   and r["target_mode"] == best_dl["target_mode"]]
        seed42 = next((r for r in dl_rows if int(r.get("seed", -1)) == SEED), None)

        def _tab_ref(r):
            tag = tag_map[r["model"]]
            path = MT.prediction_paths(pred_dir, tag, h, r["set"])
            abl = metrics.get("ablation", {}).get(r["model"], [])
            jrow = next((x for x in abl if x["horizon"] == h
                         and x["set"] == r["set"]), None)
            info = {
                "model": r["model"], "set": r["set"], "tag": tag,
                "prediction_path": str(path),
                "validation_mae": r["mae"],
                "validation_moving_mae": r.get("moving_mae"),
                "july_mae": jrow["mae"] if jrow else None,
                "july_moving_mae": jrow["moving_mae"] if jrow else None,
            }
            return info, path

        def _compare(ref_path: Path) -> dict[str, Any]:
            ref_df = pd.read_parquet(ref_path)
            if len(ref_df) != len(dl_pred_df):
                raise RuntimeError(f"{h}: DL/{ref_path.name} row counts differ")
            if not ((ref_df["t"].to_numpy() == dl_pred_df["t"].to_numpy()).all()
                    and (ref_df["vessel_id"].astype(str).to_numpy() == dl_keys).all()):
                raise RuntimeError(f"{h}: DL/{ref_path.name} rows not identical")
            ref_err = M.haversine_km(ref_df["pred_lat"], ref_df["pred_lon"],
                                     ref_df["fut_lat"], ref_df["fut_lon"])
            moving = (ref_df["speed"] > M.MOVING_THRESHOLD_KN).to_numpy()
            vessels = ref_df["vessel_id"].astype(str).to_numpy()
            res = _pair_boot(ref_err, dl_err, vessels, moving)
            res["n"] = int(len(ref_df))
            res["moving_n"] = int(moving.sum())
            return res

        seta_info, seta_path = _tab_ref(seta)
        win_info, win_path = _tab_ref(june_win)
        vs_seta = _compare(seta_path)
        if str(win_path) == str(seta_path):
            vs_win = dict(vs_seta)
        else:
            vs_win = _compare(win_path)
        row = {
            "horizon": h,
            "horizon_min": minutes,
            "dl_model": best_dl["model"],
            "dl_variant": best_dl["variant"],
            "dl_target_mode": best_dl["target_mode"],
            "dl_feature_set": best_dl.get("feature_set"),
            "dl_validation_mae": best_dl["validation_mae"],
            "dl_july_mae_mean_seeds": round(
                float(np.mean([r["mae"] for r in dl_rows])), 4) if dl_rows else None,
            "dl_july_mae_seed42": seed42["mae"] if seed42 else None,
            "dl_seeds": sorted(int(r["seed"]) for r in dl_rows),
            "dl_epochs": best_dl.get("best_epoch"),
            "tabular_set_a": seta_info,
            "tabular_june_winner": win_info,
            "tabular_june_winner_is_set_a": (
                june_win["model"] == seta["model"]
                and june_win["set"] == seta["set"]),
            "vs_tabular_set_a": vs_seta,
            "vs_tabular_june_winner": vs_win,
            "bootstrap_predictions_seed": SEED,
        }
        dl_boot.append(row)
        print(f"  {h} DL best {best_dl['model']}/{best_dl['variant']} "
              f"({best_dl['target_mode']}) vs {seta['model']}/{seta['set']}: "
              f"delta {vs_seta['delta_km']:+.4f} km "
              f"[{vs_seta['ci_low']:+.4f}, {vs_seta['ci_high']:+.4f}] "
              f"-> {vs_seta['verdict']} (moving); all rows "
              f"{vs_seta['all_rows']['verdict']}")
    metrics["dl_bootstrap"] = dl_boot
    _write_metrics(metrics, paths)


# ------------------------------------------------------------------- DL


def _gru_contract_rows(dl_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for r in dl_rows:
        if (r.get("model") == "gru" and r.get("variant") in ("ais_only", "context")
                and int(r.get("seed", SEED)) == SEED):
            out.append(dict(r))
    return out


def _sync_dl_views(metrics: dict[str, Any], tuning: dict[str, Any]) -> None:
    metrics["dl_tuning"] = tuning
    metrics["gru"] = _gru_contract_rows(metrics.get("dl", []))
    metrics["validation"]["deep_learning"] = sorted(
        [dict(v) for v in tuning.values()],
        key=lambda e: (e["horizon_min"], e["model"], e["variant"], e["target_mode"]))


def stage_dl(paths, caps, metrics, smoke: bool = False,
             epochs_override: int | None = None) -> None:
    print("\n=== stage: dl (MLP / GRU / LSTM / TCN) ===")
    df, fill_stats, meta = MT.load_samples(root=paths["root"])
    metrics["protocol"] = _protocol_block(df, fill_stats, meta, caps, metrics)
    rows = list(metrics.get("dl", []))
    if not rows and metrics.get("gru"):
        rows = list(metrics["gru"])
    tuning = dict(metrics.get("dl_tuning", {}))
    if smoke:
        tune_train, tune_val, cap_train, cap_test = 20_000, 5_000, 20_000, 5_000
        max_epochs, mlp_epochs = 2, 2
    else:
        tune_train, tune_val = MS.DL_TUNE_TRAIN_CAP, MS.DL_TUNE_VAL_CAP
        cap_train, cap_test = MS.DL_TRAIN_CAP, MS.DL_TEST_CAP
        max_epochs, mlp_epochs = MS.DL_MAX_EPOCHS, MS.MLP_MAX_EPOCHS
    if epochs_override is not None:
        max_epochs = int(epochs_override)
        mlp_epochs = int(epochs_override)
    metrics["dl"] = rows

    def on_row(row):
        rows.append(row)
        metrics["dl"] = rows
        metrics["gru"] = _gru_contract_rows(rows)
        _write_metrics(metrics, paths)

    def on_tuning(tun):
        _sync_dl_views(metrics, tun)
        _write_metrics(metrics, paths)

    new_rows, new_tuning = MS.run_dl_stage(
        df, horizons=HORIZONS, tune_train_cap=tune_train,
        tune_val_cap=tune_val, cap_train=cap_train, cap_test=cap_test,
        max_epochs=max_epochs, mlp_max_epochs=mlp_epochs, seed=SEED,
        existing_rows=rows, existing_tuning=tuning,
        on_row=on_row, on_tuning=on_tuning, root=paths["root"],
        predictions_dir=paths["predictions_dir"])
    metrics["dl"] = new_rows
    _sync_dl_views(metrics, new_tuning)
    update_validation_selection(metrics)
    _write_metrics(metrics, paths)


# ------------------------------------------------------------------- events


def stage_events(paths) -> dict[str, Any]:
    print("\n=== stage: events ===")
    out_path = paths["reports_dir"] / "events.json"
    existing = None
    if out_path.exists():
        try:
            existing = read_json(out_path)
        except Exception:
            existing = None

    def on_state(state):
        write_json(out_path, state)

    state = EV.run_events_stage(root=paths["root"], existing=existing,
                                on_state=on_state)
    write_json(out_path, state)
    print(f"  census event starts: {state['census']['event_starts']}")
    for r in state.get("models", []):
        print(f"  {r['class']:>15} {r['model']:>9}: P {r['precision']:.3f} "
              f"R {r['recall']:.3f} F1 {r['f1']:.3f} PR-AUC {r['pr_auc']:.4f} "
              f"(prev {r['prevalence']:.4f})")
    print(f"  macro F1: {state.get('macro_f1')}")
    return state


# ---------------------------------------------------------------- anomalies


def stage_anomalies(paths) -> dict[str, Any]:
    print("\n=== stage: anomalies ===")
    report = AN.run_anomalies_stage(
        root=paths["root"],
        metrics_path=paths["reports_dir"] / "metrics_trajectory.json",
        predictions_dir=paths["predictions_dir"])
    write_json(paths["reports_dir"] / "anomalies.json", report)
    print(f"  scored {report['messages_scored']} July messages; "
          f"top-{report['top_error_tail']['n']} tail with err >= "
          f"{report['top_error_tail']['err_min_km']} km")
    for name, m in report.get("methods", {}).items():
        print(f"  {name}: flagged {m['n_flagged']}, overlap "
              f"{m['overlap_top_with_tail']} ({m['overlap_pct_of_tail']}%), "
              f"enrichment {m['enrichment']}x")
    print(f"  selected: {report.get('selected_method')} "
          f"(LOF/IF Jaccard {report.get('lof_if_jaccard_pct')}%)")
    cl = report["clustering"]
    print(f"  stop points {cl['stop_points']}, silhouette {cl['silhouette_by_k']}, "
          f"best k={cl['best_k']} ({cl['best_silhouette']})")
    return report


# ------------------------------------------------------------------ scaling


def stage_scaling(paths, smoke: bool = False) -> dict[str, Any]:
    print("\n=== stage: scaling (Spark vs DuckDB) ===")
    if smoke:
        report = SC.run_scaling_stage(root=paths["root"], sizes=[20_000, 50_000],
                                      cores_list=[1, 2], reps=1)
    else:
        report = SC.run_scaling_stage(root=paths["root"])
    write_json(paths["reports_dir"] / "scaling.json", report)
    print(f"  {len(report['results'])} measurements written; "
          f"total {report['total_seconds']}s")
    return report


# ------------------------------------------------------------------ summary


def _fmt(x: Any, nd: int = 3) -> str:
    if x is None:
        return "-"
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, int):
        return f"{x:,}"
    if isinstance(x, float):
        return f"{x:,.{nd}f}"
    return str(x)


def _table(headers: list[str], rows: list[list[Any]]) -> str:
    out = ["| " + " | ".join(headers) + " |",
           "|" + "|".join(["---"] * len(headers)) + "|"]
    for r in rows:
        out.append("| " + " | ".join(v if isinstance(v, str) else _fmt(v)
                                     for v in r) + " |")
    return "\n".join(out)


def _ml_table(rows: list[dict[str, Any]]) -> str:
    return _table(
        ["Horizon (min)", "Set", "Feat.", "n train", "n test", "MAE (km)",
         "RMSE (km)", "MAE moving", "MAE berthed"],
        [[r["horizon_min"], r["set"], r["n_features"], r["n_train"], r["n_test"],
          r["mae"], r["rmse"], r["moving_mae"], r["berthed_mae"]]
         for r in sorted(rows, key=lambda x: (x["horizon_min"], x["set"]))])


def _mean(a: Sequence[float]) -> float:
    return float(np.mean(a)) if len(a) else 0.0


def build_summary(root: str | Path | None = None) -> Path:
    """Render reports/model-summary.md strictly from the JSON artifacts."""
    paths = resolve_data_paths(root)
    rdir = paths["reports_dir"]
    mpath = rdir / "metrics_trajectory.json"
    metrics = read_json(mpath) if mpath.exists() else {}
    events = read_json(rdir / "events.json") if (rdir / "events.json").exists() else {}
    anomalies = read_json(rdir / "anomalies.json") if (rdir / "anomalies.json").exists() else {}
    scaling = read_json(rdir / "scaling.json") if (rdir / "scaling.json").exists() else {}

    proto = metrics.get("protocol", {})
    baselines = metrics.get("baselines", [])
    ablation = metrics.get("ablation", {}) or {}
    lgb = ablation.get("lightgbm", [])
    spark = ablation.get("spark_gbt", [])
    ridge = ablation.get("ridge", [])
    histgb = ablation.get("hist_gb", [])
    validation = metrics.get("validation", {}) or {}
    tuning = validation.get("tuning", {}) or {}
    val_families = validation.get("families", [])
    val_selection = validation.get("selection", {}) or {}
    boots = metrics.get("bootstrap", [])
    fam_boots = metrics.get("family_bootstrap", [])
    dl_rows = metrics.get("dl", [])
    dl_agg = _dl_aggregate(metrics)
    dl_boot = metrics.get("dl_bootstrap", [])
    subgroups = metrics.get("subgroups", [])
    feature_sets = proto.get("features_sets") or get_feature_sets()
    comparison_rows = build_comparison_rows(metrics)

    L: list[str] = []
    L.append("# Modeling & Analytics Summary: Does Context Beat AIS Kinematics?")
    L.append("")
    L.append("Generated from the JSON artifacts under `reports/` "
             "(`metrics_trajectory.json`, `events.json`, `anomalies.json`, "
             f"`scaling.json`) on {proto.get('generated_at', utc_now_iso())}.")
    L.append("")

    # 1 Protocol
    L.append("## 1. Protocol and data")
    L.append("")
    L.append(f"- **Data path used**: `{proto.get('data_path', 'n/a')}` "
             f"(source: {proto.get('data_source', 'n/a')})")
    split = proto.get("split", {})
    L.append(f"- **Split**: {split.get('protocol', 'May/Jun/Jul split')} "
             f"(seed {proto.get('seed', SEED)}).")
    cap = proto.get("cap", {})
    L.append(f"- **Caps (identical rows across feature sets)**: LightGBM / Ridge / "
             f"HistGB train={_fmt(cap.get('lgb_train'))}, "
             f"test={_fmt(cap.get('lgb_test'))}; Spark GBT "
             f"train={_fmt(cap.get('spark_train'))}, "
             f"test={_fmt(cap.get('spark_test'))}; DL May-tune "
             f"train={_fmt(cap.get('dl_tune_train'))}, "
             f"val={_fmt(cap.get('dl_tune_val'))}, final "
             f"train={_fmt(cap.get('dl_train'))}, "
             f"test={_fmt(cap.get('dl_test'))}.")
    L.append(f"- **Feature sets**: additive per-group ablation "
             f"(source: {proto.get('feature_set_source', feature_source())}): "
             "A = kinematics (13); B = A + shiptype (14); C = A + geography (15: "
             "distance to harbour, territorial waters); D = A + weather (20: "
             "tmp_c, wspd, ugrd, vgrd, rh, prmsl, apcp); E = A + shiptype + "
             "geography + weather (23, union). Clean contrasts: A vs B "
             "(vessel), A vs C (geography), A vs D (weather), A vs E (all).")
    L.append("- **Fill rules**: medians fitted on May rows only, applied to all "
             "rows; shiptype missing -> -1; territorial waters -> int8. "
             f"May fit rows: {_fmt((proto.get('fill_stats') or {}).get('fit_rows'))}.")
    L.append("")
    L.append(_table(["Set", "n", "Features"],
                    [[name, len(feature_sets[name]), ", ".join(feature_sets[name])]
                     for name in ("A", "B", "C", "D", "E") if name in feature_sets]))
    L.append("")
    if proto.get("rows_by_horizon"):
        L.append(_table(
            ["Horizon", "Train avail.", "Test avail.", "ML train/test",
             "Spark train/test", "DL tune train/val", "DL train/test"],
            [[h, v["train_available"], v["test_available"],
              f"{v['train_used_lgb']:,}/{v['test_used_lgb']:,}",
              f"{v['train_used_spark']:,}/{v['test_used_spark']:,}",
              f"{v['dl_tune_train_used']:,}/{v['dl_tune_val_used']:,}",
              f"{v['train_used_dl']:,}/{v['test_used_dl']:,}"]
             for h, v in proto["rows_by_horizon"].items()]))
        L.append("")

    # 2 Baselines
    L.append("## 2. Baselines (July test rows, identical cap)")
    L.append("")
    if baselines:
        L.append(_table(
            ["Horizon (min)", "Method", "n", "MAE all (km)", "RMSE (km)",
             "MAE moving (km)", "MAE berthed (km)"],
            [[r["horizon_min"], r["method"], r["n"], r["mae"], r["rmse"],
              r["moving_mae"], r["berthed_mae"]] for r in baselines]))
    else:
        L.append("_No baseline rows found._")
    L.append("")

    # 3 Tuning and validation
    L.append("## 3. June validation: tuning and model selection")
    L.append("")
    L.append("All hyperparameters below were tuned on June validation with models "
             "trained on May only; July was never used for tuning, early stopping "
             "or threshold choice.")
    L.append("")
    if tuning:
        tr_rows = []
        for key in ("ridge", "lightgbm", "hist_gb", "spark_gbt"):
            t = tuning.get(key)
            if not t:
                continue
            grid = "; ".join(
                ", ".join(f"{k}={v}" for k, v in g.items()
                          if k not in ("val_mae", "val_rmse", "seconds"))
                + f" -> {g['val_mae']:.4f}"
                for g in t.get("grid", []))
            tr_rows.append([t.get("model", key),
                            f"{t.get('feature_set')} / {t.get('horizon')}",
                            f"{t.get('train_rows', 0):,}/{t.get('val_rows', 0):,}",
                            str(t.get("chosen")), t.get("chosen_val_mae"), grid])
        if tr_rows:
            L.append(_table(
                ["Family", "Set / horizon", "May/June rows", "Chosen",
                 "June MAE (km)", "Grid (candidate -> June MAE)"], tr_rows))
            L.append("")
    if val_families:
        L.append("### June validation metrics by family and set (May-trained)")
        L.append("")
        L.append(_table(
            ["Horizon (min)", "Family", "Set", "n train", "n val", "MAE (km)",
             "RMSE (km)", "MAE moving", "MAE berthed"],
            [[r["horizon_min"], r["model"], r["set"], r["n_train"], r["n_val"],
              r["mae"], r["rmse"], r["moving_mae"], r["berthed_mae"]]
             for r in sorted(val_families,
                             key=lambda x: (x["horizon_min"], x["model"], x["set"]))]))
        L.append("")
    dl_tuning = validation.get("deep_learning", [])
    if dl_tuning:
        L.append("### June validation metrics for DL variants (May-trained, early-stopped)")
        L.append("")
        L.append(_table(
            ["Horizon (min)", "Model", "Variant", "Target", "Best epoch",
             "June MAE (km)", "June moving MAE", "Val loss"],
            [[e["horizon_min"], e["model"], e["variant"], e["target_mode"],
              e["best_epoch"], e["validation_mae"],
              e["validation_moving_mae"], e["val_loss"]]
             for e in dl_tuning]))
        L.append("")
    if val_selection:
        L.append("### Selected best model per horizon (criterion: lowest June validation MAE)")
        L.append("")
        srows = []
        for h, _ in HORIZONS:
            s = val_selection.get(h)
            if not s:
                continue
            sel = s.get("selected", {})
            rup = s.get("runner_up") or {}
            srows.append([
                s["horizon_min"],
                f"{sel.get('model')}" + (f" set {sel.get('set')}" if sel.get("set")
                                         else f" {sel.get('variant')} ({sel.get('target_mode')})"),
                sel.get("validation_mae"), sel.get("july_mae"),
                sel.get("july_moving_mae"),
                (f"{rup.get('model')}"
                 + (f" set {rup.get('set')}" if rup.get("set")
                    else f" {rup.get('variant')} ({rup.get('target_mode')})")
                 + f" ({rup.get('validation_mae'):.4f})") if rup else "-",
            ])
        if srows:
            L.append(_table(
                ["Horizon (min)", "Selected (June best)", "June MAE (km)",
                 "July MAE (km)", "July moving MAE", "Runner-up (June MAE)"],
                srows))
            L.append("")
            for h, _ in HORIZONS:
                s = val_selection.get(h)
                if s:
                    L.append(f"- {s['reason']}")
            L.append("")

    # 4 ML family ablations
    L.append("## 4. Tabular ML families: July test ablation")
    L.append("")
    L.append("All families predict the DR correction (north/east km), reconstruct "
             "position as DR + correction and are scored with haversine error on "
             "identical July rows per horizon. Feature sets are additive: B adds "
             "only shiptype to A, C adds only geography, D adds only weather, and "
             "E is the union of all context groups.")
    L.append("")
    L.append("### 4.1 LightGBM")
    L.append("")
    L.append(_ml_table(lgb) if lgb else "_No LightGBM rows found._")
    L.append("")
    L.append("### 4.2 Ridge (linear baseline, standardized features)")
    L.append("")
    L.append(_ml_table(ridge) if ridge else "_No Ridge rows found._")
    L.append("")
    L.append("### 4.3 HistGradientBoosting (sklearn)")
    L.append("")
    L.append(_ml_table(histgb) if histgb else "_No HistGB rows found._")
    L.append("")
    L.append("### 4.4 Spark MLlib GBTRegressor")
    L.append("")
    sp = proto.get("spark_gbt_params", {})
    L.append(f"Frozen settings: {sp}")
    L.append("")
    L.append(_ml_table(spark) if spark else "_No Spark GBT rows found._")
    L.append("")

    # 5 Full comparison per horizon
    L.append("## 5. Full comparison table per horizon (July test; sorted by July MAE)")
    L.append("")
    if comparison_rows:
        for h, minutes in HORIZONS:
            rows = [r for r in comparison_rows if r["horizon"] == h]
            if not rows:
                continue
            L.append(f"### {minutes} min ({h})")
            L.append("")
            L.append(_table(
                ["Rank", "Family", "Model", "Config", "June val MAE",
                 "July MAE", "July RMSE", "July moving MAE", "July berthed MAE",
                 "n", "Seeds"],
                [[r["rank_july"], r["family"], r["model"], r["config"],
                  r.get("validation_mae"), r["july_mae"], r["july_rmse"],
                  r["july_moving_mae"], r["july_berthed_mae"], r["n"],
                  r["n_seeds"]] for r in rows]))
            L.append("")
    else:
        L.append("_No comparison rows found._")
        L.append("")

    # 6 Bootstrap & subgroups
    L.append("## 6. Is the context gain real? Paired bootstrap and subgroups")
    L.append("")
    L.append("Vessel-level paired bootstrap (2000 vessel resamples, seed 42) of "
             "error(A) - error(E) on moving July rows (speed > 0.5 kn); positive "
             "delta means E is better. All-row results and A-vs-E bootstrap for "
             "the other tabular families are included.")
    L.append("")
    if boots:
        L.append(_table(
            ["Horizon (min)", "Moving delta (km)", "95% CI moving",
             "Verdict (moving)", "All-rows delta (km)", "95% CI all rows",
             "Verdict (all rows)"],
            [[b["horizon_min"], b["delta_km"],
              f"[{b['ci_low']:+.4f}, {b['ci_high']:+.4f}]", b["verdict"],
              (b.get("all_rows") or {}).get("delta_km"),
              f"[{(b.get('all_rows') or {}).get('ci_low', 0):+.4f}, "
              f"{(b.get('all_rows') or {}).get('ci_high', 0):+.4f}]",
              (b.get("all_rows") or {}).get("verdict")] for b in boots]))
        L.append("")
    else:
        L.append("_No bootstrap rows found._")
        L.append("")
    if fam_boots:
        L.append("### A-vs-E bootstrap for every tabular family (moving vessels)")
        L.append("")
        L.append(_table(
            ["Horizon (min)", "Family", "Delta (km)", "95% CI", "Verdict"],
            [[b["horizon_min"], b["family"], b["delta_km"],
              f"[{b['ci_low']:+.4f}, {b['ci_high']:+.4f}]", b["verdict"]]
             for b in fam_boots]))
        L.append("")
    if subgroups:
        L.append("### Subgroup breakdown, set A vs set E (LightGBM)")
        L.append("")
        for h, minutes in HORIZONS:
            rows = [r for r in subgroups if r["horizon"] == h]
            if not rows:
                continue
            L.append(f"#### {minutes} min ({h})")
            L.append("")
            L.append(_table(
                ["Group", "n", "MAE A (km)", "MAE E (km)", "Delta % (E vs A)"],
                [[r["group"], r["n"], r["mae_a"], r["mae_e"], r["delta_pct"]]
                 for r in rows]))
            L.append("")
        L.append("Gains confined to one small group are leads, not conclusions.")
        L.append("")

    # 7 DL
    L.append("## 7. Deep learning: MLP / GRU / LSTM / TCN")
    L.append("")
    L.append("DL models predict either the DR residual or (``direct``) the future "
             "displacement from the current position; June validation early-stops "
             "epochs, May+June final fits evaluate July once. AIS-only and "
             "context-augmented models are matched on both target modes "
             "(``ais_only`` vs ``context`` for residual; ``ais_only_direct`` vs "
             "``context_direct`` for direct), so context effects are not "
             "confounded with target-mode effects. All matched variants were "
             "repeated with seeds 42/43/44 (mean ± std reported across seeds); "
             "LSTM is single-seed (documented).")
    L.append("")
    if dl_agg:
        L.append(_table(
            ["Horizon (min)", "Model", "Variant", "Target", "Feat. set",
             "Seeds", "June val MAE", "July MAE (mean ± std)", "July RMSE",
             "July moving", "July berthed", "Epochs", "Train rows"],
            [[a["horizon_min"], a["model"], a["variant"], a["target_mode"],
              a["feature_set"],
              a["n_seeds"], a["validation_mae"],
              f"{a['july_mae']:.4f} ± {a['july_mae_std']:.4f}",
              a["july_rmse"], a["july_moving_mae"], a["july_berthed_mae"],
              a["epochs"], a["train_rows"]]
             for a in dl_agg]))
        L.append("")
        # Matched target-mode context comparison (context vs ais_only)
        L.append("### Matched target-mode context comparison (context vs ais_only)")
        L.append("")
        match_rows = []
        for h, minutes in HORIZONS:
            for model in ("gru", "mlp"):
                for mode, ais_v, ctx_v in (
                    ("residual", "ais_only", "context"),
                    ("direct", "ais_only_direct", "context_direct"),
                ):
                    aa = [a for a in dl_agg if a["horizon"] == h
                          and a["model"] == model and a["variant"] == ais_v
                          and a["target_mode"] == mode]
                    cc = [a for a in dl_agg if a["horizon"] == h
                          and a["model"] == model and a["variant"] == ctx_v
                          and a["target_mode"] == mode]
                    if aa and cc:
                        a0, c0 = aa[0], cc[0]
                        match_rows.append([
                            minutes, model, mode,
                            f"{a0['july_mae']:.4f} ± {a0['july_mae_std']:.4f}",
                            f"{c0['july_mae']:.4f} ± {c0['july_mae_std']:.4f}",
                            round(100.0 * (1.0 - c0["july_mae"] / a0["july_mae"]), 1),
                            f"{a0['n_seeds']}/{c0['n_seeds']}",
                        ])
        if match_rows:
            L.append(_table(
                ["Horizon (min)", "Model", "Target mode",
                 "ais_only July MAE (mean ± std)", "context July MAE (mean ± std)",
                 "Context gain %", "Seeds ais/ctx"], match_rows))
            L.append("")
            L.append("Context gain % = 100 * (1 - context_MAE / ais_only_MAE), "
                     "matched on target mode and July rows; positive means context "
                     "helps. This is the confound-free test of whether shiptype + "
                     "harbour distance/territorial-waters context improves on AIS "
                     "inputs alone.")
            L.append("")

        # Direct vs residual comparison (matched feature side)
        L.append("### Direct future-position vs DR-residual target (matched features)")
        L.append("")
        cmp_rows = []
        for h, minutes in HORIZONS:
            for model in ("gru", "mlp"):
                for side, res_v, dir_v in (
                    ("ais_only", "ais_only", "ais_only_direct"),
                    ("context", "context", "context_direct"),
                ):
                    res = [a for a in dl_agg if a["horizon"] == h
                           and a["model"] == model and a["variant"] == res_v
                           and a["target_mode"] == "residual"]
                    dirr = [a for a in dl_agg if a["horizon"] == h
                            and a["model"] == model and a["variant"] == dir_v
                            and a["target_mode"] == "direct"]
                    if res and dirr:
                        r0, d0 = res[0], dirr[0]
                        cmp_rows.append([
                            minutes, model, side,
                            f"{r0['july_mae']:.4f}",
                            f"{d0['july_mae']:.4f}",
                            round(100.0 * (1.0 - d0["july_mae"] / r0["july_mae"]), 1),
                        ])
        if cmp_rows:
            L.append(_table(
                ["Horizon (min)", "Model", "Feature side", "Residual MAE (km)",
                 "Direct MAE (km)", "Delta direct vs residual %"], cmp_rows))
            L.append("")
            L.append("Delta % = 100 * (1 - direct_MAE / residual_MAE); positive "
                     "means the direct future-position target is better.")
            L.append("")
        # Seed variance table
        seed_rows = [r for r in dl_rows if len([x for x in dl_rows
                                               if x["horizon"] == r["horizon"]
                                               and x["model"] == r["model"]
                                               and x["variant"] == r["variant"]
                                               and x["target_mode"] == r["target_mode"]]) > 1]
        if seed_rows:
            L.append("### Seed variance for repeated DL variants (July MAE km)")
            L.append("")
            L.append(_table(
                ["Horizon (min)", "Model", "Variant", "Target", "Seed",
                 "July MAE", "July moving MAE", "Epochs", "Seconds"],
                [[r["horizon_min"], r["model"], r["variant"], r["target_mode"],
                  r["seed"], r["mae"], r["moving_mae"], r["epochs"], r["seconds"]]
                 for r in sorted(seed_rows, key=lambda x: (x["horizon_min"], x["model"],
                                                           x["variant"], x["seed"]))]))
            L.append("")
        # Paired DL-vs-tabular bootstrap (best DL per horizon)
        if dl_boot:
            L.append("### Paired bootstrap: best DL model vs tabular references (moving July rows)")
            L.append("")
            L.append("Best DL per horizon = lowest June validation MAE among DL "
                     "variants; paired with the best tabular set-A model by June "
                     "validation and with the June-selected tabular winner on "
                     "identical July rows (150k cap). Bootstrap uses the matched "
                     "seed-42 DL prediction table (2000 vessel resamples, seed "
                     "42); delta = tabular error - DL error, so a positive delta "
                     "means the DL model is better. Moving rows have speed > "
                     "0.5 kn; the July MAE column shows the mean across seeds "
                     "with seed 42 in parentheses.")
            L.append("")
            b_rows = []
            for b in dl_boot:
                d = b["vs_tabular_set_a"]
                dw = b["vs_tabular_june_winner"]
                dl_label = (f"{b['dl_model']}/{b['dl_variant']} "
                            f"({b['dl_target_mode']})")
                ref_label = (f"{b['tabular_set_a']['model']} set "
                             f"{b['tabular_set_a']['set']}")
                win_label = (f"{b['tabular_june_winner']['model']} set "
                             f"{b['tabular_june_winner']['set']}")
                b_rows.append([
                    b["horizon_min"], dl_label, b["dl_validation_mae"],
                    f"{b['dl_july_mae_mean_seeds']:.4f} "
                    f"({b['dl_july_mae_seed42']:.4f})",
                    f"{ref_label} ({b['tabular_set_a']['july_mae']:.4f})",
                    f"{d['delta_km']:+.4f} [{d['ci_low']:+.4f}, {d['ci_high']:+.4f}] "
                    f"{d['verdict']}",
                    (win_label + " (same)" if b["tabular_june_winner_is_set_a"]
                     else win_label),
                    f"{dw['delta_km']:+.4f} [{dw['ci_low']:+.4f}, {dw['ci_high']:+.4f}] "
                    f"{dw['verdict']}",
                    f"{d['all_rows']['delta_km']:+.4f} {d['all_rows']['verdict']}",
                ])
            L.append(_table(
                ["Horizon (min)", "Best DL (June val)", "DL June val",
                 "DL July MAE mean (seed42)", "Tabular set-A ref (July MAE)",
                 "DL vs set-A moving delta [CI] verdict",
                 "June tabular winner", "DL vs winner moving delta [CI] verdict",
                 "DL vs set-A all-rows delta verdict"], b_rows))
            L.append("")
    else:
        L.append("_No DL rows found._")
        L.append("")

    # 8 Events
    L.append("## 8. Movement-event start classification")
    L.append("")
    if events:
        L.append(f"GAP: {events.get('gap_note', EV.GAP_NOTE)}")
        L.append("")
        census = events.get("census", {}).get("full_annotations", {})
        L.append("Annotation census: " + ", ".join(
            f"{k} {v:,}" for k, v in census.items()) + ".")
        L.append("")
        L.append(f"Counts: {events.get('counts')}. Thresholds tuned on June "
                 f"validation (May-trained model), final May+June models tested "
                 f"on July only once.")
        L.append("")
        L.append(_table(
            ["Class", "Model", "Prevalence", "Threshold", "Precision", "Recall",
             "F1", "PR-AUC", "PR-AUC baseline", "F1@0.5"],
            [[r["class"], r["model"], r["prevalence"],
              r.get("threshold") if r.get("threshold") is not None else "-",
              r["precision"], r["recall"], r["f1"], r["pr_auc"],
              r["pr_auc_baseline"], r.get("f1_at_0_5", "-")]
             for r in events.get("models", [])]))
        L.append("")
        L.append(f"Macro-F1 by model: {events.get('macro_f1')}. Always-no "
                 f"baseline scores F1 = 0 and PR-AUC = prevalence.")
        L.append("")
        if events.get("best_by_class"):
            L.append("Best learned model per class by PR-AUC: "
                     + ", ".join(f"{k}: {v['model']} ({v['pr_auc']:.4f} vs prev "
                                 f"{v['prevalence']:.4f})"
                                 for k, v in events["best_by_class"].items()) + ".")
            L.append("")
        L.append(events.get("notes", ""))
    else:
        L.append("_No events report found._")
    L.append("")

    # 9 Anomalies
    L.append("## 9. Anomalies and stop-point clustering (July test)")
    L.append("")
    if anomalies:
        L.append(f"- **Scored prediction model**: {anomalies.get('model')} "
                 f"({_fmt(anomalies.get('messages_scored'))} July messages)")
        tail = anomalies.get("top_error_tail", {})
        L.append(f"- **Top error tail**: {_fmt(tail.get('n'))} messages with "
                 f"error >= {tail.get('err_min_km')} km")
        methods = anomalies.get("methods", {})
        if methods:
            L.append("")
            L.append(_table(
                ["Detector", "Params", "Flagged", "Overlap with tail",
                 "Share of tail %", "Enrichment x"],
                [[name, str(m.get("params")), m.get("n_flagged"),
                  m.get("overlap_top_with_tail"), m.get("overlap_pct_of_tail"),
                  m.get("enrichment")] for name, m in methods.items()]))
            L.append("")
            L.append(f"IF vs LOF overlap: {anomalies.get('lof_overlap_with_if')} "
                     f"rows ({anomalies.get('lof_if_jaccard_pct')}% Jaccard).")
        else:
            iso = anomalies.get("isolation_forest", {})
            L.append(f"- **Isolation Forest**: contamination {iso.get('contamination')}, "
                     f"flagged {_fmt(iso.get('n_flagged'))} messages; overlap "
                     f"{anomalies.get('overlap_top_with_if')} "
                     f"({anomalies.get('overlap_pct_of_tail')}% of tail), "
                     f"enrichment {anomalies.get('enrichment')}x")
        L.append(f"- **Selected unsupervised detector**: "
                 f"{anomalies.get('selected_method')}")
        if anomalies.get("selection_reasoning"):
            L.append(f"- **Reasoning**: {anomalies['selection_reasoning']}")
        pf = anomalies.get("plausible_flags", {})
        L.append(f"- **Top-30 plausibility**: "
                 f"{pf.get('n_with_implied_speed_gt_60kn')} with implied speed > 60 kn, "
                 f"{pf.get('n_near_harbour_lt_3km')} within 3 km of a harbour, "
                 f"{pf.get('n_with_speed_gt_0_5')} moving; "
                 f"IF flags {pf.get('n_if_flagged_in_top30', '-')}/30, "
                 f"LOF flags {pf.get('n_lof_flagged_in_top30', '-')}/30")
        cl = anomalies.get("clustering", {})
        L.append(f"- **Stop points (speed < 0.5 kn)**: {_fmt(cl.get('stop_points'))}; "
                 f"K-means on standardized lat/lon, silhouette by k: "
                 f"{cl.get('silhouette_by_k')}; best k = {cl.get('best_k')} "
                 f"(silhouette {cl.get('best_silhouette')})")
        L.append("")
        insp = anomalies.get("inspection_30", [])
        if insp:
            L.append("Five worst-ranked cases for hand inspection (full table "
                     "of 30 in `reports/anomalies.json`):")
            L.append("")
            L.append(_table(
                ["Time (UTC)", "Vessel", "Type", "Speed (kn)", "Error (km)",
                 "Moved (km)", "Implied (kn)", "dt_prev (s)", "Harbour km",
                 "IF", "LOF"],
                [[r.get("time_utc", ""), r.get("vessel_id", ""),
                  r.get("shiptype", ""), r.get("speed", ""), r.get("err_km", ""),
                  r.get("moved_km", ""), r.get("implied_kn", ""),
                  r.get("dt_prev", ""), r.get("dist_nearest_harbour_km", ""),
                  r.get("if_flag", ""), r.get("lof_flag", "")]
                 for r in insp[:5]]))
    else:
        L.append("_No anomalies report found._")
    L.append("")

    # 10 Scaling
    L.append("## 10. Spark vs DuckDB workload scaling")
    L.append("")
    if scaling:
        res = scaling.get("results", [])
        rows = scaling.get("dataset_rows", [])
        engines = [("duckdb", "DuckDB threads"), ("spark", "Spark local[N]")]
        L.append(f"Workload: {scaling.get('workload')}")
        L.append("")
        for eng, label in engines:
            L.append(f"### {label} (median of {scaling.get('repetitions')} reps, seconds)")
            L.append("")
            table_rows = []
            for m in rows:
                for cores in sorted({r["cores"] for r in res if r["engine"] == eng}):
                    entry = {"rows": m, "cores": cores}
                    for st in ("count", "filter", "groupby"):
                        match = [r for r in res if r["engine"] == eng
                                 and r["rows"] == m and r["cores"] == cores
                                 and r["stage"] == st]
                        entry[st] = match[0]["seconds"] if match else None
                    table_rows.append([m, cores, entry["count"], entry["filter"],
                                       entry["groupby"]])
            if table_rows:
                L.append(_table(["Rows", "Cores/threads", "count (s)",
                                 "filter (s)", "groupby (s)"], table_rows))
                L.append("")
        if scaling.get("session_start_seconds"):
            L.append("Spark session startup overhead (excluded from query times): "
                     + ", ".join(f"{k}: {v}s" for k, v in
                                 scaling["session_start_seconds"].items()) + ".")
            L.append("")
        L.append(scaling.get("notes", ""))
    else:
        L.append("_No scaling report found._")
    L.append("")

    # 11 Context-group discussion
    def _get(rows, **kw):
        for r in rows:
            if all(r.get(k) == v for k, v in kw.items()):
                return r
        return None

    def _delta(rows, h, set_name, key="mae"):
        a = _get(rows, horizon=h, set="A")
        g = _get(rows, horizon=h, set=set_name)
        if not (a and g) or not a.get(key):
            return None
        return 100.0 * (1.0 - float(g[key]) / float(a[key]))

    L.append("## 11. Context-group discussion: does each group help or hurt?")
    L.append("")
    L.append("Additive sets isolate one group at a time: B vs A = vessel type "
             "(shiptype), C vs A = geography (harbour distance, territorial "
             "waters), D vs A = weather (7 GFS fields), E vs A = all context "
             "together. Each cell is the July MAE change vs A, "
             "`100 * (1 - MAE_group / MAE_A)` (positive = group reduces error, "
             "negative = group hurts), shown as all-rows / moving vessels.")
    L.append("")
    fam_map = (("LightGBM", lgb), ("Ridge", ridge), ("HistGB", histgb),
               ("Spark GBT", spark))
    group_rows = []
    for fam_label, rows in fam_map:
        if not rows:
            continue
        for h, minutes in HORIZONS:
            a = _get(rows, horizon=h, set="A")
            if not a:
                continue
            cells = [minutes, fam_label, f"{a['mae']:.4f}"]
            for st in ("B", "C", "D", "E"):
                da = _delta(rows, h, st, "mae")
                dm = _delta(rows, h, st, "moving_mae")
                cells.append("-" if da is None else
                             f"{da:+.1f}% / {dm:+.1f}%")
            group_rows.append(cells)
    if group_rows:
        L.append(_table(
            ["Horizon (min)", "Family", "A MAE (km)",
             "Vessel +shiptype B (all/moving)", "Geography +C (all/moving)",
             "Weather +D (all/moving)", "All context E (all/moving)"],
            group_rows))
        L.append("")
    for grp, label in (
        ("B", "Vessel type (+shiptype, B vs A)"),
        ("C", "Geography (harbour distance + territorial waters, C vs A)"),
        ("D", "Weather (tmp_c, wind, rh, prmsl, apcp, D vs A)"),
        ("E", "All context (E vs A)"),
    ):
        parts = []
        best = None
        for fam_label, rows in fam_map:
            if not rows:
                continue
            das = [d for h, _ in HORIZONS
                   if (d := _delta(rows, h, grp, "mae")) is not None]
            dms = [d for h, _ in HORIZONS
                   if (d := _delta(rows, h, grp, "moving_mae")) is not None]
            if not das:
                continue
            parts.append(f"{fam_label}: all-rows {_mean(das):+.1f}%, "
                         f"moving {_mean(dms):+.1f}%")
            for h, minutes in HORIZONS:
                da = _delta(rows, h, grp, "mae")
                dm = _delta(rows, h, grp, "moving_mae")
                if da is not None and (best is None or da > best[0]):
                    best = (da, fam_label, minutes, dm)
        if not parts:
            continue
        txt = (f"- **{label}** — mean change vs A over horizons: "
               + "; ".join(parts) + ".")
        if best is not None:
            txt += (f" Largest all-row gain: {best[1]} {best[2]} min "
                    f"({best[0]:+.1f}% all rows, {best[3]:+.1f}% moving).")
        L.append(txt)
    L.append("")
    L.append("How to read this: a positive mean means the single added group "
             "helps on average across horizons for that family; a negative mean "
             "means it hurts. Moving-vessel deltas describe ships under way, "
             "while all-row deltas are dominated by berthed messages (about 73% "
             "of rows), where weather/geography features perturb already small "
             "near-zero-error predictions. The paired A-vs-E bootstrap in "
             "section 6 is the confirmatory test for the all-context contrast.")
    L.append("")

    # 12 Conclusions
    L.append("## 12. Conclusions")
    L.append("")
    conclusions = []

    # Baselines vs models per horizon
    for h, minutes in HORIZONS:
        dr = _get(baselines, horizon=h, method="dr")
        stay = _get(baselines, horizon=h, method="stay")
        if not (dr and lgb):
            continue
        a = _get(lgb, horizon=h, set="A")
        e = _get(lgb, horizon=h, set="E")
        if a and e:
            imp_a = 100.0 * (1.0 - a["moving_mae"] / dr["moving_mae"])
            imp_e = 100.0 * (1.0 - e["moving_mae"] / dr["moving_mae"])
            gain = 100.0 * (1.0 - e["moving_mae"] / a["moving_mae"])
            conclusions.append(
                f"- **{minutes} min moving**: stay {stay['moving_mae']:.3f} km, "
                f"DR {dr['moving_mae']:.3f} km; LightGBM A {a['moving_mae']:.3f} km "
                f"(-{imp_a:.1f}% vs DR), E {e['moving_mae']:.3f} km "
                f"(-{imp_e:.1f}% vs DR); E vs A {gain:+.1f}%.")

    # Best family per horizon from July + validation selection
    for h, minutes in HORIZONS:
        s = val_selection.get(h)
        if s:
            sel = s.get("selected", {})
            label = (f"{sel.get('model')} set {sel.get('set')}"
                     if sel.get("set") else
                     f"{sel.get('model')}/{sel.get('variant')} ({sel.get('target_mode')})")
            conclusions.append(
                f"- **{minutes} min validation selection**: {label} had the lowest "
                f"June validation MAE ({sel.get('validation_mae', 0):.4f} km); "
                f"July MAE {sel.get('july_mae', float('nan')):.4f} km, moving "
                f"{sel.get('july_moving_mae', float('nan')):.4f} km.")
        rows_h = [r for r in comparison_rows if r["horizon"] == h
                  and r["family"] != "baseline"]
        if rows_h:
            best = rows_h[0]
            conclusions.append(
                f"- **{minutes} min July best overall**: {best['model']} "
                f"{best['config']} at {best['july_mae']:.4f} km MAE "
                f"(moving {best['july_moving_mae']:.4f} km).")

    # Context ablation across families
    for fam, rows in (("LightGBM", lgb), ("Ridge", ridge), ("HistGB", histgb),
                      ("Spark GBT", spark)):
        if not rows:
            continue
        for h, minutes in HORIZONS:
            a = _get(rows, horizon=h, set="A")
            e = _get(rows, horizon=h, set="E")
            if a and e:
                gain = 100.0 * (1.0 - e["mae"] / a["mae"])
                gain_m = 100.0 * (1.0 - e["moving_mae"] / a["moving_mae"])
                conclusions.append(
                    f"- **{fam} {minutes} min E vs A**: all-row MAE "
                    f"{a['mae']:.4f} -> {e['mae']:.4f} km ({gain:+.1f}%), moving "
                    f"{a['moving_mae']:.4f} -> {e['moving_mae']:.4f} km "
                    f"({gain_m:+.1f}%).")

    # Bootstrap
    for h, minutes in HORIZONS:
        b = _get(boots, horizon=h)
        if b:
            allb = b.get("all_rows") or {}
            conclusions.append(
                f"- **Bootstrap {minutes} min (LightGBM A vs E)**: moving verdict "
                f"**{b['verdict']}** (delta {b['delta_km']:+.4f} km, 95% CI "
                f"[{b['ci_low']:+.4f}, {b['ci_high']:+.4f}]); all rows "
                f"**{allb.get('verdict', 'n/a')}** "
                f"(delta {allb.get('delta_km', 0):+.4f} km).")

    # DL context vs ais_only, matched on target mode; direct vs residual matched
    for h, minutes in HORIZONS:
        for model in ("gru", "mlp"):
            for mode, ais_v, ctx_v in (
                ("residual", "ais_only", "context"),
                ("direct", "ais_only_direct", "context_direct"),
            ):
                aa = _get(dl_agg, horizon=h, model=model, variant=ais_v,
                          target_mode=mode)
                cc = _get(dl_agg, horizon=h, model=model, variant=ctx_v,
                          target_mode=mode)
                if aa and cc:
                    conclusions.append(
                        f"- **{model.upper()} {minutes} min ({mode}, matched)**: "
                        f"ais_only {aa['july_mae']:.4f} ± {aa['july_mae_std']:.4f} km "
                        f"vs context {cc['july_mae']:.4f} ± {cc['july_mae_std']:.4f} km "
                        f"-> context gain "
                        f"{100.0 * (1.0 - cc['july_mae'] / aa['july_mae']):+.1f}% "
                        f"({cc['n_seeds']} seeds).")
            for side, res_v, dir_v in (
                ("ais_only", "ais_only", "ais_only_direct"),
                ("context", "context", "context_direct"),
            ):
                rr = _get(dl_agg, horizon=h, model=model, variant=res_v,
                          target_mode="residual")
                dd = _get(dl_agg, horizon=h, model=model, variant=dir_v,
                          target_mode="direct")
                if rr and dd:
                    conclusions.append(
                        f"- **{model.upper()} {minutes} min direct vs residual "
                        f"({side})**: residual {rr['july_mae']:.4f} km vs direct "
                        f"{dd['july_mae']:.4f} km "
                        f"({100.0 * (1.0 - dd['july_mae'] / rr['july_mae']):+.1f}% "
                        f"direct vs residual).")
        lstm = _get(dl_agg, horizon=h, model="lstm", variant="context")
        tcn = _get(dl_agg, horizon=h, model="tcn", variant="context")
        gc = _get(dl_agg, horizon=h, model="gru", variant="context")
        if lstm and tcn:
            conclusions.append(
                f"- **Alternative sequence archs {minutes} min**: LSTM context "
                f"{lstm['july_mae']:.4f} km, TCN context {tcn['july_mae']:.4f} km "
                f"(GRU context {gc['july_mae'] if gc else float('nan'):.4f} km).")
    for b in dl_boot:
        d = b["vs_tabular_set_a"]
        dw = b["vs_tabular_june_winner"]
        allv = d["all_rows"]
        conclusions.append(
            f"- **DL vs tabular bootstrap {b['horizon_min']} min**: best DL "
            f"{b['dl_model']}/{b['dl_variant']} ({b['dl_target_mode']}) July "
            f"{b['dl_july_mae_mean_seeds']:.4f} km vs "
            f"{b['tabular_set_a']['model']} set {b['tabular_set_a']['set']} "
            f"{b['tabular_set_a']['july_mae']:.4f} km: moving delta "
            f"{d['delta_km']:+.4f} km [{d['ci_low']:+.4f}, {d['ci_high']:+.4f}] "
            f"-> **{d['verdict']}**; all rows **{allv['verdict']}** "
            f"(delta {allv['delta_km']:+.4f} km). vs June tabular winner: "
            + ("same model" if b["tabular_june_winner_is_set_a"]
               else f"{b['tabular_june_winner']['model']} set "
                    f"{b['tabular_june_winner']['set']}")
            + f" -> moving **{dw['verdict']}**.")

    # Events
    if events and events.get("models"):
        learned = [r for r in events["models"] if r["model"] != "always_no"]
        best_lift = max(float(r["pr_auc"]) - float(r["pr_auc_baseline"])
                        for r in learned)
        conclusions.append(
            f"- **Events**: best PR-AUC lift over prevalence is {best_lift:+.4f} "
            f"across {len(learned)} learned model/class combinations; macro-F1 "
            f"{events.get('macro_f1')}. "
            + ("The pre-event kinematic/context window does not rank event starts "
               "meaningfully better than prevalence (honest null result)."
               if best_lift < 0.02 else
               "Some ranking lift over prevalence is present; see table."))
    # Anomalies
    if anomalies:
        methods = anomalies.get("methods", {})
        mstr = "; ".join(f"{k}: enrichment {v.get('enrichment')}x, "
                         f"{v.get('overlap_pct_of_tail')}% of tail"
                         for k, v in methods.items())
        conclusions.append(
            f"- **Anomalies**: {mstr}; selected detector "
            f"{anomalies.get('selected_method')}. Best stop-cluster "
            f"k={anomalies.get('clustering', {}).get('best_k')} "
            f"(silhouette {anomalies.get('clustering', {}).get('best_silhouette')}).")
    # Scaling
    if scaling and scaling.get("results"):
        def _best(engine, stage, cores=8, rows=None):
            rl = [r for r in scaling["results"] if r["engine"] == engine
                  and r["stage"] == stage and r["cores"] == cores]
            if rows is not None:
                rl = [r for r in rl if r["rows"] == rows]
            return min((r["seconds"] for r in rl), default=None)
        max_rows = max(scaling.get("dataset_rows", [0]))
        conclusions.append(
            f"- **Scaling ({max_rows:,} rows, 8 threads/local[8])**: DuckDB "
            f"count/filter/groupby = {_best('duckdb', 'count', rows=max_rows)}/"
            f"{_best('duckdb', 'filter', rows=max_rows)}/"
            f"{_best('duckdb', 'groupby', rows=max_rows)} s; Spark = "
            f"{_best('spark', 'count', rows=max_rows)}/"
            f"{_best('spark', 'filter', rows=max_rows)}/"
            f"{_best('spark', 'groupby', rows=max_rows)} s "
            f"(Spark session startup excluded and reported separately).")
    if proto.get("data_source") == "data/guide":
        conclusions.append(
            "- **Data note**: these numbers were produced on the prebuilt "
            "`data/guide` fallback because fresh `data/work` artifacts were not "
            "available; rerun `--stage all` once data/work is ready.")
    L.extend(conclusions if conclusions else ["_Not enough artifacts for conclusions._"])
    L.append("")

    # Update comparison block in metrics JSON
    if mpath.exists() and metrics:
        metrics.setdefault("comparison", {})["note"] = " ".join(
            c.replace("- **", "").replace("**", "").strip() for c in conclusions)
        metrics["comparison"]["per_horizon"] = comparison_rows
        metrics["comparison"]["generated_at"] = utc_now_iso()
        write_json(mpath, metrics)

    out = rdir / "model-summary.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(L) + "\n")
    print(f"[summary] wrote {out}")
    return out


# --------------------------------------------------------------------- CLI


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", default="all",
                    choices=["all", "baselines", "ml", "bootstrap", "dl",
                             "events", "anomalies", "scaling", "summary"])
    ap.add_argument("--root", default=None, help="project root override")
    ap.add_argument("--smoke", action="store_true",
                    help="small caps/timings for a quick code validation run")
    ap.add_argument("--skip-spark", action="store_true",
                    help="skip Spark work in the ml stage")
    ap.add_argument("--fresh", action="store_true",
                    help="ignore existing reports and recompute from scratch")
    ap.add_argument("--lgb-train-cap", type=int, default=None)
    ap.add_argument("--lgb-test-cap", type=int, default=None)
    ap.add_argument("--spark-train-cap", type=int, default=None)
    ap.add_argument("--spark-test-cap", type=int, default=None)
    ap.add_argument("--dl-train-cap", type=int, default=None)
    ap.add_argument("--dl-test-cap", type=int, default=None)
    ap.add_argument("--dl-epochs", type=int, default=None)
    args = ap.parse_args()

    paths = resolve_data_paths(args.root)
    paths["reports_dir"].mkdir(parents=True, exist_ok=True)
    M.log_data_paths(paths)

    caps = {
        "lgb_train": MT.LGB_TRAIN_CAP, "lgb_test": MT.LGB_TEST_CAP,
        "spark_train": MT.SPARK_TRAIN_CAP, "spark_test": MT.SPARK_TEST_CAP,
        "dl_tune_train": MS.DL_TUNE_TRAIN_CAP,
        "dl_tune_val": MS.DL_TUNE_VAL_CAP,
        "dl_train": MS.DL_TRAIN_CAP, "dl_test": MS.DL_TEST_CAP,
    }
    if args.smoke:
        caps = {"lgb_train": 20_000, "lgb_test": 5_000,
                "spark_train": 2_000, "spark_test": 1_000,
                "dl_tune_train": 20_000, "dl_tune_val": 5_000,
                "dl_train": 20_000, "dl_test": 5_000}
    overrides = {"lgb_train": args.lgb_train_cap, "lgb_test": args.lgb_test_cap,
                 "spark_train": args.spark_train_cap,
                 "spark_test": args.spark_test_cap,
                 "dl_train": args.dl_train_cap, "dl_test": args.dl_test_cap}
    for k, v in overrides.items():
        if v is not None:
            caps[k] = int(v)

    stages = STAGES_ALL if args.stage == "all" else [args.stage]
    t_start = time.perf_counter()
    if any(s in ("baselines", "ml", "bootstrap", "dl") for s in stages):
        metrics = _load_metrics(paths, fresh=args.fresh)
    else:
        metrics = None

    for stage in stages:
        t0 = time.perf_counter()
        if stage == "baselines":
            stage_baselines(paths, caps, metrics)
        elif stage == "ml":
            stage_ml(paths, caps, metrics, skip_spark=args.skip_spark,
                     smoke=args.smoke)
        elif stage == "bootstrap":
            stage_bootstrap(paths, metrics)
        elif stage == "dl":
            stage_dl(paths, caps, metrics, smoke=args.smoke,
                     epochs_override=args.dl_epochs)
        elif stage == "events":
            if args.fresh:
                ep = paths["reports_dir"] / "events.json"
                if ep.exists():
                    ep.unlink()
            stage_events(paths)
        elif stage == "anomalies":
            stage_anomalies(paths)
        elif stage == "scaling":
            stage_scaling(paths, smoke=args.smoke)
        elif stage == "summary":
            build_summary(paths["root"])
        print(f"[stage {stage}] done in {time.perf_counter() - t0:.1f}s")
    print(f"\nAll requested stages done in {time.perf_counter() - t_start:.1f}s")


if __name__ == "__main__":
    main()
