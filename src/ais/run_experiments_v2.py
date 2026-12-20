"""v2 Experiment orchestrator for multi-season / multi-year Piraeus AIS.

Stages (resumable, writes frozen v2 JSON artifacts to ``reports/``):
  baselines  - Stay-Put and Fixed Dead Reckoning on untouched uniform test windows
  ml         - LightGBM L1 full ladder (A..E_nowx x 15/30/60m) + adaptive-vs-uniform
               at 60m E; Spark MLlib GBTRegressor (A and E only x 15/30/60m)
  dl         - Slaughter-style FusionGRU (A..E_nowx x 15/30/60m, seed 42;
               seeds 42/43/44 on 60m A & E) + MLPControl (A & E x 15/30/60m),
               pure fp32 training with fp64 Haversine loss
  bootstrap  - Vessel-level paired bootstrap CIs (underway primary + all rows),
               subgroups (shiptype, season, wind, harbour/island, seen/unseen),
               and Slaughter Fig. 9 error-regime matrix
  events     - Strict future movement-event classification (t+60s, t+600s]
               for Spark LR/RF + LightGBM (A vs E)
  scaling    - Real per-month Spark ETL scaling + Spark vs DuckDB query bench
  summary    - Generate reports/model-summary.md from v2 JSON artifacts
  all        - Run every stage in sequence (never Spark + PyTorch simultaneously)

Usage:
    PYTHONPATH=src uv run python -m ais.run_experiments_v2 --profile dev_local --stage all
    PYTHONPATH=src uv run python -m ais.run_experiments_v2 --profile full_16m --stage all
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

_SRC = Path(__file__).resolve().parents[1]
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from ais import config as C  # noqa: E402
from ais import metrics as M  # noqa: E402
from ais import models_tabular as MT  # noqa: E402
from ais import models_sequence as MS  # noqa: E402
from ais import events as EV  # noqa: E402
from ais import scaling as SC  # noqa: E402

STAGES_V2 = ("baselines", "ml", "dl", "bootstrap", "events", "scaling", "summary")


def _default_metrics(profile: str) -> dict[str, Any]:
    prof = C.PROFILES[profile]
    return {
        "version": "v2",
        "profile": profile,
        "protocol": {
            "primary_metric": "Underway vessels (speed > 0.5 kn) Haversine MAE (km)",
            "secondary_metrics": "All-rows MAE/RMSE and Berthed (speed <= 0.5 kn) MAE",
            "target": "DR residual (res_north_km, res_east_km); L1 proxy for trees, fp64 Haversine loss for DL",
            "grid": {
                "segment_gap_s": C.SEGMENT_GAP_S_V2,
                "resample_step_s": C.RESAMPLE_STEP_S,
                "max_interp_gap_s": C.MAX_INTERP_GAP_S,
                "history_steps": C.HISTORY_STEPS,
                "horizon_steps": C.HORIZON_STEPS,
                "test_stride_steps": C.TEST_STRIDE_STEPS,
                "local_tz": C.LOCAL_TZ,
            },
            "split": {k: [f"{y}-{m:02d}" for y, m in v] for k, v in prof.items()},
            "feature_sets": {k: C.set_features_v2(k) for k in C.FEATURE_SET_NAMES_V2},
            "categorical_cols": list(C.CATEGORICAL_COLS_V2),
            "adaptive_keep_rates": dict(C.ADAPTIVE_KEEP_RATES),
            "seed": C.SEED,
            "generated_at": M.utc_now_iso(),
        },
        "baselines": [],
        "ablation": {"lightgbm": [], "spark_gbt": []},
        "adaptive_vs_uniform": [],
        "feature_importance_E": {},
        "dl": [],
        "bootstrap": [],
        "dl_vs_lgb_bootstrap": [],
        "subgroups": [],
        "regime_matrix": [],
        "data_counts": {},
    }


def _load_or_init_metrics(reports_dir: Path, profile: str, fresh: bool = False) -> dict[str, Any]:
    path = reports_dir / "metrics_trajectory.json"
    if not fresh and path.is_file():
        data = M.read_json(path)
        if data.get("version") == "v2" and data.get("profile") == profile:
            dflt = _default_metrics(profile)
            for k, v in dflt.items():
                data.setdefault(k, v)
            data["ablation"].setdefault("lightgbm", [])
            data["ablation"].setdefault("spark_gbt", [])
            return data
    return _default_metrics(profile)


def _save_metrics(reports_dir: Path, metrics: dict[str, Any]) -> None:
    metrics["protocol"]["updated_at"] = M.utc_now_iso()
    M.write_json(reports_dir / "metrics_trajectory.json", metrics)


def _seen_vessels_set(root: Path, profile: str) -> set[str]:
    base = root / "data" / "work_v2" / "resampled"
    seen: set[str] = set()
    for yr, mo in C.PROFILES[profile]["train"] + C.PROFILES[profile]["val"]:
        p = base / f"year={yr}" / f"month={mo:02d}"
        if p.is_dir():
            df = pd.read_parquet(p, columns=["vessel_id"])
            seen.update(df["vessel_id"].astype(str).unique().tolist())
    return seen


def stage_baselines(root: Path, reports_dir: Path, profile: str, metrics: dict[str, Any]) -> None:
    print(f"\n=== [v2] baselines ({profile}) ===", flush=True)
    rows: list[dict[str, Any]] = []
    for h, minutes in C.HORIZONS_V2:
        tr, va, te, info = MT.load_resampled_split(
            profile=profile, root=root, horizon=h, adaptive_train=True,
            test_stride=C.TEST_STRIDE_STEPS,
        )
        metrics["data_counts"][h] = {
            "train_adaptive_rows": int(len(tr)),
            "val_rows": int(len(va)),
            "test_rows": int(len(te)),
            "test_underway_rows": int((te["speed"] > 0.5).sum()),
            "test_berthed_rows": int((te["speed"] <= 0.5).sum()),
        }
        b_rows = MT.run_baselines_v2(te, horizon=h, minutes=minutes)
        rows.extend(b_rows)
        for r in b_rows:
            print(
                f"  {h} {r['method']:>4}: underway={r['moving_mae']:.4f} "
                f"all={r['mae']:.4f} berthed={r['berthed_mae']:.4f} (n={r['n']:,})",
                flush=True,
            )
    metrics["baselines"] = rows
    _save_metrics(reports_dir, metrics)


def stage_ml(
    root: Path,
    reports_dir: Path,
    pred_dir: Path,
    profile: str,
    metrics: dict[str, Any],
    skip_spark: bool = False,
) -> None:
    print(f"\n=== [v2] ml: LightGBM (A..E_nowx) + Adaptive-vs-Uniform + Spark GBT (A, E) ({profile}) ===", flush=True)
    lgb_cap = 400_000 if profile == "dev_local" else 1_500_000
    spark_cap = 150_000 if profile == "dev_local" else 250_000

    # LightGBM full ladder
    lgb_done = {(r["horizon"], r["set"]) for r in metrics["ablation"].get("lightgbm", [])}
    for h, minutes in C.HORIZONS_V2:
        pending_sets = [s for s in C.FEATURE_SET_NAMES_V2 if (h, s) not in lgb_done]
        need_avu = (h == "p3600") and not metrics.get("adaptive_vs_uniform")
        if not pending_sets and not need_avu:
            continue
        tr, va, te, info = MT.load_resampled_split(
            profile=profile, root=root, horizon=h, adaptive_train=True,
            test_stride=C.TEST_STRIDE_STEPS, max_train_rows=lgb_cap,
        )
        if pending_sets:
            new_rows, imp_e = MT.run_lightgbm_v2(
                tr, va, te, horizon=h, minutes=minutes,
                sets=pending_sets, predictions_dir=pred_dir, tag="lgb_v2", seed=C.SEED,
            )
            metrics["ablation"]["lightgbm"].extend(new_rows)
            if imp_e:
                metrics["feature_importance_E"].update(imp_e)
            _save_metrics(reports_dir, metrics)
        if need_avu:
            tr_raw_u, va_u, te_u, _ = MT.load_resampled_split(
                profile=profile, root=root, horizon="p3600", adaptive_train=False,
                test_stride=C.TEST_STRIDE_STEPS, max_train_rows=lgb_cap,
            )
            avu_rows = MT.run_adaptive_vs_uniform_lgb(
                tr_raw_u, va_u, te_u, horizon="p3600", minutes=60, seed=C.SEED,
            )
            metrics["adaptive_vs_uniform"] = avu_rows
            _save_metrics(reports_dir, metrics)
            del tr_raw_u, va_u, te_u
        del tr, va, te

    # Spark MLlib GBTRegressor (A and E only)
    if skip_spark:
        print("[spark_v2] skipped (--skip-spark)", flush=True)
        return
    sp_done = {(r["horizon"], r["set"]) for r in metrics["ablation"].get("spark_gbt", [])}
    sp_pending_h = [
        (h, m, [s for s in ("A", "E") if (h, s) not in sp_done])
        for h, m in C.HORIZONS_V2
    ]
    sp_pending_h = [(h, m, ss) for h, m, ss in sp_pending_h if ss]
    if not sp_pending_h:
        return

    from ais.data_pipeline import get_spark_v2

    spark = get_spark_v2("ais-v2-mllib", master="local[8]", driver_memory="4g")
    try:
        for h, minutes, ss in sp_pending_h:
            tr, va, te, _ = MT.load_resampled_split(
                profile=profile, root=root, horizon=h, adaptive_train=True,
                test_stride=C.TEST_STRIDE_STEPS, max_train_rows=spark_cap,
            )
            sp_rows = MT.run_spark_gbt_v2(
                spark, tr, te, horizon=h, minutes=minutes, sets=ss,
                predictions_dir=pred_dir, cap_train=spark_cap, seed=C.SEED,
            )
            metrics["ablation"]["spark_gbt"].extend(sp_rows)
            _save_metrics(reports_dir, metrics)
            del tr, va, te
    finally:
        spark.stop()


def stage_dl(
    root: Path,
    reports_dir: Path,
    pred_dir: Path,
    profile: str,
    metrics: dict[str, Any],
) -> None:
    print(f"\n=== [v2] dl: FusionGRU (A..E_nowx) + MLPControl (A, E) pure fp32 + fp64 Haversine ({profile}) ===", flush=True)
    max_tr = 350_000 if profile == "dev_local" else 1_000_000
    epochs = 12 if profile == "dev_local" else 15

    for h, minutes in C.HORIZONS_V2:
        specs: list[tuple[str, str, int]] = []
        for s in C.FEATURE_SET_NAMES_V2:
            specs.append(("gru", s, C.SEED))
        # Multi-seed repeats strictly on 60m A and E
        if h == "p3600":
            for s in ("A", "E"):
                for sd in (43, 44):
                    specs.append(("gru", s, sd))
        # Single-step MLP control on A and E
        for s in ("A", "E"):
            specs.append(("mlp", s, C.SEED))

        def _on_row(row):
            metrics["dl"].append(row)
            _save_metrics(reports_dir, metrics)

        MS.run_dl_v2_horizon(
            profile=profile,
            horizon=h,
            minutes=minutes,
            specs=specs,
            root=root,
            predictions_dir=pred_dir,
            epochs=epochs,
            patience=3,
            batch_size=2048,
            max_train_rows=max_tr,
            existing_rows=metrics["dl"],
            on_row=_on_row,
            verbose=True,
        )


def _pair_boot_v2(pa: pd.DataFrame, pe: pd.DataFrame, horizon: str, minutes: int,
                  family: str, label_a: str, label_e: str) -> dict[str, Any]:
    ea = pa["err_km"].to_numpy(dtype=np.float64)
    ee = pe["err_km"].to_numpy(dtype=np.float64)
    vessels = pa["vessel_id"].astype(str).to_numpy()
    moving = (pa["speed"] > 0.5).to_numpy()
    b_mov = M.vessel_bootstrap(ea[moving], ee[moving], vessels[moving], reps=2000, seed=C.SEED)
    b_all = M.vessel_bootstrap(ea, ee, vessels, reps=2000, seed=C.SEED)

    def _relabel(v: str) -> str:
        return v.replace("E better", f"{label_e} better").replace("A better", f"{label_a} better")

    return {
        "horizon": horizon,
        "horizon_min": minutes,
        "family": family,
        "contrast": f"{label_a} vs {label_e}",
        "delta_km_underway": round(b_mov["delta_km"], 4),
        "ci_low_underway": round(b_mov["ci_low"], 4),
        "ci_high_underway": round(b_mov["ci_high"], 4),
        "verdict_underway": _relabel(b_mov["verdict"]),
        "n_vessels_underway": int(b_mov["n_vessels"]),
        "n_rows_underway": int(b_mov["n_rows"]),
        "delta_km_all": round(b_all["delta_km"], 4),
        "ci_low_all": round(b_all["ci_low"], 4),
        "ci_high_all": round(b_all["ci_high"], 4),
        "verdict_all": _relabel(b_all["verdict"]),
    }


def stage_bootstrap(root: Path, reports_dir: Path, pred_dir: Path, profile: str, metrics: dict[str, Any]) -> None:
    print(f"\n=== [v2] bootstrap, subgroups & Fig. 9 regime matrix ({profile}) ===", flush=True)
    boots: list[dict[str, Any]] = []
    dl_vs_lgb: list[dict[str, Any]] = []
    subgroups: list[dict[str, Any]] = []
    seen = _seen_vessels_set(root, profile)

    for h, minutes in C.HORIZONS_V2:
        pa_path = pred_dir / f"lgb_v2_{h}_A.parquet"
        if not pa_path.exists():
            continue
        pa = pd.read_parquet(pa_path).sort_values(["segment_id", "t"]).reset_index(drop=True)
        for s_cmp in ("A_T", "B", "C", "D", "E_nowx", "E"):
            pc_path = pred_dir / f"lgb_v2_{h}_{s_cmp}.parquet"
            if not pc_path.exists():
                continue
            pc = pd.read_parquet(pc_path).sort_values(["segment_id", "t"]).reset_index(drop=True)
            if len(pa) == len(pc):
                boots.append(_pair_boot_v2(pa, pc, h, minutes, "lightgbm", "A", s_cmp))
                if s_cmp == "E":
                    subgroups.extend(
                        M.subgroup_table_v2(
                            pa, pa["err_km"].to_numpy(), pc["err_km"].to_numpy(),
                            horizon=h, seen_vessels=seen, min_n=100,
                        )
                    )
        # GRU A vs E
        ga_p = pred_dir / f"dl_v2_gru_{h}_A_s42.parquet"
        ge_p = pred_dir / f"dl_v2_gru_{h}_E_s42.parquet"
        if ga_p.exists() and ge_p.exists():
            ga = pd.read_parquet(ga_p).sort_values(["segment_id", "t"]).reset_index(drop=True)
            ge = pd.read_parquet(ge_p).sort_values(["segment_id", "t"]).reset_index(drop=True)
            if len(ga) == len(ge):
                boots.append(_pair_boot_v2(ga, ge, h, minutes, "gru", "A", "E"))
                # GRU E vs LightGBM E
                pe_path = pred_dir / f"lgb_v2_{h}_E.parquet"
                if pe_path.exists():
                    pe = pd.read_parquet(pe_path).sort_values(["segment_id", "t"]).reset_index(drop=True)
                    if len(pe) == len(ge):
                        dl_vs_lgb.append(
                            _pair_boot_v2(pe, ge, h, minutes, "gru_vs_lgb", "lgb_E", "gru_E")
                        )
        # GRU A vs MLP A (sequence history value)
        ma_p = pred_dir / f"dl_v2_mlp_{h}_A_s42.parquet"
        if ga_p.exists() and ma_p.exists():
            ga = pd.read_parquet(ga_p).sort_values(["segment_id", "t"]).reset_index(drop=True)
            ma = pd.read_parquet(ma_p).sort_values(["segment_id", "t"]).reset_index(drop=True)
            if len(ga) == len(ma):
                dl_vs_lgb.append(
                    _pair_boot_v2(ma, ga, h, minutes, "gru_vs_mlp", "mlp_A", "gru_A")
                )

    # Slaughter Fig. 9 regime matrix on 60-min best GRU E (fallback LightGBM E)
    regime: list[dict[str, Any]] = []
    p60 = pred_dir / "dl_v2_gru_p3600_E_s42.parquet"
    if not p60.exists():
        p60 = pred_dir / "lgb_v2_p3600_E.parquet"
    if p60.exists():
        df60 = pd.read_parquet(p60)
        # Compute 30-min input distance proxy (speed * 0.5h * 1.852) and true 60-min output distance
        base = root / "data" / "work_v2" / "resampled"
        te_parts = []
        for yr, mo in C.PROFILES[profile]["test"]:
            pp = base / f"year={yr}" / f"month={mo:02d}"
            if pp.is_dir():
                te_parts.append(pd.read_parquet(pp, columns=["segment_id", "t", "lat", "lon", "speed_roll5"]))
        if te_parts:
            te_ctx = pd.concat(te_parts, ignore_index=True)
            merged = df60.merge(te_ctx, on=["segment_id", "t"], how="left")
            merged["hist_dist_km"] = merged["speed_roll5"].fillna(0.0) * 1.852 * 0.5
            merged["fut_dist_km"] = M.haversine_km(
                merged["lat"].to_numpy(), merged["lon"].to_numpy(),
                merged["fut_lat"].to_numpy(), merged["fut_lon"].to_numpy(),
            )
            regime = M.error_regime_matrix(merged, merged["err_km"].to_numpy())

    metrics["bootstrap"] = boots
    metrics["dl_vs_lgb_bootstrap"] = dl_vs_lgb
    metrics["subgroups"] = subgroups
    metrics["regime_matrix"] = regime
    _save_metrics(reports_dir, metrics)
    for b in boots:
        if b["contrast"] == "A vs E":
            print(
                f"  {b['horizon']} {b['family']:>8} A vs E: underway Δ={b['delta_km_underway']:+.4f} km "
                f"[{b['ci_low_underway']:+.4f}, {b['ci_high_underway']:+.4f}] -> {b['verdict_underway']}",
                flush=True,
            )


def stage_events(root: Path, reports_dir: Path, profile: str) -> None:
    print(f"\n=== [v2] events (strict future (t+60s, t+600s], {profile}) ===", flush=True)
    res = EV.run_events_stage(root=root, profile=profile, sets=("A", "E"))
    M.write_json(reports_dir / "events.json", res)
    print(f"[events_v2] saved reports/events.json (macro_f1={res.get('macro_f1')})", flush=True)


def stage_scaling(root: Path, reports_dir: Path) -> None:
    print("\n=== [v2] scaling (real monthly ETL + Spark vs DuckDB) ===", flush=True)
    res = SC.run_scaling_v2(root=root, reps=3)
    M.write_json(reports_dir / "scaling.json", res)
    print(f"[scaling_v2] saved reports/scaling.json ({res.get('total_seconds')}s)", flush=True)


def stage_summary(reports_dir: Path, profile: str) -> None:
    m_path = reports_dir / "metrics_trajectory.json"
    if not m_path.is_file():
        return
    m = M.read_json(m_path)
    lines = [
        f"# Piraeus AIS v2 Modeling Summary (`{profile}`)",
        "",
        f"Generated: {M.utc_now_iso()}",
        "",
        "**Primary Metric:** Underway vessels (`speed > 0.5 kn`) Haversine MAE (km) on untouched uniform non-overlapping test windows (3-min grid, 10-step / 30-min history, unified DR-residual target).",
        "",
        "## 1. Baselines",
        "",
        "| Horizon | Method | Underway MAE (km) | All MAE (km) | Berthed MAE (km) | n (underway) |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for b in m.get("baselines", []):
        lines.append(
            f"| {b['horizon']} ({b['horizon_min']}m) | {b['method']} | "
            f"{b['moving_mae']:.4f} | {b['mae']:.4f} | {b['berthed_mae']:.4f} | {b['moving_n']:,} |"
        )
    lines += [
        "",
        "## 2. LightGBM L1 Ablation (A..E_nowx)",
        "",
        "| Horizon | Set | Underway MAE | All MAE | Berthed MAE | RMSE | Val Underway |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for r in m.get("ablation", {}).get("lightgbm", []):
        lines.append(
            f"| {r['horizon']} | {r['set']} | {r['moving_mae']:.4f} | {r['mae']:.4f} | "
            f"{r['berthed_mae']:.4f} | {r['rmse']:.4f} | {r.get('val_moving_mae', 0):.4f} |"
        )
    if m.get("ablation", {}).get("spark_gbt"):
        lines += [
            "",
            "## 3. Spark MLlib GBTRegressor (A vs E)",
            "",
            "| Horizon | Set | Underway MAE | All MAE | Berthed MAE | n_train |",
            "|---|---|---:|---:|---:|---:|",
        ]
        for r in m["ablation"]["spark_gbt"]:
            lines.append(
                f"| {r['horizon']} | {r['set']} | {r['moving_mae']:.4f} | {r['mae']:.4f} | "
                f"{r['berthed_mae']:.4f} | {r.get('n_train', 0):,} |"
            )
    if m.get("dl"):
        lines += [
            "",
            "## 4. Deep Learning (FusionGRU & MLPControl, fp32 + fp64 Haversine Loss)",
            "",
            "| Horizon | Model | Set | Seed | Underway MAE | All MAE | Berthed MAE | Epoch |",
            "|---|---|---|---:|---:|---:|---:|---:|",
        ]
        for r in m["dl"]:
            lines.append(
                f"| {r['horizon']} | {r['model']} | {r['set']} | {r['seed']} | "
                f"{r['moving_mae']:.4f} | {r['mae']:.4f} | {r['berthed_mae']:.4f} | {r['best_epoch']} |"
            )
    if m.get("adaptive_vs_uniform"):
        lines += [
            "",
            "## 5. Adaptive vs Uniform Training Sampling (60m Set E, LightGBM)",
            "",
            "| Sampling | Train Rows | Underway MAE | All MAE | Berthed MAE |",
            "|---|---:|---:|---:|---:|",
        ]
        for r in m["adaptive_vs_uniform"]:
            lines.append(
                f"| {r.get('sampling', r.get('mode', '?'))} | {r.get('train_rows', 0):,} | "
                f"{r['moving_mae']:.4f} | {r['mae']:.4f} | {r['berthed_mae']:.4f} |"
            )
    if m.get("bootstrap"):
        lines += [
            "",
            "## 6. Vessel-Level Paired Bootstrap (Positive Delta = Context Better)",
            "",
            "| Horizon | Family | Contrast | Underway Δ (km) | 95% CI | Verdict |",
            "|---|---|---|---:|---|---|",
        ]
        for b in m["bootstrap"]:
            lines.append(
                f"| {b['horizon']} | {b['family']} | {b['contrast']} | "
                f"{b['delta_km_underway']:+.4f} | [{b['ci_low_underway']:+.4f}, {b['ci_high_underway']:+.4f}] | "
                f"**{b['verdict_underway']}** |"
            )
    (reports_dir / "model-summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("[summary_v2] wrote reports/model-summary.md", flush=True)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="v2 AIS experiment runner")
    parser.add_argument("--profile", default="dev_local", choices=list(C.PROFILES.keys()))
    parser.add_argument("--stage", default="all", choices=["all", *STAGES_V2])
    parser.add_argument("--skip-spark", action="store_true")
    parser.add_argument("--fresh", action="store_true")
    args = parser.parse_args(argv)

    root = C.ROOT
    reports_dir = C.REPORTS
    pred_dir = reports_dir / "predictions"
    reports_dir.mkdir(parents=True, exist_ok=True)
    pred_dir.mkdir(parents=True, exist_ok=True)

    metrics = _load_or_init_metrics(reports_dir, args.profile, fresh=args.fresh)
    stages = list(STAGES_V2) if args.stage == "all" else [args.stage]

    t0 = time.perf_counter()
    for st in stages:
        if st == "baselines":
            stage_baselines(root, reports_dir, args.profile, metrics)
        elif st == "ml":
            stage_ml(root, reports_dir, pred_dir, args.profile, metrics, skip_spark=args.skip_spark)
        elif st == "dl":
            stage_dl(root, reports_dir, pred_dir, args.profile, metrics)
        elif st == "bootstrap":
            stage_bootstrap(root, reports_dir, pred_dir, args.profile, metrics)
        elif st == "events":
            stage_events(root, reports_dir, args.profile)
        elif st == "scaling":
            stage_scaling(root, reports_dir)
        elif st == "summary":
            stage_summary(reports_dir, args.profile)

    print(f"\n[run_experiments_v2] completed stages={stages} profile={args.profile} in {time.perf_counter()-t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
