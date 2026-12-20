"""Anomaly scoring and stop-point clustering on the July test messages.

* Rank July messages by the best 60-minute prediction model's distance error
  (set E; LightGBM or Spark GBT, whichever has the lower July MAE in
  reports/metrics_trajectory.json; trains LightGBM E on the fly if the saved
  prediction table is absent).
* Compare the top-2000 error tail with Isolation Forest flags on kinematic /
  context features (contamination=0.005): overlap, share of tail and
  enrichment over the base flag rate.
* Write the 30 worst-ranked messages as a hand-inspection table with the
  context needed to judge each case (speed, error, distance moved, implied
  speed, message gap, speed change, harbour distance).
* K-means clustering of stop points (speed < 0.5 kn) on standardized
  lat/lon for k in {4,6,8,12,16}, silhouette pick of best k.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

from ais.metrics import (
    haversine_km, read_json, resolve_data_paths, r4, utc_now_iso, write_json,
)

IF_FEATURES: list[str] = [
    "speed", "dlat", "dlon", "dt_prev", "dspeed", "dcourse",
    "dist_nearest_harbour_km", "msg_idx",
]
KS: list[int] = [4, 6, 8, 12, 16]
CONTEXT_COLS: list[str] = [
    "t", "vessel_id", "speed", "lat", "lon", "dlat", "dlon", "dt_prev",
    "dspeed", "dcourse", "msg_idx", "shiptype", "dist_nearest_harbour_km",
    "nearest_harbour", "in_territorial_waters",
]


def _pick_prediction_table(metrics_path: Path, pred_dir: Path):
    """Return (tag, path, description) for the best 60-minute set-E model."""
    candidates: list[tuple[float, str, str, Path]] = []
    if metrics_path.exists():
        try:
            metrics = read_json(metrics_path)
            ablation = metrics.get("ablation", {})
            for key, tag in (("lightgbm", "lgb"), ("spark_gbt", "spark")):
                for row in ablation.get(key, []):
                    if row.get("horizon") == "p3600" and row.get("set") == "E":
                        path = pred_dir / f"{tag}_p3600_E.parquet"
                        if path.exists():
                            candidates.append((float(row["mae"]), tag, key, path))
        except Exception as exc:
            print(f"[anomalies] could not read metrics ({exc}); checking prediction files")
    for tag in ("lgb", "spark"):
        path = pred_dir / f"{tag}_p3600_E.parquet"
        if path.exists() and not any(c[3] == path for c in candidates):
            candidates.append((float("inf"), tag, tag, path))
    if candidates:
        candidates.sort(key=lambda c: c[0])
        mae, tag, key, path = candidates[0]
        return tag, path, (f"set E, p3600 ({key}, July test; July MAE "
                           f"{mae:.4f} km)" if np.isfinite(mae) else
                           f"set E, p3600 ({key}, July test)")
    return None, None, None


def _fallback_train_p3600(root: Path, pred_dir: Path) -> tuple[str, Path, str]:
    """Train LightGBM set E p3600 quickly when no saved prediction exists."""
    from ais.models_tabular import load_samples, run_lightgbm_ablation
    print("[anomalies] no saved July p3600 E predictions; training LightGBM E quickly")
    df, _, _ = load_samples(root=root)
    rows, _ = run_lightgbm_ablation(
        df, horizons=[("p3600", 60)], sets=["E"],
        predictions_dir=pred_dir)
    path = pred_dir / "lgb_p3600_E.parquet"
    mae = rows[0]["mae"] if rows else float("nan")
    return "lgb", path, f"set E, p3600 (LightGBM, July test; July MAE {mae:.4f} km)"


def _ensure_context(df: pd.DataFrame, root: Path) -> pd.DataFrame:
    missing = [c for c in CONTEXT_COLS if c not in df.columns]
    if not missing:
        return df
    paths = resolve_data_paths(root)
    spath = paths["samples"]
    if not spath.exists():
        raise RuntimeError(f"prediction table lacks {missing} and samples not found at {spath}")
    ctx = pd.read_parquet(spath, columns=["t", "vessel_id"] + [c for c in missing if c != "t" and c != "vessel_id"])
    out = df.merge(ctx, on=["t", "vessel_id"], how="left", sort=False)
    return out


def anomaly_stage(df: pd.DataFrame, model_desc: str) -> dict[str, Any]:
    """Error-tail vs Isolation Forest comparison + top-30 inspection table."""
    from sklearn.ensemble import IsolationForest

    df = df.copy()
    err = haversine_km(df["pred_lat"], df["pred_lon"],
                       df["fut_lat"], df["fut_lon"]).astype(np.float64)
    df["err_km"] = err
    n = len(df)

    # May medians are already applied to the saved features; fill any residual
    # gaps from the scored table for robustness.
    if_feats = df[IF_FEATURES].copy()
    if if_feats.isna().any().any():
        if_feats = if_feats.fillna(if_feats.median(numeric_only=True))
    if_model = IsolationForest(
        n_estimators=200, contamination=0.005, random_state=42, n_jobs=4)
    flags = if_model.fit_predict(if_feats.to_numpy(dtype=np.float64)) == -1

    # Second unsupervised detector on the same kinematic/context features:
    # Local Outlier Factor (local density deviation), same contamination.
    from sklearn.neighbors import LocalOutlierFactor
    lof_model = LocalOutlierFactor(
        n_neighbors=20, contamination=0.005, novelty=False, n_jobs=4)
    lof_flags = lof_model.fit_predict(if_feats.to_numpy(dtype=np.float64)) == -1

    top_n = min(2000, n)
    order = np.argsort(-err, kind="mergesort")
    tail_idx = order[:top_n]
    tail_mask = np.zeros(n, dtype=bool)
    tail_mask[tail_idx] = True

    def _overlap_stats(det_flags: np.ndarray) -> dict[str, Any]:
        ov = int((tail_mask & det_flags).sum())
        rate = float(det_flags.mean()) if n else 0.0
        enrich = ((ov / top_n) / rate) if (top_n and rate > 0) else 0.0
        return {
            "n_flagged": int(det_flags.sum()),
            "overlap_top_with_tail": ov,
            "overlap_pct_of_tail": round(100.0 * ov / top_n, 1) if top_n else 0.0,
            "enrichment": round(float(enrich), 2),
        }

    if_stats = _overlap_stats(flags)
    lof_stats = _overlap_stats(lof_flags)
    overlap = int(if_stats["overlap_top_with_tail"])
    enrichment = float(if_stats["enrichment"])
    both = int((flags & lof_flags).sum())
    union = int((flags | lof_flags).sum())

    # Method selection: the prediction-error tail is the supervised proxy for
    # "unexpected behaviour"; an unsupervised detector is useful to the extent
    # it enriches that tail over its base flag rate. Pick the detector with the
    # higher enrichment on identical rows/features; ties favour Isolation
    # Forest (lower variance, no neighbour graph memory).
    if lof_stats["enrichment"] > if_stats["enrichment"]:
        selected = "local_outlier_factor"
        reasoning = (
            f"LocalOutlierFactor (k=20, contamination=0.005) has the higher "
            f"enrichment over the top-2000 prediction-error tail "
            f"({lof_stats['enrichment']}x vs Isolation Forest "
            f"{if_stats['enrichment']}x) on the same 8 kinematic/context "
            f"features; it was therefore selected as the unsupervised flagger. "
            f"The error tail itself remains a supervised-proxy ranking that "
            f"depends on the best p3600 trajectory model; neither unsupervised "
            f"detector sees future positions.")
    else:
        selected = "isolation_forest"
        reasoning = (
            f"Isolation Forest (200 trees, contamination=0.005) has the higher "
            f"enrichment over the top-2000 prediction-error tail "
            f"({if_stats['enrichment']}x vs LOF {lof_stats['enrichment']}x) on "
            f"the same 8 kinematic/context features and was selected as the "
            f"unsupervised flagger. LOF (k=20) is reported as the second "
            f"detector; the two methods overlap on {both} rows "
            f"({100.0 * both / max(union, 1):.1f}% Jaccard). The error tail is "
            f"a supervised-proxy ranking from the best p3600 trajectory model; "
            f"neither unsupervised detector sees future positions.")

    out: dict[str, Any] = {
        "messages_scored": int(n),
        "model": model_desc,
        "top_error_tail": {
            "n": int(top_n),
            "err_min_km": round(float(np.sort(err)[-top_n]), 2) if top_n else 0.0,
        },
        "isolation_forest": {
            "contamination": 0.005,
            "n_flagged": int(flags.sum()),
            "n_estimators": 200,
            "features": list(IF_FEATURES),
            "random_state": 42,
            **{k: v for k, v in if_stats.items() if k != "n_flagged"},
        },
        "overlap_top_with_if": overlap,
        "overlap_pct_of_tail": if_stats["overlap_pct_of_tail"],
        "enrichment": if_stats["enrichment"],
        "methods": {
            "isolation_forest": {
                "params": {"n_estimators": 200, "contamination": 0.005,
                           "random_state": 42, "features": list(IF_FEATURES)},
                **if_stats,
            },
            "local_outlier_factor": {
                "params": {"n_neighbors": 20, "contamination": 0.005,
                           "novelty": False, "metric": "euclidean",
                           "features": list(IF_FEATURES)},
                **lof_stats,
            },
        },
        "lof_overlap_with_if": both,
        "lof_if_jaccard_pct": round(100.0 * both / max(union, 1), 1),
        "selected_method": selected,
        "selection_reasoning": reasoning,
    }

    # Hand-inspection table: 30 worst cases with judging context.
    ranked = df.iloc[tail_idx[:30]].copy()
    dt_prev = ranked["dt_prev"].fillna(0.0)
    ranked["implied_kn"] = (
        np.hypot(ranked["dlat"].to_numpy(dtype=float) * 111.32,
                 ranked["dlon"].to_numpy(dtype=float) * 111.32
                 * np.cos(np.radians(ranked["lat"].to_numpy(dtype=float))))
        / np.maximum(dt_prev.to_numpy(dtype=float), 1.0) * 3600.0 / 1.852)
    ranked["time_utc"] = (pd.to_datetime(ranked["t"], unit="ms", utc=True)
                          .dt.strftime("%m-%d %H:%M"))
    ranked["moved_km"] = haversine_km(
        ranked["lat"], ranked["lon"], ranked["fut_lat"], ranked["fut_lon"])
    ranked["if_flag"] = flags[tail_idx[:30]]
    ranked["lof_flag"] = lof_flags[tail_idx[:30]]
    keep = ["time_utc", "vessel_id", "shiptype", "speed", "err_km", "moved_km",
            "implied_kn", "dt_prev", "dspeed", "dist_nearest_harbour_km",
            "nearest_harbour", "in_territorial_waters", "lat", "lon",
            "pred_lat", "pred_lon", "if_flag", "lof_flag"]
    keep = [c for c in keep if c in ranked.columns]
    insp = ranked[keep].copy()
    if "vessel_id" in insp.columns:
        insp["vessel_id"] = insp["vessel_id"].astype(str).str[:12]
    num_cols = insp.select_dtypes(include=[np.number]).columns
    insp[num_cols] = insp[num_cols].round(3)
    out["inspection_30"] = insp.where(pd.notna(insp), None).to_dict("records")
    out["plausible_flags"] = {
        "n_with_implied_speed_gt_60kn": int((insp["implied_kn"] > 60).sum()),
        "n_near_harbour_lt_3km": int((insp["dist_nearest_harbour_km"] < 3).sum()),
        "n_with_speed_gt_0_5": int((insp["speed"] > 0.5).sum()),
        "n_if_flagged_in_top30": int(insp["if_flag"].sum()),
        "n_lof_flagged_in_top30": int(insp["lof_flag"].sum()),
    }
    return out


def cluster_stage(df: pd.DataFrame) -> dict[str, Any]:
    """K-means on stop points (speed < 0.5 kn), standardized lat/lon."""
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score
    from sklearn.preprocessing import StandardScaler

    stops = df.loc[df["speed"] < 0.5, ["lat", "lon", "vessel_id"]].dropna().copy()
    if len(stops) > 300_000:
        stops = stops.sample(300_000, random_state=42).reset_index(drop=True)
    stop_points = int(len(stops))
    result: dict[str, Any] = {
        "stop_points": stop_points,
        "features": "standardized lat/lon",
        "scaler": "StandardScaler",
        "ks": list(KS),
        "silhouette_by_k": {},
        "best_k": None,
        "best_silhouette": None,
        "clusters": [],
    }
    if stop_points < 4:
        return result
    coords = stops[["lat", "lon"]].to_numpy(dtype=np.float64)
    scaler = StandardScaler().fit(coords)
    scaled = scaler.transform(coords)
    ks = [k for k in KS if k < stop_points]
    scores: dict[int, float] = {}
    for k in ks:
        km = KMeans(n_clusters=k, n_init=4, random_state=42).fit(scaled)
        sample = min(20_000, stop_points)
        sil = float(silhouette_score(scaled, km.labels_, sample_size=sample,
                                     random_state=42))
        scores[k] = round(sil, 4)
    result["silhouette_by_k"] = {str(k): v for k, v in scores.items()}
    if not scores:
        return result
    best_k = max(scores, key=lambda k: scores[k])
    best_sil = scores[best_k]
    km = KMeans(n_clusters=best_k, n_init=4, random_state=42).fit(scaled)
    labels = km.labels_
    stops["cluster"] = labels
    # Centroids back in original lat/lon degrees.
    centers = scaler.inverse_transform(km.cluster_centers_)
    clusters = []
    for c in range(best_k):
        grp = stops[stops["cluster"] == c]
        if len(grp) == 0:
            continue
        clusters.append({
            "cluster": int(c),
            "n": int(len(grp)),
            "vessels": int(grp["vessel_id"].nunique()),
            "lat": round(float(centers[c, 0]), 5),
            "lon": round(float(centers[c, 1]), 5),
            "share_pct": round(100.0 * len(grp) / stop_points, 1),
        })
    clusters.sort(key=lambda r: -r["n"])
    result["clusters"] = clusters
    result["best_k"] = int(best_k)
    result["best_silhouette"] = round(float(best_sil), 4)
    return result


def run_anomalies_stage(root: str | Path | None = None,
                        metrics_path: str | Path | None = None,
                        predictions_dir: str | Path | None = None
                        ) -> dict[str, Any]:
    """Load the best 60-min July predictions, score anomalies, cluster stops."""
    t0 = time.perf_counter()
    paths = resolve_data_paths(root)
    root_path = Path(root) if root is not None else paths["root"]
    mpath = Path(metrics_path) if metrics_path is not None else paths["reports_dir"] / "metrics_trajectory.json"
    pdir = Path(predictions_dir) if predictions_dir is not None else paths["predictions_dir"]
    tag, path, desc = _pick_prediction_table(mpath, pdir)
    if path is None:
        tag, path, desc = _fallback_train_p3600(root_path, pdir)
    print(f"[anomalies] scored with {desc} ({path})")
    df = pd.read_parquet(path)
    df = _ensure_context(df, root_path)
    if "fut_lat" not in df.columns:
        df["fut_lat"] = df["p3600_lat"]
        df["fut_lon"] = df["p3600_lon"]
    report = anomaly_stage(df, desc)
    report["clustering"] = cluster_stage(df)
    report["generated_at"] = utc_now_iso()
    report["prediction_table"] = str(path)
    report["stage_seconds"] = round(time.perf_counter() - t0, 1)
    return report
