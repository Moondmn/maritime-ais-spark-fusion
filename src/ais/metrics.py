"""Shared metrics, feature sets, fill rules and data-path resolution.

Everything in the modeling & analytics layer imports its metric definitions
and feature-set nesting from here so LightGBM, Spark MLlib, the GRU and the
event/anomaly stages all evaluate on the same yardstick:

* error = great-circle (haversine) distance in km between predicted and
  actual future position;
* moving / berthed split at speed > 0.5 kn;
* paired vessel-level bootstrap for A-vs-E comparisons;
* feature sets follow the additive per-group ablation design of
  ``ais.config.set_features``: A = AIS kinematics (13), B = A + shiptype
  (14), C = A + geography (15), D = A + weather (20), E = A + shiptype +
  geography + weather (23, union); a local identical fallback is used when
  ``ais.config`` is not importable yet.

Data resolution always prefers fresh ``data/work`` artifacts and falls back
to the prebuilt ``data/guide`` equivalents, logging which one is used.
"""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

# ------------------------------------------------------------------ constants

R_KM = 6371.0088
M_PER_DEG = 111_320.0
KN_TO_MS = 1852.0 / 3600.0
MOVING_THRESHOLD_KN = 0.5
SEED = 42
PROJECT_ROOT = Path(__file__).resolve().parents[2]

HORIZONS: list[tuple[str, int]] = [("p900", 15), ("p1800", 30), ("p3600", 60)]
HORIZON_MINUTES: dict[str, int] = dict(HORIZONS)
TARGETS: list[str] = ["north", "east"]

SHIPTYPE_NAMES: dict[int, str] = {
    30: "fishing", 31: "towing", 32: "towing large", 35: "military",
    36: "sailing", 37: "pleasure", 40: "high-speed craft", 41: "high-speed craft",
    50: "pilot", 51: "search and rescue", 52: "tug", 60: "passenger",
    70: "cargo", 71: "cargo haz-A", 72: "cargo haz-B", 73: "cargo haz-C",
    74: "cargo haz-D", 79: "cargo other", 80: "tanker", 81: "tanker haz-A",
    82: "tanker haz-B", 83: "tanker haz-C", 84: "tanker haz-D",
    89: "tanker other",
}

# --------------------------------------------------------------- feature sets

_A_KINEMATICS: list[str] = [
    "speed", "course", "heading", "dlat", "dlon", "dspeed", "dcourse",
    "dt_prev", "speed_roll5", "msg_idx", "hour", "lat", "lon",
]
_SHIP: list[str] = ["shiptype"]
_GEO: list[str] = ["dist_nearest_harbour_km", "in_territorial_waters"]
_WEATHER: list[str] = ["tmp_c", "wspd", "ugrd", "vgrd", "rh", "prmsl", "apcp"]

# Additive per-group ablation sets (same semantics as ais.config.set_features):
# B adds only shiptype, C only geography, D only weather; E is the union.
_FALLBACK_SETS: dict[str, list[str]] = {
    "A": list(_A_KINEMATICS),
    "B": list(_A_KINEMATICS) + list(_SHIP),
    "C": list(_A_KINEMATICS) + list(_GEO),
    "D": list(_A_KINEMATICS) + list(_WEATHER),
    "E": list(_A_KINEMATICS) + list(_SHIP) + list(_GEO) + list(_WEATHER),
}

_FEATURE_SETS_CACHE: dict[str, list[str]] | None = None
_FEATURE_SOURCE_CACHE: str | None = None


def _sets_from_config() -> dict[str, list[str]] | None:
    """Use ``ais.config.set_features`` exactly when that module is importable.

    The protocol uses additive per-group ablation sets: A = AIS kinematics
    (13), B = A + shiptype (14), C = A + geography (15), D = A + weather (20),
    E = A + shiptype + geography + weather (23, the union). This gives clean
    contrasts A vs B (vessel), A vs C (geography), A vs D (weather) and A vs E
    (all context). No cumulative normalization is applied.
    """
    try:
        from ais.config import set_features  # type: ignore
    except Exception:
        return None
    try:
        raw = {name: [str(c) for c in set_features(name)]
               for name in ("A", "B", "C", "D", "E")}
    except Exception:
        return None
    if not all(raw.get(n) for n in ("A", "B", "C", "D", "E")):
        return None
    return raw


def get_feature_sets() -> dict[str, list[str]]:
    """Return a fresh copy of the A..E feature-set mapping.

    Imported from ``ais.config.set_features`` when available, otherwise the
    identical local fallback is used. The choice is cached for the process.
    """
    global _FEATURE_SETS_CACHE, _FEATURE_SOURCE_CACHE
    if _FEATURE_SETS_CACHE is None:
        from_config = _sets_from_config()
        if from_config is not None:
            _FEATURE_SETS_CACHE = from_config
            _FEATURE_SOURCE_CACHE = "ais.config.set_features"
        else:
            _FEATURE_SETS_CACHE = {k: list(v) for k, v in _FALLBACK_SETS.items()}
            _FEATURE_SOURCE_CACHE = "ais.metrics fallback (identical nesting)"
    return {k: list(v) for k, v in _FEATURE_SETS_CACHE.items()}


def feature_source() -> str:
    """Where the feature-set definitions came from."""
    get_feature_sets()
    return _FEATURE_SOURCE_CACHE or "unknown"


def all_feature_columns() -> list[str]:
    """Union of all feature columns across A..E, order preserved."""
    sets = get_feature_sets()
    return list(dict.fromkeys(c for name in ("A", "B", "C", "D", "E")
                              for c in sets[name]))


# ----------------------------------------------------------- data path helpers


def resolve_data_paths(root: str | Path | None = None) -> dict[str, Any]:
    """Locate dataset artifacts, preferring fresh ``data/work`` over guide."""
    root = Path(root) if root is not None else PROJECT_ROOT
    work_samples = root / "data/work/samples/samples.parquet"
    guide_samples = root / "data/guide/samples/samples.parquet"
    work_clean = root / "data/work/clean/clean.parquet"
    guide_clean = root / "data/guide/clean/clean.parquet"
    work_fused = root / "data/work/fused/fused.parquet"
    guide_fused = root / "data/guide/fused/fused.parquet"

    samples = work_samples if work_samples.exists() else guide_samples
    clean = work_clean if work_clean.exists() else guide_clean
    fused = work_fused if work_fused.exists() else guide_fused

    synopses = root / "data/raw/unipi_ais_dynamic_synopses.zip"
    return {
        "root": root,
        "samples": samples,
        "clean": clean,
        "fused": fused,
        "synopses": synopses,
        "samples_source": "data/work" if samples == work_samples else "data/guide",
        "clean_source": "data/work" if clean == work_clean else "data/guide",
        "predictions_dir": root / "reports/predictions",
        "reports_dir": root / "reports",
    }


def log_data_paths(paths: Mapping[str, Any], prefix: str = "[data]") -> None:
    """Print which artifacts a stage will use."""
    print(f"{prefix} samples: {paths['samples']} ({paths['samples_source']})")
    print(f"{prefix} clean:   {paths['clean']} ({paths['clean_source']})")
    print(f"{prefix} feature sets: {feature_source()}")


# ------------------------------------------------------------------- geometry


def haversine_km(lat1: Any, lon1: Any, lat2: Any, lon2: Any) -> np.ndarray:
    """Great-circle distance in km (WGS-84 mean Earth radius 6371.0088 km)."""
    p1 = np.radians(np.asarray(lat1, dtype=np.float64))
    p2 = np.radians(np.asarray(lat2, dtype=np.float64))
    dphi = p2 - p1
    dlam = np.radians(np.asarray(lon2, dtype=np.float64)
                      - np.asarray(lon1, dtype=np.float64))
    a = np.sin(dphi / 2.0) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dlam / 2.0) ** 2
    return 2.0 * R_KM * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def dead_reckoning(lat: Any, lon: Any, speed_kn: Any, course_deg: Any,
                   horizon_s: float) -> tuple[np.ndarray, np.ndarray]:
    """Dead-reckoning position after ``horizon_s`` seconds.

    Uses the same local flat-earth approximation as the target builder:
    speed (kn) x time -> metres along the course, converted to degrees with
    111.32 km per degree of latitude and cos(lat) scaling for longitude.
    Missing speed/course behave as zero (no drift).
    """
    lat_arr = np.asarray(lat, dtype=np.float64)
    lon_arr = np.asarray(lon, dtype=np.float64)
    speed = np.nan_to_num(np.asarray(speed_kn, dtype=np.float64), nan=0.0)
    course = np.nan_to_num(np.asarray(course_deg, dtype=np.float64), nan=0.0)
    dist_m = speed * KN_TO_MS * float(horizon_s)
    theta = np.radians(course)
    north_m = dist_m * np.cos(theta)
    east_m = dist_m * np.sin(theta)
    lat_dr = lat_arr + north_m / M_PER_DEG
    lon_dr = lon_arr + east_m / (M_PER_DEG * np.cos(np.radians(lat_arr)))
    return lat_dr, lon_dr


def reconstruct_position(dr_lat: Any, dr_lon: Any, res_north_km: Any,
                         res_east_km: Any, lat: Any) -> tuple[np.ndarray, np.ndarray]:
    """Reconstruct predicted lat/lon from DR plus a north/east correction (km)."""
    dr_lat = np.asarray(dr_lat, dtype=np.float64)
    dr_lon = np.asarray(dr_lon, dtype=np.float64)
    res_n = np.asarray(res_north_km, dtype=np.float64)
    res_e = np.asarray(res_east_km, dtype=np.float64)
    lat_arr = np.asarray(lat, dtype=np.float64)
    pred_lat = dr_lat + res_n / 111.32
    pred_lon = dr_lon + res_e / (111.32 * np.cos(np.radians(lat_arr)))
    return pred_lat, pred_lon


def displacement_target(lat: Any, lon: Any, fut_lat: Any, fut_lon: Any
                        ) -> tuple[np.ndarray, np.ndarray]:
    """Direct-target displacement (km north, km east) from current to future."""
    lat_arr = np.asarray(lat, dtype=np.float64)
    lon_arr = np.asarray(lon, dtype=np.float64)
    dy_km = (np.asarray(fut_lat, dtype=np.float64) - lat_arr) * 111.32
    dx_km = ((np.asarray(fut_lon, dtype=np.float64) - lon_arr) * 111.32
             * np.cos(np.radians(lat_arr)))
    return dy_km, dx_km


def reconstruct_position_from_displacement(lat: Any, lon: Any, dy_km: Any,
                                           dx_km: Any) -> tuple[np.ndarray, np.ndarray]:
    """Reconstruct predicted lat/lon from a direct north/east displacement (km)."""
    lat_arr = np.asarray(lat, dtype=np.float64)
    lon_arr = np.asarray(lon, dtype=np.float64)
    pred_lat = lat_arr + np.asarray(dy_km, dtype=np.float64) / 111.32
    pred_lon = lon_arr + (np.asarray(dx_km, dtype=np.float64)
                          / (111.32 * np.cos(np.radians(lat_arr))))
    return pred_lat, pred_lon


def predict_position_from_res(test: pd.DataFrame, horizon: str,
                              res_north_km: Any, res_east_km: Any) -> pd.DataFrame:
    """Copy ``test`` and add fut_lat/fut_lon/pred_lat/pred_lon columns."""
    out = test.copy()
    out["fut_lat"] = out[f"{horizon}_lat"]
    out["fut_lon"] = out[f"{horizon}_lon"]
    pred_lat, pred_lon = reconstruct_position(
        out[f"dr_{horizon}_lat"], out[f"dr_{horizon}_lon"],
        res_north_km, res_east_km, out["lat"])
    out["pred_lat"] = pred_lat
    out["pred_lon"] = pred_lon
    out["err_km"] = haversine_km(pred_lat, pred_lon, out["fut_lat"], out["fut_lon"])
    return out


# ------------------------------------------------------------ error / splits


def error_table(df: pd.DataFrame, pred_lat: str = "pred_lat",
                pred_lon: str = "pred_lon", fut_lat: str = "fut_lat",
                fut_lon: str = "fut_lon", speed_col: str = "speed",
                moving_threshold_kn: float = MOVING_THRESHOLD_KN) -> dict[str, Any]:
    """Distance-error metrics with all / moving / berthed splits.

    Moving means ``speed > 0.5`` kn; berthed is the complement. Empty splits
    report 0.0 error with count 0 so the JSON stays numeric.
    """
    err = haversine_km(df[pred_lat].to_numpy(), df[pred_lon].to_numpy(),
                       df[fut_lat].to_numpy(), df[fut_lon].to_numpy())
    speed = df[speed_col].to_numpy(dtype=np.float64)
    moving = speed > moving_threshold_kn
    berthed = ~moving
    n = int(len(err))

    def _mean(x: np.ndarray) -> float:
        return float(x.mean()) if x.size else 0.0

    return {
        "n": n,
        "mae": _mean(err),
        "rmse": float(np.sqrt((err ** 2).mean())) if n else 0.0,
        "p95": float(np.percentile(err, 95)) if n else 0.0,
        "moving_n": int(moving.sum()),
        "moving_mae": _mean(err[moving]),
        "berthed_n": int(berthed.sum()),
        "berthed_mae": _mean(err[berthed]),
    }


def error_table_from_errors(df: pd.DataFrame, err: np.ndarray,
                            speed_col: str = "speed",
                            moving_threshold_kn: float = MOVING_THRESHOLD_KN) -> dict[str, Any]:
    """Same splits when the error array is already computed."""
    err = np.asarray(err, dtype=np.float64)
    speed = df[speed_col].to_numpy(dtype=np.float64)
    moving = speed > moving_threshold_kn
    n = int(err.size)

    def _mean(x: np.ndarray) -> float:
        return float(x.mean()) if x.size else 0.0

    return {
        "n": n,
        "mae": _mean(err),
        "rmse": float(np.sqrt((err ** 2).mean())) if n else 0.0,
        "p95": float(np.percentile(err, 95)) if n else 0.0,
        "moving_n": int(moving.sum()),
        "moving_mae": _mean(err[moving]),
        "berthed_n": int((~moving).sum()),
        "berthed_mae": _mean(err[~moving]),
    }


# ---------------------------------------------------------------- bootstrap


def _verdict(ci_low: float, ci_high: float) -> str:
    if ci_low > 0.0:
        return "E better"
    if ci_high < 0.0:
        return "A better"
    return "no clear gain"


def vessel_bootstrap(err_a: Any, err_e: Any, vessels: Any, reps: int = 2000,
                     seed: int = SEED) -> dict[str, Any]:
    """Vessel-level paired bootstrap of ``mean(err_a - err_e)``.

    Vessels (not rows) are resampled with replacement, preserving the pairing
    of A and E predictions on identical rows. Positive delta means A has the
    larger error, i.e. E is better. Deterministic for a given seed and data.
    """
    ea = np.asarray(err_a, dtype=np.float64)
    ee = np.asarray(err_e, dtype=np.float64)
    if ea.shape != ee.shape:
        raise ValueError(f"error arrays differ in shape: {ea.shape} vs {ee.shape}")
    v = pd.Series(np.asarray(vessels))
    if len(v) != len(ea):
        raise ValueError("vessels length must match error arrays")
    diff = pd.Series(ea - ee)
    g = diff.groupby(v.to_numpy(), sort=True)
    sums = g.sum().to_numpy(dtype=np.float64)
    counts = g.count().to_numpy(dtype=np.float64)
    k = len(sums)
    rng = np.random.default_rng(seed)
    boot = np.empty(reps, dtype=np.float64)
    for i in range(reps):
        idx = rng.integers(0, k, k)
        boot[i] = sums[idx].sum() / counts[idx].sum()
    delta = float(diff.mean())
    ci_low = float(np.percentile(boot, 2.5))
    ci_high = float(np.percentile(boot, 97.5))
    return {
        "delta_km": delta,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "verdict": _verdict(ci_low, ci_high),
        "reps": int(reps),
        "n_vessels": int(k),
        "n_rows": int(len(ea)),
        "p_e_better": float((boot > 0.0).mean()),
    }


# ------------------------------------------------------------ subgroup table


def subgroup_table(test: pd.DataFrame, err_a: np.ndarray, err_e: np.ndarray,
                   horizon: str, min_n: int = 500) -> list[dict[str, Any]]:
    """A-vs-E error by subgroup (speed, turning, harbour distance, shiptype).

    ``test`` must hold context columns (speed, dlat, dlon,
    dist_nearest_harbour_km, shiptype) for the same rows as the errors.
    ``delta_pct`` is the percentage MAE reduction of E vs A (positive = E
    better).
    """
    base = test[["speed", "dlat", "dlon", "dist_nearest_harbour_km",
                 "shiptype"]].copy()
    base["err_a"] = np.asarray(err_a, dtype=np.float64)
    base["err_e"] = np.asarray(err_e, dtype=np.float64)
    rows: list[dict[str, Any]] = []

    def add(group: str, sub: pd.DataFrame, n_min: int = min_n) -> None:
        if len(sub) < n_min:
            return
        mae_a = float(sub.err_a.mean())
        mae_e = float(sub.err_e.mean())
        delta_pct = 100.0 * (1.0 - mae_e / mae_a) if mae_a > 0 else 0.0
        rows.append({
            "horizon": horizon,
            "group": group,
            "n": int(len(sub)),
            "mae_a": round(mae_a, 4),
            "mae_e": round(mae_e, 4),
            "delta_pct": round(delta_pct, 1),
        })

    add("all rows", base)
    moving = base[base.speed > MOVING_THRESHOLD_KN]
    add("moving", moving)
    for lo, hi in ((0, 1), (1, 4), (4, 8), (8, 12), (12, 25)):
        add(f"speed ({lo},{hi}]",
            moving[(moving.speed > lo) & (moving.speed <= hi)])
    if len(moving):
        turn = np.hypot(moving.dlat.to_numpy(dtype=float),
                        moving.dlon.to_numpy(dtype=float) * 0.85)
        q75 = float(np.nanquantile(turn, 0.75)) if np.isfinite(turn).any() else 0.0
        add("moving straight", moving[turn <= q75])
        add("moving turning", moving[turn > q75])
    for lo, hi in ((0, 1), (1, 3), (3, 6), (6, 100)):
        add(f"harbour ({lo},{hi}]",
            base[(base.dist_nearest_harbour_km > lo)
                 & (base.dist_nearest_harbour_km <= hi)])
    for st, grp in moving.groupby("shiptype"):
        try:
            key = int(st)
        except (TypeError, ValueError):
            continue
        if key < 0:
            name = "unknown"
        else:
            name = SHIPTYPE_NAMES.get(key, str(key))
        add(f"shiptype {name}", grp, n_min=1000)
    return rows


# ----------------------------------------------------- row caps / determinism


def cap_rows(df: pd.DataFrame, n: int | None, seed: int = SEED) -> pd.DataFrame:
    """Deterministic identical subsample (sorted random indices).

    Same input row order, same ``n`` and ``seed`` -> exactly the same rows.
    Returned frame is reset to a clean 0..k-1 index so downstream row_id
    alignment is simple.
    """
    if n is None or len(df) <= n:
        return df.reset_index(drop=True)
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(len(df), size=int(n), replace=False))
    return df.iloc[idx].reset_index(drop=True)


# ------------------------------------------------------------------ fill rules


def apply_fill_rules(df: pd.DataFrame, feature_cols: Sequence[str] | None = None,
                     fit_month: int = 5, month_col: str = "month") -> tuple[pd.DataFrame, dict[str, Any]]:
    """Fill missing feature values using medians fitted on May rows only.

    Rules (identical across feature sets):
    * ``shiptype`` missing -> -1;
    * ``in_territorial_waters`` -> int8 (missing -> 0);
    * every other feature column -> May median (leakage rule: fit stats on
      the training month only, apply to all rows).
    """
    feature_cols = list(feature_cols) if feature_cols is not None else all_feature_columns()
    out = df.copy()

    # Special-cased fields first so their sentinels are not overwritten.
    if "shiptype" in out.columns:
        ship_missing = float(out["shiptype"].isna().mean())
        out["shiptype"] = out["shiptype"].fillna(-1.0).astype(np.float64)
    else:
        ship_missing = 0.0
    if "in_territorial_waters" in out.columns:
        terr_missing = float(out["in_territorial_waters"].isna().mean())
        out["in_territorial_waters"] = (
            out["in_territorial_waters"].fillna(0).astype(np.int8))
    else:
        terr_missing = 0.0

    if month_col in out.columns:
        fit_mask = out[month_col] == fit_month
    else:
        fit_mask = pd.Series(True, index=out.index)
    fit_rows = int(fit_mask.sum())

    median_cols = [c for c in feature_cols
                   if c not in ("shiptype", "in_territorial_waters")
                   and c in out.columns]
    medians: dict[str, float] = {}
    missing_pct: dict[str, float] = {}
    for c in median_cols:
        col = pd.to_numeric(out[c], errors="coerce")
        missing_pct[c] = round(100.0 * float(col.isna().mean()), 4)
        med = float(col[fit_mask].median()) if fit_rows else float("nan")
        if not math.isfinite(med):
            med = 0.0
        medians[c] = med
        out[c] = col.fillna(med)
    if "shiptype" in out.columns:
        missing_pct["shiptype"] = round(100.0 * ship_missing, 4)
        medians["shiptype"] = -1.0
    if "in_territorial_waters" in out.columns:
        missing_pct["in_territorial_waters"] = round(100.0 * terr_missing, 4)
        medians["in_territorial_waters"] = 0.0

    stats = {
        "fit_month": int(fit_month),
        "fit_rows": fit_rows,
        "inference_rule": "medians fitted on May rows only; shiptype missing -> -1; in_territorial_waters -> int8",
        "medians": {k: round(v, 6) for k, v in sorted(medians.items())},
        "missing_pct_before_fill": dict(sorted(missing_pct.items())),
    }
    return out, stats


# ------------------------------------------------------------------ JSON utils


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _json_clean(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _json_clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_clean(v) for v in obj]
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return None if not math.isfinite(val) else val
    if isinstance(obj, (np.ndarray,)):
        return [_json_clean(v) for v in obj.tolist()]
    if isinstance(obj, (pd.Timestamp, datetime)):
        return obj.isoformat()
    if obj is pd.NA:
        return None
    return obj


def write_json(path: str | Path, obj: Any, indent: int = 1) -> None:
    """Atomically write a JSON artifact (numpy-safe, no NaN tokens)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(_json_clean(obj), indent=indent, allow_nan=False) + "\n")
    tmp.replace(path)


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text())


def r4(x: float) -> float:
    return round(float(x), 4)
