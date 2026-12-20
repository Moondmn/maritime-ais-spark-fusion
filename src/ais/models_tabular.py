"""Tabular trajectory models: baselines, LightGBM ablation, Spark GBT ablation.

Target choice: predict the dead-reckoning correction in km
(``res_{h}_north_km``, ``res_{h}_east_km``) with two regressors and
reconstruct the future position as DR + correction. Every metric is haversine
distance (km) between the reconstructed and the actual future position.

Protocol:
* May trains, June validates/tunes (settings frozen from the guide's June
  tuning: Spark GBT maxDepth=5, maxIter=50, lossType=absolute, seed=42),
  July tests;
* final models train on May+June with frozen settings, evaluated on July;
* identical rows across all A..E sets per horizon (deterministic cap, seed 42);
* May-only medians fill missing features; shiptype missing -> -1; territorial
  waters -> int8.
"""

from __future__ import annotations

import inspect
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from ais.config import (
    ADAPTIVE_KEEP_RATES, CATEGORICAL_COLS_V2, FEATURE_SET_NAMES_V2,
    HARBOUR_TYPE_NAMES, PROFILES, SHIPTYPE_GROUP_NAMES, TEST_STRIDE_STEPS,
    WORK_V2_RESAMPLED,
)
from ais.metrics import (
    HORIZONS, HORIZON_MINUTES, SEED, all_feature_columns,
    all_feature_columns_v2, apply_fill_rules, apply_fill_rules_v2,
    apply_fitted_fill_rules_v2, cap_rows, error_table,
    error_table_from_errors, get_feature_sets,
    get_feature_sets_v2, haversine_km, log_data_paths,
    predict_position_from_res, r4, resolve_data_paths, write_json,
)

# Caps: identical rows across sets; documented in the protocol block.
LGB_TRAIN_CAP = 350_000
LGB_TEST_CAP = 150_000
# Spark local[4] GBT is ~16 s per 50k-row/50-iteration fit on this laptop, so
# the Spark ablation uses a smaller documented cap (60k train / 60k test)
# while still comparing all 5 sets x 3 horizons on identical rows.
SPARK_TRAIN_CAP = 60_000
SPARK_TEST_CAP = 60_000
# June-validation caps for tuning / family selection (May trains, June scores).
VAL_TRAIN_CAP = 200_000
VAL_VAL_CAP = 100_000
TUNE_TRAIN_CAP = 250_000
TUNE_VAL_CAP = 120_000
SPARK_TUNE_TRAIN_CAP = 50_000
SPARK_TUNE_VAL_CAP = 30_000
SPARK_VAL_TRAIN_CAP = 50_000
SPARK_VAL_VAL_CAP = 30_000

RIDGE_PARAMS: dict[str, Any] = {"alpha": 10.0}

HISTGB_PARAMS: dict[str, Any] = {
    "max_iter": 300,
    "learning_rate": 0.05,
    "max_leaf_nodes": 63,
    "l2_regularization": 1.0,
    "min_samples_leaf": 20,
    "early_stopping": False,
    "random_state": SEED,
}

LGB_TUNE_GRID: list[dict[str, Any]] = [
    {"num_leaves": 63, "n_estimators": 300, "learning_rate": 0.05},
    {"num_leaves": 127, "n_estimators": 300, "learning_rate": 0.05},
    {"num_leaves": 127, "n_estimators": 450, "learning_rate": 0.04},
]
RIDGE_ALPHA_GRID: list[float] = [0.1, 1.0, 10.0, 100.0]
HISTGB_TUNE_GRID: list[dict[str, Any]] = [
    {"max_leaf_nodes": 63, "max_iter": 300, "learning_rate": 0.05},
    {"max_leaf_nodes": 127, "max_iter": 300, "learning_rate": 0.05},
    {"max_leaf_nodes": 63, "max_iter": 450, "learning_rate": 0.04},
]
SPARK_TUNE_GRID: list[dict[str, int]] = [
    {"maxDepth": 4, "maxIter": 30},
    {"maxDepth": 5, "maxIter": 30},
    {"maxDepth": 5, "maxIter": 50},
]

LGB_PARAMS: dict[str, Any] = {
    "n_estimators": 300,
    "learning_rate": 0.05,
    "num_leaves": 127,
    "min_child_samples": 20,
    "subsample": 0.7,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "reg_lambda": 1.0,
    "random_state": SEED,
    "n_jobs": 8,
    "deterministic": True,
    "force_col_wise": True,
    "verbosity": -1,
}

SPARK_GBT_PARAMS: dict[str, Any] = {
    "maxDepth": 5,
    "maxIter": 50,
    "seed": SEED,
}

LGB_V2_PARAMS: dict[str, Any] = {
    **LGB_PARAMS,
    "objective": "regression_l1",
}

SPARK_GBT_V2_PARAMS: dict[str, Any] = {
    "maxDepth": 5,
    "maxIter": 40,
    "seed": SEED,
}

PRED_COLS_V2: list[str] = [
    "t", "vessel_id", "segment_id", "year", "month", "speed", "is_maneuver",
    "shiptype_group", "dist_nearest_harbour_km", "dist_nearest_island_km",
    "in_piraeus_port", "wspd", "fut_lat", "fut_lon", "pred_lat", "pred_lon",
    "err_km",
]

_V2_CAT_CATEGORIES: dict[str, list[int]] = {
    "shiptype_group": sorted(SHIPTYPE_GROUP_NAMES.keys()),
    "nearest_harbour_type": sorted(HARBOUR_TYPE_NAMES.keys()),
}

META_COLS: list[str] = [
    "t", "vessel_id", "segment_id", "month", "lat", "lon", "speed", "heading",
    "course", "shiptype", "dist_nearest_harbour_km", "in_territorial_waters",
    "nearest_harbour", "dlat", "dlon", "dspeed", "dcourse", "dt_prev",
    "speed_roll5", "msg_idx", "hour",
]
PRED_COLS: list[str] = META_COLS + [
    "fut_lat", "fut_lon", "pred_lat", "pred_lon", "err_km",
]


def needed_columns(horizons: Sequence[tuple[str, int]] = HORIZONS) -> list[str]:
    cols = list(META_COLS) + all_feature_columns()
    for h, _ in horizons:
        cols += [f"{h}_lat", f"{h}_lon", f"dr_{h}_lat", f"dr_{h}_lon",
                 f"res_{h}_north_km", f"res_{h}_east_km"]
    return list(dict.fromkeys(cols))


def load_samples(path: str | Path | None = None,
                 root: str | Path | None = None) -> tuple[pd.DataFrame, dict[str, Any], dict[str, Any]]:
    """Load the fused sample table and apply the May-median fill rules."""
    paths = resolve_data_paths(root)
    sample_path = Path(path) if path is not None else paths["samples"]
    if not sample_path.exists():
        raise FileNotFoundError(f"samples table not found: {sample_path}")
    cols = needed_columns()
    df = pd.read_parquet(sample_path, columns=cols)
    df["month"] = df["month"].astype(np.int32)
    df, fill_stats = apply_fill_rules(df, feature_cols=all_feature_columns())
    meta = {
        "data_path": str(sample_path),
        "data_source": paths["samples_source"] if path is None else "explicit",
        "rows_loaded": int(len(df)),
        "month_counts": {str(int(k)): int(v) for k, v in
                         df["month"].value_counts().sort_index().items()},
        "fill_stats": fill_stats,
    }
    print(f"[data] samples: {sample_path} ({meta['data_source']}), "
          f"rows={len(df)}, feature_sets={len(get_feature_sets())}, "
          f"feature_cols={len(all_feature_columns())}")
    return df, fill_stats, meta


# ------------------------------------------------------------------ baselines


def run_baselines(df: pd.DataFrame, horizons: Sequence[tuple[str, int]] = HORIZONS,
                  cap_test: int | None = LGB_TEST_CAP, seed: int = SEED) -> list[dict[str, Any]]:
    """Stay-put and dead-reckoning baselines on July test rows.

    Uses the same deterministic July cap as the tabular ablation so the ``n``
    matches the model rows; ``stay`` predicts the current position, ``dr`` the
    dead-reckoned future position already stored in the sample table.
    """
    rows: list[dict[str, Any]] = []
    for name, minutes in horizons:
        test_full = df[(df["month"] == 7) & df[f"{name}_lat"].notna()]
        test = cap_rows(test_full, cap_test, seed)
        for method in ("stay", "dr"):
            work = test.copy()
            if method == "stay":
                work["pred_lat"] = work["lat"]
                work["pred_lon"] = work["lon"]
            else:
                work["pred_lat"] = work[f"dr_{name}_lat"]
                work["pred_lon"] = work[f"dr_{name}_lon"]
            work["fut_lat"] = work[f"{name}_lat"]
            work["fut_lon"] = work[f"{name}_lon"]
            m = error_table(work)
            rows.append({
                "horizon": name,
                "horizon_min": minutes,
                "method": method,
                "n": m["n"],
                "mae": r4(m["mae"]),
                "rmse": r4(m["rmse"]),
                "moving_n": m["moving_n"],
                "moving_mae": r4(m["moving_mae"]),
                "berthed_n": m["berthed_n"],
                "berthed_mae": r4(m["berthed_mae"]),
            })
    return rows


# -------------------------------------------------------------------- helpers


def _select_horizon_rows(df: pd.DataFrame, horizon: str, cap_train: int | None,
                         cap_test: int | None, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Identical train/test rows used by every feature set for a horizon."""
    train_full = df[df["month"].isin([5, 6]) & df[f"{horizon}_lat"].notna()]
    test_full = df[(df["month"] == 7) & df[f"{horizon}_lat"].notna()]
    return (cap_rows(train_full, cap_train, seed),
            cap_rows(test_full, cap_test, seed))


def save_predictions(preds: pd.DataFrame, tag: str, horizon: str, set_name: str,
                     predictions_dir: str | Path) -> Path:
    out = Path(predictions_dir) / f"{tag}_{horizon}_{set_name}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    keep = [c for c in PRED_COLS if c in preds.columns]
    tmp = out.with_suffix(".parquet.tmp")
    preds[keep].to_parquet(tmp, index=False)
    tmp.replace(out)
    return out


def _row_from_table(horizon: str, minutes: int, set_name: str, n_features: int,
                    n_train: int, n_test: int, m: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "horizon": horizon,
        "horizon_min": minutes,
        "set": set_name,
        "n_features": int(n_features),
        "n_train": int(n_train),
        "n_test": int(n_test),
        "mae": r4(m["mae"]),
        "rmse": r4(m["rmse"]),
        "moving_mae": r4(m["moving_mae"]),
        "berthed_mae": r4(m["berthed_mae"]),
        "moving_n": int(m["moving_n"]),
        "berthed_n": int(m["berthed_n"]),
        "p95": r4(m["p95"]),
    }


def prediction_paths(predictions_dir: str | Path, tag: str, horizon: str,
                     set_name: str) -> Path:
    return Path(predictions_dir) / f"{tag}_{horizon}_{set_name}.parquet"


# ------------------------------------------------------------------- LightGBM


def record_importance_for_set(
    store: dict[str, dict[str, float]],
    horizon: str,
    set_name: str,
    importance: Mapping[str, float],
) -> None:
    """Only record feature importances when set_name == 'E' (fixes v1 overwrite bug)."""
    if str(set_name).strip().upper() == "E":
        store[horizon] = dict(importance)


def _fit_lgbm_pair(train: pd.DataFrame, test: pd.DataFrame, horizon: str,
                   features: Sequence[str], params: Mapping[str, Any] | None = None
                   ) -> tuple[np.ndarray, np.ndarray, dict[str, dict[str, float]]]:
    """Fit north/east residual LightGBM regressors and predict test rows."""
    from lightgbm import LGBMRegressor

    p = dict(LGB_PARAMS if params is None else params)
    x_train = train[list(features)].to_numpy(dtype=np.float32, copy=False)
    x_test = test[list(features)].to_numpy(dtype=np.float32, copy=False)
    preds: list[np.ndarray] = []
    importances: dict[str, dict[str, float]] = {}
    for target, label in (("north", f"res_{horizon}_north_km"),
                          ("east", f"res_{horizon}_east_km")):
        y = train[label].to_numpy(dtype=np.float64)
        model = LGBMRegressor(**p)
        model.fit(x_train, y)
        preds.append(np.asarray(model.predict(x_test), dtype=np.float64))
        gain = model.booster_.feature_importance(importance_type="gain")
        total = float(gain.sum()) or 1.0
        importances[target] = {str(f): float(g / total)
                               for f, g in zip(features, gain)}
    return preds[0], preds[1], importances


def run_lightgbm_ablation(
    df: pd.DataFrame,
    horizons: Sequence[tuple[str, int]] = HORIZONS,
    sets: Sequence[str] | None = None,
    cap_train: int | None = LGB_TRAIN_CAP,
    cap_test: int | None = LGB_TEST_CAP,
    seed: int = SEED,
    predictions_dir: str | Path | None = None,
    existing_rows: Iterable[dict[str, Any]] | None = None,
    on_row: Callable[[dict[str, Any]], None] | None = None,
    params: Mapping[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, float]]]:
    """LightGBM ablation across feature sets and horizons.

    ``existing_rows`` enables resumption: completed (horizon, set) pairs are
    skipped. ``on_row`` is called after each new row so callers can persist
    progress. Returns (rows, feature_importance_E_by_horizon).
    """
    feature_sets = get_feature_sets()
    set_names = list(sets) if sets is not None else ["A", "B", "C", "D", "E"]
    pred_dir = Path(predictions_dir) if predictions_dir is not None else \
        resolve_data_paths()["predictions_dir"]
    rows = list(existing_rows or [])
    done = {(r["horizon"], r["set"]) for r in rows}
    importances_e: dict[str, dict[str, float]] = {}

    for name, minutes in horizons:
        pending = [s for s in set_names if (name, s) not in done]
        if not pending:
            continue
        train, test = _select_horizon_rows(df, name, cap_train, cap_test, seed)
        if len(train) == 0 or len(test) == 0:
            print(f"[lgbm] {name}: empty split (train={len(train)}, test={len(test)}), skipping")
            continue
        print(f"[lgbm] {name}: train={len(train)} test={len(test)} "
              f"sets={pending}")
        for set_name in pending:
            feats = feature_sets[set_name]
            t0 = time.perf_counter()
            res_n, res_e, importances = _fit_lgbm_pair(train, test, name, feats, params)
            elapsed = time.perf_counter() - t0
            scored = predict_position_from_res(test, name, res_n, res_e)
            m = error_table(scored)
            row = _row_from_table(name, minutes, set_name, len(feats),
                                  len(train), len(test), m)
            save_predictions(scored, "lgb", name, set_name, pred_dir)
            # Equal-weight average of the north/east gain shares (Set E only).
            imp_avg = {
                f: round(0.5 * (importances["north"].get(f, 0.0)
                                + importances["east"].get(f, 0.0)), 6)
                for f in feats
            }
            record_importance_for_set(importances_e, name, set_name, imp_avg)
            rows.append(row)
            if on_row is not None:
                on_row(row)
            print(f"[lgbm] {name} {set_name}: mae {m['mae']:.4f} "
                  f"moving {m['moving_mae']:.4f} berthed {m['berthed_mae']:.4f} "
                  f"({elapsed:.1f}s)")
    return rows, importances_e


# ---------------------------------------------------------------- Spark GBT


def get_spark(master: str = "local[4]", app_name: str = "ais-tabular",
              driver_memory: str = "3g"):
    """Spark local session with the project's standard memory/shuffle settings."""
    from pyspark.sql import SparkSession

    return (SparkSession.builder
            .master(master)
            .appName(app_name)
            .config("spark.sql.shuffle.partitions", "16")
            .config("spark.ui.enabled", "false")
            .config("spark.driver.memory", driver_memory)
            .config("spark.driver.host", "127.0.0.1")
            .config("spark.driver.bindAddress", "127.0.0.1")
            .config("spark.sql.execution.arrow.pyspark.enabled", "true")
            .getOrCreate())


def _spark_gbt_predict(spark, train: pd.DataFrame, test: pd.DataFrame,
                       horizon: str, features: Sequence[str],
                       params: Mapping[str, Any] | None = None
                       ) -> tuple[np.ndarray, np.ndarray]:
    from pyspark.ml.feature import VectorAssembler
    from pyspark.ml.regression import GBTRegressor

    p = dict(SPARK_GBT_PARAMS if params is None else params)
    labels = [f"res_{horizon}_north_km", f"res_{horizon}_east_km"]

    tr = train[list(features) + labels].astype(np.float64).copy()
    tr["row_id"] = np.arange(len(tr), dtype=np.int64)
    sdf_tr = spark.createDataFrame(tr)
    va = VectorAssembler(inputCols=list(features), outputCol="features")
    asm_tr = va.transform(sdf_tr).select("features", *labels).persist()

    te = test[list(features)].astype(np.float64).copy()
    te["row_id"] = np.arange(len(te), dtype=np.int64)
    sdf_te = spark.createDataFrame(te)
    asm_te = va.transform(sdf_te).select("row_id", "features").persist()

    preds: list[np.ndarray] = []
    for label in labels:
        gbt = GBTRegressor(
            featuresCol="features", labelCol=label, predictionCol="prediction",
            lossType="absolute", maxDepth=int(p["maxDepth"]),
            maxIter=int(p["maxIter"]), seed=int(p["seed"]))
        model = gbt.fit(asm_tr)
        out = (model.transform(asm_te)
               .select("row_id", "prediction").toPandas())
        out = out.sort_values("row_id")
        if not (out["row_id"].to_numpy() == np.arange(len(te))).all():
            raise RuntimeError("Spark prediction row_id alignment failed")
        preds.append(out["prediction"].to_numpy(dtype=np.float64))
        del model, out
    asm_tr.unpersist()
    asm_te.unpersist()
    return preds[0], preds[1]


def run_spark_ablation(
    df: pd.DataFrame,
    horizons: Sequence[tuple[str, int]] = HORIZONS,
    sets: Sequence[str] | None = None,
    cap_train: int | None = SPARK_TRAIN_CAP,
    cap_test: int | None = SPARK_TEST_CAP,
    seed: int = SEED,
    predictions_dir: str | Path | None = None,
    existing_rows: Iterable[dict[str, Any]] | None = None,
    on_row: Callable[[dict[str, Any]], None] | None = None,
    spark=None,
    master: str = "local[4]",
    params: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Spark MLlib GBTRegressor ablation with frozen/tuned settings."""
    p = dict(SPARK_GBT_PARAMS if params is None else params)
    feature_sets = get_feature_sets()
    set_names = list(sets) if sets is not None else ["A", "B", "C", "D", "E"]
    pred_dir = Path(predictions_dir) if predictions_dir is not None else \
        resolve_data_paths()["predictions_dir"]
    rows = list(existing_rows or [])
    done = {(r["horizon"], r["set"]) for r in rows}
    own_spark = spark is None
    if own_spark:
        spark = get_spark(master=master, app_name="ais-spark-gbt")
    try:
        for name, minutes in horizons:
            pending = [s for s in set_names if (name, s) not in done]
            if not pending:
                continue
            train, test = _select_horizon_rows(df, name, cap_train, cap_test, seed)
            if len(train) == 0 or len(test) == 0:
                print(f"[spark] {name}: empty split, skipping")
                continue
            print(f"[spark] {name}: train={len(train)} test={len(test)} "
                  f"sets={pending} params={p}")
            for set_name in pending:
                feats = feature_sets[set_name]
                t0 = time.perf_counter()
                res_n, res_e = _spark_gbt_predict(spark, train, test, name,
                                                  feats, p)
                elapsed = time.perf_counter() - t0
                scored = predict_position_from_res(test, name, res_n, res_e)
                m = error_table(scored)
                row = _row_from_table(name, minutes, set_name, len(feats),
                                      len(train), len(test), m)
                save_predictions(scored, "spark", name, set_name, pred_dir)
                rows.append(row)
                if on_row is not None:
                    on_row(row)
                print(f"[spark] {name} {set_name}: mae {m['mae']:.4f} "
                      f"moving {m['moving_mae']:.4f} "
                      f"berthed {m['berthed_mae']:.4f} ({elapsed:.1f}s)")
    finally:
        if own_spark:
            spark.stop()
    return rows


# ------------------------------------------- extra sklearn ML families


def _fit_pair_sklearn(factory: Callable[[], Any], train: pd.DataFrame,
                      test: pd.DataFrame, horizon: str,
                      features: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
    """Fit two sklearn regressors (north/east residual) and predict test rows."""
    x_train = train[list(features)].to_numpy(dtype=np.float32, copy=False)
    x_test = test[list(features)].to_numpy(dtype=np.float32, copy=False)
    preds: list[np.ndarray] = []
    for label in (f"res_{horizon}_north_km", f"res_{horizon}_east_km"):
        y = train[label].to_numpy(dtype=np.float64)
        model = factory()
        model.fit(x_train, y)
        preds.append(np.asarray(model.predict(x_test), dtype=np.float64))
    return preds[0], preds[1]


def _ridge_factory(alpha: float):
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), Ridge(alpha=float(alpha)))


def _histgb_factory(params: Mapping[str, Any]):
    from sklearn.ensemble import HistGradientBoostingRegressor
    p = dict(params)
    p.setdefault("random_state", SEED)
    p.setdefault("early_stopping", False)
    return HistGradientBoostingRegressor(**p)


def _run_sklearn_ablation(
    df: pd.DataFrame, family: str, factory_for_set: Callable[[str], Callable[[], Any]],
    tag: str, horizons: Sequence[tuple[str, int]], sets: Sequence[str] | None,
    cap_train: int | None, cap_test: int | None, seed: int,
    predictions_dir: str | Path | None,
    existing_rows: Iterable[dict[str, Any]] | None,
    on_row: Callable[[dict[str, Any]], None] | None,
) -> list[dict[str, Any]]:
    feature_sets = get_feature_sets()
    set_names = list(sets) if sets is not None else ["A", "B", "C", "D", "E"]
    pred_dir = Path(predictions_dir) if predictions_dir is not None else \
        resolve_data_paths()["predictions_dir"]
    rows = list(existing_rows or [])
    done = {(r["horizon"], r["set"]) for r in rows}
    for name, minutes in horizons:
        pending = [s for s in set_names if (name, s) not in done]
        if not pending:
            continue
        train, test = _select_horizon_rows(df, name, cap_train, cap_test, seed)
        if len(train) == 0 or len(test) == 0:
            continue
        print(f"[{family}] {name}: train={len(train)} test={len(test)} sets={pending}")
        for set_name in pending:
            feats = feature_sets[set_name]
            t0 = time.perf_counter()
            res_n, res_e = _fit_pair_sklearn(
                factory_for_set(set_name), train, test, name, feats)
            elapsed = time.perf_counter() - t0
            scored = predict_position_from_res(test, name, res_n, res_e)
            m = error_table(scored)
            row = _row_from_table(name, minutes, set_name, len(feats),
                                  len(train), len(test), m)
            save_predictions(scored, tag, name, set_name, pred_dir)
            rows.append(row)
            if on_row is not None:
                on_row(row)
            print(f"[{family}] {name} {set_name}: mae {m['mae']:.4f} "
                  f"moving {m['moving_mae']:.4f} ({elapsed:.1f}s)")
    return rows


def run_ridge_ablation(
    df: pd.DataFrame, horizons: Sequence[tuple[str, int]] = HORIZONS,
    sets: Sequence[str] | None = None, cap_train: int | None = LGB_TRAIN_CAP,
    cap_test: int | None = LGB_TEST_CAP, seed: int = SEED,
    alpha: float = RIDGE_PARAMS["alpha"],
    predictions_dir: str | Path | None = None,
    existing_rows: Iterable[dict[str, Any]] | None = None,
    on_row: Callable[[dict[str, Any]], None] | None = None,
) -> list[dict[str, Any]]:
    """Linear (standardized Ridge) baseline across sets and horizons."""
    return _run_sklearn_ablation(
        df, "ridge", lambda _set: (lambda: _ridge_factory(alpha)), "ridge",
        horizons, sets, cap_train, cap_test, seed, predictions_dir,
        existing_rows, on_row)


def run_histgb_ablation(
    df: pd.DataFrame, horizons: Sequence[tuple[str, int]] = HORIZONS,
    sets: Sequence[str] | None = None, cap_train: int | None = LGB_TRAIN_CAP,
    cap_test: int | None = LGB_TEST_CAP, seed: int = SEED,
    params: Mapping[str, Any] | None = None,
    predictions_dir: str | Path | None = None,
    existing_rows: Iterable[dict[str, Any]] | None = None,
    on_row: Callable[[dict[str, Any]], None] | None = None,
) -> list[dict[str, Any]]:
    """sklearn HistGradientBoostingRegressor family across sets and horizons."""
    p = dict(HISTGB_PARAMS if params is None else params)
    p["random_state"] = seed
    return _run_sklearn_ablation(
        df, "hist_gb", lambda _set: (lambda: _histgb_factory(p)), "histgb",
        horizons, sets, cap_train, cap_test, seed, predictions_dir,
        existing_rows, on_row)


# ----------------------------------------------- June tuning / validation


def _validate_window(df: pd.DataFrame, horizon: str, cap_train: int | None,
                     cap_val: int | None, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """May train / June validation rows for tuning (July is never touched)."""
    train_full = df[(df["month"] == 5) & df[f"{horizon}_lat"].notna()]
    val_full = df[(df["month"] == 6) & df[f"{horizon}_lat"].notna()]
    return (cap_rows(train_full, cap_train, seed),
            cap_rows(val_full, cap_val, seed))


def _score_validation(val: pd.DataFrame, horizon: str, res_n: np.ndarray,
                      res_e: np.ndarray) -> dict[str, Any]:
    scored = predict_position_from_res(val, horizon, res_n, res_e)
    return error_table(scored)


def tune_ridge(df: pd.DataFrame, horizon: str = "p1800", set_name: str = "E",
               cap_train: int | None = TUNE_TRAIN_CAP,
               cap_val: int | None = TUNE_VAL_CAP, seed: int = SEED
               ) -> dict[str, Any]:
    """June validation grid for Ridge alpha (May trains, June scores)."""
    train, val = _validate_window(df, horizon, cap_train, cap_val, seed)
    feats = get_feature_sets()[set_name]
    minutes = HORIZON_MINUTES[horizon]
    grid = []
    for alpha in RIDGE_ALPHA_GRID:
        t0 = time.perf_counter()
        rn, re = _fit_pair_sklearn(lambda a=alpha: _ridge_factory(a),
                                   train, val, horizon, feats)
        m = _score_validation(val, horizon, rn, re)
        grid.append({"alpha": float(alpha), "val_mae": r4(m["mae"]),
                     "val_rmse": r4(m["rmse"]), "seconds": round(time.perf_counter() - t0, 2)})
        print(f"[tune ridge] alpha={alpha}: June mae {m['mae']:.4f}")
    best = min(grid, key=lambda r: r["val_mae"])
    return {"model": "ridge", "horizon": horizon, "horizon_min": minutes,
            "feature_set": set_name, "train_rows": len(train), "val_rows": len(val),
            "metric": "June MAE (km)", "tuning_split": "train May, validate June",
            "grid": grid, "chosen": {"alpha": best["alpha"]},
            "chosen_val_mae": best["val_mae"], "seed": seed}


def tune_lightgbm(df: pd.DataFrame, horizon: str = "p1800", set_name: str = "A",
                  cap_train: int | None = TUNE_TRAIN_CAP,
                  cap_val: int | None = TUNE_VAL_CAP, seed: int = SEED
                  ) -> dict[str, Any]:
    """June validation grid for LightGBM hyperparameters (May trains)."""
    train, val = _validate_window(df, horizon, cap_train, cap_val, seed)
    feats = get_feature_sets()[set_name]
    grid = []
    best_row = None
    best_params = None
    for overrides in LGB_TUNE_GRID:
        params = {**LGB_PARAMS, **overrides, "random_state": seed}
        t0 = time.perf_counter()
        rn, re, _ = _fit_lgbm_pair(train, val, horizon, feats, params)
        m = _score_validation(val, horizon, rn, re)
        row = {"num_leaves": int(params["num_leaves"]),
               "n_estimators": int(params["n_estimators"]),
               "learning_rate": float(params["learning_rate"]),
               "val_mae": r4(m["mae"]), "val_rmse": r4(m["rmse"]),
               "seconds": round(time.perf_counter() - t0, 2)}
        grid.append(row)
        if best_row is None or row["val_mae"] < best_row["val_mae"]:
            best_row = row
            best_params = params
        print(f"[tune lgbm] leaves={params['num_leaves']} "
              f"trees={params['n_estimators']} lr={params['learning_rate']}: "
              f"June mae {m['mae']:.4f}")
    return {"model": "lightgbm", "horizon": horizon,
            "horizon_min": HORIZON_MINUTES[horizon], "feature_set": set_name,
            "train_rows": len(train), "val_rows": len(val),
            "metric": "June MAE (km)", "tuning_split": "train May, validate June",
            "grid": grid, "chosen_params": best_params,
            "chosen": {"num_leaves": best_row["num_leaves"],
                       "n_estimators": best_row["n_estimators"],
                       "learning_rate": best_row["learning_rate"]},
            "chosen_val_mae": best_row["val_mae"], "seed": seed}


def tune_histgb(df: pd.DataFrame, horizon: str = "p1800", set_name: str = "E",
                cap_train: int | None = TUNE_TRAIN_CAP,
                cap_val: int | None = TUNE_VAL_CAP, seed: int = SEED
                ) -> dict[str, Any]:
    """June validation grid for HistGradientBoosting (May trains)."""
    train, val = _validate_window(df, horizon, cap_train, cap_val, seed)
    feats = get_feature_sets()[set_name]
    grid = []
    best_row = None
    best_params = None
    for overrides in HISTGB_TUNE_GRID:
        params = {**HISTGB_PARAMS, **overrides, "random_state": seed}
        t0 = time.perf_counter()
        rn, re = _fit_pair_sklearn(lambda p=params: _histgb_factory(p),
                                   train, val, horizon, feats)
        m = _score_validation(val, horizon, rn, re)
        row = {"max_leaf_nodes": int(params["max_leaf_nodes"]),
               "max_iter": int(params["max_iter"]),
               "learning_rate": float(params["learning_rate"]),
               "val_mae": r4(m["mae"]), "val_rmse": r4(m["rmse"]),
               "seconds": round(time.perf_counter() - t0, 2)}
        grid.append(row)
        if best_row is None or row["val_mae"] < best_row["val_mae"]:
            best_row = row
            best_params = params
        print(f"[tune histgb] leaves={params['max_leaf_nodes']} "
              f"iters={params['max_iter']} lr={params['learning_rate']}: "
              f"June mae {m['mae']:.4f}")
    return {"model": "hist_gb", "horizon": horizon,
            "horizon_min": HORIZON_MINUTES[horizon], "feature_set": set_name,
            "train_rows": len(train), "val_rows": len(val),
            "metric": "June MAE (km)", "tuning_split": "train May, validate June",
            "grid": grid, "chosen_params": best_params,
            "chosen": {"max_leaf_nodes": best_row["max_leaf_nodes"],
                       "max_iter": best_row["max_iter"],
                       "learning_rate": best_row["learning_rate"]},
            "chosen_val_mae": best_row["val_mae"], "seed": seed}


def tune_spark_gbt(df: pd.DataFrame, horizon: str = "p1800",
                   set_name: str = "A",
                   cap_train: int | None = SPARK_TUNE_TRAIN_CAP,
                   cap_val: int | None = SPARK_TUNE_VAL_CAP, seed: int = SEED,
                   spark=None, master: str = "local[4]") -> dict[str, Any]:
    """June validation grid for Spark GBT depth/iterations (May trains)."""
    train, val = _validate_window(df, horizon, cap_train, cap_val, seed)
    feats = get_feature_sets()[set_name]
    own = spark is None
    if own:
        spark = get_spark(master=master, app_name="ais-spark-tune")
    grid = []
    best_row = None
    try:
        for cfg in SPARK_TUNE_GRID:
            params = {"maxDepth": cfg["maxDepth"], "maxIter": cfg["maxIter"], "seed": seed}
            t0 = time.perf_counter()
            rn, re = _spark_gbt_predict(spark, train, val, horizon, feats, params)
            m = _score_validation(val, horizon, rn, re)
            row = {"maxDepth": int(cfg["maxDepth"]), "maxIter": int(cfg["maxIter"]),
                   "val_mae": r4(m["mae"]), "val_rmse": r4(m["rmse"]),
                   "seconds": round(time.perf_counter() - t0, 1)}
            grid.append(row)
            if best_row is None or row["val_mae"] < best_row["val_mae"]:
                best_row = row
            print(f"[tune spark] depth={cfg['maxDepth']} iters={cfg['maxIter']}: "
                  f"June mae {m['mae']:.4f} ({row['seconds']}s)")
    finally:
        if own:
            spark.stop()
    if best_row is None:
        raise RuntimeError("Spark GBT tuning produced no rows")
    return {"model": "spark_gbt", "horizon": horizon,
            "horizon_min": HORIZON_MINUTES[horizon], "feature_set": set_name,
            "train_rows": len(train), "val_rows": len(val),
            "metric": "June MAE (km)", "tuning_split": "train May, validate June",
            "grid": grid,
            "chosen": {"maxDepth": best_row["maxDepth"],
                       "maxIter": best_row["maxIter"]},
            "chosen_val_mae": best_row["val_mae"], "seed": seed}


def run_sklearn_validation(
    df: pd.DataFrame, lgb_params: Mapping[str, Any], ridge_alpha: float,
    histgb_params: Mapping[str, Any], sets: Sequence[str] = ("A", "E"),
    horizons: Sequence[tuple[str, int]] = HORIZONS,
    cap_train: int | None = VAL_TRAIN_CAP, cap_val: int | None = VAL_VAL_CAP,
    seed: int = SEED,
) -> list[dict[str, Any]]:
    """June validation metrics for Ridge, LightGBM and HistGB (May-trained)."""
    feature_sets = get_feature_sets()
    rows: list[dict[str, Any]] = []
    for name, minutes in horizons:
        train, val = _validate_window(df, name, cap_train, cap_val, seed)
        if len(train) == 0 or len(val) == 0:
            continue
        for set_name in sets:
            feats = feature_sets[set_name]
            x_lgb = {**dict(lgb_params), "random_state": seed}
            x_hist = {**dict(histgb_params), "random_state": seed}
            for model_name, runner in (
                ("ridge", lambda: _fit_pair_sklearn(
                    lambda: _ridge_factory(ridge_alpha), train, val, name, feats)),
                ("lightgbm", lambda: _fit_lgbm_pair(
                    train, val, name, feats, x_lgb)[:2]),
                ("hist_gb", lambda: _fit_pair_sklearn(
                    lambda: _histgb_factory(x_hist), train, val, name, feats)),
            ):
                t0 = time.perf_counter()
                rn, re = runner()
                m = _score_validation(val, name, rn, re)
                rows.append({
                    "horizon": name, "horizon_min": minutes,
                    "model": model_name, "set": set_name,
                    "n_train": int(len(train)), "n_val": int(len(val)),
                    "mae": r4(m["mae"]), "rmse": r4(m["rmse"]),
                    "moving_mae": r4(m["moving_mae"]),
                    "berthed_mae": r4(m["berthed_mae"]),
                    "seconds": round(time.perf_counter() - t0, 1),
                })
                print(f"[val] {name} {model_name} {set_name}: June mae {m['mae']:.4f}")
    return rows


def run_spark_validation(
    df: pd.DataFrame, spark_params: Mapping[str, Any],
    sets: Sequence[str] = ("A", "E"),
    horizons: Sequence[tuple[str, int]] = HORIZONS,
    cap_train: int | None = SPARK_VAL_TRAIN_CAP,
    cap_val: int | None = SPARK_VAL_VAL_CAP, seed: int = SEED,
    spark=None, master: str = "local[4]",
) -> list[dict[str, Any]]:
    """June validation metrics for Spark GBT (May-trained, frozen settings)."""
    feature_sets = get_feature_sets()
    own = spark is None
    if own:
        spark = get_spark(master=master, app_name="ais-spark-validation")
    rows: list[dict[str, Any]] = []
    try:
        for name, minutes in horizons:
            train, val = _validate_window(df, name, cap_train, cap_val, seed)
            if len(train) == 0 or len(val) == 0:
                continue
            for set_name in sets:
                feats = feature_sets[set_name]
                t0 = time.perf_counter()
                rn, re = _spark_gbt_predict(spark, train, val, name, feats,
                                            spark_params)
                m = _score_validation(val, name, rn, re)
                rows.append({
                    "horizon": name, "horizon_min": minutes,
                    "model": "spark_gbt", "set": set_name,
                    "n_train": int(len(train)), "n_val": int(len(val)),
                    "mae": r4(m["mae"]), "rmse": r4(m["rmse"]),
                    "moving_mae": r4(m["moving_mae"]),
                    "berthed_mae": r4(m["berthed_mae"]),
                    "seconds": round(time.perf_counter() - t0, 1),
                })
                print(f"[val] {name} spark_gbt {set_name}: June mae {m['mae']:.4f}")
    finally:
        if own:
            spark.stop()
    return rows


def load_predictions(predictions_dir: str | Path, tag: str, horizon: str,
                     set_name: str) -> pd.DataFrame:
    path = prediction_paths(predictions_dir, tag, horizon, set_name)
    if not path.exists():
        raise FileNotFoundError(f"prediction table missing: {path}")
    return pd.read_parquet(path)


# ------------------------------------------------------------------ v2 models


def _call_adaptive_sample_train(df: pd.DataFrame, seed: int = SEED) -> pd.DataFrame:
    try:
        from ais.resample import adaptive_sample_train

        return adaptive_sample_train(df, seed=seed)
    except ImportError:
        if len(df) == 0:
            return df.reset_index(drop=True)
        rng = np.random.default_rng(seed)
        speed = df["speed"].to_numpy(dtype=np.float64)
        maneuver = (
            df["is_maneuver"].to_numpy(dtype=np.int8)
            if "is_maneuver" in df.columns
            else np.zeros(len(df), dtype=np.int8)
        )
        keep_prob = np.where(
            maneuver == 1,
            ADAPTIVE_KEEP_RATES["maneuver"],
            np.where(
                speed > 0.5,
                ADAPTIVE_KEEP_RATES["straight_moving"],
                ADAPTIVE_KEEP_RATES["berthed"],
            ),
        )
        mask = rng.random(len(df)) < keep_prob
        return df.loc[mask].reset_index(drop=True)


def _call_uniform_sample_train(
    df: pd.DataFrame,
    seed: int = SEED,
    target_n: int | None = None,
) -> pd.DataFrame:
    try:
        from ais.resample import uniform_sample_train

        sig = inspect.signature(uniform_sample_train)
        kwargs: dict[str, Any] = {}
        if "seed" in sig.parameters:
            kwargs["seed"] = seed
        if target_n is not None:
            if "target_n" in sig.parameters:
                kwargs["target_n"] = int(target_n)
                return uniform_sample_train(df, **kwargs)
            if "keep_rate" in sig.parameters and len(df) > 0:
                kwargs["keep_rate"] = min(1.0, float(target_n) / float(len(df)))
                sampled = uniform_sample_train(df, **kwargs)
                return cap_rows(sampled, target_n, seed=seed)
        sampled = uniform_sample_train(df, **kwargs)
        if target_n is not None:
            if len(sampled) >= target_n:
                return cap_rows(sampled, target_n, seed=seed)
            return cap_rows(df, target_n, seed=seed)
        return sampled
    except ImportError:
        if target_n is not None:
            return cap_rows(df, target_n, seed=seed)
        return df.reset_index(drop=True)


def _call_uniform_sample_test(
    df: pd.DataFrame,
    stride_steps: int = TEST_STRIDE_STEPS,
) -> pd.DataFrame:
    try:
        from ais.resample import uniform_sample_test

        sig = inspect.signature(uniform_sample_test)
        if "stride_steps" in sig.parameters:
            return uniform_sample_test(df, stride_steps=stride_steps)
        if "stride" in sig.parameters:
            return uniform_sample_test(df, stride=stride_steps)
        return uniform_sample_test(df, stride_steps)
    except ImportError:
        if len(df) == 0:
            return df.reset_index(drop=True)
        if "step_idx" in df.columns:
            mask = (df["step_idx"].to_numpy(dtype=np.int64) % int(stride_steps)) == 0
            return df.loc[mask].reset_index(drop=True)
        return df.iloc[:: int(stride_steps)].reset_index(drop=True)


def _read_v2_split_partitions(
    resampled_dir: Path,
    months: Sequence[tuple[int, int]],
    horizon: str,
) -> pd.DataFrame:
    valid_col = f"valid_{horizon}"
    frames: list[pd.DataFrame] = []
    for year, month in months:
        part_dir = resampled_dir / f"year={int(year):04d}" / f"month={int(month):02d}"
        if not part_dir.exists():
            raise FileNotFoundError(f"resampled partition missing: {part_dir}")
        part = pd.read_parquet(part_dir)
        if "year" not in part.columns:
            part["year"] = np.int32(year)
        if "month" not in part.columns:
            part["month"] = np.int32(month)
        if valid_col not in part.columns:
            raise KeyError(f"missing {valid_col!r} in partition {part_dir}")
        part = part.loc[part[valid_col] == 1]
        if len(part):
            frames.append(part)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def load_resampled_split(
    profile: str,
    root: str | Path | None = None,
    horizon: str = "p3600",
    adaptive_train: bool = True,
    test_stride: int = TEST_STRIDE_STEPS,
    max_train_rows: int | None = None,
    seed: int = SEED,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Load v2 resampled partitions for ``profile``, sample splits, and fit train-only fills."""
    if profile not in PROFILES:
        raise KeyError(f"unknown profile {profile!r}; expected one of {list(PROFILES)}")
    resampled_dir = (
        Path(root) / "data/work_v2/resampled"
        if root is not None
        else WORK_V2_RESAMPLED
    )
    split_cfg = PROFILES[profile]
    train_raw = _read_v2_split_partitions(resampled_dir, split_cfg["train"], horizon)
    val_raw = _read_v2_split_partitions(resampled_dir, split_cfg["val"], horizon)
    test_raw = _read_v2_split_partitions(resampled_dir, split_cfg["test"], horizon)

    if adaptive_train:
        train_df = _call_adaptive_sample_train(train_raw, seed=seed)
    else:
        train_df = _call_uniform_sample_train(train_raw, seed=seed)
    if max_train_rows is not None:
        train_df = cap_rows(train_df, max_train_rows, seed=seed)

    test_df = _call_uniform_sample_test(test_raw, stride_steps=test_stride)
    val_df = _call_uniform_sample_test(val_raw, stride_steps=test_stride)
    if len(val_df) < 5_000 and test_stride > 5:
        val_df = _call_uniform_sample_test(val_raw, stride_steps=5)

    all_cols = all_feature_columns_v2()
    train_df, fill_stats = apply_fill_rules_v2(train_df, feature_cols=all_cols)
    medians = fill_stats["medians"]
    val_df = apply_fitted_fill_rules_v2(val_df, medians, feature_cols=all_cols)
    test_df = apply_fitted_fill_rules_v2(test_df, medians, feature_cols=all_cols)

    seen_vessels = (
        sorted(train_df["vessel_id"].dropna().astype(str).unique().tolist())
        if "vessel_id" in train_df.columns and len(train_df)
        else []
    )
    meta: dict[str, Any] = {
        "profile": profile,
        "horizon": horizon,
        "adaptive_train": bool(adaptive_train),
        "test_stride": int(test_stride),
        "max_train_rows": max_train_rows,
        "resampled_dir": str(resampled_dir),
        "n_train_raw": int(len(train_raw)),
        "n_val_raw": int(len(val_raw)),
        "n_test_raw": int(len(test_raw)),
        "n_train": int(len(train_df)),
        "n_val": int(len(val_df)),
        "n_test": int(len(test_df)),
        "n_train_vessels": len(seen_vessels),
        "seen_vessels": seen_vessels,
        "fill_stats": fill_stats,
    }
    print(
        f"[data v2] profile={profile} horizon={horizon} "
        f"train={len(train_df)} (raw={len(train_raw)}, adaptive={adaptive_train}) "
        f"val={len(val_df)} test={len(test_df)}"
    )
    return train_df, val_df, test_df, meta


def save_predictions_v2(
    preds: pd.DataFrame,
    tag: str,
    horizon: str,
    set_name: str,
    predictions_dir: str | Path,
) -> Path:
    """Atomically save v2 prediction table with canonical metadata and error columns."""
    out = Path(predictions_dir) / f"{tag}_{horizon}_{set_name}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    keep = [c for c in PRED_COLS_V2 if c in preds.columns]
    tmp = out.with_suffix(".parquet.tmp")
    preds[keep].to_parquet(tmp, index=False)
    tmp.replace(out)
    return out


def run_baselines_v2(
    test_df: pd.DataFrame,
    horizon: str,
    minutes: int,
) -> list[dict[str, Any]]:
    """Stay-Put and Fixed Dead-Reckoning baselines on identical v2 test windows."""
    rows: list[dict[str, Any]] = []
    fut_lat = test_df[f"{horizon}_lat"].to_numpy(dtype=np.float64)
    fut_lon = test_df[f"{horizon}_lon"].to_numpy(dtype=np.float64)
    for method in ("stay", "dr"):
        if method == "stay":
            pred_lat = test_df["lat"].to_numpy(dtype=np.float64)
            pred_lon = test_df["lon"].to_numpy(dtype=np.float64)
        else:
            pred_lat = test_df[f"dr_{horizon}_lat"].to_numpy(dtype=np.float64)
            pred_lon = test_df[f"dr_{horizon}_lon"].to_numpy(dtype=np.float64)
        err = haversine_km(pred_lat, pred_lon, fut_lat, fut_lon)
        m = error_table_from_errors(test_df, err)
        rows.append({
            "horizon": horizon,
            "horizon_min": int(minutes),
            "method": method,
            "n": m["n"],
            "mae": r4(m["mae"]),
            "rmse": r4(m["rmse"]),
            "p95": r4(m["p95"]),
            "moving_n": m["moving_n"],
            "moving_mae": r4(m["moving_mae"]),
            "berthed_n": m["berthed_n"],
            "berthed_mae": r4(m["berthed_mae"]),
        })
    return rows


def _prepare_lgbm_v2_features(
    df: pd.DataFrame,
    features: Sequence[str],
) -> tuple[pd.DataFrame, list[str]]:
    """Prepare DataFrame for LightGBM v2 with native categorical columns."""
    cat_cols = [c for c in CATEGORICAL_COLS_V2 if c in features]
    out = pd.DataFrame(index=df.index)
    for col in features:
        if col in cat_cols:
            vals = pd.to_numeric(df[col], errors="coerce")
            cats = _V2_CAT_CATEGORIES[col]
            out[col] = pd.Categorical(vals.astype("Int64"), categories=cats)
        else:
            out[col] = pd.to_numeric(df[col], errors="coerce").astype(np.float32)
    return out, cat_cols


def _fit_lgbm_v2_pair(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame | None,
    test_df: pd.DataFrame,
    horizon: str,
    features: Sequence[str],
    params: Mapping[str, Any] | None = None,
    seed: int = SEED,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray | None,
    np.ndarray | None,
    dict[str, dict[str, float]],
]:
    from lightgbm import LGBMRegressor

    p = {**LGB_V2_PARAMS, **(dict(params) if params is not None else {})}
    p.setdefault("objective", "regression_l1")
    p["random_state"] = int(seed)

    x_train, cat_cols = _prepare_lgbm_v2_features(train_df, features)
    x_test, _ = _prepare_lgbm_v2_features(test_df, features)
    has_val = val_df is not None and len(val_df) > 0
    x_val = _prepare_lgbm_v2_features(val_df, features)[0] if has_val else None

    test_preds: list[np.ndarray] = []
    val_preds: list[np.ndarray] = []
    importances: dict[str, dict[str, float]] = {}

    for target, label in (
        ("north", f"res_{horizon}_north_km"),
        ("east", f"res_{horizon}_east_km"),
    ):
        y = train_df[label].to_numpy(dtype=np.float64)
        model = LGBMRegressor(**p)
        fit_kwargs: dict[str, Any] = {}
        if cat_cols:
            fit_kwargs["categorical_feature"] = cat_cols
        model.fit(x_train, y, **fit_kwargs)
        test_preds.append(np.asarray(model.predict(x_test), dtype=np.float64))
        if x_val is not None:
            val_preds.append(np.asarray(model.predict(x_val), dtype=np.float64))
        gain = model.booster_.feature_importance(importance_type="gain")
        total = float(gain.sum()) or 1.0
        importances[target] = {
            str(f): float(g / total) for f, g in zip(features, gain)
        }

    return (
        test_preds[0],
        test_preds[1],
        val_preds[0] if has_val else None,
        val_preds[1] if has_val else None,
        importances,
    )


def run_lightgbm_v2(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame | None,
    test_df: pd.DataFrame,
    horizon: str,
    minutes: int,
    sets: Sequence[str] = FEATURE_SET_NAMES_V2,
    params: Mapping[str, Any] | None = None,
    predictions_dir: str | Path | None = None,
    tag: str = "lgb_v2",
    seed: int = SEED,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, float]]]:
    """Train and evaluate v2 LightGBM L1 models with native categoricals across sets."""
    feature_sets = get_feature_sets_v2()
    rows: list[dict[str, Any]] = []
    importances_e: dict[str, dict[str, float]] = {}

    for set_name in sets:
        feats = feature_sets[set_name]
        t0 = time.perf_counter()
        res_n, res_e, val_n, val_e, importances = _fit_lgbm_v2_pair(
            train_df, val_df, test_df, horizon, feats, params=params, seed=seed
        )
        elapsed = time.perf_counter() - t0

        scored = predict_position_from_res(test_df, horizon, res_n, res_e)
        m = error_table(scored)
        row = _row_from_table(
            horizon, int(minutes), set_name, len(feats), len(train_df), len(test_df), m
        )
        if val_df is not None and val_n is not None and val_e is not None:
            val_scored = predict_position_from_res(val_df, horizon, val_n, val_e)
            vm = error_table(val_scored)
            row["n_val"] = int(len(val_df))
            row["val_mae"] = r4(vm["mae"])
            row["val_moving_mae"] = r4(vm["moving_mae"])
        else:
            row["n_val"] = 0
            row["val_mae"] = None
            row["val_moving_mae"] = None

        if predictions_dir is not None:
            save_predictions_v2(scored, tag, horizon, set_name, predictions_dir)

        imp_avg = {
            f: round(
                0.5 * (importances["north"].get(f, 0.0) + importances["east"].get(f, 0.0)),
                6,
            )
            for f in feats
        }
        record_importance_for_set(importances_e, horizon, set_name, imp_avg)
        rows.append(row)
        val_str = (
            f"val_mae {row['val_mae']:.4f} val_moving {row['val_moving_mae']:.4f} "
            if row["val_mae"] is not None
            else ""
        )
        print(
            f"[lgb_v2] {horizon} {set_name}: {val_str}"
            f"test_mae {m['mae']:.4f} moving {m['moving_mae']:.4f} "
            f"berthed {m['berthed_mae']:.4f} ({elapsed:.1f}s)"
        )
    return rows, importances_e


def _write_parquet_chunks(
    df: pd.DataFrame,
    out_dir: Path,
    chunk_rows: int = 100_000,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    n = len(df)
    if n == 0:
        df.to_parquet(out_dir / "part-00000.parquet", index=False)
        return
    for idx, start in enumerate(range(0, n, chunk_rows)):
        df.iloc[start : start + chunk_rows].to_parquet(
            out_dir / f"part-{idx:05d}.parquet", index=False
        )


def _spark_gbt_predict_v2(
    spark,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    horizon: str,
    features: Sequence[str],
    params: Mapping[str, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    from pyspark.ml.feature import VectorAssembler
    from pyspark.ml.regression import GBTRegressor

    p = {**SPARK_GBT_V2_PARAMS, **(dict(params) if params is not None else {})}
    labels = [f"res_{horizon}_north_km", f"res_{horizon}_east_km"]
    feat_list = list(features)

    with tempfile.TemporaryDirectory(prefix="ais_spark_v2_") as tmp_root:
        tmp_dir = Path(tmp_root)
        tr = train_df[feat_list + labels].astype(np.float64).copy()
        tr["row_id"] = np.arange(len(tr), dtype=np.int64)
        te = test_df[feat_list].astype(np.float64).copy()
        te["row_id"] = np.arange(len(te), dtype=np.int64)

        tr_dir = tmp_dir / "train"
        te_dir = tmp_dir / "test"
        _write_parquet_chunks(tr, tr_dir)
        _write_parquet_chunks(te, te_dir)

        sdf_tr = spark.read.parquet(str(tr_dir))
        sdf_te = spark.read.parquet(str(te_dir))
        va = VectorAssembler(inputCols=feat_list, outputCol="features")
        asm_tr = va.transform(sdf_tr).select("features", *labels).persist()
        asm_te = va.transform(sdf_te).select("row_id", "features").persist()

        preds: list[np.ndarray] = []
        expected_ids = np.arange(len(te), dtype=np.int64)
        try:
            for idx, label in enumerate(labels):
                gbt = GBTRegressor(
                    featuresCol="features",
                    labelCol=label,
                    predictionCol="prediction",
                    lossType="absolute",
                    maxDepth=int(p["maxDepth"]),
                    maxIter=int(p["maxIter"]),
                    seed=int(p["seed"]),
                )
                model = gbt.fit(asm_tr)
                pred_dir = tmp_dir / f"pred_{idx}"
                (
                    model.transform(asm_te)
                    .select("row_id", "prediction")
                    .write.mode("overwrite")
                    .parquet(str(pred_dir))
                )
                out = pd.read_parquet(pred_dir).sort_values("row_id")
                if not np.array_equal(out["row_id"].to_numpy(dtype=np.int64), expected_ids):
                    raise RuntimeError("Spark v2 prediction row_id alignment failed")
                preds.append(out["prediction"].to_numpy(dtype=np.float64))
                del model, out
        finally:
            asm_tr.unpersist()
            asm_te.unpersist()

    return preds[0], preds[1]


def run_spark_gbt_v2(
    spark,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    horizon: str,
    minutes: int,
    sets: Sequence[str] = ("A", "E"),
    params: Mapping[str, Any] | None = None,
    predictions_dir: str | Path | None = None,
    cap_train: int | None = 250_000,
    cap_test: int | None = None,
    seed: int = SEED,
) -> list[dict[str, Any]]:
    """Run Spark MLlib GBTRegressor (lossType='absolute') on v2 sets A and E."""
    p = {**SPARK_GBT_V2_PARAMS, **(dict(params) if params is not None else {})}
    p["seed"] = int(p.get("seed", seed))
    feature_sets = get_feature_sets_v2()

    allowed = {"A", "E"}
    set_list = [s for s in sets if s in allowed]
    if len(set_list) != len(list(sets)):
        invalid = [s for s in sets if s not in allowed]
        raise ValueError(f"Spark v2 only supports sets ('A', 'E'), got {invalid}")

    tr_capped = cap_rows(train_df, cap_train, seed=seed)
    te_capped = cap_rows(test_df, cap_test, seed=seed)

    own_spark = spark is None
    if own_spark:
        spark = get_spark(app_name="ais-spark-gbt-v2")

    rows: list[dict[str, Any]] = []
    try:
        for set_name in set_list:
            feats = feature_sets[set_name]
            t0 = time.perf_counter()
            res_n, res_e = _spark_gbt_predict_v2(
                spark, tr_capped, te_capped, horizon, feats, p
            )
            elapsed = time.perf_counter() - t0
            scored = predict_position_from_res(te_capped, horizon, res_n, res_e)
            m = error_table(scored)
            row = _row_from_table(
                horizon, int(minutes), set_name, len(feats),
                len(tr_capped), len(te_capped), m,
            )
            if predictions_dir is not None:
                save_predictions_v2(scored, "spark_v2", horizon, set_name, predictions_dir)
            rows.append(row)
            print(
                f"[spark_v2] {horizon} {set_name}: mae {m['mae']:.4f} "
                f"moving {m['moving_mae']:.4f} berthed {m['berthed_mae']:.4f} "
                f"({elapsed:.1f}s)"
            )
    finally:
        if own_spark:
            spark.stop()
    return rows


def run_adaptive_vs_uniform_lgb(
    train_df_full: pd.DataFrame,
    val_df: pd.DataFrame | None,
    test_df: pd.DataFrame,
    horizon: str = "p3600",
    minutes: int = 60,
    params: Mapping[str, Any] | None = None,
    seed: int = SEED,
) -> list[dict[str, Any]]:
    """Compare adaptive vs uniform training sampling on Set E evaluated on identical test_df."""
    valid_col = f"valid_{horizon}"
    if valid_col in train_df_full.columns:
        pool = train_df_full.loc[train_df_full[valid_col] == 1].reset_index(drop=True)
    else:
        pool = train_df_full.reset_index(drop=True)

    tr_adaptive = _call_adaptive_sample_train(pool, seed=seed)
    tr_uniform_matched = _call_uniform_sample_train(
        pool, seed=seed, target_n=len(tr_adaptive)
    )
    tr_uniform_full = _call_uniform_sample_train(pool, seed=seed, target_n=None)

    feats_e = get_feature_sets_v2()["E"]
    all_cols = all_feature_columns_v2()
    rows: list[dict[str, Any]] = []

    for sampling_name, tr_arm in (
        ("adaptive", tr_adaptive),
        ("uniform_matched", tr_uniform_matched),
        ("uniform_full", tr_uniform_full),
    ):
        tr_filled, fill_stats = apply_fill_rules_v2(tr_arm, feature_cols=all_cols)
        medians = fill_stats["medians"]
        val_filled = (
            apply_fitted_fill_rules_v2(val_df, medians, feature_cols=all_cols)
            if val_df is not None and len(val_df) > 0
            else None
        )
        test_filled = apply_fitted_fill_rules_v2(test_df, medians, feature_cols=all_cols)

        t0 = time.perf_counter()
        res_n, res_e, val_n, val_e, _ = _fit_lgbm_v2_pair(
            tr_filled, val_filled, test_filled, horizon, feats_e, params=params, seed=seed
        )
        elapsed = time.perf_counter() - t0

        scored = predict_position_from_res(test_filled, horizon, res_n, res_e)
        m = error_table(scored)

        if "is_maneuver" in scored.columns:
            man_mask = (
                (scored["is_maneuver"].to_numpy(dtype=np.int8) == 1)
                & (scored["speed"].to_numpy(dtype=np.float64) > 0.5)
            )
            man_n = int(man_mask.sum())
            man_mae = r4(float(scored.loc[man_mask, "err_km"].mean())) if man_n else 0.0
        else:
            man_n = 0
            man_mae = None

        if val_filled is not None and val_n is not None and val_e is not None:
            val_scored = predict_position_from_res(val_filled, horizon, val_n, val_e)
            vm = error_table(val_scored)
            val_mae = r4(vm["mae"])
            val_moving_mae = r4(vm["moving_mae"])
            n_val = int(len(val_filled))
        else:
            val_mae = None
            val_moving_mae = None
            n_val = 0

        row: dict[str, Any] = {
            "sampling": sampling_name,
            "horizon": horizon,
            "horizon_min": int(minutes),
            "set": "E",
            "n_train": int(len(tr_filled)),
            "n_val": n_val,
            "n_test": int(len(test_filled)),
            "val_mae": val_mae,
            "val_moving_mae": val_moving_mae,
            "mae": r4(m["mae"]),
            "rmse": r4(m["rmse"]),
            "moving_mae": r4(m["moving_mae"]),
            "berthed_mae": r4(m["berthed_mae"]),
            "maneuver_n": man_n,
            "maneuver_mae": man_mae,
            "moving_n": int(m["moving_n"]),
            "berthed_n": int(m["berthed_n"]),
            "p95": r4(m["p95"]),
            "seconds": round(elapsed, 2),
        }
        rows.append(row)
        print(
            f"[ablation adaptive_vs_uniform] {sampling_name} ({horizon} E, n_train={len(tr_filled)}): "
            f"mae {m['mae']:.4f} moving {m['moving_mae']:.4f} ({elapsed:.1f}s)"
        )

    return rows
