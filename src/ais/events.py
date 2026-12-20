"""Movement-event start classification from the preceding trajectory.

Label universe: every cleaned dynamic message (the samples table carries the
same 1.43M-message universe as clean, plus trailing/context features). The
synopses rows only carry annotations, so sampling them would leave no
negative examples. A class-C start table is built from the synopses; a message
at time t is positive for class C iff the vessel has a C_START annotation in
[t, t + 600 s). The census contains no GAP_START (only GAP_END), so the GAP
class is dropped (planned contingency).

Models compared per class (one-vs-rest):
* ``always_no``  - no-event baseline (F1 = 0, precision/recall = 0, PR-AUC =
  test prevalence);
* ``logreg``     - Spark MLlib LogisticRegression with inverse-prevalence
  class weights;
* ``rf``         - Spark MLlib RandomForestClassifier with class weights;
* ``lgbm``       - LightGBM binary classifier with scale_pos_weight.

Threshold tuning: for every model/class a May-trained model scores the June
validation cap and the probability threshold maximising F1 is selected; the
final model is retrained on May+June (frozen threshold) and evaluated once on
Jul. PR-AUC is threshold-free (sklearn average_precision_score) and compared
with the always-no baseline (prevalence). Reported honestly: near-prevalence
PR-AUC is a null result.
"""

from __future__ import annotations

import ast
import csv
import io
import time
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import pandas as pd

from ais.metrics import (
    SEED, apply_fill_rules, cap_rows, resolve_data_paths, r4, utc_now_iso,
    write_json,
)
from ais.models_tabular import get_spark

MONTH_ABBR = {1: "jan", 2: "feb", 3: "mar", 4: "apr", 5: "may", 6: "jun", 7: "jul", 8: "aug", 9: "sep", 10: "oct", 11: "nov", 12: "dec"}
CLASSES = ["STOP", "CHANGE_IN_SPEED", "SLOW_MOTION"]
GAP_CLASSES = ["GAP"]
LABEL_WINDOW_S = 600
GAP_NOTE = ("No GAP_START annotations exist in the corpus (only GAP_END); "
            "the GAP class is dropped.")
EVENT_FEATURES = [
    "speed", "course", "heading", "dlat", "dlon", "dspeed", "dcourse",
    "dt_prev", "speed_roll5", "msg_idx", "hour", "lat", "lon",
    "dist_nearest_harbour_km", "in_territorial_waters", "shiptype",
]
MODEL_KINDS = ("logreg", "rf", "lgbm")
ALL_MODELS = ("always_no",) + MODEL_KINDS
# Bounded caps for Spark LR/RF runtime on the shared laptop (documented in
# reports/events.json); deterministic cap_rows(seed=42), identical across models.
TUNE_TRAIN_CAP = 150_000
TUNE_VAL_CAP = 150_000
TRAIN_CAP = 250_000
TEST_CAP = 150_000

LGB_EVENT_PARAMS: dict[str, Any] = {
    "n_estimators": 300,
    "learning_rate": 0.05,
    "num_leaves": 63,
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


def best_f1_threshold(y_true: Sequence[int], prob: Sequence[float]
                      ) -> tuple[float, float]:
    """Threshold maximising F1 over probability cut-offs (ties handled).

    Evaluates only cut-offs at the end of each tied-score group so that
    ``prob >= threshold`` reproduces the exact operating point. Returns
    ``(threshold, best_f1)``; default ``(0.5, 0.0)`` when there are no
    positives.
    """
    y = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(prob, dtype=np.float64)
    if y.size == 0 or y.sum() == 0:
        return 0.5, 0.0
    order = np.argsort(-p, kind="mergesort")
    ys = y[order]
    ps = p[order]
    tp = np.cumsum(ys)
    fp = np.cumsum(1 - ys)
    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / float(ys.sum())
    denom = precision + recall
    f1 = np.where(denom > 0, 2.0 * precision * recall / np.maximum(denom, 1e-12), 0.0)
    # Only cut-offs after all rows with the same probability are valid.
    is_group_end = np.r_[ps[1:] != ps[:-1], True]
    cand = np.flatnonzero(is_group_end)
    best_pos = cand[int(np.argmax(f1[cand]))]
    return float(ps[best_pos]), float(f1[best_pos])


def load_event_starts(synopses_path: str | Path | None = None,
                      root: str | Path | None = None,
                      year_months: Sequence[tuple[int, int]] | None = None
                      ) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Parse synopses annotations -> event starts + census."""
    paths = resolve_data_paths(root)
    path = Path(synopses_path) if synopses_path is not None else paths["synopses"]
    if not path.exists():
        raise FileNotFoundError(f"synopses archive not found: {path}")
    yms = year_months if year_months is not None else [(2017, 5), (2017, 6), (2017, 7)]
    rows: list[tuple[int, str, str]] = []
    census: Counter[str] = Counter()
    with zipfile.ZipFile(path) as zf:
        names = set(zf.namelist())
        for yr, mo in yms:
            abbr = MONTH_ABBR[mo]
            member = f"ais_synopses/{yr}/unipi_ais_synopses_{abbr}_{yr}.csv"
            if member not in names:
                raise FileNotFoundError(f"missing {member} in {path}")
            with zf.open(member) as raw:
                text = io.TextIOWrapper(raw, encoding="utf-8", errors="replace",
                                        newline="")
                reader = csv.reader(text)
                header = next(reader)
                i_t = header.index("t")
                i_v = header.index("vessel_id")
                i_a = header.index("annotations")
                for row in reader:
                    if len(row) <= i_a:
                        continue
                    raw_ann = row[i_a]
                    if not raw_ann:
                        continue
                    try:
                        anns = ast.literal_eval(raw_ann)
                    except (ValueError, SyntaxError):
                        continue
                    if not isinstance(anns, (list, tuple)):
                        continue
                    try:
                        t = int(row[i_t])
                    except (ValueError, TypeError):
                        continue
                    vessel = row[i_v]
                    for a in anns:
                        a = str(a).strip("'\" ")
                        census[a] += 1
                        if a.endswith("_START"):
                            cls = a[:-len("_START")]
                            if cls in CLASSES:
                                rows.append((t, vessel, cls))
            print(f"[events] parsed synopses {abbr} {yr}: {sum(census.values())} annotations so far")
    ev = pd.DataFrame(rows, columns=["t_event", "vessel_id", "event_class"])
    if len(ev):
        ev = ev.drop_duplicates(["vessel_id", "t_event", "event_class"])
    census_out = {
        "full_annotations": dict(census.most_common()),
        "event_starts": {f"{cls}_START": int((ev.event_class == cls).sum())
                         for cls in CLASSES},
    }
    return ev, census_out


def _features_from_clean(clean_path: Path, fused_path: Path | None
                         ) -> tuple[pd.DataFrame, str]:
    """Fallback feature builder from clean messages (+ fused context if present)."""
    df = pd.read_parquet(
        clean_path,
        columns=["t", "vessel_id", "month", "lon", "lat", "heading", "speed",
                 "course", "segment_id"])
    df = df.sort_values(["segment_id", "t"], kind="mergesort").reset_index(drop=True)
    seg = df["segment_id"].to_numpy()
    new_seg = np.empty(len(df), dtype=bool)
    new_seg[0] = True
    if len(df) > 1:
        new_seg[1:] = seg[1:] != seg[:-1]

    def _diff(values: np.ndarray) -> np.ndarray:
        out = np.full(len(df), np.nan, dtype=np.float64)
        if len(df) > 1:
            out[1:] = values[1:] - values[:-1]
        out[new_seg] = np.nan
        return out

    df["dt_prev"] = _diff(df["t"].to_numpy(dtype=np.float64)) / 1000.0
    df["dlat"] = _diff(df["lat"].to_numpy(dtype=np.float64))
    df["dlon"] = _diff(df["lon"].to_numpy(dtype=np.float64))
    df["dspeed"] = _diff(df["speed"].to_numpy(dtype=np.float64))
    df["dcourse"] = _diff(df["course"].to_numpy(dtype=np.float64))
    g = df.groupby("segment_id", sort=False)
    df["speed_roll5"] = g["speed"].transform(
        lambda s: s.rolling(5, min_periods=1).mean())
    df["msg_idx"] = g.cumcount().astype(np.int64)
    df["hour"] = pd.to_datetime(df["t"], unit="ms", utc=True).dt.hour.astype(np.int32)

    if fused_path is not None and fused_path.exists():
        ctx_cols = ["t", "vessel_id", "shiptype", "dist_nearest_harbour_km",
                    "in_territorial_waters"]
        try:
            fused = pd.read_parquet(fused_path, columns=ctx_cols)
            df = df.merge(fused, on=["t", "vessel_id"], how="left")
        except Exception as exc:  # pragma: no cover - defensive for partial artifacts
            print(f"[events] fused context unavailable ({exc}); kinematics only")
    return df, f"clean ({clean_path})"


def load_messages(root: str | Path | None = None,
                  samples_path: str | Path | None = None,
                  profile: str | None = None,
                  sets: Sequence[str] | None = None,
                  feature_set: str | None = None
                  ) -> tuple[pd.DataFrame, list[str], str]:
    """Load the message universe with trailing-window/kinematic/context features."""
    paths = resolve_data_paths(root)
    if profile is not None or sets is not None or feature_set is not None:
        # resolve via experiments/work_v2 resampled paths if requested
        resampled_dir = paths.get("resampled") or (Path(root) / "data" / "work_v2" / "resampled" if root else Path("data/work_v2/resampled"))
        # determine feature set / columns
        f_set = feature_set or (sets[0] if sets else None) or "A"
        # If a specific profile or feature set is requested, let's see how run_experiments structures it or fallback to samples/clean
    spath = Path(samples_path) if samples_path is not None else paths["samples"]
    cols_needed = ["t", "vessel_id", "month"] + EVENT_FEATURES
    source = ""
    df = None
    if spath.exists():
        import pyarrow.parquet as pq
        schema_cols = set(pq.read_schema(spath).names)
        if all(c in schema_cols for c in cols_needed):
            df = pd.read_parquet(spath, columns=cols_needed)
            source = f"samples ({spath})"
    if df is None:
        clean = paths["clean"]
        if not clean.exists():
            raise FileNotFoundError(
                f"neither usable samples ({spath}) nor clean ({clean}) found")
        df, source = _features_from_clean(clean, paths["fused"])
    df["month"] = df["month"].astype(np.int32)
    present = [c for c in EVENT_FEATURES if c in df.columns]
    missing = [c for c in EVENT_FEATURES if c not in df.columns]
    if missing:
        print(f"[events] feature columns missing from source, omitted: {missing}")
    df, _ = apply_fill_rules(df, feature_cols=present)
    print(f"[data] events messages: {source}, rows={len(df)}, "
          f"features={len(present)}")
    return df, present, source


def label_messages(msg: pd.DataFrame, ev: pd.DataFrame,
                   window_s: int = LABEL_WINDOW_S,
                   min_lead_s: int = 60) -> pd.DataFrame:
    """Positive for class C iff a C_START occurs strictly in (t + min_lead_s, t + window_s]."""
    left = msg[["t", "vessel_id"]].copy()
    left["_rid"] = np.arange(len(left), dtype=np.int64)
    if min_lead_s > 0:
        left["t_query"] = left["t"] + int(min_lead_s) * 1000 + 1
        tolerance = (int(window_s) - int(min_lead_s)) * 1000 - 1
    else:
        left["t_query"] = left["t"]
        tolerance = int(window_s) * 1000
    left = left.sort_values("t_query", kind="mergesort")
    labels = pd.DataFrame(index=msg.index)
    for cls in CLASSES:
        right = (ev[ev["event_class"] == cls][["vessel_id", "t_event"]]
                 .rename(columns={"t_event": "t_hit"})
                 .sort_values("t_hit", kind="mergesort"))
        m = pd.merge_asof(
            left, right, left_on="t_query", right_on="t_hit", by="vessel_id",
            direction="forward", tolerance=max(tolerance, 0))
        hit = pd.Series(m["t_hit"].notna().to_numpy(dtype=bool),
                        index=m["_rid"].to_numpy())
        labels[cls] = hit.reindex(np.arange(len(msg))).fillna(False).astype(np.int8).to_numpy()
    return labels


def _spark_prob(spark, kind: str, train: pd.DataFrame, test: pd.DataFrame,
                features: Sequence[str], label_col: str,
                test_row_ids: np.ndarray) -> np.ndarray:
    """Train one binary Spark classifier with class weights; return P(y=1)."""
    from pyspark.ml.classification import LogisticRegression, RandomForestClassifier
    from pyspark.ml.feature import VectorAssembler

    train_n = len(train)
    n_pos = int(train[label_col].sum())
    n_neg = train_n - n_pos
    if n_pos == 0 or n_neg == 0:
        raise RuntimeError(f"{label_col}: degenerate labels (pos={n_pos}, neg={n_neg})")
    weights = np.where(train[label_col].to_numpy() == 1,
                       train_n / (2.0 * n_pos), train_n / (2.0 * n_neg))

    tr = train[list(features)].astype(np.float64).copy()
    tr["label"] = train[label_col].astype(np.float64).to_numpy()
    tr["w"] = weights.astype(np.float64)
    tr["row_id"] = np.arange(train_n, dtype=np.int64)
    sdf_tr = spark.createDataFrame(tr)
    va = VectorAssembler(inputCols=list(features), outputCol="features")
    tr_vec = va.transform(sdf_tr).select("features", "label", "w")

    te = test[list(features)].astype(np.float64).copy()
    te["row_id"] = np.asarray(test_row_ids, dtype=np.int64)
    sdf_te = spark.createDataFrame(te)
    te_vec = va.transform(sdf_te).select("row_id", "features")

    if kind == "logreg":
        model = LogisticRegression(
            featuresCol="features", labelCol="label", weightCol="w",
            maxIter=30, regParam=0.01)
    elif kind == "rf":
        model = RandomForestClassifier(
            featuresCol="features", labelCol="label", weightCol="w",
            numTrees=100, maxDepth=8, seed=SEED)
    else:
        raise ValueError(f"unknown Spark event model kind: {kind}")
    fitted = model.fit(tr_vec)
    out = (fitted.transform(te_vec)
           .select("row_id", "probability").toPandas())
    out = out.sort_values("row_id")
    if not (out["row_id"].to_numpy() == np.arange(len(test))).all():
        raise RuntimeError("Spark event prediction row_id alignment failed")
    prob1 = np.array([float(p[1]) for p in out["probability"]], dtype=np.float64)
    del fitted, out
    return prob1


def _lgb_prob(train: pd.DataFrame, test: pd.DataFrame,
              features: Sequence[str], label_col: str,
              seed: int = SEED) -> np.ndarray:
    """Train a weighted LightGBM binary classifier; return P(y=1)."""
    from lightgbm import LGBMClassifier

    n_pos = int(train[label_col].sum())
    n_neg = len(train) - n_pos
    if n_pos == 0 or n_neg == 0:
        raise RuntimeError(f"{label_col}: degenerate labels (pos={n_pos}, neg={n_neg})")
    params = dict(LGB_EVENT_PARAMS)
    params["random_state"] = seed
    params["scale_pos_weight"] = n_neg / max(n_pos, 1)
    clf = LGBMClassifier(**params)
    clf.fit(train[list(features)].to_numpy(dtype=np.float32),
            train[label_col].to_numpy(dtype=np.int64))
    return np.asarray(
        clf.predict_proba(test[list(features)].to_numpy(dtype=np.float32))[:, 1],
        dtype=np.float64)


def _binary_metrics(y: np.ndarray, prob: np.ndarray, threshold: float
                    ) -> dict[str, float]:
    y = np.asarray(y, dtype=np.int64)
    yhat = (np.asarray(prob, dtype=np.float64) >= float(threshold)).astype(np.int64)
    tp = int(((y == 1) & (yhat == 1)).sum())
    fp = int(((y == 0) & (yhat == 1)).sum())
    fn = int(((y == 1) & (yhat == 0)).sum())
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)
          if (precision + recall) else 0.0)
    if y.sum():
        from sklearn.metrics import average_precision_score
        pr_auc = float(average_precision_score(y, prob))
    else:
        pr_auc = 0.0
    return {"precision": r4(precision), "recall": r4(recall), "f1": r4(f1),
            "pr_auc": r4(pr_auc), "tp": tp, "fp": fp, "fn": fn}


def _run_events_v2_profile(
    root: str | Path | None,
    profile: str,
    sets: Sequence[str] = ("A", "E"),
    master: str = "local[8]",
) -> dict[str, Any]:
    """Profile-driven multi-year strict-future (t+60s, t+600s] event classification."""
    from ais import config as C
    from ais.metrics import apply_fill_rules_v2, apply_fitted_fill_rules_v2

    t0 = time.perf_counter()
    paths = resolve_data_paths(root)
    root_path = Path(paths["root"])
    prof = C.PROFILES[profile]
    year_months = C.profile_months(profile)
    ev, census = load_event_starts(root=root_path, year_months=year_months)

    all_cols = list(dict.fromkeys(["t", "vessel_id", "year", "month"] + C.set_features_v2("E")))
    resamp_base = root_path / "data" / "work_v2" / "resampled"

    def _load_split(ym_list: Sequence[tuple[int, int]]) -> pd.DataFrame:
        parts = []
        for yr, mo in ym_list:
            p = resamp_base / f"year={int(yr)}" / f"month={int(mo):02d}"
            if not p.is_dir():
                raise FileNotFoundError(f"missing resampled partition for events: {p}")
            parts.append(pd.read_parquet(p, columns=all_cols))
        return pd.concat(parts, ignore_index=True)

    tr_df = _load_split(prof["train"])
    va_df = _load_split(prof["val"])
    te_df = _load_split(prof["test"])

    # Label strictly in (t + 60s, t + 600s]
    tr_lab = label_messages(tr_df, ev, window_s=LABEL_WINDOW_S, min_lead_s=60)
    va_lab = label_messages(va_df, ev, window_s=LABEL_WINDOW_S, min_lead_s=60)
    te_lab = label_messages(te_df, ev, window_s=LABEL_WINDOW_S, min_lead_s=60)
    for cls in CLASSES:
        tr_df[cls] = tr_lab[cls].to_numpy()
        va_df[cls] = va_lab[cls].to_numpy()
        te_df[cls] = te_lab[cls].to_numpy()

    prevalence: dict[str, Any] = {}
    for cls in CLASSES:
        tr_pos = int(tr_df[cls].sum())
        te_pos = int(te_df[cls].sum())
        prevalence[cls] = {
            "train": round(tr_pos / max(len(tr_df), 1), 6),
            "test": round(te_pos / max(len(te_df), 1), 6),
            "train_pos": tr_pos,
            "test_pos": te_pos,
            "test_pct": round(100.0 * te_pos / max(len(te_df), 1), 2),
        }

    # Bounded caps for fast, consistent comparison across Spark LR/RF & LightGBM
    tr_cap = cap_rows(tr_df, TRAIN_CAP, SEED)
    va_cap = cap_rows(va_df, TUNE_VAL_CAP, SEED)
    te_cap = cap_rows(te_df, TEST_CAP, SEED)

    e_feats = C.set_features_v2("E")
    tr_filled, fill_stats = apply_fill_rules_v2(tr_cap, feature_cols=e_feats)
    medians = fill_stats["medians"]
    va_filled = apply_fitted_fill_rules_v2(va_cap, medians, feature_cols=e_feats)
    te_filled = apply_fitted_fill_rules_v2(te_cap, medians, feature_cols=e_feats)

    va_rids = np.arange(len(va_filled), dtype=np.int64)
    te_rids = np.arange(len(te_filled), dtype=np.int64)

    models: list[dict[str, Any]] = []
    for cls in CLASSES:
        prev_test = float(te_filled[cls].mean()) if len(te_filled) else 0.0
        models.append({
            "class": cls, "model": "always_no", "feature_set": None,
            "prevalence": round(prev_test, 6),
            "prevalence_pct": round(100.0 * prev_test, 2),
            "precision": 0.0, "recall": 0.0, "f1": 0.0,
            "pr_auc": round(prev_test, 6),
            "pr_auc_baseline": round(prev_test, 6),
            "threshold": None,
            "train_n": int(len(tr_filled)), "test_n": int(len(te_filled)),
            "seconds": 0.0,
        })

    spark = get_spark(master=master, app_name="ais-v2-events")
    try:
        for s_name in sets:
            feats = C.set_features_v2(s_name)
            for cls in CLASSES:
                y_val = va_filled[cls].to_numpy(dtype=np.int64)
                y_test = te_filled[cls].to_numpy(dtype=np.int64)
                for kind in MODEL_KINDS:
                    start = time.perf_counter()
                    if kind == "lgbm":
                        prob_val = _lgb_prob(tr_filled, va_filled, feats, cls, SEED)
                        prob_test = _lgb_prob(tr_filled, te_filled, feats, cls, SEED)
                    else:
                        prob_val = _spark_prob(spark, kind, tr_filled, va_filled, feats, cls, va_rids)
                        prob_test = _spark_prob(spark, kind, tr_filled, te_filled, feats, cls, te_rids)
                    thr, val_f1 = best_f1_threshold(y_val, prob_val)
                    met = _binary_metrics(y_test, prob_test, thr)
                    prev = float(y_test.mean()) if len(y_test) else 0.0
                    row = {
                        "class": cls,
                        "model": kind,
                        "feature_set": s_name,
                        "prevalence": round(prev, 6),
                        "prevalence_pct": round(100.0 * prev, 2),
                        "precision": met["precision"],
                        "recall": met["recall"],
                        "f1": met["f1"],
                        "pr_auc": met["pr_auc"],
                        "pr_auc_baseline": round(prev, 6),
                        "threshold": round(float(thr), 6),
                        "validation_f1_at_threshold": r4(val_f1),
                        "tp": met["tp"], "fp": met["fp"], "fn": met["fn"],
                        "train_n": int(len(tr_filled)),
                        "val_n": int(len(va_filled)),
                        "test_n": int(len(te_filled)),
                        "seconds": round(time.perf_counter() - start, 1),
                    }
                    models.append(row)
                    print(
                        f"[events_v2] {cls:>15} {kind:>6} ({s_name}): "
                        f"F1={met['f1']:.3f} PR-AUC={met['pr_auc']:.4f} "
                        f"(prev={prev:.4f}, {row['seconds']}s)",
                        flush=True,
                    )
    finally:
        spark.stop()

    macro_by_set: dict[str, dict[str, float]] = {}
    for s_name in sets:
        macro_by_set[s_name] = {}
        for kind in MODEL_KINDS:
            f1s = [r["f1"] for r in models if r["model"] == kind and r.get("feature_set") == s_name]
            macro_by_set[s_name][kind] = round(float(np.mean(f1s)), 4) if f1s else 0.0

    return {
        "version": "v2",
        "profile": profile,
        "classes": list(CLASSES),
        "gap_note": GAP_NOTE,
        "prevalence": prevalence,
        "census": census,
        "label_window_s": LABEL_WINDOW_S,
        "min_lead_s": 60,
        "label_rule": "strict future (t + 60 s, t + 600 s] (no instantaneous t_hit == t leakage)",
        "split": {k: [f"{y}-{m:02d}" for y, m in v] for k, v in prof.items()},
        "sets": list(sets),
        "counts": {
            "train_full": int(len(tr_df)), "val_full": int(len(va_df)), "test_full": int(len(te_df)),
            "train": int(len(tr_filled)), "val": int(len(va_filled)), "test": int(len(te_filled)),
        },
        "models": models,
        "macro_f1": _macro_f1(models),
        "macro_f1_by_set": macro_by_set,
        "best_by_class": _best_by_class(models),
        "notes": _notes(models, prevalence),
        "generated_at": utc_now_iso(),
        "stage_seconds": round(time.perf_counter() - t0, 1),
    }


def run_events_stage(
    root: str | Path | None = None,
    existing: Mapping[str, Any] | None = None,
    on_state: Callable[[dict[str, Any]], None] | None = None,
    spark=None,
    master: str = "local[4]",
    profile: str | None = None,
    sets: Sequence[str] | None = None,
    feature_set: str | None = None,
) -> dict[str, Any]:
    """Run the multi-model event-classification stage; resumable per model."""
    if profile is not None:
        return _run_events_v2_profile(
            root=root,
            profile=profile,
            sets=tuple(sets) if sets is not None else ("A", "E"),
            master=master if master != "local[4]" else "local[8]",
        )
    paths = resolve_data_paths(root)
    t0 = time.perf_counter()
    ev, census = load_event_starts(root=root)
    msg, features, source = load_messages(root=root, profile=profile, sets=sets, feature_set=feature_set)
    labels = label_messages(msg, ev)
    df = msg[["t", "vessel_id", "month"] + list(features)].copy()
    for cls in CLASSES:
        df[cls] = labels[cls].to_numpy()
    del msg, labels

    train_full = df[df["month"].isin([5, 6])].reset_index(drop=True)
    test_full = df[df["month"] == 7].reset_index(drop=True)
    may_full = df[df["month"] == 5].reset_index(drop=True)
    june_full = df[df["month"] == 6].reset_index(drop=True)

    tune_train = cap_rows(may_full, TUNE_TRAIN_CAP, SEED)
    tune_val = cap_rows(june_full, TUNE_VAL_CAP, SEED)
    train = cap_rows(train_full, TRAIN_CAP, SEED)
    test = cap_rows(test_full, TEST_CAP, SEED)
    tune_row_ids = np.arange(len(tune_val), dtype=np.int64)
    test_row_ids = np.arange(len(test), dtype=np.int64)

    prevalence = {}
    for cls in CLASSES:
        tr_pos = int(train_full[cls].sum())
        te_pos = int(test_full[cls].sum())
        prevalence[cls] = {
            "train": round(tr_pos / max(len(train_full), 1), 6),
            "test": round(te_pos / max(len(test_full), 1), 6),
            "train_pos": tr_pos,
            "test_pos": te_pos,
            "test_pct": round(100.0 * te_pos / max(len(test_full), 1), 2),
        }

    state: dict[str, Any] = dict(existing) if existing else {}
    if state and state.get("message_source") not in (None, source):
        print(f"[events] dataset changed ({state.get('message_source')} -> {source}); "
              "resetting event model results")
        state = {}
    state.update({
        "classes": list(CLASSES),
        "gap_note": GAP_NOTE,
        "prevalence": prevalence,
        "census": census,
        "label_window_s": LABEL_WINDOW_S,
        "split": {"train": [5, 6], "tune_train": [5], "validation": [6],
                  "test": [7]},
        "universe": "cleaned dynamic messages",
        "message_source": source,
        "features": list(features),
        "caps": {"tune_train": int(TUNE_TRAIN_CAP), "tune_val": int(TUNE_VAL_CAP),
                 "train": int(TRAIN_CAP), "test": int(TEST_CAP), "seed": SEED},
        "counts": {
            "train_full": int(len(train_full)), "test_full": int(len(test_full)),
            "tune_train": int(len(tune_train)), "tune_val": int(len(tune_val)),
            "train": int(len(train)), "test": int(len(test)),
        },
        "threshold_protocol": (
            "For each model/class: train on May (capped), score June validation "
            "(capped), choose the probability threshold maximising F1; retrain "
            "on May+June (capped) and evaluate July (capped) at the frozen "
            "threshold. PR-AUC is threshold-free."),
        "model_params": {
            "logreg": {"maxIter": 30, "regParam": 0.01, "weightCol": "inverse-prevalence"},
            "rf": {"numTrees": 100, "maxDepth": 8, "weightCol": "inverse-prevalence", "seed": SEED},
            "lgbm": {**LGB_EVENT_PARAMS, "scale_pos_weight": "n_neg/n_pos"},
        },
        "generated_at": utc_now_iso(),
    })
    models: list[dict[str, Any]] = list(state.get("models", []))
    done = {(r["class"], r["model"]) for r in models}

    # Always-no baseline rows (no training required).
    added_baseline = False
    for cls in CLASSES:
        if (cls, "always_no") in done:
            continue
        prev_test = float(test[cls].mean()) if len(test) else 0.0
        models.append({
            "class": cls, "model": "always_no",
            "prevalence": round(prev_test, 6),
            "prevalence_pct": round(100.0 * prev_test, 2),
            "precision": 0.0, "recall": 0.0, "f1": 0.0,
            "pr_auc": round(prev_test, 6),
            "pr_auc_baseline": round(prev_test, 6),
            "threshold": None,
            "train_n": int(len(train)), "test_n": int(len(test)),
            "train_pos": int(train[cls].sum()), "test_pos": int(test[cls].sum()),
            "seconds": 0.0,
        })
        done.add((cls, "always_no"))
        added_baseline = True
    state["models"] = models
    state["macro_f1"] = _macro_f1(models)
    if on_state is not None and added_baseline:
        on_state(state)

    own_spark = spark is None
    if own_spark:
        spark = get_spark(master=master, app_name="ais-events")

    try:
        for cls in CLASSES:
            y_val = tune_val[cls].to_numpy(dtype=np.int64)
            y_test = test[cls].to_numpy(dtype=np.int64)
            for kind in MODEL_KINDS:
                if (cls, kind) in done:
                    continue
                start = time.perf_counter()
                # ---- threshold tuning on June (May-trained model)
                t_tune = time.perf_counter()
                if kind == "lgbm":
                    prob_val = _lgb_prob(tune_train, tune_val, features, cls, SEED)
                else:
                    prob_val = _spark_prob(spark, kind, tune_train, tune_val,
                                           features, cls, tune_row_ids)
                threshold, val_f1 = best_f1_threshold(y_val, prob_val)
                val_pr_auc = _binary_metrics(y_val, prob_val, 0.5)["pr_auc"]
                tune_sec = time.perf_counter() - t_tune

                # ---- final model on May+June, one July evaluation
                t_final = time.perf_counter()
                if kind == "lgbm":
                    prob_test = _lgb_prob(train, test, features, cls, SEED)
                else:
                    prob_test = _spark_prob(spark, kind, train, test,
                                            features, cls, test_row_ids)
                met = _binary_metrics(y_test, prob_test, threshold)
                met_05 = _binary_metrics(y_test, prob_test, 0.5)
                final_sec = time.perf_counter() - t_final
                prev = float(y_test.mean()) if len(y_test) else 0.0
                row = {
                    "class": cls,
                    "model": kind,
                    "prevalence": round(prev, 6),
                    "prevalence_pct": round(100.0 * prev, 2),
                    "precision": met["precision"],
                    "recall": met["recall"],
                    "f1": met["f1"],
                    "pr_auc": met["pr_auc"],
                    "pr_auc_baseline": round(prev, 6),
                    "threshold": round(float(threshold), 6),
                    "threshold_tuned_on": "June 2017 validation (May-trained model)",
                    "validation_f1_at_threshold": r4(val_f1),
                    "validation_pr_auc_0_5": r4(val_pr_auc),
                    "precision_at_0_5": met_05["precision"],
                    "recall_at_0_5": met_05["recall"],
                    "f1_at_0_5": met_05["f1"],
                    "tp": met["tp"], "fp": met["fp"], "fn": met["fn"],
                    "train_n": int(len(train)),
                    "test_n": int(len(test)),
                    "tune_train_n": int(len(tune_train)),
                    "tune_val_n": int(len(tune_val)),
                    "train_pos": int(train[cls].sum()),
                    "test_pos": int(y_test.sum()),
                    "class_weight": ("scale_pos_weight = n_neg/n_pos" if kind == "lgbm"
                                     else "n/(2*n_pos) positive, n/(2*n_neg) negative"),
                    "seconds": round(time.perf_counter() - start, 1),
                    "tune_seconds": round(tune_sec, 1),
                    "final_seconds": round(final_sec, 1),
                }
                models.append(row)
                done.add((cls, kind))
                state["models"] = models
                state["macro_f1"] = _macro_f1(models)
                if on_state is not None:
                    on_state(state)
                print(f"[events] {cls:>15} {kind:>6}: thr={threshold:.3f} "
                      f"P {met['precision']:.3f} R {met['recall']:.3f} "
                      f"F1 {met['f1']:.3f} PR-AUC {met['pr_auc']:.4f} "
                      f"(prev {prev:.4f}, tune_f1 {val_f1:.3f}) "
                      f"({row['seconds']}s)")
    finally:
        if own_spark:
            spark.stop()

    state["macro_f1"] = _macro_f1(models)
    state["models"] = models
    state["best_by_class"] = _best_by_class(models)
    state["notes"] = _notes(models, prevalence)
    state["generated_at"] = utc_now_iso()
    state["stage_seconds"] = round(time.perf_counter() - t0, 1)
    return state


def _macro_f1(models: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for kind in ALL_MODELS:
        f1s = [float(r["f1"]) for r in models if r["model"] == kind]
        out[kind] = round(float(np.mean(f1s)), 4) if f1s else None
    return out


def _best_by_class(models: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for cls in CLASSES:
        cand = [r for r in models if r["class"] == cls and r["model"] != "always_no"]
        if not cand:
            continue
        best = max(cand, key=lambda r: (float(r["pr_auc"]), float(r["f1"])))
        out[cls] = {"model": best["model"], "pr_auc": best["pr_auc"],
                    "f1": best["f1"], "prevalence": best["pr_auc_baseline"]}
    return out


def _notes(models: Sequence[Mapping[str, Any]], prevalence: Mapping[str, Any]) -> str:
    learned = [r for r in models if r["model"] != "always_no"]
    if not learned:
        return "No learned models completed. " + GAP_NOTE
    lifts = []
    for r in learned:
        base = float(r["pr_auc_baseline"]) or 1e-9
        lifts.append((float(r["pr_auc"]) - base, float(r["pr_auc"]), base,
                      r["class"], r["model"]))
    best_lift, best_auc, best_base, cls, kind = max(lifts, key=lambda x: x[0])
    if best_lift < 0.02:
        verdict = ("PR-AUC barely exceeds the always-no prevalence for every "
                   "class and model: with this pre-event kinematic window the "
                   "classifiers cannot rank event starts meaningfully better "
                   "than random against these algorithmic labels (honest null "
                   "result).")
    else:
        verdict = (f"Best ranking lift: {cls}/{kind} PR-AUC {best_auc:.4f} vs "
                   f"prevalence {best_base:.4f} (+{best_lift:.4f}). Synopses "
                   f"labels are algorithmic annotations derived from the "
                   f"trajectory, so predictability from the 10-minute "
                   f"pre-event kinematic window is expected and should not be "
                   f"read as human-annotated event semantics; the label join is "
                   f"index-preserving merge_asof on (vessel_id, t).")
    return (f"Universe: every cleaned dynamic message; label = class start in "
            f"the next {LABEL_WINDOW_S} s; classifiers: Spark LR, Spark RF and "
            f"LightGBM (inverse-prevalence class weights) plus always-no "
            f"baseline; thresholds tuned on June validation, May+June final "
            f"models, July test. {GAP_NOTE} {verdict}")
