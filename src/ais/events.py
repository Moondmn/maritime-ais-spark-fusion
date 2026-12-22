"""Strict-future movement-event early-warning classification (RQ2).

A resampled message at time ``t`` is labeled positive for class ``C`` iff the
vessel has a ``C_START`` annotation in the UniPi synopses strictly in the
future window ``(t + 60 s, t + 600 s]`` (avoiding same-timestamp leakage).
The corpus contains no ``GAP_START`` annotations (only ``GAP_END``), so the
``GAP`` class is dropped.

Models compared per class (one-vs-rest) across feature sets ``A`` vs ``E``:
* ``always_no``  - no-event baseline (F1 = 0, PR-AUC = test prevalence);
* ``logreg``     - Spark MLlib LogisticRegression with inverse-prevalence weights;
* ``rf``         - Spark MLlib RandomForestClassifier with class weights;
* ``lgbm``       - LightGBM binary classifier with ``scale_pos_weight``.
"""

from __future__ import annotations

import ast
import csv
import io
import tempfile
import time
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from ais import config as C
from ais.logging_utils import get_logger
from ais.metrics import SEED, cap_rows, r4, utc_now_iso
from ais.spark_utils import get_spark_v2, write_parquet_chunks

log = get_logger(__name__)

MONTH_ABBR = {1: "jan", 2: "feb", 3: "mar", 4: "apr", 5: "may", 6: "jun", 7: "jul", 8: "aug", 9: "sep", 10: "oct", 11: "nov", 12: "dec"}
CLASSES = ["STOP", "CHANGE_IN_SPEED", "SLOW_MOTION"]
GAP_CLASSES = ["GAP"]
LABEL_WINDOW_S = 600
GAP_NOTE = ("No GAP_START annotations exist in the corpus (only GAP_END); "
            "the GAP class is dropped.")
MODEL_KINDS = ("logreg", "rf", "lgbm")
ALL_MODELS = ("always_no",) + MODEL_KINDS
TRAIN_CAP, TUNE_VAL_CAP, TEST_CAP = C.PROFILES["full_16m"].events_caps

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
    root_path = Path(root) if root is not None else C.ROOT
    path = (
        Path(synopses_path)
        if synopses_path is not None
        else root_path / "data" / "raw" / "unipi_ais_synopses.zip"
    )
    if not path.exists():
        raise FileNotFoundError(f"synopses archive not found: {path}")
    yms = year_months if year_months is not None else C.profile_months("full_16m")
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
            log.info("[events] parsed synopses %s %s: %d annotations so far", abbr, yr, sum(census.values()))
    ev = pd.DataFrame(rows, columns=["t_event", "vessel_id", "event_class"])
    if len(ev):
        ev = ev.drop_duplicates(["vessel_id", "t_event", "event_class"])
    census_out = {
        "full_annotations": dict(census.most_common()),
        "event_starts": {f"{cls}_START": int((ev.event_class == cls).sum())
                         for cls in CLASSES},
    }
    return ev, census_out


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

    te = test[list(features)].astype(np.float64).copy()
    te["row_id"] = np.asarray(test_row_ids, dtype=np.int64)

    va = VectorAssembler(inputCols=list(features), outputCol="features")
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

    with tempfile.TemporaryDirectory(prefix="ais_events_spark_") as tmp_root:
        tmp_dir = Path(tmp_root)
        tr_dir = tmp_dir / "train"
        te_dir = tmp_dir / "test"
        write_parquet_chunks(tr, tr_dir)
        write_parquet_chunks(te, te_dir)

        sdf_tr = spark.read.parquet(str(tr_dir))
        sdf_te = spark.read.parquet(str(te_dir))
        tr_vec = va.transform(sdf_tr).select("features", "label", "w")
        te_vec = va.transform(sdf_te).select("row_id", "features")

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
    params = dict(C.LGB_EVENT_PARAMS)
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
    master: str | None = None,
    driver_memory: str | None = None,
    train_cap: int | None = TRAIN_CAP,
    val_cap: int | None = TUNE_VAL_CAP,
    test_cap: int | None = TEST_CAP,
) -> dict[str, Any]:
    """Profile-driven multi-year strict-future (t+60s, t+600s] event classification."""
    from ais.metrics import apply_fill_rules_v2, apply_fitted_fill_rules_v2

    t0 = time.perf_counter()
    root_path = Path(root) if root is not None else C.ROOT
    prof = C.PROFILES[profile]
    year_months = C.profile_months(profile)
    ev, census = load_event_starts(root=root_path, year_months=year_months)

    all_cols = list(dict.fromkeys(["t", "vessel_id", "year", "month"] + C.set_features_v2("E")))
    resamp_base = root_path / "data" / "work" / "resampled"

    def _load_split(ym_list: Sequence[tuple[int, int]]) -> pd.DataFrame:
        parts = []
        for yr, mo in ym_list:
            p = resamp_base / f"year={int(yr)}" / f"month={int(mo):02d}"
            if not p.is_dir():
                raise FileNotFoundError(f"missing resampled partition for events: {p}")
            parts.append(pd.read_parquet(p, columns=all_cols))
        return pd.concat(parts, ignore_index=True)

    tr_df = _load_split(prof.train)
    va_df = _load_split(prof.val)
    te_df = _load_split(prof.test)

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
    tr_cap = cap_rows(tr_df, train_cap, SEED)
    va_cap = cap_rows(va_df, val_cap, SEED)
    te_cap = cap_rows(te_df, test_cap, SEED)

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

    spark = get_spark_v2(master=master, driver_memory=driver_memory, app_name="ais-events")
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
                    log.info(
                        "[events_v2] %15s %6s (%s): F1=%.3f PR-AUC=%.4f (prev=%.4f, %ss)",
                        cls, kind, s_name, met["f1"], met["pr_auc"], prev, row["seconds"],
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
                "profile": profile,
        "classes": list(CLASSES),
        "gap_note": GAP_NOTE,
        "prevalence": prevalence,
        "census": census,
        "label_window_s": LABEL_WINDOW_S,
        "min_lead_s": 60,
        "label_rule": "strict future (t + 60 s, t + 600 s] (no instantaneous t_hit == t leakage)",
        "split": prof.split_labels(),
        "sets": list(sets),
        "counts": {
            "train_full": int(len(tr_df)), "val_full": int(len(va_df)), "test_full": int(len(te_df)),
            "train": int(len(tr_filled)), "val": int(len(va_filled)), "test": int(len(te_filled)),
        },
        "caps": {"train": train_cap, "val": val_cap, "test": test_cap},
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
    master: str | None = None,
    driver_memory: str | None = None,
    profile: str = "full_16m",
    sets: Sequence[str] | None = None,
    train_cap: int | None = TRAIN_CAP,
    val_cap: int | None = TUNE_VAL_CAP,
    test_cap: int | None = TEST_CAP,
) -> dict[str, Any]:
    """Run the profile-driven strict-future event-classification stage."""
    return _run_events_v2_profile(
        root=root,
        profile=profile,
        sets=tuple(sets) if sets is not None else ("A", "E"),
        master=master,
        driver_memory=driver_memory,
        train_cap=train_cap,
        val_cap=val_cap,
        test_cap=test_cap,
    )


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
