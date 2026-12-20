# Artifact and report data contract

All analysis results are frozen JSON (plus one Markdown summary) under `reports/`.
`src/ais/report.py` and the notebooks read **only** these artifacts; numbers in
`docs/report.md`, `docs/dashboard.html` and `docs/figures/` are derived from
them and never hand-copied.

Conventions: sizes in bytes unless named `_km`, `_s`, `_ms`, `_pct`; timestamps
are UNIX epoch **milliseconds** (`t`, `timestamp_`); labels `p900`, `p1800`,
`p3600` are 15, 30, 60-minute horizons; `mae`/`rmse`/`*_mae` are haversine
distance errors in kilometres. Fractional metrics (`precision`, `recall`, `f1`,
`pr_auc`, `prevalence`) are in [0, 1].

---

## 1. `reports/pipeline.json` — written by `ais.pipeline`

Top level:

| Key | Meaning |
|---|---|
| `stages` | dict keyed `verify`, `subset`, `clean`, `fuse`, `samples`; each is the stage dict below plus `status`, `timing_s`, `generated_at` |
| `rows` | `{subset, clean, fused, samples}` row counts |
| `timings_s` | stage → seconds; `total_timing_s` = sum |
| `row_reconciliation` | stage → list of `{step, rows_in, rows_out, delta, reason}` |
| `checks` | assembled boolean/quality checks per stage (verify MD5/size, clean rules, fusion row preservation, target/feature leakage, coverage) |
| `raw_checksums` | file key → `{md5, expected_md5, md5_ok, size_bytes, expected_size, size_ok}` |
| `completed_stages` | list of stages recorded complete with their artifact present |
| `project`, `config`, `artifacts`, `generated_at`, `updated_at` | run metadata, full pipeline configuration (`bbox`, `segment_gap_s`, `horizons_s`, `speed_cap_kn`, `seed`, `gfs_tolerance_*`, `feature_sets`, `spark`), artifact paths and timestamps |
| `nist_activity_tags` | NIST NBDRA activity tags (framework, per-stage tags, roles) |

Stage dicts (fields used by the report):

- **verify**: `manifest`, `manifest_record_id`, `manifest_doi`, `expected_files`, `checked`, `files[]` (`key`, `exists`, `size_bytes`, `expected_size`, `size_ok`, `md5`, `expected_md5`, `md5_ok`), `all_md5_match`, `all_ok`.
- **subset**: `year`, `days` (`{"5": [10, 11], ...}`), `per_month[]` (`month` as `"YYYY-MM"`, `days`, `raw_file_rows`, `raw_rows`, `vessels`, `day_window_ms`), `rows_in`, `rows_out`, `raw_rows_total`, `vessels`, `reconciliation`, `checks`.
- **clean**: `rules[]` (`rule`, `removed` or `affected`), `rows_in`, `rows_out` (= `rows_raw`, `rows_final`), `removal_pct`, `reconciliation`, `checks`.
- **fuse**: `joins[]` (`join`, `rows`, `rows_ok`, `matched_pct`, `country_matched_pct`, `harbour_median_km`, `harbour_p95_km`, `in_waters_pct`, `direction`, `tolerance_ms`, `unmatched_rows`, `min_age_ms`, `max_age_ms`, `per_month`, `weather_sources`), `rows_in`, `rows_out`, `rows_preserved`, `weather{direction, tolerance_ms, tolerance_hours, matched_pct}`, `comparison{actual, expected, drift}`, `checks`. Each stage also records `status` (`completed`), `timing_s`, `completed_at`, `output` and `stage_elapsed_s`; top-level `row_reconciliation` repeats the reconciliation lists.
- **samples**: `rows_in`, `rows_out`, `vessels`, `segments`, `coverage[]` (`horizon`, `horizon_s`, `horizon_min`, `coverage_pct`, `rows_with_target`, `rows_without_future`), `leakage_checks[]` (`horizon`, `direction`, `tolerance_ms`, `dt_min_ms`, `dt_max_ms`, `dt_min_s`, `dt_max_s`, `target_null_consistent`, `leakage_ok`), `feature_leakage_checks`, `all_horizons_present_pct`, `dead_reckoning`, `dt_units` (`milliseconds`), `target_policy`, `checks`.

`fused.parquet` / `samples.parquet` columns: `t, vessel_id, lon, lat, heading, speed, course, month, segment_id, country, shiptype, dist_nearest_harbour_km, nearest_harbour, in_territorial_waters, tmp_c, wspd, ugrd, vgrd, rh, prmsl, apcp`; samples add trailing features `dt_prev, dlat, dlon, dspeed, dcourse, speed_roll5, msg_idx, hour, shiptype_code` and, per horizon `h ∈ {p900,p1800,p3600}`, targets `h_lat, h_lon, h_dt`, dead-reckoning positions `dr_h_lat, dr_h_lon`, residuals `res_h_north_km, res_h_east_km`.

---

## 2. `reports/metrics_trajectory.json` — written by `ais.run_experiments` (stages `baselines`, `ml`, `bootstrap`, `dl`, `summary`)

Top level (extended schema): `protocol`, `baselines[]`, `ablation{lightgbm[], ridge[], hist_gb[], spark_gbt[]}`, `validation{tuning{}, families[], deep_learning[], selection{}}`, `bootstrap[]`, `family_bootstrap[]`, `gru[]` (legacy GRU contract view), `dl[]`, `dl_tuning{}`, `subgroups[]`, `feature_importance_E{p900{}, p1800{}, p3600{}}`, `comparison{note, per_horizon[], generated_at}`.

### `baselines[]`

| Field | Type | Meaning |
|---|---|---|
| `horizon` | `"p900" \| "p1800" \| "p3600"` | horizon key |
| `horizon_min` | int | 15 / 30 / 60 |
| `method` | `"stay" \| "dr"` | stay-put or dead-reckoning |
| `n`, `moving_n`, `berthed_n` | int | rows, moving (speed > 0.5 kn), berthed |
| `mae`, `rmse`, `moving_mae`, `berthed_mae` | float km | distance errors |

### `ablation.lightgbm[]` / `ablation.spark_gbt[]`

| Field | Type | Meaning |
|---|---|---|
| `horizon`, `horizon_min` | str, int | horizon |
| `set` | `"A".."E"` | feature set |
| `n_features` | int | features in the set |
| `n_train`, `n_test` | int | capped rows used (identical across sets) |
| `mae`, `rmse`, `moving_mae`, `berthed_mae` | float km | errors on July test |

### `validation` (June split; May-trained models)

- `tuning{ridge, lightgbm, hist_gb, spark_gbt}`: each `{model, horizon, horizon_min, feature_set, train_rows, val_rows, metric, tuning_split, grid[{<params>, val_mae, val_rmse, seconds}], chosen{...}, chosen_val_mae, seed}`.
- `families[]`: `{horizon, horizon_min, model, set, n_train, n_val, mae, rmse, moving_mae, berthed_mae, ...}`.
- `deep_learning[]`: `{horizon, horizon_min, model, variant, target_mode, best_epoch, validation_mae, validation_moving_mae, val_loss}`.
- `selection{horizon: {horizon, horizon_min, criterion, candidates_considered, selected{..., validation_mae, july_mae, july_moving_mae}, runner_up{...}, reason}}`.

### `dl[]` (deep-learning raw per-seed rows)

`horizon, horizon_min, model (mlp|gru|lstm|tcn), variant (ais_only|context|context_direct), target_mode (residual|direct), feature_set, seed, n, train_rows, epochs, seconds, mae, rmse, moving_mae, berthed_mae, validation_mae, validation_moving_mae, device, amp_bf16` (plus run metadata). `report.py` aggregates them across seeds into mean ± std per `(horizon, model, variant, target_mode)`.

### `family_bootstrap[]`

`horizon, horizon_min, family, delta_km, ci_low, ci_high, verdict, ...` — A vs E bootstrap for each tabular family.

### `bootstrap[]` (vessel-level paired bootstrap, A vs E)

| Field | Meaning |
|---|---|
| `horizon`, `horizon_min` | horizon |
| `delta_km` | mean(error A − error E) over moving rows; positive ⇒ E better |
| `ci_low`, `ci_high` | 95% bootstrap CI (2000 vessel resamples) |
| `verdict` | human-readable verdict derived from the CI |
| `all_rows{delta_km, ci_low, ci_high, verdict}` | same on all rows |

### `gru[]` (PyTorch sequence model)

| Field | Meaning |
|---|---|
| `horizon`, `horizon_min`, `variant` | `"ais_only"` or `"context"` |
| `n`, `moving_n`, `berthed_n`, `train_rows` | rows |
| `mae`, `rmse`, `moving_mae`, `berthed_mae` | float km |
| `epochs`, `epochs_ran`, `best_val_loss`, `seconds` | training trace |
| `device`, `amp_bf16`, `seed` | execution parameters |
| `sequence_features`, `context_features`, `window` | model inputs |

### `subgroups[]`

`horizon`, `horizon_min`, `group`, `n`, `mae_a`, `mae_e`, `delta_pct`.

### `comparison.per_horizon[]`

`horizon, horizon_min, family (baseline|tabular_ml|deep_learning), model, config, validation_mae, july_mae, july_rmse, july_moving_mae, july_berthed_mae, n, n_seeds, source, rank_july`.

### `protocol`

`data_path`, `data_source`, `train_rows`, `test_rows`, `cap{...}`,
`rows_by_horizon{...}`, `rows_loaded`, `month_counts`, `seed`, `horizons[]`,
`split`, `features_sets{A..E}`, `feature_set_source`, `fill_stats`,
`ridge_params`, `lgb_params`, `histgb_params`, `spark_gbt_params`, `gru_params`
(window, hidden, layers, batch_size, max_epochs, mlp_max_epochs, patience,
tuning, seeded_variants, specs[], sequence_features[], context_features[]),
`generated_at`.

---

## 3. `reports/events.json` — written by `ais.run_experiments` (stage `events`)

| Key | Meaning |
|---|---|
| `classes` | `["STOP", "CHANGE_IN_SPEED", "SLOW_MOTION"]` |
| `gap_note` | explanation that no GAP_START exists (GAP dropped) |
| `census` | `full_annotations` counts per synopsis event name (plus per-class counts) |
| `prevalence{CLASS}` | `{train, test, train_pos, test_pos, test_pct}` |
| `label_window_s` | 600 (label = class start in the next 10 minutes) |
| `split` | `{train: [5,6], tune_train: [5], validation: [6], test: [7]}` |
| `universe`, `message_source`, `features`, `caps`, `counts` | context and split row counts |
| `threshold_protocol`, `model_params` | June threshold tuning protocol and model parameters/weights |
| `models[]` | `class, model` (`always_no`/`logreg`/`rf`/`lgbm`), `prevalence, prevalence_pct, threshold, threshold_tuned_on, validation_f1_at_threshold, validation_pr_auc_0_5, precision, recall, f1, pr_auc, pr_auc_baseline, precision_at_0_5, recall_at_0_5, f1_at_0_5, tp, fp, fn, train_n, test_n, train_pos, test_pos, class_weight, seconds` |
| `macro_f1` | `{always_no, logreg, rf, lgbm}` |
| `best_by_class` | best learned model per class by PR-AUC |
| `notes` | generated verdict string |
| `generated_at`, `stage_seconds` | metadata |

---

## 4. `reports/anomalies.json` — written by `ais.run_experiments` (stage `anomalies`)

| Key | Meaning |
|---|---|
| `messages_scored`, `model` | July messages scored and the model description |
| `top_error_tail` | `{n: 2000, err_min_km}` |
| `isolation_forest` | `{contamination: 0.005, n_flagged, n_estimators: 200, features[], random_state: 42, overlap_top_with_tail, overlap_pct_of_tail, enrichment}` |
| `overlap_top_with_if`, `overlap_pct_of_tail`, `enrichment` | tail ∩ IF flags and enrichment over base flag rate (selected-detector view when LOF wins: see `methods`) |
| `methods` | `{isolation_forest: {params{...}, n_flagged, overlap_top_with_tail, overlap_pct_of_tail, enrichment}, local_outlier_factor: {params{n_neighbors: 20, contamination: 0.005, ...}, ...}}` |
| `lof_overlap_with_if`, `lof_if_jaccard_pct` | overlap between the two detectors' flags |
| `selected_method`, `selection_reasoning` | chosen unsupervised detector (higher tail enrichment; ties favour IF) and rationale |
| `inspection_30[]` | worst 30 cases with `time_utc, vessel_id (12-char prefix), shiptype, speed, err_km, moved_km, implied_kn, dt_prev, dspeed, dist_nearest_harbour_km, nearest_harbour, in_territorial_waters, lat, lon, pred_lat, pred_lon, if_flag, lof_flag` |
| `plausible_flags` | `{n_with_implied_speed_gt_60kn, n_near_harbour_lt_3km, n_with_speed_gt_0_5, n_if_flagged_in_top30, n_lof_flagged_in_top30}` |
| `clustering` | `{stop_points, features, scaler, ks[], silhouette_by_k{k: v}, best_k, best_silhouette, clusters[{cluster, n, vessels, lat, lon, share_pct}]}` |
| `generated_at`, `prediction_table`, `stage_seconds` | metadata |

---

## 5. `reports/scaling.json` — written by `ais.run_experiments` (stage `scaling`)

| Key | Meaning |
|---|---|
| `workload` | workload description |
| `dataset_rows[]` | row-count sizes benchmarked |
| `results[]` | `{engine: "duckdb"\|"spark", rows, cores, stage: "count"\|"filter"\|"groupby", seconds, ...}` |
| `engines{duckdb, spark}` | metadata |
| `duckdb_version`, `spark_version` | versions |
| `session_start_seconds` | Spark session startup, excluded from query times |
| `engine_total_seconds{duckdb, spark}` | total wall time per engine |
| `repetitions`, `notes` | protocol |
| `source`, `source_rows`, `subsets` | input files |
| `generated_at`, `total_seconds` | metadata |

---

## 6. Other artifacts

- `reports/model-summary.md` — human-readable summary rendered from the JSONs above by `ais.run_experiments --stage summary`.
- `reports/setup-benchmark.json` — environment benchmark from `notebooks/01-setup-benchmark.ipynb`; `summary.{python, pandas_load_s, duckdb_groupby_s, spark_read_count_s, spark_groupby_s, ram_stress_s, cpu_gflops, gpu}`, `dataset.{rows, vessels, segments, months, lat_range, lon_range, weather_non_null_pct}`.
- `reports/predictions/*.parquet` — per-model July scored predictions (`{lgb|spark|gru}_{p900|p1800|p3600}_{A..E}.parquet`, `gru_*`), intermediate for anomalies; not read by `report.py`.
- `data/work/{raw,clean,fused,samples}/*.parquet` — pipeline stage artifacts; `data/guide/` holds the prebuilt reference subset used when `data/work` is absent.

## 7. Consumer rules

1. Never edit `reports/*.json` by hand; regenerate with `ais.pipeline` / `ais.run_experiments`.
2. `src/ais/report.py` tolerates missing or partial reports: it emits `pending` placeholders and still writes valid Markdown/HTML/figures.
3. Fields may be added by producers; consumers must ignore unknown keys.
4. Numbers shown in `docs/report.md` and `docs/dashboard.html` must be traceable to a key listed here.
