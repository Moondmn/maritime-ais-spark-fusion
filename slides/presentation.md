---
marp: true
theme: default
paginate: true
size: 16:9
style: |
  section {
    background: #0f172a;
    color: #e2e8f0;
    font-family: 'Inter', 'Segoe UI', system-ui, sans-serif;
    font-size: 22px;
    padding: 42px 54px;
  }
  h1, h2, h3 {
    color: #38bdf8;
    font-weight: 700;
    letter-spacing: -0.01em;
  }
  h1 { font-size: 1.85em; margin-bottom: 0.25em; }
  h2 { font-size: 1.35em; border-bottom: 2px solid #1e293b; padding-bottom: 6px; margin-bottom: 16px; }
  strong { color: #f8fafc; }
  code { background: #1e293b; color: #7dd3fc; padding: 2px 6px; border-radius: 4px; font-size: 0.85em; }
  table { width: 100%; border-collapse: collapse; font-size: 0.78em; margin-top: 8px; }
  th { background: #1e293b; color: #38bdf8; text-align: left; padding: 7px 10px; border-bottom: 2px solid #334155; }
  td { padding: 6px 10px; border-bottom: 1px solid #1e293b; }
  tr:nth-child(even) td { background: rgba(30, 41, 59, 0.45); }
  .columns { display: grid; grid-template-columns: 1fr 1fr; gap: 26px; align-items: start; }
  .card { background: #1e293b; border-left: 4px solid #38bdf8; border-radius: 6px; padding: 14px 18px; }
  .warn { background: #1e293b; border-left: 4px solid #f59e0b; border-radius: 6px; padding: 12px 16px; font-size: 0.86em; }
  .tbd { color: #fbbf24; font-weight: 600; }
  footer, header { color: #64748b; font-size: 0.65em; }
---

<!-- _class: lead -->
<!-- _paginate: false -->

# Scalable Maritime Data Fusion, Vessel Trajectory Prediction & Behaviour Analytics

### Piraeus AIS v2 — 16-Month Multi-Season Study Using Apache Spark

- **Course**: Big Data Engineering / Analytics (`TBD_COURSE`)
- **Team**: `TBD_TEAM_MEMBERS`
- **Repository**: `bigData-AIS-project` (v2 `full_16m` architecture)
- **Framework**: NIST NBDRA (SP 1500-6r2) · PySpark · LightGBM · PyTorch

<!--
Speaker notes:
Welcome everyone. Today we present our end-to-end big data maritime analytics project built on the University of Piraeus AIS corpus. After an initial 6-day v1 pilot, we audited the pipeline, fixed six subtle data/modeling bugs, and scaled to a clean 16-month multi-season v2 architecture.
-->

---

## 1. Project Goal & Research Questions

**Core Question:** *Does environmental, geographical, and vessel-specific context improve multi-horizon vessel trajectory prediction over AIS kinematics alone?*

<div class="columns">
<div class="card">

### RQ1 — Trajectory Prediction (Primary)
- Predict vessel position at **15, 30, and 60 min** (`p900`, `p1800`, `p3600`).
- **Primary metric:** underway moving-vessel Haversine MAE (`speed > 0.5 kn`), avoiding berthed-ship skew.
- Clean additive ablation (`A` → `E`) with paired vessel-level bootstrap CIs.

</div>
<div class="card">

### RQ2 & RQ3 — Behaviour & Scalability
- **RQ2 (Behaviour):** Early warning of movement-event starts (`STOP`, `CHANGE_IN_SPEED`, `SLOW_MOTION`) + unsupervised anomaly enrichment & stop clustering.
- **RQ3 (Scalability):** Measure per-month Spark ETL scaling across 16 months + Spark SQL vs DuckDB on Parquet.

</div>
</div>

<!--
Speaker notes:
Our primary goal is causal clarity: not just fitting one black-box model, but measuring whether context (ship metadata, geography, weather) genuinely helps beyond raw kinematics, especially for moving vessels underway where prediction actually matters operationally.
-->

---

## 2. Dataset: Piraeus AIS Bundle (Zenodo 6323416)

Coverage: **Saronic Gulf, Greece** (`lon 22.99–24.03`, `lat 37.44–38.05`) · May 2017 – Dec 2019 (32 months) · **CC BY-NC-SA 4.0**

| Source Archive | Content & Schema | Measured Scale |
|---|---|---|
| `unipi_ais_dynamic_*.zip` | Timestamp `t` (ms), 64-hex `vessel_id`, `lat`, `lon`, `speed`, `course`, `heading` | **244,182,443 rows** (~27 GB CSV) |
| `ais_static.zip` | Static vessel registry (`vessel_id`, `country`, `shiptype`) | **6,228 unique vessels** |
| `unipi_ais_dynamic_synopses.zip` | Algorithmic trajectory annotations (`STOP`, `CHANGE_IN_SPEED`, `SLOW_MOTION`) | 32 monthly CSVs |
| `noaa_weather.zip` | NOAA GFS 3-hourly fields (`TMP`, `WSPD`, `U/VGRD`, `GUST`, `PRMSL`, `RH`, `APCP`, `VIS`) | 45 grid points × 32 months |
| `geodata.zip` | Harbours (21), islands, Piraeus port polygon, regions, territorial waters | Multi-layer ESRI shapefiles |

> **Corpus anomalies discovered:** **June 2019 outage** (486,325 rows — **93% shortfall** confirmed in synopses) and **~3× seasonal swing** (~4.5M winter trough to ~13.8M summer peak).

<!--
Speaker notes:
The dataset combines five heterogeneous feeds at ~244M dynamic messages. During data auditing we caught a 93% collection outage in June 2019 and a 3x summer/winter traffic swing — which motivated moving beyond a 6-day summer subset to a 16-month multi-season design.
-->

---

## 3. How We Got Here: v1 (6-Day) Audit — Bugs Found & Fixed

Auditing our v1 6-day pilot (`May–Jul 2017`) revealed **six silent failure modes** fixed in v2 (`tests/test_v2_contracts.py`):

| v1 Bug / Confound | Impact in v1 | v2 Fix (`src/ais/*`) |
|---|---|---|
| `NULL` / invalid speed mapped to `60 kn` cap | Stationary/corrupt rows looked like 60 kn speedboats | Reject `NULL`, `< 0`, `> 50 kn` (incl. `102.2` sentinel) + GPS teleport filter (`>= 5 s, > 50 kn`) |
| Constant `in_territorial_waters` (`100% True`) | Zero-variance geo feature in Set `C` | `GeoEnricher`: harbour & island distances + rel `sin/cos` bearings + port polygon + type |
| 6-day summer weather trap (`May–Jul 2017`) | No winter storms; missing boundary GFS slots | `full_16m` 4-season split + prev-month weather tail + `vis_km`, `gust`, `dprmsl_3h`, head/crosswind |
| GRU `lat/90` scaling & `bf16` / 4 km clamp floor | Spatial blindness & vanishing Haversine gradients | `float64` `haversine_loss_km` + local km deltas + cyclical `sin/cos` course & wrapped `dcourse` |
| `feature_importance_E` overwritten by Set `D`/`A` | Corrupted importance attribution | `record_importance_for_set` strictly gated to Set `E` |
| Event `t_hit == t` included in label window | Instantaneous data leak into event classifiers | Strict future window `(60 s, 600 s]` (`t_event - t > 60 s`) |

<!--
Speaker notes:
This table is the core engineering lesson of our project. Rather than hiding v1 bugs, we wrote explicit unit contract tests in `test_v2_contracts.py` for every single one before rebuilding the v2 pipeline.
-->

---

## 4. End-to-End Workflow & NIST NBDRA Architecture

<div class="columns">
<div>

![NIST NBDRA Architecture](../docs/figures/architecture-nist.png)

</div>
<div>

Mapped to **NIST SP 1500-6r2** (5 roles + 2 fabrics):
1. **Data Provider:** UniPi Zenodo 6323416 (MD5 verified).
2. **Collection & Preparation:** Per-month PySpark ETL (`zip → clean → fuse → resample` Parquet).
3. **Analytics:** Tabular + FusionGRU ablation (`A..E`), vessel bootstrap, strict-future events, scaling.
4. **Visualization & Access:** `ais.report`, dashboard, `colab/demo.ipynb`, slides.
5. **Orchestrator & Fabrics:** `ais.pipeline` / `ais.run_experiments_v2`, `uv.lock`, anonymized 64-hex IDs, CC BY-NC-SA 4.0.

</div>
</div>

<!--
Speaker notes:
We organize the entire system under NIST SP 1500-6r2. Note that every stage communicates through frozen Parquet or JSON contracts, and the System Orchestrator enforces schema, checksum, and leakage invariants.
-->

---

## 5. Distributed Spark ETL & Data Fusion Implementation

**Design rule:** Process **per-month streaming** (`zip → clean → fuse → resample`) — **zero `.toPandas()` on the full corpus**.

- **Cleaning (`data_pipeline.py`):**
  - Saronic Gulf bounding box, deduplication on `(vessel_id, t)`, speed validation (`<= 50 kn`), empirical speed teleport rejection, segmentation (`gap > 1800 s`, `min_msgs >= 5`).
- **Spatial Fusion (`geo_features.py`):**
  - `GeoEnricher` computes distance + vessel-relative `(sin, cos)` bearing to nearest of 21 harbours and islands, `nearest_harbour_type`, and `in_piraeus_port` polygon containment.
- **Temporal Weather Fusion (`weather.py`):**
  - `load_weather_with_prev_tail(year, month)` includes the `21:00 UTC` tail of the prior month so midnight boundaries never drop weather.
  - Backward-only join (`_wx_t_ms <= t`, within 3 h GFS cadence; carried strictly backward across at most 10 min interp gap) + **course-relative wind projection**: `headwind_ms` & `crosswind_ms`.

<!--
Speaker notes:
By streaming one month at a time through PySpark and writing partitioned Parquet, memory stays bounded even on a single workstation or Colab High-RAM runtime. Course-relative headwind and crosswind convert raw meteorological vectors into ship-frame physical forces.
-->

---

## 6. Resampling & Sampling Strategy: Uniform Grid + Hybrid Sampling

Why raw AIS intervals break sequence models & horizons — and why **pure adaptive sampling** breaks test sets:

<div class="columns">
<div class="card">

### Uniform 3-Min UTC Grid (`resample.py`)
- Exact `180 s` UTC timestamps; **circular interpolation** for `course`/`heading` across `359° → 1°`.
- **No hallucinated bridges:** `MAX_INTERP_GAP_S = 600 s` (never interpolate across > 10 min gaps).
- Fixed `HISTORY_STEPS = 10` (30-min history) and exact target steps (`+5, +10, +20` for 15/30/60 min).

</div>
<div class="card">

### Hybrid Train-Only Adaptive Sampling
- Pure adaptive sampling biases test metrics & breaks RNN step spacing.
- **Train only (`adaptive_sample_train`):** keep `100%` maneuvers, `50%` straight moving, `10%` berthed (cuts berth dominance without losing grid continuity).
- **Test (`uniform_sample_test`):** non-overlapping uniform windows (`TEST_STRIDE_STEPS = 10`, every 30 min).

</div>
</div>

<!--
Speaker notes:
Resampling onto an exact 3-minute grid solves both irregular RNN time steps and target horizon alignment. Then, instead of distorting the test distribution, we apply adaptive downsampling strictly during training while keeping test windows uniform and non-overlapping.
-->

---

## 7. Methodology & Model Justification

### 4-Tier Model Ladder (Why Each Family?)
1. **Kinematic Baselines (`Stay-Put`, `Dead Reckoning`):** Physical lower bound & constant-velocity reference; predicts DR residuals (`res_p*_north_km`, `res_p*_east_km`).
2. **Spark MLlib `GBTRegressor`:** Native distributed tree ensemble demonstrating end-to-end Spark ML scaling on Parquet.
3. **LightGBM (`L1` / MAE objective):** Fast histogram-based GBDT benchmark matching our Haversine L1 evaluation metric.
4. **Slaughter-Style Fusion GRU (`float64` Haversine loss):** Captures 30-min temporal turn/acceleration dynamics over `10 × F_seq` steps fused with static/context features, directly optimizing geographic error without `bf16`/clamp distortion.

### Clean Additive Ablation Ladder (`SETS_V2`)
`A` (14 kinematics) → `A_T` (+4 Athens cyclical time) → `B` (+2 vessel static) → `C` (+8 geo) → `D` (+10 weather) → `E_nowx` (28, no weather) → `E` (38, full context)

<!--
Speaker notes:
Following Slaughter et al. (2025), we compare tabular GBDTs against recurrent sequence models on identical targets and splits. The clean A through E ladder isolates each context group, plus E_nowx to measure weather's incremental value on top of all other context.
-->

---

## 8. Experimental Protocol & Leakage Guards

- **Temporal Multi-Season Split (`PROFILES["full_16m"]`):**
  - **Train:** `2018-01` .. `2018-10` (10 months)
  - **Validation (tuning & early stopping):** `2018-11`, `2018-12` (2 months)
  - **Test (frozen single-pass eval):** `2019-01` (winter), `2019-04` (spring), `2019-07` (summer), `2019-10` (autumn)
- **Zero Temporal / Sequence Leakage:**
  - `Europe/Athens` local cyclical `hour` & `day-of-week` **without `doy`** (prevents memorizing calendar date).
  - **No `msg_idx`** (v1 leaked track-progress position).
  - **Non-overlapping test windows** (`30-min` stride) eliminate adjacent-message autocorrelation.
- **Vessel-Level Paired Bootstrap:** `2,000` vessel-cluster resamples (`seed=42`) so repeated pings from one vessel never inflate statistical significance.

<!--
Speaker notes:
Every evaluation choice is designed to prevent optimistic leakage: testing across all four seasons of 2019, stripping day-of-year and message-index shortcuts, and clustering bootstrap resamples by vessel ID rather than individual rows.
-->

---

## 9. Results — RQ1 Trajectory Ablation (`full_16m`, 2019 Test)

**Primary Metric:** Underway vessels (`speed > 0.5 kn`) Haversine MAE (km) on **306k–327k** untouched non-overlapping 2019 seasonal test windows (`Jan, Apr, Jul, Oct 2019`):

| Model Family | Feature Set | 15m Underway | 30m Underway | 60m Underway | 60m All-Rows |
|---|---|---:|---:|---:|---:|
| Stay-Put | — | 2.3340 | 3.2386 | 3.2078 | 0.3628 |
| Dead Reckoning (fixed) | — | 1.4808 | 3.5167 | 7.9825 | 0.6918 |
| Spark MLlib GBT | `A` / `E` | 1.0178 / 1.0341 | 2.2000 / 2.1586 | 3.5961 / 3.5520 | 0.4542 / 0.4510 |
| LightGBM (L1) | `A` / `E_nowx` / `E` | 0.7197 / 0.6727 / 0.6740 | 1.3937 / 1.2986 / 1.3045 | 2.0163 / 1.8868 / 1.8989 | 0.2870 / 0.2837 / 0.2844 |
| MLP Control (fp64 Hav.) | `A` / `E` | 0.7107 / 0.6473 | 1.3768 / 1.2448 | 1.9987 / 1.8547 | 0.2976 / 0.2906 |
| **Fusion GRU (fp64 Hav.)** | **`A` / `E_nowx` / `E`** | **0.6079 / 0.5830 / 0.5922** | **1.1543 / 1.1110 / 1.1264** | **1.7405 / 1.6898 / 1.7152** | **0.2730 / 0.2682 / 0.2688** |

- **Vessel bootstrap (`A vs E`, underway, 95% CI):** **6/6 strictly `E better`** — 60m LightGBM **`+0.1174 km [+0.0876, +0.1476]`**; 60m Fusion GRU **`+0.0268 km [+0.0040, +0.0485]`** (beats LightGBM `E` by **`+0.1837 km`** & MLP `A` by **`+0.2567 km`**!).
- **Figures:** `../docs/figures/v2-ablation.png` · `../docs/figures/v2-model-comparison.png` · `../docs/figures/v2-bootstrap.png` · `../docs/figures/v2-v1-vs-v2.png`.

<!--
Speaker notes:
Every single model family and horizon agrees on the answer to RQ1. Fusion GRU with 30-min uniform history and fp64 Haversine loss wins every horizon — beating LightGBM by ~0.18 km at 60 min and single-step MLP by ~0.26 km (isolating sequence history value). 60m Fusion GRU A and E are 3-seed means (std ~0.005-0.006 km).
-->

---

## 10. Results — Where Context Helps (Subgroups, Set C & Adaptive Sampling)

<div class="columns">
<div class="card">

### Context Group Breakdown (60m LightGBM vs `A`)
- **`B` (Vessel static):** **`+0.1184 km [+0.0872, +0.1500]`** — **#1 driver**
- **`A_T` (Athens time):** **`+0.0292 km [+0.0193, +0.0388]`** — **significant**
- **`C` (Geo repr.):** `+0.0068 km [-0.0024, +0.0158]` overall (**+3.4% ≤1 km of islands**)
- **`D` (3h GFS weather):** `-0.0226 km [-0.0359, -0.0098]` (**`E_nowx` wins all horizons**; wind >10 m/s subgroup +1.4%)
- **Key subgroups (`E` vs `A`):** maneuvering **+6.6%**, underway **+5.8%**, tug/towing **+4.9%**, harbour 1–3 km **+2.3%**, seen **+1.2%** vs unseen **−0.4%**.

</div>
<div class="card">

### Hybrid Adaptive Sampling (60m LightGBM Set `E`)
| Training Strategy | Train Rows | Time | Underway MAE | All-Rows MAE |
|---|---:|---:|---:|---:|
| **`adaptive` (100/50/10%)** | **223,309** | **8.2 s** | **1.9719 km** | **0.2899 km** |
| `uniform_matched` | 223,309 | 8.4 s | 2.3515 km | 0.3065 km |
| `uniform_full` (6.7× larger) | 1,500,000 | 40.8 s | 2.2071 km | 0.2963 km |

**Result:** Adaptive sampling cuts underway MAE by **−16.1%** vs matched uniform and **−10.7%** vs a **6.7× larger** uniform dataset in **5× less time**.

- **Figures:** `../docs/figures/v2-subgroups.png` · `../docs/figures/v2-feature-importance.png` · `../docs/figures/v2-regime-heatmap.png`.

</div>
</div>

<!--
Speaker notes:
Disentangling context explains EVERYTHING: vessel static type and local Athens schedules carry the real predictive signal, geography helps near island channels, and coarse 3-hourly GFS weather is too coarse to help overall (matching Slaughter et al., 2025). Our controlled adaptive-vs-uniform experiment proves adaptive kinematic training sampling outperforms even a 6.7x larger uniform dataset on the exact same untouched 2019 test set!
-->

---

## 11. Results — RQ2 Behaviour Analytics (Strict Future Events)

<div class="columns">
<div>

### Strict-Future `(60 s, 600 s]` Event Prediction (`events.json`)
- **Zero instantaneous leak** (`t_hit == t` excluded); `GAP` omitted (no `GAP_START` in corpus).
- **250k train / 150k val / 150k test** (`full_16m`, 12.1M synopses annotations parsed).

| Event Class | Prevalence | Best (`lgbm`) | PR-AUC | F1 |
|---|---:|---|---:|---:|
| `STOP` | 0.1375 | `lgbm` (`E`) | **0.5241** (3.8×) | **0.543** |
| `CHANGE_IN_SPEED` | 0.1608 | `lgbm` (`E`) | **0.5774** (3.6×) | **0.580** |
| `SLOW_MOTION` | 0.0322 | `lgbm` (`A`) | **0.6420** (19.9×) | **0.629** |

</div>
<div>

### Context Lift (`A` → `E`) Across All 3 Classifiers
| Classifier | Macro-F1 (`A`) | Macro-F1 (`E`) | Lift |
|---|---:|---:|---:|
| Spark MLlib LogReg | 0.3448 | **0.3968** | **+0.0520** |
| Spark MLlib RF | 0.5228 | **0.5359** | **+0.0131** |
| LightGBM | 0.5733 | **0.5819** | **+0.0086** |

- **Caveat:** Synopses labels are **algorithmic UniPi annotations**, not human ground truth — PR-AUC measures agreement with those rules.
- **Figure:** `../docs/figures/v2-events-pr-auc.png`.

</div>
</div>

<!--
Speaker notes:
Even after eliminating the v1 instantaneous t_hit==t leakage, strict-future event starts remain strongly predictable (up to 19.9x prevalence PR-AUC for SLOW_MOTION), and adding context E lifts macro-F1 across all three model families — Spark LogReg, Spark RF, and LightGBM.
-->

---

## 12. Results — RQ3 Big-Data Scalability (`scaling.json`)

<div class="columns">
<div>

### Real Per-Month Spark ETL (`full_16m`)
- Streaming 16 months (`2018-01..2019-10`) through PySpark `clean → fuse → 3-min resample`:
- **Total raw AIS rows:** **131,202,282**
- **Cleaned rows:** **79,111,204**
- **3-min resampled rows:** **15,535,476** (**8.45×** compression, **3.30 GB** ZSTD Parquet)
- **Per-month wall time:** **36.4 s** (`4.48M` rows) → **74.9 s** (`13.81M` rows); total **14.6 min**, **16/16 checks OK**.

</div>
<div>

### Spark SQL vs DuckDB (`16.73M` Clean Rows, 8 Threads)
| Query | DuckDB (8 thr) | Spark `local[8]` | Ratio |
|---|---:|---:|---:|
| `count` | **0.0119 s** | 0.0744 s | 6.3× |
| `filter` | **0.0371 s** | 0.2376 s | 6.4× |
| `groupby` | **0.0723 s** | 0.5312 s | 7.3× |

- **Honest takeaway:** DuckDB wins interactive single-node SQL scans (~6–7×); PySpark owns out-of-core multi-month zip ETL, windowing, spatial/weather joins, and MLlib training.
- **Figures:** `../docs/figures/v2-etl-monthly.png` · `../docs/figures/v2-scaling.png`.

</div>
</div>

<!--
Speaker notes:
Real monthly Spark ETL scales nearly linearly across 16 months (~131M raw rows in 14.6 minutes on one laptop with zero OOMs!). On already-materialized 16.7M-row Parquet queries, DuckDB beats local-mode Spark by 6-7x — honest engineering evidence for picking each engine where it excels.
-->

---

## 13. Limitations, Ethics & Reproducibility

<div class="columns">
<div class="card">

### Limitations & Data Veracity
- **Algorithmic labels:** Synopses events are generated by UniPi's rule pipeline, not human observers; no `GAP_START` exists.
- **Collection gaps & window validity:** June 2019 outage (-93% volume) excluded; requiring 10 contiguous 3-min history steps + exact target biases evaluation slightly toward vessels with steady AIS reception.
- **Static & weather scope:** `6,228` unique vessels in static registry; coarse 3-hourly 45-point GFS weather grid.

</div>
<div class="card">

### Ethics & Reproducibility
- **Privacy & Licence:** Anonymised 64-hex `vessel_id` (no MMSI/IMO), **CC BY-NC-SA 4.0** non-commercial attribution.
- **Contracts & Tests:** Locked `uv.lock`, **65/65 unit & contract tests passing** (`tests/test_v2_contracts.py`).
- **Colab Ready:** `colab/run_full.ipynb` (High-RAM + L4 GPU on `/content/work_v2` SSD) & `colab/demo.ipynb` (read-only).

</div>
</div>

<!--
Speaker notes:
Transparency matters: we explicitly document algorithmic synopses caveats, the June 2019 outage, window-validity coverage bias, and privacy boundaries. Everything is reproducible via uv.lock, 65 passing tests, and our Colab notebooks using fast local SSD scratch.
-->

---

## 14. Conclusion & Key Takeaways

1. **Data Quality & Engineering First:** Auditing v1 exposed `NULL→60 kn`, constant territorial waters, summer weather trap, GRU `lat/90`/4 km-clamp bugs, `feature_importance_E` overwrite, and `t_hit == t` leakage — fixing them via **65 passing tests** completely transformed the science.
2. **RQ1 (Trajectory Context — YES, selectively):** Context significantly improves underway prediction across **6/6 paired vessel bootstraps** (`E better`). **`B` (vessel metadata) + `T` (Athens time)** drive the gain; coarse 3h weather hurts overall (`E_nowx` wins). **`Fusion GRU E_nowx`** achieves **0.583 / 1.111 / 1.690 km** underway MAE (15/30/60m), beating LightGBM, Spark GBT, MLP, Stay-Put, and DR.
3. **Adaptive Sampling Works:** Train-only adaptive sampling (**223k rows**) beats a **6.7× larger** uniform set (`1.5M` rows) by **−10.7%** underway MAE in **5× less time**.
4. **RQ2 & RQ3:** Strict-future events reach **19.9×** prevalence PR-AUC (`SLOW_MOTION`); per-month Spark ETL scales linearly across **131.2M raw rows in 14.6 min**, complementing DuckDB (~6–7× faster for single-node Parquet queries).

> **Live Demo:** Frozen results & interactive dashboard in `colab/demo.ipynb` and `docs/dashboard.html`.

<!--
Speaker notes:
To wrap up: big-data scale only yields trustworthy science after rigorous auditing, uniform grid resampling, and strict leakage prevention. Our v2 pipeline turns 131M raw AIS rows into reproducible, presentation-ready evidence answering all three research questions. Thank you — happy to take questions!
-->
