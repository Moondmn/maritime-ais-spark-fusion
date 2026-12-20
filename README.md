# Scalable Maritime Data Fusion, Vessel Trajectory Prediction and Behaviour Analytics Using Apache Spark

Big Data course project built on the **University of Piraeus AIS Dataset** (Saronic Gulf, Greece; Zenodo record `6323416`).

**Main research question (RQ1):** *Does incorporating environmental (weather), geographical (harbours, islands, Piraeus port), vessel-specific (shiptype, flag), and local temporal context improve multi-horizon vessel trajectory prediction (15 / 30 / 60 min) compared with AIS kinematics alone?*

---

## Headline Results (`full_16m` — 16 Months: 2018 + 4 Seasonal Months of 2019)

- **Scale:** `131,202,282` raw AIS rows → `79,111,204` clean rows → `15,535,476` uniform 3-minute resampled rows (`8.45×` compression, `3.30 GB` ZSTD Parquet) processed out-of-core in **14.6 min** via PySpark (`local[8]`).
- **RQ1 Verdict (Underway `speed > 0.5 kn` primary metric, 306k–327k non-overlapping 2019 test windows):**
  - Context **significantly improves** trajectory prediction across **6/6** vessel-level paired bootstraps (`A` vs `E`, LightGBM & FusionGRU across 15/30/60 min).
  - **`FusionGRU E_nowx` (`A+T+B+C`) wins every horizon:** **`0.5830 / 1.1110 / 1.6898 km`** underway (`0.0847 / 0.1722 / 0.2682 km` all-rows) — inside Slaughter et al. (2025)'s published 1-hour SOTA range (`1.26–1.89 km`).
  - **Context contribution (60 min LightGBM vs `A`):** vessel static `B` (`+0.1184 km`) > Athens local time `A_T` (`+0.0292 km`) > geo representation `C` (`+0.0068 km`, `+3.4%` within 1 km of islands) > coarse 3-hour GFS weather `D` (`-0.0226 km` overall; `+1.4%` E-vs-A lift in wind `>10 m/s`).
- **Adaptive Training Sampling (60 min LightGBM Set `E`):** `adaptive` (`223k` rows, `8.2 s`) = **`1.9719 km`** underway vs `uniform_matched` (`223k`, `2.3515 km`, **−16.1%**) and `uniform_full` (`1.5M`, `40.8 s`, `2.2071 km`, **−10.7%**).
- **RQ2 (Strict-Future Events `(t+60 s, t+600 s]`):** Context `E` lifts macro-F1 on all 3 classifiers (LogReg `0.345→0.397`, RF `0.523→0.536`, LightGBM `0.573→0.582`); PR-AUC reaches `19.9×` prevalence on `SLOW_MOTION`.
- **RQ3 (Scaling):** Spark ETL scales linearly (`36.4 s` at `4.48M` raw rows → `74.9 s` at `13.81M`); on `16.73M` materialized clean Parquet rows, single-node DuckDB (`8` threads) is ~6–7× faster than Spark SQL (`local[8]`).

---

## Repository Structure

```text
├── src/ais/
│   ├── config.py              # Frozen v2 schemas, profiles (dev_local, full_16m), feature sets A..E
│   ├── data_pipeline.py       # Out-of-core per-month Spark ETL (extract -> clean -> fuse -> resample)
│   ├── pipeline.py            # CLI orchestrator for v2 Spark ETL -> reports/pipeline.json
│   ├── geo_features.py        # Vectorized harbour (21), island (60), and Piraeus port spatial enrichment
│   ├── weather.py             # Cross-month backward-only GFS loader + headwind/crosswind projection
│   ├── resample.py            # Uniform 3-min UTC grid resampler + training-only adaptive sampler
│   ├── metrics.py             # Haversine, DR reconstruction, fill rules, vessel bootstrap, regime matrix
│   ├── models_tabular.py      # Baselines, LightGBM L1, Spark MLlib GBT, adaptive-vs-uniform ablation
│   ├── models_sequence.py     # Pure-fp32 FusionGRU + MLPControl with fp64 Haversine loss
│   ├── events.py              # Strict-future (t+60s, t+600s] movement-event classification
│   ├── scaling.py             # Real per-month Spark ETL scaling + Spark SQL vs DuckDB benchmark
│   ├── run_experiments_v2.py  # Unified v2 experiment CLI -> reports/*.json + reports/model-summary.md
│   ├── report_v2.py           # Slide-ready figures (docs/figures/v2-*.png), docs/report.md, dashboard.html
│   └── report.py              # CLI wrapper delegating to ais.report_v2
├── colab/
│   ├── setup.ipynb / .py      # Google Colab environment & GPU/Spark verification
│   ├── run_full.ipynb / .py   # End-to-end v2 runner on Colab (GPU + Drive sync)
│   └── demo.ipynb / .py       # Zero-compute presentation demo reading frozen reports & figures
├── slides/
│   └── presentation.md        # 15-slide Marp presentation deck with speaker notes
├── docs/
│   ├── report.md              # Generated v2 technical report
│   ├── dashboard.html         # Generated standalone HTML dashboard
│   └── figures/               # 10 v2 PNG figures + NIST architecture diagram
├── reports/
│   ├── pipeline.json          # Frozen 16-month ETL audit & timings
│   ├── metrics_trajectory.json# Frozen RQ1 ablation, bootstrap, subgroups, regime matrix
│   ├── events.json            # Frozen RQ2 strict-future event metrics
│   ├── scaling.json           # Frozen RQ3 Spark ETL & Spark-vs-DuckDB timings
│   ├── model-summary.md       # Frozen compact Markdown summary
│   └── v1_6day/               # Historical v1 6-day pilot metrics (used for v1-vs-v2 comparison)
└── tests/
    ├── test_v2_contracts.py          # 11 contract tests (cleaning, geo, weather, resample, loss, events)
    └── test_v2_metrics_and_report.py # Metrics, bootstrap, fill rules, and frozen artifact verification
```

---

## Reproducing Locally

```bash
# 1. Install dependencies (Python 3.12 + uv)
uv sync

# 2. Run out-of-core per-month Spark ETL (requires Zenodo raw zips under data/raw/)
PYTHONPATH=src uv run python -m ais.pipeline --profile full_16m --resume

# 3. Run all v2 experiments (baselines, LightGBM, Spark GBT, FusionGRU, MLP, bootstrap, events, scaling)
PYTHONPATH=src uv run python -m ais.run_experiments_v2 --profile full_16m --stage all

# 4. Regenerate docs/figures/v2-*.png, docs/report.md, and docs/dashboard.html
PYTHONPATH=src uv run python -m ais.report

# 5. Run unit & contract tests
PYTHONPATH=src uv run python -m unittest discover -s tests -p 'test_*.py' -v
```
