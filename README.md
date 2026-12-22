# Scalable Maritime Data Fusion, Vessel Trajectory Prediction and Behaviour Analytics Using Apache Spark

Big Data course project built on the **University of Piraeus AIS Dataset** (Saronic Gulf, Greece; Zenodo record `6323416`).

**Main research question (RQ1):** *Does incorporating vessel metadata (shiptype, flag), local Athens time, geography (harbours, islands, Piraeus port), and NOAA weather improve multi-horizon vessel trajectory prediction (15 / 30 / 60 min) compared with AIS kinematics alone?*

---

## Executed Colab Notebook (`full_31m`)

- **Google Colab:** [Open `piraeus_ais_standalone.ipynb`](https://colab.research.google.com/drive/12TlRaZk9nlbFRS3hIqjnUEp0YG5WWIBb)
- **Local copy:** [`colab/piraeus_ais_standalone.ipynb`](colab/piraeus_ais_standalone.ipynb) (self-contained notebook with embedded `src/ais/` modules and Drive checkpointing)

---

## Headline Results (`full_16m` Local vs `full_31m` Colab L4)

| Metric | Local `full_16m` (16 months) | Colab `full_31m` (31 months) |
|---|---:|---:|
| Raw AIS -> Clean -> 3-min Grid | 131.2M -> 79.1M -> 15.54M | 243.7M -> 156.4M -> 31.09M |
| Row Reduction / ZSTD Parquet | 8.45x / 3.30 GB (223 B/row) | 7.84x / 6.64 GB (224 B/row) |
| Spark ETL Time | 14.6 min (`local[8]`, 4g, SSD) | 66.8 min (`local[12]`, 23g) |
| 60m Underway Test Windows | 18,406 | 56,871 |
| Dead Reckoning Baseline (60m) | 7.983 km | 8.033 km |
| **FusionGRU `E_nowx` (15 / 30 / 60m)** | **0.583 / 1.111 / 1.690 km** | **0.551 / 1.059 / 1.623 km** |
| FusionGRU `E` (3-seed 60m) | 1.715 / 1.707 / 1.723 km | 1.634 / 1.640 / 1.637 km |
| GRU Context Lift (`A -> E`, 60m) | +27 m `[+4, +49]` | +52 m `[+35, +67]` |
| Adaptive vs Uniform Full (60m, LGB) | 223k beats 1.5M (-10.7%) | 1.73M beats 11.52M (-15.0%) |
| RQ2 `SLOW_MOTION` PR-AUC | 0.642 (19.9x random) | 0.674 (21.2x random) |
| RQ3 DuckDB vs Spark SQL | 6.3-7.3x faster (8c, 16.7M) | 2.6-3.8x faster (12c, 31.1M) |

- **RQ1 Verdict:** Context significantly improves underway trajectory prediction across **6/6** vessel-level paired bootstraps (`A` vs `E`, LightGBM and FusionGRU across 15/30/60 min).
- **Context Contribution (60m LightGBM vs `A`):** vessel type/flag `B` (+118 m / +120 m) > Athens local time `A_T` (+29 m) > geography `C` (+7 m / +2 m overall; +3.4% within 1 km of islands) > coarse 3-hourly GFS weather `D` (-23 m / -21 m overall; +1.4% in wind >10 m/s).
- **Why `full_31m` excludes June 2019:** terrestrial receiver outage dropped traffic by 93% (`486k` rows vs ~8-13M normal summer months).

---

## Presentations

Both decks are exported as standalone offline HTML files (double-click to open, no server needed):

- **Short 10-minute deck (18 slides):** [`slides/index.html`](slides/index.html) (source: `slides/slides.md`)
- **Complete technical walkthrough (34 slides, 6 sections):** [`slides/complete.html`](slides/complete.html) (source: `slides/slides-full.md`)

```bash
cd slides
npm install
npm run dev              # preview short deck
npm run dev:complete     # preview complete walkthrough
npm run export:html      # rebuild slides/index.html
npm run export:complete  # rebuild slides/complete.html
```

---

## Repository Structure

```text
├── src/ais/
│   ├── config.py              # Frozen schemas, run profiles, feature sets, hyperparameters
│   ├── logging_utils.py       # Shared stdout logger configuration
│   ├── spark_utils.py         # Unified Spark session + chunked Parquet staging
│   ├── data_pipeline.py       # Out-of-core per-month Spark ETL (extract -> clean -> fuse -> resample)
│   ├── audit.py               # DuckDB/PyArrow invariant audit for resampled month partitions
│   ├── drive_sync.py          # Incremental Google Drive mirror for Colab checkpoints
│   ├── pipeline.py            # CLI orchestrator for Spark ETL -> reports/pipeline.json
│   ├── geo_features.py        # Vectorized harbour (21), island (60), and Piraeus port enrichment
│   ├── weather.py             # Cross-month backward-only GFS loader + headwind/crosswind
│   ├── resample.py            # Uniform 3-min UTC grid resampler + training-only adaptive sampler
│   ├── metrics.py             # Haversine, DR reconstruction, fill rules, vessel bootstrap
│   ├── models_tabular.py      # Baselines, LightGBM L1, Spark MLlib GBT, sampling ablation
│   ├── models_sequence.py     # Pure-fp32 FusionGRU + MLPControl with fp64 Haversine loss
│   ├── events.py              # Strict-future (t+60s, t+600s] movement-event classification
│   ├── scaling.py             # Real per-month Spark ETL scaling + Spark SQL vs DuckDB benchmark
│   ├── stages.py              # Resumable experiment stages
│   ├── run_experiments.py     # Experiment CLI -> reports/*.json + reports/model-summary.md
│   └── report.py              # Report & figure generator (writes locally to docs/)
├── colab/
│   ├── piraeus_ais_standalone.ipynb # Self-contained Colab notebook (full_31m executed)
│   └── build_standalone.py          # Syncs embedded module cells from src/ais/
├── slides/
│   ├── slides.md              # 18-slide short presentation source
│   ├── slides-full.md         # 34-slide complete walkthrough source (6 sections)
│   ├── components/            # Vue SVG charts & icon component
│   ├── layouts/               # Cover, section divider, deck, and closing layouts
│   ├── styles/index.css       # Shared dark theme tokens & layout styles
│   ├── index.html             # Exported standalone short deck
│   └── complete.html          # Exported standalone complete deck
├── reports/
│   ├── pipeline.json          # Frozen 16-month ETL audit & timings
│   ├── metrics_trajectory.json# Frozen RQ1 ablation, bootstrap, subgroups, regime matrix
│   ├── events.json            # Frozen RQ2 strict-future event metrics
│   ├── scaling.json           # Frozen RQ3 Spark ETL & Spark-vs-DuckDB timings
│   └── model-summary.md       # Compact Markdown summary
└── tests/
    ├── test_contracts.py          # Contract tests (cleaning, geo, weather, resample, loss, events)
    └── test_metrics_and_report.py # Metrics, bootstrap, fill rules, and frozen artifact checks
```

---

## Reproducing Locally

```bash
# 1. Install dependencies (Python 3.12 + uv)
uv sync

# 2. Run out-of-core per-month Spark ETL (requires Zenodo raw zips under data/raw/)
PYTHONPATH=src uv run python -m ais.pipeline --profile full_16m --resume

# 3. Run all experiments (baselines, LightGBM, Spark GBT, FusionGRU, MLP, bootstrap, events, scaling)
PYTHONPATH=src uv run python -m ais.run_experiments --profile full_16m --stage all

# 4. Run unit & contract tests
PYTHONPATH=src uv run python -m unittest discover -s tests -p 'test_*.py' -v

# 5. Keep the standalone Colab notebook synced after editing src/ais/
uv run python colab/build_standalone.py
uv run python colab/build_standalone.py --check
```
