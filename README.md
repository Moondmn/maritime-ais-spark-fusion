# Scalable Maritime Data Fusion, Vessel Trajectory Prediction and Behaviour Analytics Using Apache Spark

**Research question:** *Does environmental, geographical and vessel-specific context improve vessel trajectory prediction over AIS kinematics alone?*

This project builds a reproducible big-data pipeline over the Piraeus AIS corpus (Saronic Gulf, Greece; May 2017 – December 2019). It fuses heterogeneous maritime data — AIS movement messages, NOAA GFS weather, geodata (harbours, territorial waters, regions) and vessel metadata — with PySpark and Spark SQL, writes partitioned Parquet, and runs three analytics blocks: a multi-horizon trajectory-prediction ablation (LightGBM, Spark MLlib GBT, PyTorch GRU against stay-put and dead-reckoning baselines), movement-event classification from the synopses labels, and anomaly detection plus stop-point clustering. A scaling study compares Spark with DuckDB on the same Parquet files.

The system architecture is mapped to the NIST Big Data Reference Architecture (NIST SP 1500-6r2) in [`docs/nist-mapping.md`](docs/nist-mapping.md).

---

## Repository structure

```
.
├── README.md                      this file
├── pyproject.toml, uv.lock        locked Python 3.12 environment (uv)
├── data/
│   ├── raw/                       Zenodo zips + _zenodo_manifest.json + _inventory.json (gitignored)
│   ├── external/                  extracted ais_static, geodata, weather (gitignored)
│   ├── work/                      fresh pipeline output: raw/ clean/ fused/ samples/ (gitignored)
│   └── guide/                     prebuilt reference subset used for cross-checks
├── src/ais/
│   ├── config.py                  paths, bbox, horizons, feature sets A–E
│   ├── data_pipeline.py           Collection + Preparation (clean, segment, fuse, targets)
│   ├── pipeline.py                stage CLI -> reports/pipeline.json
│   ├── metrics.py                 haversine error, baselines, bootstrap, shared helpers
│   ├── models_tabular.py          Ridge, LightGBM, HistGB, Spark MLlib GBT ablations + June tuning/validation
│   ├── models_sequence.py         PyTorch MLP / GRU / LSTM / TCN (AIS-only vs context; residual vs direct)
│   ├── events.py                  movement-event classification (always-no, Spark logreg/RF, LightGBM; June-tuned thresholds)
│   ├── anomalies.py               error-tail vs Isolation Forest + LocalOutlierFactor + K-means stop clusters
│   ├── scaling.py                 Spark vs DuckDB workload scaling
│   ├── run_experiments.py         stage CLI -> reports/{metrics_trajectory,events,anomalies,scaling}.json + model-summary.md
│   └── report.py                  figures, docs/report.md, docs/dashboard.html
├── reports/                       frozen JSON/Markdown results (contract: docs/data-contract.md)
├── docs/
│   ├── report.md                  full academic report (generated from reports/*.json)
│   ├── dashboard.html             self-contained offline dashboard
│   ├── nist-mapping.md            NIST NBDRA role/activity/component mapping + characteristics
│   ├── data-contract.md           artifact schemas
│   └── figures/                   generated PNG figures
├── notebooks/
│   ├── 01-setup-benchmark.ipynb   environment + GPU + Spark benchmark
│   └── 02-data-exploration.ipynb  EDA of the fused dataset
├── colab/
│   ├── setup.ipynb                Colab bootstrap (clone, deps, Drive, verify)
│   └── demo.ipynb                 presentation notebook reading reports only
└── tests/
    ├── test_pipeline.py          16 unittests for verify/subset/clean/fuse/samples artifacts
    ├── test_models.py            24 unittests for tabular/DL models, metrics, events, anomalies, scaling
    └── test_report.py            14 unittests for report generation (JSON loading, formatting, graceful gaps)
```

---

## Requirements

- Linux (developed on Arch/CachyOS; any x86-64 Linux with Python 3.12 works)
- [uv](https://docs.astral.sh/uv/) for the locked environment
- **Java 17** (JDK 17) on `PATH` for PySpark 4.3
- Optional CUDA GPU (PyTorch cu128 wheels; the GRU falls back to CPU when unavailable)
- Disk: the full Piraeus bundle is ~4.7 GB compressed / ~27 GB CSV uncompressed; the guide-scale pipeline subset is far smaller

## Setup

```bash
cd /path/to/bigData-AIS-project
uv sync
java -version          # must report 17.x
```

All commands below use `uv run` and `PYTHONPATH=src`.

---

## Running the project

### 1. Data pipeline (Collection → Preparation)

```bash
PYTHONPATH=src uv run python -m ais.pipeline --stage all
```

Stages are resumable. Outputs go to `data/work/{raw,clean,fused,samples}/` and the stage report to `reports/pipeline.json`. The pipeline verifies the raw zips against `data/raw/_zenodo_manifest.json`, cleans and segments the whole-day subset, and fuses static metadata, geography and backward-only weather.

### 2. Experiments (Analytics)

```bash
PYTHONPATH=src uv run python -m ais.run_experiments --stage all
```

Stage names: `baselines`, `ml`, `bootstrap`, `dl`, `events`, `anomalies`, `scaling`, `summary` (or `all`). Individual stages can be resumed or run separately, e.g.:

```bash
PYTHONPATH=src uv run python -m ais.run_experiments --stage ml
PYTHONPATH=src uv run python -m ais.run_experiments --smoke --stage ml --skip-spark
```

Artifacts: `reports/metrics_trajectory.json`, `reports/events.json`, `reports/anomalies.json`, `reports/scaling.json`, `reports/model-summary.md`.

> Do not run Spark and the full experiment matrix simultaneously with other heavy jobs on the same laptop: Spark local mode is configured for `local[4]` with a 3 GB driver and 16 shuffle partitions.

### 3. Report, figures and dashboard (Visualization)

```bash
PYTHONPATH=src uv run python -m ais.report
```

Regenerates `docs/figures/*.png`, `docs/report.md` and `docs/dashboard.html` from the frozen JSON reports. Missing reports are shown as pending rather than fabricated. `uv run python src/ais/report.py` works as well.

### 4. Notebooks

```bash
# execute the EDA notebook headless (pandas only, < 30 s)
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/02-data-exploration.ipynb

# interactive
uv run jupyter lab
```

Notebooks are jupytext pairs (`.py` + `.ipynb`). Edit the `.py` and rebuild the `.ipynb` with:

```bash
uv run jupytext --to ipynb notebooks/02-data-exploration.py
```

### 5. Colab (optional)

Open `colab/setup.ipynb` on Google Colab: it optionally clones the repo (set `REPO_URL`, `BRANCH`, `PRIVATE_REPO=1` with a `GH_TOKEN` stored in Colab Secrets), installs `uv` and the dependencies, mounts Drive, sets `AIS_ROOT`, optionally downloads the Zenodo record when `data/raw` is empty, and verifies Java/Spark/GPU. Then `colab/demo.ipynb` presents the frozen reports and figures. Neither Colab notebook is executed during development (no network/Colab runtime).

### 6. Tests

```bash
PYTHONPATH=src uv run python -m unittest discover -s tests -p 'test_*.py' -v
```

Three stdlib `unittest` suites are discovered (54 tests total): `tests/test_pipeline.py` (16), `tests/test_models.py` (24) and `tests/test_report.py` (14). No pytest is required.

---

## Data provenance and licence

- **Primary corpus:** University of Piraeus, *The Piraeus AIS Dataset for Large-scale Maritime Data Analytics*, Zenodo record [6323416](https://doi.org/10.5281/zenodo.6323416) (concept DOI `10.5281/zenodo.5562629`), version of 2022-03-02. Dataset paper: *Data in Brief* 2022, DOI [10.1016/j.dib.2021.107782](https://doi.org/10.1016/j.dib.2021.107782).
- **Contents:** dynamic AIS (2017–2019, 32 monthly CSVs), static vessel registry, synopses event labels, NOAA GFS weather shapefiles, geodata shapefiles.
- **Coverage:** Saronic Gulf, Greece — lon 22.99–24.03, lat 37.44–38.05.
- **Licence:** **CC BY-NC-SA 4.0**. Attribution is required; non-commercial use and share-alike apply. Cite both the Zenodo record and the Data in Brief paper in any reuse.
- **Privacy:** vessel identifiers in the release are anonymised 64-hex hashes; there are no MMSI/IMO numbers or personal data. AIS is a public-safety broadcast service; this project makes no individual-surveillance claims.
- **Weather:** NOAA GFS historical analysis (NOAA data policy), 45 grid points, 3-hourly, 194,400 records.
- **Geodata:** bundled shapefiles (harbours, regions, islands, territorial waters, Piraeus port, receivers, coverage).

Raw and derived data (`data/`) are excluded from git; the Zenodo checksums in `data/raw/_zenodo_manifest.json` verify the downloads.

---

## Measured dataset facts

| Fact | Value |
|---|---|
| Full dynamic AIS corpus | 244,182,443 rows, 32 months, ~27 GB CSV |
| Per-year rows | 2017: 52,286,568 (8 months) · 2018: 99,360,972 · 2019: 92,534,303 |
| Known outage | June 2019: 486,325 rows, 93% shortfall |
| Guide-scale subset | 3,381,824 raw messages → 1,427,200 cleaned messages |
| Vessels / track segments (subset) | 640 vessels / 6,055 segments |
| Static registry | 3,743 vessels; 81.8% of subset messages matched |
| Weather grid | 45 points, 3-hourly, 194,400 records; 100% of cleaned messages matched (backward-only) |
| Harbours | 21 |

These numbers are recorded in `reports/pipeline.json` (and cross-checked against the reference `data/guide/` artifacts).

---

## Results

All result numbers are generated from the frozen JSON reports; see [`reports/model-summary.md`](reports/model-summary.md), [`docs/report.md`](docs/report.md) and [`docs/dashboard.html`](docs/dashboard.html). The report and dashboard are regenerated with `PYTHONPATH=src uv run python -m ais.report` and never hand-edit numbers.

| Section | Artifact |
|---|---|
| Baseline and ablations (sets A–E, 15/30/60 min) | `reports/metrics_trajectory.json` |
| Vessel-level paired bootstrap (A vs E) | `reports/metrics_trajectory.json` |
| GRU AIS-only vs context | `reports/metrics_trajectory.json` |
| Movement-event classification | `reports/events.json` |
| Anomaly tail + stop clusters | `reports/anomalies.json` |
| Spark vs DuckDB scaling | `reports/scaling.json` |
| Human-readable summary | `reports/model-summary.md` |
| Environment benchmark | `reports/setup-benchmark.json` |

---

## Reproducibility

- **Seeds:** `SEED = 42` everywhere (row caps, LightGBM, Spark GBT, GRU init, K-means, Isolation Forest, bootstrap).
- **Locked environment:** `uv.lock` + `.python-version` (Python 3.12); `uv sync --frozen` reproduces the exact packages.
- **Data resolution:** the pipeline prefers `data/work/` artifacts and falls back to `data/guide/`; results are reset if the resolved sample path changes.
- **Splits:** May trains, June validates/tunes (settings frozen), July tests. Final models train on May+June with frozen settings; July is never used for tuning or feature choice.
- **Controlled ablation:** identical rows across feature sets A–E per horizon; May-only medians for missing values; vessel-level paired bootstrap for uncertainty.
- **Leakage guards:** weather joined backward-only within one 3-hour GFS cadence; trailing-only segment features; targets matched within the same segment; row-count reconciliations recorded in `reports/pipeline.json`.
- **No hidden steps:** one command per layer; reports are frozen JSON; the report generator only reads them.

## Limitations and ethics

- One region (Saronic Gulf) and one summer subset (May–July 2017) for the guide-scale experiments; conclusions do not automatically transfer to other waters or seasons.
- Synopses event labels are algorithmic annotations from the UniPi pipeline, not human ground truth; event results are a benchmark against those labels.
- Static metadata is thin (shiptype, country; 81.8% matched); weather is a coarse 3-hourly 45-point GFS grid.
- Vessels overlap across monthly splits; the bootstrap resamples at vessel level, but habitual behaviour correlation remains.
- June 2019 is a collection outage and is excluded from quality-sensitive comparisons; every monthly audit makes the dip visible.
- Anomaly results are plausibility-ranked error tails for human inspection, not proven misbehaviour; AIS identifiers are anonymised and the corpus is CC BY-NC-SA 4.0 (non-commercial, share-alike, attributed).

## References and project links

- NIST SP 1500-6r2 (2019), *NIST Big Data Interoperability Framework: Volume 6, Reference Architecture*, DOI 10.6028/NIST.SP.1500-6r2.
- NIST SP 1500-2r2 (2019), *Volume 2, Definitions (Taxonomies)*, DOI 10.6028/NIST.SP.1500-2r2.
- Piraeus AIS dataset: Zenodo [10.5281/zenodo.6323416](https://doi.org/10.5281/zenodo.6323416); *Data in Brief* 2022, DOI [10.1016/j.dib.2021.107782](https://doi.org/10.1016/j.dib.2021.107782).
- Slaughter, Siderius & Lipor (2025), *Vessel trajectory prediction with recurrent neural networks: An evaluation of datasets, features, and architectures*, *Journal of Ocean Engineering and Science*, DOI [10.1016/j.joes.2024.01.002](https://doi.org/10.1016/j.joes.2024.01.002); code: <https://github.com/isaacOnline/ships>.
- Høgenhaug et al., *AIS-forecast*: <https://github.com/axelfhagen/AIS-forecast>.
- Katkuri, *Vessel trajectory prediction using AIS data*: <https://github.com/Aditya-Katkuri/Vessel-trajectory-prediction-using-AIS-data>.
- AIS-ACNet, *Engineering Applications of Artificial Intelligence* (2024), DOI [10.1016/j.engappai.2024.107936](https://doi.org/10.1016/j.engappai.2024.107936); code: <https://github.com/yuyolshin/AIS-ACNet>.
- mbkers, *ship-trajectory-prediction*: <https://github.com/mbkers/ship-trajectory-prediction>.

Full related-work notes, citations and NIST mapping are in [`docs/report.md`](docs/report.md) and [`docs/nist-mapping.md`](docs/nist-mapping.md).
