# NIST Big Data Reference Architecture mapping

Source framework: NIST SP 1500-6r2, *NIST Big Data Interoperability Framework: Volume 6, Reference Architecture* (October 2019, Version 3), DOI [10.6028/NIST.SP.1500-6r2](https://doi.org/10.6028/NIST.SP.1500-6r2). Big-data characteristics follow SP 1500-2r2 (Volume 2, Taxonomies), DOI [10.6028/NIST.SP.1500-2r2](https://doi.org/10.6028/NIST.SP.1500-2r2).

This document maps the project **"Scalable Maritime Data Fusion, Vessel Trajectory Prediction and Behaviour Analytics Using Apache Spark"** onto the NIST Big Data Reference Architecture (NBDRA). Every component is a concrete file, stage or artifact in this repository, not a textbook box. Numbers are measured from the Piraeus AIS bundle and from the project's own pipeline outputs (cited in §4).

---

## 1. The reference model in one paragraph

The NBDRA is a vendor-neutral conceptual model with **five roles** and **two cross-cutting fabrics**. The roles exchange data and control through an *information flow*; the fabrics apply to every role. The document provides two complementary views: the **activities view** (what each role does) and the **functional component view** (which classes of software components implement it). Both views are given below for this project.

| NBDRA role | Responsibility |
|---|---|
| Data Provider | Introduces new data feeds into the system. |
| Big Data Application Provider | Executes the five activities in order: Collection → Preparation → Analytics → Visualization → Access. |
| Big Data Framework Provider | Supplies infrastructure, data platforms and processing frameworks. |
| System Orchestrator | Defines, integrates and runs the application; owns policy, monitoring, audit and resource management. |
| Data Consumer | Consumes the analytics and visualizations. |
| Management Fabric *(cross-cutting)* | Monitoring, provisioning and configuration, package management, resource management, data life-cycle management. |
| Security and Privacy Fabric *(cross-cutting)* | Authentication and authorization, audit, privacy. |

---

## 2. Roles mapped to this project

| NBDRA role | Concrete instantiation | Project artifact |
|---|---|---|
| **Data Provider** | University of Piraeus AIS bundle (Zenodo record 6323416, DOI 10.5281/zenodo.6323416): dynamic AIS 2017–2019, static vessel registry, synopsis event labels, NOAA GFS weather shapefiles, geodata shapefiles (harbours, regions, territorial waters, Piraeus port, receivers, islands, coverage). Single frozen release, checksums recorded. | `data/raw/*.zip`, `data/raw/_zenodo_manifest.json`, `data/raw/_inventory.json` |
| **Application Provider — Collection** | Acquisition of the 8 Zenodo archives with checksum verification; extraction to `data/external/` (AIS static, geodata, weather); raw dynamic and synopses zips kept untouched. | `data/raw/`, `data/external/{ais_static,geodata,weather}/` |
| **Application Provider — Preparation** | PySpark pipeline: ingest raw AIS subset, clean (dedup on `vessel_id + t`, bounding-box and validity filters, speed cap, minimum-segment filter), segment on gaps > 600 s, fuse static metadata + geography (nearest harbour, harbour distance, territorial waters) + backward-only weather (`merge_asof` on latest record at or before `t`, tolerance ≤ one 3-hour GFS cadence), build multi-horizon targets and dead-reckoning-correction labels, write partitioned Parquet and windowed samples. | `src/ais/data_pipeline.py`, `src/ais/pipeline.py`; `data/work/{raw,clean,fused,samples}/`; `reports/pipeline.json` |
| **Application Provider — Analytics** | (a) Trajectory-prediction ablation over five additive feature sets (A kinematics; B A+shiptype; C A+geography; D A+weather; E union) and three horizons, with stay-put/dead-reckoning baselines, vessel-level paired bootstrap, DL-vs-tabular bootstrap and June validation tuning/model selection; tabular families: Ridge, LightGBM, HistGradientBoosting, Spark MLlib `GBTRegressor`; DL: MLP, GRU, LSTM, causal TCN (AIS-only vs context; residual vs direct targets, seeds 42/43/44). (b) Movement-event classification from synopses labels (always-no, Spark logreg/RF, LightGBM; June-tuned thresholds). (c) Anomaly detection: prediction-error tail vs Isolation Forest and LocalOutlierFactor, stop-point K-means clustering. (d) Spark vs DuckDB scaling study. | `src/ais/{models_tabular,models_sequence,metrics,events,anomalies,scaling,run_experiments}.py`; `reports/{metrics_trajectory,events,anomalies,scaling}.json`, `reports/model-summary.md` |
| **Application Provider — Visualization** | Standalone dark-themed HTML dashboard and report figures generated from the frozen JSON reports with matplotlib (no network, figures embedded). Exploration notebook on the fused Parquet. Presentation notebook over the reports. | `src/ais/report.py`; `docs/dashboard.html`, `docs/report.md`, `docs/figures/*.png`; `notebooks/02-data-exploration.ipynb`; `colab/demo.ipynb` |
| **Application Provider — Access** | Public repository, README, this mapping, data-contract document, Colab bootstrap and demo, reproducible commands. | `README.md`, `docs/`, `colab/setup.ipynb`, `colab/demo.ipynb` |
| **Framework Provider — Infrastructure** | Linux laptop (UV-managed Python 3.12 virtual environment, JDK 17 for Spark, optional CUDA GPU for the GRU); Google Colab / Drive as optional partner runtime. | `.venv/`, `pyproject.toml`, `uv.lock`, `colab/setup.py` |
| **Framework Provider — Data platforms** | Parquet as the columnar interchange and storage format across stages; JSON as the frozen report contract; DuckDB as the embedded analytical database for the scaling comparison. | `data/work/`, `data/guide/`, `reports/*.json`; `src/ais/config.py`, `docs/data-contract.md` |
| **Framework Provider — Processing** | Apache Spark (PySpark 4.3 local mode, Spark SQL DataFrames, Spark MLlib GBT/logistic regression/random forest); pandas + NumPy + scikit-learn/LightGBM for tabular baselines; PyTorch for the GRU; DuckDB for the scaling baseline. | `src/ais/` modules; `uv.lock` |
| **System Orchestrator** | Two command entry points (`-m ais.pipeline --stage all`, `-m ais.run_experiments --stage all`); stage ordering, idempotent artifact writes, leakage and row-count checks encoded as assertions, configuration frozen in one module; report generation as the final read-only stage. | `src/ais/config.py`, `src/ais/pipeline.py`, `src/ais/run_experiments.py`, `src/ais/report.py`, `README.md` |
| **Data Consumer** | Instructor, classmates and future students reading the report/dashboard; downstream notebooks consuming `reports/*.json` only. | `docs/report.md`, `docs/dashboard.html`, `notebooks/02-data-exploration.ipynb`, `colab/demo.ipynb` |
| **Management Fabric** | Runtime and dependency locking (`uv.lock`, `.python-version`), run configuration (`config.py`), per-stage JSON reports recording row counts and timings, monthly-volume audit detecting the June 2019 outage, data life-cycle stages `raw → clean → fused → samples`, cleanup of throwaway scripts. | `pyproject.toml`, `uv.lock`, `src/ais/config.py`, `reports/pipeline.json` |
| **Security and Privacy Fabric** | Checksum verification of every Zenodo archive; no network credentials in files (Colab reads an optional `GH_TOKEN` from Secrets only); anonymised 64-hex `vessel_id` with no MMSI/IMO; CC BY-NC-SA 4.0 attribution and non-commercial terms; no claim of individual surveillance. | `data/raw/_zenodo_manifest.json`, `_inventory.json`, `colab/setup.py`, `README.md` (Licence), `docs/report.md` (Ethics) |

---

## 3. Activities view and functional component view

### 3.1 Activities view (SP 1500-6r2 §4.1)

| Role | Activity | Activities in this project | Inputs → outputs |
|---|---|---|---|
| Data Provider | Ingest / publish | Piraeus AIS bundle on Zenodo | External corpus → `data/raw/*.zip` |
| Application Provider | **Collection** | Download, checksum verify, unzip, discover schema; select the whole-day subset (3,381,824 raw rows) for the guide-scale pipeline while keeping full corpus counts on record | Archives → `data/external/`, `data/work/raw/raw.parquet` |
| Application Provider | **Preparation** | Parse `t` (ms → s), validate bbox, dedup `(vessel_id, t)`, cap speed, drop tiny segments, segment on gaps > 600 s, backward-only temporal join to weather, spatial join to harbours and territorial waters, left join static metadata, build multi-horizon targets + dead-reckoning residual, window samples | `raw.parquet` → `clean.parquet` → `fused.parquet` → `samples.parquet` |
| Application Provider | **Analytics** | Ablation (5 additive feature sets × 3 horizons × 4 tabular families), paired vessel-level bootstrap CIs, subgroup breakdown; DL MLP/GRU/LSTM/TCN with matched residual/direct and AIS-only/context controls + seed variance; event classification from synopses labels; anomaly tail analysis (IF + LOF) and K-means stop clusters; Spark vs DuckDB scaling | `samples.parquet`, `fused.parquet` → `reports/*.json` |
| Application Provider | **Visualization** | Matplotlib figures, generated Markdown report, self-contained HTML dashboard, EDA notebook, demo notebook | `reports/*.json` → `docs/figures/*.png`, `docs/dashboard.html`, `docs/report.md` |
| Application Provider | **Access** | README, NIST mapping, data contract, `uv`-locked environment, Colab bootstrap, public repo | Repo → Data Consumer |
| Framework Provider | Infrastructure / platform / processing | Laptop + optional Colab/Drive; Parquet + JSON; Spark, DuckDB, LightGBM, PyTorch | Supports Collection–Analytics |
| System Orchestrator | Orchestrate | Stage CLI, config, row-count reconciliation, leakage guards, frozen reports | `pipeline.py`, `run_experiments.py`, `config.py` |
| Data Consumer | Consume | Read report/dashboard/notebooks | Frozen artifacts → reader |

### 3.2 Functional component view (SP 1500-6r2 §4.2)

| NBDRA component class | Project component |
|---|---|
| Infrastructure framework | Linux workstation, `uv` virtual environment (Python 3.12), JDK 17, optional CUDA 12.8 GPU; optional Google Colab |
| Data platform framework | Apache Parquet (partitioned stage tables), JSON report artifacts, DuckDB embedded database, local filesystem (`data/work`) |
| Processing framework | Apache Spark 4.3 local mode (DataFrames/Spark SQL, MLlib), pandas/NumPy, scikit-learn, LightGBM, PyTorch |
| Monitoring framework | Per-stage row-count and timing records in `reports/pipeline.json`; monthly-volume audit and June 2019 outage detection; test suites `tests/test_pipeline.py`, `tests/test_models.py`, `tests/test_report.py` (54 tests total) |
| Package manager | `uv` with `pyproject.toml` and `uv.lock` |
| Resource manager | Spark local-mode driver configuration in `src/ais/config.py`; dataset subsampling caps for tractable runs |
| Data life-cycle manager | Stage directories `data/work/raw → clean → fused → samples`; frozen report contract in `docs/data-contract.md`; `.gitignore` excluding large data |
| Authentication / authorization | Optional GitHub token read from Colab Secrets for private clone only; no credentials committed (`.env` ignored) |
| Audit | Checksums in `_zenodo_manifest.json`; row-count reconciliation at every join; leakage assertions; bootstrap CIs |

---

## 4. NIST Volume 2 big-data characteristics (measured)

Every entry is a measured count or a quantity derived from the pipeline artifacts, not an estimate.

| Characteristic | Measured evidence in this project |
|---|---|
| **Volume** | **244,182,443** dynamic AIS rows over **32 months** in the full release, **~27 GB** CSV uncompressed (2017: 52,286,568 rows / 8 months; 2018: 99,360,972 rows / 12 months; 2019: 92,534,303 rows / 12 months). The guide-scale subset used for the pipeline is 3,381,824 raw messages → 1,427,200 cleaned rows; static registry has 3,743 vessels; weather layer has 194,400 records (45 grid points × 3-hourly × 32 months); geodata has 21 harbours. |
| **Velocity** | Mean ≈ 7.6 million messages/month (~250k/day) over the full release; monthly totals range from ~4.5M (winter trough) to ~13.8M (summer peak); messages arrive at second-level timestamps inside the receiver footprint (Saronic Gulf). |
| **Variety** | Five heterogeneous sources: dynamic AIS messages (CSV, 7 columns), static vessel registry (vessel id, country, shiptype), algorithmic synopsis event labels (7 event classes), GFS weather fields (temperature, pressure, humidity, wind, precipitation in shapefiles), GIS layers (harbours, regions, territorial waters, port, receivers, islands in shapefiles). |
| **Variability** | Strong seasonal cycle (winter trough vs summer peak, ~3× swing); uneven monthly file counts (2017 starts in May); schema drift (`t` vs `timestamp`, empty kinematics in synopsis rows); speed units undocumented. |
| **Veracity** | June 2019 collection outage: **486,325 rows**, a **93% shortfall** against the 7–10M monthly norm (confirmed by the synopses file shrinking by the same factor); static metadata available for only **81.8%** of vessels (E set); labels are algorithmically derived, not human-annotated. |
| **Validity** | Bounding-box enforcement (Saronic Gulf; 100% of kept fused rows inside), duplicate removal on `(vessel_id, t)`, speed cap at 60 kn, minimum segment length 5 messages; 3,381,824 raw → 1,427,200 cleaned rows; checksum verification of every download. |
| **Volatility** | Availability gaps: June 2019 hole; 2017 begins in May; once ingested the corpus is frozen and versioned, with derived Parquet stages reproducible from raw zips. |
| **Vulnerability** | Privacy: vessel identifiers are anonymised 64-hex hashes (no MMSI/IMO), no personal data; operational: optional token only from Colab Secrets, never written to files; legal: CC BY-NC-SA 4.0 non-commercial/share-alike terms. |
| **Visualization** | Matplotlib figures in `docs/figures/` (NIST architecture, ablation across tabular families, baselines, validation-vs-test, feature importance, DL comparison, GRU comparison, events PR-AUC, anomalies/stop clusters, scaling) plus EDA figures from notebook 02, the self-contained dark dashboard `docs/dashboard.html`, exploration notebook `notebooks/02-data-exploration.ipynb`, presentation notebook `colab/demo.ipynb`. |
| **Value** | 15/30/60-minute position prediction and movement-event early warning from fused maritime data; quantified answer to whether environmental, geographical and vessel context improve prediction over AIS kinematics alone; reproducible Spark pipeline and scaling evidence (Spark vs DuckDB) for port and coastal analytics. |

All ten Volume 2 characteristics are represented; the June 2019 outage and the 81.8% static match rate are the two quality facts that most shape the design (anomaly audit in Preparation; explicit E-set coverage reporting in Analytics).

---

## 5. Architecture diagram

### 5.1 Mermaid source (text form)

```mermaid
flowchart TB
    SO["System Orchestrator<br/>run_experiments / pipeline CLI, config.py, leakage & row-count audits"]
    DP["Data Provider<br/>UniPi Zenodo 6323416: AIS dynamic, static, synopses, GFS weather, geodata"]
    subgraph APP["Big Data Application Provider"]
        direction LR
        C["Collection<br/>download, checksum, unzip<br/>data/raw, data/external"] --> P["Preparation<br/>Spark clean + segment + fuse<br/>data/work/{raw,clean,fused,samples}"]
        P --> A["Analytics<br/>ablation, GRU, events, anomalies, scaling<br/>reports/*.json"]
        A --> V["Visualization<br/>report.py figures, dashboard, notebooks"]
        V --> AC["Access<br/>README, docs, colab"]
    end
    subgraph FP["Big Data Framework Provider"]
        INF["Infrastructure<br/>Linux + uv venv, JDK 17, GPU / Colab"]
        PLAT["Data platforms<br/>Parquet, JSON reports, DuckDB"]
        PROC["Processing<br/>Spark 4.3, MLlib, LightGBM, PyTorch"]
    end
    DC["Data Consumer<br/>instructor, class, future students"]
    MF["Management Fabric<br/>uv.lock, config, per-stage JSON, monthly audit, lifecycle"]
    SF["Security & Privacy Fabric<br/>checksums, Secrets-only token, anonymised IDs, CC BY-NC-SA"]

    DP -->|"checksummed archives"| C
    A -->|"frozen JSON/MD"| V
    AC --> DC
    FP --> APP
    SO --> APP
    SO --> FP
    SO -.-> MF
    SO -.-> SF
    MF -.-> APP
    SF -.-> APP
    DP -.-> SF
```

### 5.2 Text diagram (matches `docs/figures/architecture-nist.png`)

```
                         +-----------------------------+
                         |    System Orchestrator      |
                         |  pipeline.py, run_experiments.py, config.py, report.py |
                         +--------------+--------------+
                                        | orchestrates
 +----------------------+    +----------v----------------------------------------+
 |    Data Provider     |    |        Big Data Application Provider            |
 |  UniPi Zenodo bundle |    |                                                  |
 |  AIS dynamic/static  |--->| Collection -> Preparation -> Analytics ->        |
 |  synopses, weather,  |    |   Vision: Visualization -> Access                |
 |  geodata             |    |                                                  |
 +----------------------+    +----+---------------------------------------------+
                                  | reads/writes Parquet + JSON
 +----------------------+    +----v---------------------------------------------+
 |   Framework Provider |    |  Infrastructure | Platforms | Processing         |
 |   Linux + uv + JDK17 |--->|  laptop/Colab   | Parquet,  | Spark 4.3, MLlib,   |
 |   optional GPU       |    |                 | DuckDB,   | LightGBM, PyTorch   |
 +----------------------+    |                 | JSON      |                     |
                             +---------------------------------+-----------------+
 +-----------------------------------------------------------------------------------+
 | Management Fabric      : uv.lock, config.py, per-stage JSON, row-count audit,     |
 |                          monthly-volume check, lifecycle raw->clean->fused->samples|
 | Security/Privacy Fabric: checksums, Secrets-only tokens, anonymised IDs, licence  |
 +-----------------------------------------------------------------------------------+
                                        |
                                        v
                         +-----------------------------+
                         |        Data Consumer        |
                         | report, dashboard, notebooks|
                         +-----------------------------+
```

The generated figure (`docs/figures/architecture-nist.png`) is produced by `src/ais/report.py` and embedded in `docs/dashboard.html` and `docs/report.md`.

---

## 6. Guidance: where each project activity sits in the NBDRA

1. **Collection** is deliberately minimal: the data is a frozen community release, so the work is verification (MD5 against the Zenodo manifest), not streaming ingestion. In the NBDRA sense the Data Provider is external; the project's Collection activity is acquisition plus provenance recording.
2. **Preparation** is the architectural centre of gravity: Spark cleans 3.38M raw rows into 1.43M fused rows with static, geography and backward-only weather context. The fusion rules live in one module (`src/ais/data_pipeline.py`) so the temporal-leakage boundary is auditable.
3. **Analytics** carries the research question: the A–E feature-set ablation is a sequence of experiments under one orchestrator, with the *same rows* for every set (controlled comparison) and vessel-level bootstrap (paired, group-aware). Events, anomalies and scaling are secondary analytics blocks on the same fused artifact.
4. **Visualization** consumes only the frozen JSON reports; it never re-runs analysis. This keeps the numbers in the report identical to the numbers in the dashboard and notebook.
5. **Access** is the repository and documents; the Colab notebooks are a thin presentation/run surface, not a second implementation.
6. **Management and Security/Privacy fabrics** are present throughout: checksummed downloads, no secrets in files, anonymised identifiers, licence attribution, locked dependencies, per-stage manifests, and monthly-volume audits that surface June 2019 instead of hiding it.

## 7. References

- NIST SP 1500-6r2, *NIST Big Data Interoperability Framework: Volume 6, Reference Architecture*, Version 3, October 2019. DOI: 10.6028/NIST.SP.1500-6r2.
- NIST SP 1500-2r2, *NIST Big Data Interoperability Framework: Volume 2, Definitions*, Version 3, October 2019. DOI: 10.6028/NIST.SP.1500-2r2.
- University of Piraeus, *The Piraeus AIS Dataset for Large-scale Maritime Data Analytics*, Zenodo record 6323416, DOI: 10.5281/zenodo.6323416.
- S. Varlamis et al., "The Piraeus AIS dataset for large-scale maritime data analytics", *Data in Brief*, 2022. DOI: 10.1016/j.dib.2021.107782.
- Slaughter, Siderius, Lipor (2025), "Vessel trajectory prediction with recurrent neural networks: An evaluation of datasets, features, and architectures", *Journal of Ocean Engineering and Science*. DOI: 10.1016/j.joes.2024.01.002.
