---
theme: default
title: Piraeus AIS · Complete Project Walkthrough (16m Local + 31m Colab)
author: Big Data course project
aspectRatio: 16/9
canvasWidth: 1280
colorSchema: dark
transition: slide-left
routerMode: hash
exportFilename: piraeus-ais-complete
lineNumbers: false
drawings:
  persist: false
fonts:
  provider: none
  sans: Public Sans
  mono: ui-monospace
htmlAttrs:
  lang: en
layout: cover
---

<p class="eyebrow kicker-bar">Complete Technical Walkthrough · Big Data Course Project</p>

# Scalable Maritime Data Fusion &amp; Trajectory Prediction

<p class="cover-sub">End-to-end Spark ETL, curved-earth math, storage &amp; compute findings, model tuning, <code>full_16m</code> vs <code>full_31m</code> results, and future roadmap.</p>

<p class="cover-answer">Verified across <em>131.2M rows locally (16m)</em> and <em>243.7M rows on Colab (31m)</em>.</p>

<div class="cover-meta">
  <span><SIcon name="database" :size="15" /> 5 data feeds</span>
  <span><SIcon name="clock" :size="15" /> 31 valid months</span>
  <span><SIcon name="cpu" :size="15" /> Spark · DuckDB · LightGBM · GRU</span>
</div>
<div style="margin-top: 22px;">
  <a class="link-pill" href="https://colab.research.google.com/drive/12TlRaZk9nlbFRS3hIqjnUEp0YG5WWIBb" target="_blank" rel="noopener"><SIcon name="link" :size="15" /> Open Executed full_31m Colab Notebook</a>
</div>

::art::

<RouteTrace />

---
layout: deck
dense: true
section: Roadmap
group: Overview
total: 34
deckTitle: Piraeus AIS · Complete Technical Walkthrough
---

# Six sections from raw maritime pings to reproducible insights

<p class="lead">Built from audited pipelines, source configs, Persian study docs, and executed Colab <code>full_31m</code> outputs - zero code dumps</p>

<div class="body">
<div class="agenda-grid">
  <div class="agenda-item">
    <span class="num">01 · PROBLEM &amp; DATA</span>
    <h3><SIcon name="compass" :size="18" /> Domain &amp; 5 Feeds</h3>
    <p>Research questions, Piraeus traffic, 5 Zenodo feeds, and 4 raw-data audit discoveries.</p>
    <span class="slides-range">Slides 03–07</span>
  </div>
  <div class="agenda-item">
    <span class="num">02 · BIG-DATA PIPELINE</span>
    <h3><SIcon name="layers" :size="18" /> Spark ETL &amp; Storage</h3>
    <p>NIST NBDRA architecture, ETL funnel, cleaning map, and local vs Colab ZSTD/Parquet findings.</p>
    <span class="slides-range">Slides 08–12</span>
  </div>
  <div class="agenda-item">
    <span class="num">03 · MATH &amp; CHALLENGES</span>
    <h3><SIcon name="globe" :size="18" /> Earth Curvature &amp; Fixes</h3>
    <p>37.9°N meridian pinch, compass wrap, <code>bf16</code>/<code>fp32</code> precision traps, and 7 pipeline bugs solved.</p>
    <span class="slides-range">Slides 13–16</span>
  </div>
  <div class="agenda-item">
    <span class="num">04 · MODELS &amp; RIGOR</span>
    <h3><SIcon name="cpu" :size="18" /> Design &amp; Overfitting</h3>
    <p>Leak-free protocol, 38 features, model outputs/configs, and val-vs-test generalization checks.</p>
    <span class="slides-range">Slides 17–21</span>
  </div>
  <div class="agenda-item">
    <span class="num">05 · RESULTS</span>
    <h3><SIcon name="chart" :size="18" /> 16m vs 31m Findings</h3>
    <p>RQ1 accuracy, context ablation, regimes, adaptive sampling, RQ2 events, and RQ3 scaling.</p>
    <span class="slides-range">Slides 22–30</span>
  </div>
  <div class="agenda-item">
    <span class="num">06 · WRAP-UP</span>
    <h3><SIcon name="rocket" :size="18" /> Repro &amp; Future Work</h3>
    <p>Automated audits, Colab notebook run, honest limitations, and production roadmap.</p>
    <span class="slides-range">Slides 31–34</span>
  </div>
</div>
</div>

---
layout: section
number: "01"
kicker: Section 01 · Problem & Data
heading: Problem, Maritime Domain & Five Public Data Feeds
subtitle: Why predicting a ship's next hour in the Saronic Gulf matters - and what our initial audit of 32 calendar months uncovered.
topics: ["3 Research Questions", "Piraeus Hub & HSC", "Zenodo 6323416", "4 Audit Discoveries"]
---

---
layout: deck
dense: true
section: 01 · Executive Overview
group: Part 01 · Problem & Data
total: 34
deckTitle: Piraeus AIS · Complete Technical Walkthrough
---

# Three research questions answered across two executed data scales

<p class="lead">Every number comes from frozen JSON reports - local <code>full_16m</code> (131.2M raw rows) and Colab <code>full_31m</code> (243.7M raw rows)</p>

<div class="body">
<div class="card-grid three" style="margin-top: 6px;">
  <div class="card hi">
    <span class="k">RQ1 · Trajectory Context</span>
    <h3><SIcon name="target" :size="18" /> Does context help?</h3>
    <p><b>Yes, 6/6 paired bootstraps.</b> <code>FusionGRU E_nowx</code> reaches <b>1.69 km</b> (16m) and <b>1.62 km</b> (31m) at 60 min - up to <b>4.95×</b> better than straight-line dead reckoning.</p>
    <p style="margin-top: auto; padding-top: 8px; color: var(--text);">Vessel type &amp; Athens local time drive the gain; coarse 3-hourly weather hurts at 60 min.</p>
  </div>
  <div class="card indigo">
    <span class="k indigo">RQ2 · Event Early Warning</span>
    <h3><SIcon name="alert" :size="18" /> 1–10 min warnings?</h3>
    <p><b>Yes, strictly leak-free.</b> Forecasting <code>(t+60 s, t+600 s]</code> stops, speed changes, and slow-downs lifts Macro-F1 across all 3 classifiers (LogReg, RF, LightGBM).</p>
    <p style="margin-top: auto; padding-top: 8px; color: var(--text);">Rare slow-downs (3.2% rate) hit <b>19.9×</b> (16m) and <b>21.2×</b> (31m) random guessing.</p>
  </div>
  <div class="card good">
    <span class="k good">RQ3 · Big-Data Scaling</span>
    <h3><SIcon name="zap" :size="18" /> Scales honestly?</h3>
    <p><b>Yes, linearly.</b> Per-month Spark ETL processes 131.2M rows in <b>14.6 min</b> locally and 243.7M rows (31/31 months, 6.64 GB Parquet) on Colab with 100% audit pass.</p>
    <p style="margin-top: auto; padding-top: 8px; color: var(--text);">On finished Parquet, single-node DuckDB is <b>2.6–7.3×</b> faster than Spark SQL.</p>
  </div>
</div>
<p class="callout push-down" style="margin-bottom: 14px; font-size: 16.5px;"><b>Core thesis:</b> In maritime big data, <b>data quality, spherical math, target design, and context resolution</b> beat throwing raw volume at a black box.</p>
</div>

---
layout: deck
dense: true
section: 01 · Domain Motivation
group: Part 01 · Problem & Data
total: 34
deckTitle: Piraeus AIS · Complete Technical Walkthrough
---

# Why predicting a ship's next hour in the Saronic Gulf is hard

<div class="body">
<div class="cols cols-wide-right" style="gap: 36px;">
  <div class="stats" style="gap: 18px;">
    <div class="point">
      <h3><SIcon name="shield" :size="17" /> Collision avoidance &amp; port ETA</h3>
      <p style="font-size: 16.5px;">Tankers need kilometres to stop. 15–60 min forecasts give vessel traffic services (VTS) time to coordinate berths, tugs, and safe crossings.</p>
    </div>
    <div class="point">
      <h3><SIcon name="anchor" :size="17" /> Extreme vessel diversity</h3>
      <p style="font-size: 16.5px;">Piraeus mixes 12 kn cargo ships, slow harbour tugs, anchored tankers, and <b>30–40 kn fast ferries (HSC)</b> weaving around 60 islands and 21 harbours.</p>
    </div>
    <div class="point">
      <h3><SIcon name="compass" :size="17" /> Heading ≠ Course (river analogy)</h3>
      <p style="font-size: 16.5px;">Like swimming across a current, <b>heading</b> is where the bow points, while <b>course (COG)</b> is actual track over ground. Speeds use <b>knots</b> (<code>1 kn = 1.852 km/h</code>).</p>
    </div>
  </div>
  <div class="question" style="padding: 24px 28px;">
    <p class="label">The core hypothesis</p>
    <p class="q" style="font-size: 24px;">If a model knows <em>vessel type</em>, <em>local Athens hour</em>, <em>harbour &amp; island geometry</em>, and <em>weather</em>, can it anticipate turns and slow-downs better than motion alone?</p>
    <p class="measure" style="font-size: 16px;"><b>Why dead reckoning fails:</b> Straight-line projection scores <b>1.48 km</b> at 15 min, flips behind "stay put" at 30 min (<b>3.52 vs 3.24 km</b>), and explodes to <b>7.98–8.03 km</b> at 60 min because real ships turn, brake, and dock.</p>
  </div>
</div>
</div>

---
layout: deck
dense: true
section: 01 · Datasets & Fusion Feeds
group: Part 01 · Problem & Data
total: 34
deckTitle: Piraeus AIS · Complete Technical Walkthrough
---

# Five public data feeds fused from Zenodo record 6323416

<p class="lead">University of Piraeus AIS Dataset (Saronic Gulf, Greece) · 7 ZIP archives (~4.75 GB compressed) · MD5-verified at ingest</p>

<div class="body">
  <table class="tbl dense" style="font-size: 15.5px;">
    <thead><tr><th>Feed</th><th>Source Archive</th><th>Raw Scale</th><th>Resolution &amp; What It Contributes</th></tr></thead>
    <tbody>
      <tr><td><span class="tag">A</span>Dynamic AIS</td><td class="dim"><code>unipi_ais_dynamic_2017..2019.zip</code></td><td>243.7M (31m)<br><span class="dim">131.2M (16m)</span></td><td class="dim">Irregular 10–329 s VHF pings: timestamp, anonymized SHA vessel ID, lat, lon, speed, course, heading.</td></tr>
      <tr><td><span class="tag">B</span>Vessel Registry</td><td class="dim"><code>ais_static.zip</code> (0.3 MB)</td><td>6,228 vessels</td><td class="dim">AIS shiptype code grouped into 10 classes (0–9: ferry, HSC, cargo, tanker, tug…) &amp; flag (Greek vs foreign).</td></tr>
      <tr><td><span class="tag">T</span>Local Clock</td><td class="dim">Derived from UTC timestamp</td><td>Per 3-min step</td><td class="dim"><code>Europe/Athens</code> local hour &amp; day-of-week with Greek daylight-saving time (ferries follow local schedules).</td></tr>
      <tr><td><span class="tag">C</span>Spatial Geodata</td><td class="dim"><code>geodata.zip</code> (4.9 MB)</td><td>21 harbours · 60 islands</td><td class="dim">Shapefiles vectorized to distance (km), relative bearing (sin/cos), harbour type, &amp; Piraeus port polygon flag.</td></tr>
      <tr><td><span class="tag">D</span>NOAA GFS Weather</td><td class="dim"><code>noaa_weather.zip</code> (6.8 MB)</td><td>45 pts · 3-hourly</td><td class="dim">Temp, wind, gusts, pressure + 3h trend, humidity, rain, visibility → projected headwind &amp; crosswind.</td></tr>
      <tr><td><span class="tag plain">ev</span>Synopses Events</td><td class="dim"><code>unipi_ais_dynamic_synopses.zip</code></td><td>24.0M (31m)<br><span class="dim">12.1M (16m)</span></td><td class="dim">Algorithmic event tags: <code>STOP</code>, <code>CHANGE_IN_SPEED</code>, <code>SLOW_MOTION</code> (209k <code>GAP_END</code>, zero <code>GAP_START</code>).</td></tr>
    </tbody>
  </table>
  <p class="micro push-down" style="padding-bottom: 14px;">Privacy &amp; licensing: vessel IDs are 64-char anonymized hashes (no MMSI/IMO numbers). Public dataset licence: CC BY-NC-SA 4.0.</p>
</div>

---
layout: deck
dense: true
section: 01 · Exploratory Data Audit
group: Part 01 · Problem & Data
total: 34
deckTitle: Piraeus AIS · Complete Technical Walkthrough
---

# Four raw-data discoveries that shaped every pipeline decision

<p class="lead">Auditing all 32 calendar months (May 2017 – Dec 2019) before modeling prevented four major distortions</p>

<div class="body">
<div class="card-grid" style="gap: 16px;">
  <div class="card bad" style="padding: 15px 18px;">
    <span class="k warn">Discovery 01 · Severe Imbalance</span>
    <h3>94% of test rows are parked ships</h3>
    <p>Most vessels sit at berth or anchor. A lazy "stay put" guess scores <b>0.36 km</b> overall - masking a <b>3.21 km</b> error on moving ships.</p>
    <p style="color: var(--text);"><b>Action:</b> Score <b>Underway (&gt;0.5 kn)</b> as primary metric; use adaptive sampling in training only.</p>
  </div>
  <div class="card bad" style="padding: 15px 18px;">
    <span class="k warn">Discovery 02 · Receiver Outage</span>
    <h3>June 2019 dropped by −93%</h3>
    <p>The terrestrial receiver suffered an outage leaving only <b>486k rows</b> in June 2019 vs ~8–13M normal summer volume.</p>
    <p style="color: var(--text);"><b>Action:</b> Excluded <code>2019-06</code> cleanly from both <code>full_16m</code> and <code>full_31m</code> (31 valid months).</p>
  </div>
  <div class="card bad" style="padding: 15px 18px;">
    <span class="k warn">Discovery 03 · Speed Sentinel vs Fast Craft</span>
    <h3>102.2 kn overflows vs 40 kn HSC ferries</h3>
    <p>AIS encodes missing speed as <code>102.2 kn</code> (159 hits / 500k sample; moved 14 m in 56 s!). Yet <b>84.3%</b> of real &gt;25 kn rows are Greek HSC fast ferries (~93% HSC+passenger).</p>
    <p style="color: var(--text);"><b>Action:</b> Cap at <b>50 kn</b> - kills corrupt overflows without deleting real fast-ferry traffic.</p>
  </div>
  <div class="card bad" style="padding: 15px 18px;">
    <span class="k warn">Discovery 04 · Strong Seasonality</span>
    <h3>3.1× more traffic in summer than winter</h3>
    <p>Monthly volume swings from <b>4.3–4.5M</b> rows in winter (Jan 2019) to <b>13.8M</b> in peak July summer (2018-07).</p>
    <p style="color: var(--text);"><b>Action:</b> Test spans all 4 seasons (Jan/Apr/Jul/Oct in 16m; all 11 valid 2019 months in 31m).</p>
  </div>
</div>
</div>

---
layout: section
number: "02"
kicker: Section 02 · Architecture & Spark ETL
heading: Big-Data Architecture, Spark ETL & Storage Findings
subtitle: Out-of-core monthly processing aligned with NIST NBDRA - plus what we measured about Spark, ZSTD, Parquet, and local vs Colab hardware.
topics: ["NIST NBDRA", "ETL Funnel", "Before/After Map", "ZSTD & Parquet", "Local vs Colab"]
---

---
layout: deck
dense: true
section: 02 · NIST NBDRA Architecture
group: Part 02 · Spark ETL & Storage
total: 34
deckTitle: Piraeus AIS · Complete Technical Walkthrough
---

# End-to-end architecture aligned with NIST Big Data Reference (SP 1500-6r2)

<div class="body">
  <p class="lane-label">Five NIST NBDRA pillars + management &amp; privacy cross-cutting layers</p>
  <div class="flow">
    <div class="step"><h3>1 · Provider</h3><p>Zenodo 6323416 ZIPs, MD5-verified at ingest</p><p class="n">4.75 GB zip</p></div>
    <div class="step"><h3>2 · Preparation</h3><p>Per-month Spark ETL: clean, fuse, 3-min grid</p><p class="n">31.1M rows</p></div>
    <div class="step"><h3>3 · Analytics</h3><p>Resumable stages: GBT, LightGBM, GRU, events</p><p class="n">7 feature sets</p></div>
    <div class="step"><h3>4 · Visualization</h3><p>Frozen JSONs → 9 charts, report, dashboard, 2 decks</p><p class="n">Auto-built</p></div>
    <div class="step" style="border-color: var(--accent-line); background: linear-gradient(180deg, rgba(94,200,242,0.08), transparent), var(--surface);"><h3>5 · Governance</h3><p>DuckDB/Arrow audits, 19 tests, SHA vessel IDs</p><p class="n hi">31/31 pass</p></div>
  </div>
  <div class="cols cols-2" style="margin-top: 22px; gap: 24px;">
    <div class="panel accent-top" style="padding: 18px 22px;">
      <p class="label"><SIcon name="drive" :size="14" /> Why out-of-core per-month execution?</p>
      <p class="small" style="font-size: 16px;">Never calls <code>.toPandas()</code> on the full corpus. Processing <b>one month at a time</b> extracts a single CSV from ZIP, cleans, fuses, resamples, audits, writes ZSTD Parquet, then deletes the temp CSV - strictly bounding RAM (4 GB local / 23 GB Colab) and enabling <code>--resume</code>.</p>
    </div>
    <div class="panel accent-top" style="padding: 18px 22px;">
      <p class="label"><SIcon name="zap" :size="14" /> Local NVMe SSD staging on Colab</p>
      <p class="small" style="font-size: 16px;">Reading 3.3–6.6 GB of Parquet directly from mounted Google Drive over FUSE is painfully slow. Staging active ZIPs and Parquet onto Colab's local SSD (<code>/content/ais_project</code>) and syncing completed checkpoints incrementally to Drive prevents timeouts and data loss.</p>
    </div>
  </div>
</div>

---
layout: deck
dense: true
section: 02 · Spark ETL Funnel
group: Part 02 · Spark ETL & Storage
total: 34
deckTitle: Piraeus AIS · Complete Technical Walkthrough
---

# Inside the Spark ETL funnel: from noisy VHF pings to uniform 3-min tracks

<div class="body">
  <div class="flow">
    <div class="step"><h3>Ingest</h3><p>Extract 1 month CSV from ZIP; verify schema</p><p class="n">131.2M / 243.7M</p></div>
    <div class="step"><h3>Clean</h3><p>Bbox, dedup, speed ≤50 kn, GPS jump filter</p><p class="n">79.1M / 156.4M</p></div>
    <div class="step"><h3>Fuse</h3><p>Static join + vectorized geo + past-only weather</p><p class="n">73 wide cols</p></div>
    <div class="step"><h3>Resample</h3><p><code>applyInPandas</code> 3-min UTC grid, ≤10m gap</p><p class="n">15.5M / 31.1M</p></div>
    <div class="step" style="border-color: var(--accent-line);"><h3>Store</h3><p>Partitioned ZSTD Parquet + 5-check audit</p><p class="n hi">3.30 / 6.64 GB</p></div>
  </div>
  <div class="cols cols-2" style="margin-top: 22px; gap: 28px;">
    <div>
      <p class="label">Exact row-reduction breakdown</p>
      <ul class="bullets tight">
        <li><b>Cleaning (~36–40% dropped):</b> removes out-of-box points, duplicate <code>(vessel_id, t)</code>, teleport jumps (&gt;50 kn over ≥5 s), and short tracks (&lt;5 pings after 30-min silence split).</li>
        <li><b>3-min resampling (~5.0× reduction):</b> compresses irregular 10–60 s moving bursts into 1 clean grid step every <code>180 s</code> UTC without interpolating gaps &gt;10 min.</li>
        <li><b>Combined ratio = raw ÷ resampled:</b> <b>8.45×</b> on <code>full_16m</code> (1.66× × 5.09×) and <b>7.84×</b> on <code>full_31m</code> (1.56× × 5.03×).</li>
      </ul>
    </div>
    <div>
      <p class="label">Per-stage ETL time share (local <code>full_16m</code> = 871 s)</p>
      <div class="card" style="padding: 16px 20px; gap: 10px;">
        <div style="display:flex; justify-content:space-between; font-size:15px;"><span><b>Fuse + Resample</b> (<code>applyInPandas</code> + geo/wx)</span><span class="accent"><b>74.7%</b> · 651 s</span></div>
        <div style="height:8px; background:var(--surface-2); border-radius:4px; overflow:hidden;"><div style="width:74.7%; height:100%; background:var(--accent);"></div></div>
        <div style="display:flex; justify-content:space-between; font-size:15px; margin-top:4px;"><span><b>Clean</b> (dedup, bbox, teleport filter)</span><span style="color:var(--indigo);"><b>20.7%</b> · 180 s</span></div>
        <div style="height:8px; background:var(--surface-2); border-radius:4px; overflow:hidden;"><div style="width:20.7%; height:100%; background:var(--indigo);"></div></div>
        <div style="display:flex; justify-content:space-between; font-size:15px; margin-top:4px;"><span><b>Extract</b> (temp CSV unzip)</span><span class="muted"><b>3.7%</b> · 32 s</span></div>
        <div style="height:8px; background:var(--surface-2); border-radius:4px; overflow:hidden;"><div style="width:3.7%; height:100%; background:var(--line-strong);"></div></div>
      </div>
      <p class="micro" style="margin-top: 10px;">Geo enrichment alone runs vectorized at ~0.53 s per 50,000 points.</p>
    </div>
  </div>
</div>

---
layout: deck
section: 02 · Cleaning in Action
group: Part 02 · Spark ETL & Storage
total: 34
deckTitle: Piraeus AIS · Complete Technical Walkthrough
---

# Cleaning and a fixed 3-minute grid turn noisy pings into learnable tracks

<div class="body">
  <SaronicTransform />
</div>

---
layout: deck
dense: true
section: 02 · Spark, ZSTD & Parquet Findings
group: Part 02 · Spark ETL & Storage
total: 34
deckTitle: Piraeus AIS · Complete Technical Walkthrough
---

# What we learned running Spark, ZSTD &amp; Parquet locally vs on Google Colab

<div class="body">
<div class="cols cols-2" style="gap: 28px;">
  <div>
    <p class="label">Local machine vs Google Colab runtime</p>
    <table class="tbl dense" style="font-size: 14.5px;">
      <thead><tr><th>Property</th><th>Local (<code>full_16m</code>)</th><th>Colab (<code>full_31m</code>)</th></tr></thead>
      <tbody>
        <tr><td>Spark &amp; Mode</td><td class="dim">4.3.0 · <code>local[8]</code></td><td class="dim">3.5.10 · <code>local[12]</code></td></tr>
        <tr><td>Driver RAM</td><td class="dim">4 GB (local SSD)</td><td class="dim">23 GB / 53 GB host</td></tr>
        <tr><td>DuckDB / GPU</td><td class="dim">DuckDB 2.0.1</td><td class="dim">1.3.2 · NVIDIA L4</td></tr>
        <tr><td>Total ETL Time</td><td><b>14.6 min</b> (871 s)</td><td><b>66.8 min</b> (4,011 s)</td></tr>
        <tr class="best"><td>Avg per Month</td><td><b>~54 s / mo</b> (36–75 s)</td><td>~129 s / mo (64–194 s)</td></tr>
        <tr><td>ZSTD Parquet</td><td>3.30 GB (15.54M)</td><td>6.64 GB (31.09M)</td></tr>
        <tr><td>Bytes / Row</td><td><b>223.0 B</b> (219–235)</td><td><b>224.0 B</b> (73 cols)</td></tr>
      </tbody>
    </table>
    <p class="micro" style="margin-top: 10px;">Spark JVM startup overhead alone measured <b>4.48 s</b> per fresh session on local <code>full_16m</code>.</p>
  </div>
  <div class="stats" style="gap: 14px;">
    <div class="card hi" style="padding: 15px 18px;">
      <span class="k">Finding 01 · ZSTD + Parquet Magic</span>
      <h3 style="font-size: 18px;">Only 223 bytes/row for 73 wide columns</h3>
      <p style="font-size: 15px;">Despite holding features, history flags, geo, weather, and 3 future targets/residuals, dictionary/RLE + ZSTD compresses repeated <code>vessel_id</code>, <code>shiptype</code>, and 3h weather to <b>219–235 B/row</b> uniformly across every month.</p>
    </div>
    <div class="card bad" style="padding: 15px 18px;">
      <span class="k warn">Finding 02 · More Cores ≠ Faster ETL</span>
      <h3 style="font-size: 18px;">Local 8c beat Colab 12c by ~2.3×/month</h3>
      <p style="font-size: 15px;">Even with 12 vCPUs and 23 GB RAM, Colab's virtualized CPU + Arrow/Python <code>applyInPandas</code> serialization made each month ~2.3× slower than local bare-metal SSD.</p>
    </div>
    <div class="card good" style="padding: 15px 18px;">
      <span class="k good">Finding 03 · Column Pruning &amp; Splitting</span>
      <h3 style="font-size: 18px;">Read only needed columns + hybrid runtime</h3>
      <p style="font-size: 15px;">Parquet column pruning lets ML/SQL read 14–38 cols without loading all 73. On Colab, run ETL/tabular on High-RAM CPU and FusionGRU on L4 GPU.</p>
    </div>
  </div>
</div>
</div>

---
layout: section
number: "03"
kicker: Section 03 · Math & Challenges
heading: Curved-Earth Math, Precision Traps & Bugs Solved
subtitle: Why flat-paper geometry, bf16 floats, and naive Spark filters silently wreck maritime predictions at 37.9°N - and how we fixed each one.
topics: ["37.9°N Longitude Pinch", "Haversine Arc", "bf16 & fp32 Floors", "7 Pipeline Fixes"]
---

---
layout: deck
dense: true
section: 03 · Curved-Earth & 37.9°N Math
group: Part 03 · Math & Challenges
total: 34
deckTitle: Piraeus AIS · Complete Technical Walkthrough
---

# The Earth is curved: why Piraeus at 37.9°N breaks flat-paper math

<p class="lead">Like slices of an orange, longitude meridians converge toward the pole - creating a <b>21% horizontal error</b> if ignored</p>

<div class="body">
<div class="cols cols-wide-left" style="gap: 26px; align-items: center;">
  <EarthMathDiagram />
  <div class="stats" style="gap: 14px;">
    <div class="panel accent-top" style="padding: 14px 18px;">
      <p class="label" style="margin-bottom: 6px !important;">1 · The 37.9°N scaling distortion</p>
      <p class="small" style="font-size: 15px;">North–south <code>1° lat ≈ 111.32 km</code> everywhere. East–west in the Saronic Gulf (<code>lat ≈ 37.9°</code>), <code>cos(37.9°) ≈ 0.789</code> shrinks <code>1° lon</code> to <b>87.8 km</b>. Naive Pythagoras on <code>(Δlat, Δlon)</code> warps distances and DR bearings by ~21%!</p>
    </div>
    <div class="panel" style="padding: 14px 18px;">
      <p class="label" style="margin-bottom: 6px !important;">2 · Great-circle Haversine (R = 6,371 km)</p>
      <p class="small" style="font-size: 15px;">Instead of cutting a straight chord inside the orange, Haversine measures the <b>curved surface arc</b> between two GPS points in km - used in both evaluation and our neural loss.</p>
    </div>
    <div class="panel" style="padding: 14px 18px;">
      <p class="label" style="margin-bottom: 6px !important;">3 · Circular compass math</p>
      <p class="small" style="font-size: 15px;">Averaging <code>359°</code> and <code>1°</code> naively yields <code>180°</code> (south!). We interpolate via <code>(sin θ, cos θ)</code> and wrap <code>Δcourse ∈ (−180°, +180°]</code>.</p>
    </div>
  </div>
</div>
</div>

---
layout: deck
dense: true
section: 03 · Numerical Precision Traps
group: Part 03 · Math & Challenges
total: 34
deckTitle: Piraeus AIS · Complete Technical Walkthrough
---

# Two hidden floating-point bugs that nearly stalled neural training at 37.9°N

<p class="lead">Standard deep-learning tricks (<code>bf16</code> mixed precision &amp; <code>clamp(min=1e-7)</code>) silently destroy GPS accuracy</p>

<div class="body">
<div class="cols cols-2" style="gap: 26px;">
  <div class="card bad" style="padding: 20px 22px; gap: 10px;">
    <span class="k warn">Trap 01 · bf16 Coordinate Collapse at 37.9°N</span>
    <h3>1 rounding step = 28 km!</h3>
    <p style="font-size: 16px;"><code>bfloat16</code> keeps only <b>~2–3 decimal digits</b> of precision. Great for images and text, catastrophic for GPS latitudes around <code>37.9°</code>:</p>
    <div style="background:var(--surface-2); border:1px solid var(--line); border-radius:8px; padding:12px 14px; font-family:var(--mono); font-size:14px; color:var(--text);">
      bf16 step near 37.9° = <b style="color:var(--warn);">0.25°</b><br>
      0.25° × 111.32 km/° = <b style="color:var(--warn);">≈ 27.8 km!</b>
    </div>
    <p style="font-size: 15.5px;"><b>Impact:</b> <code>37.91°</code> and <code>37.95°</code> collapse to the exact same float - squashing the entire Port of Piraeus and surrounding islands into a single point!</p>
  </div>
  <div class="card bad" style="padding: 20px 22px; gap: 10px;">
    <span class="k warn">Trap 02 · Haversine Clamp Gradient Death</span>
    <h3>Clamp 1e-7 creates a 4.0 km blind spot</h3>
    <p style="font-size: 16px;">To avoid <code>NaN</code> from <code>√0</code>, typical code clamps <code>a.clamp(min=1e-7)</code>. But in Haversine, <code>a ∝ (d / R)²</code>:</p>
    <div style="background:var(--surface-2); border:1px solid var(--line); border-radius:8px; padding:12px 14px; font-family:var(--mono); font-size:14px; color:var(--text);">
      2 × 6,371 km × √1e-7 = <b style="color:var(--warn);">≈ 4.0 km floor</b><br>
      gradient below 4.0 km = <b style="color:var(--warn);">0.0 (dead!)</b>
    </div>
    <p style="font-size: 15.5px;"><b>Impact:</b> Since 15–60 min errors are <b>0.6–1.7 km</b>, the network literally receives zero gradient signal and stops learning!</p>
  </div>
</div>
<div class="callout push-down" style="margin-bottom: 14px; font-size: 16px;">
  <SIcon name="check" :size="17" style="color:var(--good);" /> <b>Our verified fix (<code>models_sequence.py</code>):</b> Train model weights in pure <b><code>fp32</code></b> (zero <code>bf16</code>), reconstruct <code>(lat, lon)</code> and compute Haversine in <b><code>fp64</code></b> using <code>2·atan2(√(a+ε), √(1−a+ε))</code> with <b><code>ε = 1e-14</code></b> → <b>1.3 m floor</b> with exact finite gradients tested at 0 m, 100 m, 1 km, and 20 km!
</div>
</div>

---
layout: deck
dense: true
section: 03 · Real-World Pipeline Traps
group: Part 03 · Math & Challenges
total: 34
deckTitle: Piraeus AIS · Complete Technical Walkthrough
---

# Seven real-world data &amp; Spark bugs we discovered and locked down

<div class="body">
<table class="tbl dense" style="font-size: 14.5px;">
  <thead><tr><th>Bug / Trap</th><th>What Actually Happened</th><th>Root-Cause Fix &amp; Contract Test</th></tr></thead>
  <tbody>
    <tr><td>1 · NULL → 60 kn</td><td class="dim">PySpark comparison mapped missing speeds to fake <b>60 kn</b> rockets.</td><td>NULL-safe validator rejects &lt;0 / &gt;50 kn; audit asserts <code>zero_fake_speed_60</code>.</td></tr>
    <tr><td>2 · Constant geo col</td><td class="dim">Upstream <code>in_territorial_waters</code> was <b>100% True</b> - zero signal.</td><td>Replaced with vectorized distance &amp; bearing to 21 harbours, 60 islands, port polygon.</td></tr>
    <tr><td>3 · Jitter "manoeuvres"</td><td class="dim">83% of raw manoeuvres in <code>dev_local</code> were parked ships (<code>&lt;0.5 kn</code>) with compass jitter!</td><td>Redefined <code>is_maneuver</code> strictly for moving ships (<code>speed &gt; 0.5 kn</code>).</td></tr>
    <tr><td>4 · Midnight weather gap</td><td class="dim">00:00–02:59 on day 1 lost weather; 3h09m max age flagged in audit.</td><td>Pre-load prev month's <code>21:00 UTC</code> tail; backward-only join (99.5–100% cov, valid carry-back).</td></tr>
    <tr><td>5 · GPS teleport / gaps</td><td class="dim">Corrupt jumps + interpolating outages drew straight lines over islands.</td><td>&gt;50 kn jump filter (≥5 s); split track at 30 min; hard 10-min interpolation cap.</td></tr>
    <tr><td>6 · Overwritten importance</td><td class="dim">Feature importance dict for Set <code>E</code> got overwritten by later sets.</td><td>Guard locks logging strictly to <code>set_name == "E"</code>.</td></tr>
    <tr><td>7 · Event leak &amp; GAP</td><td class="dim"><code>t_hit == t</code> leaked active stops; <b>0 <code>GAP_START</code></b> tags vs 209k <code>GAP_END</code>.</td><td>Strict future <code>(t+60 s, t+600 s]</code> window; dropped <code>GAP</code> honestly.</td></tr>
  </tbody>
</table>
<p class="callout" style="margin-top: 14px; font-size: 15.5px;"><SIcon name="shield" :size="16" /> All fixes enforced by <b>19 automated unit &amp; contract tests</b> (<code>tests/</code>) + per-month audits (<b>16/16</b> local, <b>31/31</b> Colab).</p>
</div>

---
layout: section
number: "04"
kicker: Section 04 · Models & Rigor
heading: Features, Model Configurations & Generalization Checks
subtitle: What every model predicts, why we chose each architecture, exact hyperparameters, and how we proved zero overfitting or leakage.
topics: ["Leak-Free Protocol", "38 Features", "4 Model Tiers", "Val vs Test Check"]
---

---
layout: deck
dense: true
section: 04 · Target & Evaluation Protocol
group: Part 04 · Models & Rigor
total: 34
deckTitle: Piraeus AIS · Complete Technical Walkthrough
---

# How we designed a leak-free, apples-to-apples evaluation protocol

<div class="body">
<div class="why">
  <div class="why-row" style="padding: 12px 0;"><h3 style="font-size: 18px;">Unified DR-Residual target (<code>ΔN, ΔE km</code>)</h3><p style="font-size: 16px;">Every model predicts only the <b>correction to straight-line dead reckoning</b> in km, then reconstructs <code>(lat, lon)</code> with <code>cos(lat)</code> - same target across trees and neural nets.</p></div>
  <div class="why-row" style="padding: 12px 0;"><h3 style="font-size: 18px;">Strict temporal split (no peeking)</h3><p style="font-size: 16px;"><b>16m:</b> Train Jan–Oct 2018 · Val Nov–Dec 2018 · Test 4 seasons of 2019.<br><b>31m:</b> Train May 2017–Oct 2018 · Val Nov–Dec 2018 · Test all 11 valid months of 2019.</p></div>
  <div class="why-row" style="padding: 12px 0;"><h3 style="font-size: 18px;">Removed <code>doy</code> &amp; <code>msg_idx</code></h3><p style="font-size: 16px;">Excluding day-of-year stops models from memorizing single-year weather dates; dropping <code>msg_idx</code> removes recording-start artifacts.</p></div>
  <div class="why-row" style="padding: 12px 0;"><h3 style="font-size: 18px;">Train-only fit &amp; 30-min test stride</h3><p style="font-size: 16px;">Medians &amp; z-scores fit <b>strictly on train</b>. Test uses non-overlapping 30-min windows (<code>stride = 10</code> steps) so consecutive rows aren't 90% duplicates.</p></div>
  <div class="why-row" style="padding: 12px 0;"><h3 style="font-size: 18px;">Underway MAE + 2,000× vessel bootstrap</h3><p style="font-size: 16px;">Primary metric scores moving ships (<code>&gt;0.5 kn</code>; <b>18.4k</b> in 16m, <b>56.9k</b> in 31m at 60m). Resampling <b>whole vessels</b> gives honest 95% confidence intervals.</p></div>
</div>
</div>

---
layout: deck
dense: true
section: 04 · Feature Engineering & Ablation
group: Part 04 · Models & Rigor
total: 34
deckTitle: Piraeus AIS · Complete Technical Walkthrough
---

# 38 engineered features organized into 7 nested ablation sets

<p class="lead">Start from motion only (A), add one context feed at a time, then compare full fusion with and without weather</p>

<div class="body">
<div class="cols cols-wide-left" style="gap: 28px;">
  <table class="tbl dense" style="font-size: 14.5px;">
    <thead><tr><th>Set</th><th>Added</th><th class="num">Cols</th><th>Engineered Features</th></tr></thead>
    <tbody>
      <tr><td><span class="tag">A</span></td><td>Motion</td><td class="num">14</td><td class="dim">lat/lon, speed, sin/cos course &amp; heading, deltas, 5-step rolling stats</td></tr>
      <tr><td><span class="tag">A<sub>T</sub></span></td><td>+ Time</td><td class="num">18</td><td class="dim">Athens local hour &amp; day-of-week (sin/cos with Greek DST)</td></tr>
      <tr><td><span class="tag">B</span></td><td>+ Vessel</td><td class="num">16</td><td class="dim">10 ship-type groups (ferry, HSC, cargo, tug…) &amp; Greek flag</td></tr>
      <tr><td><span class="tag">C</span></td><td>+ Geo</td><td class="num">22</td><td class="dim">Distance &amp; relative bearing to 21 harbours, 60 islands, Piraeus port</td></tr>
      <tr><td><span class="tag">D</span></td><td>+ Weather</td><td class="num">24</td><td class="dim">Temp, wind, gusts, pressure/3h, rain, vis + <b>headwind &amp; crosswind</b></td></tr>
      <tr class="best"><td><span class="tag">E<sub>nowx</sub></span></td><td>All − Wx</td><td class="num">28</td><td>A + T + B + C (best FusionGRU at every horizon on 16m &amp; 31m)</td></tr>
      <tr><td><span class="tag">E</span></td><td>All</td><td class="num">38</td><td class="dim">A + T + B + C + D (full fusion; best LightGBM on 31m)</td></tr>
    </tbody>
  </table>
  <div class="stats" style="gap: 14px;">
    <div class="panel accent-top" style="padding: 15px 18px;">
      <p class="label"><SIcon name="wind" :size="14" /> Relative bearing &amp; headwind</p>
      <p class="small" style="font-size: 15px;">Compass wind direction is meaningless without vessel heading. Projecting <code>(u, v)</code> wind onto course gives physical <b>headwind</b> (slows ship) and <b>crosswind</b> (pushes sideways).</p>
    </div>
    <div class="panel" style="padding: 15px 18px;">
      <p class="label"><SIcon name="globe" :size="14" /> Why Set C is a "representation gain"</p>
      <p class="small" style="font-size: 15px;">Mathematically, distances are deterministic functions of <code>(lat, lon)</code> in Set A. Providing them saves trees from carving 60 islands via thousands of axis-aligned splits!</p>
    </div>
  </div>
</div>
</div>

---
layout: deck
dense: true
section: 04 · Model Outputs, Why & Exact Configs
group: Part 04 · Models & Rigor
total: 34
deckTitle: Piraeus AIS · Complete Technical Walkthrough
---

# Four model tiers: what each outputs, why we chose it, and exact configs

<p class="lead">Every RQ1 model outputs <b><code>(ΔNorth, ΔEast)</code> km</b> relative to DR · every RQ2 classifier outputs calibrated 1–10 min event probability</p>

<div class="body">
<table class="tbl dense" style="font-size: 13.8px;">
  <thead><tr><th>Model (Role)</th><th>Exact Config in <code>src/ais/</code></th><th>Why This Instead of Alternatives?</th></tr></thead>
  <tbody>
    <tr><td><b>Stay-Put / DR</b><br><span class="dim">Physics floor</span></td><td class="dim">No learning; <code>KN_TO_MS = 0.514444</code>, <code>M_PER_DEG = 111,320</code>, NaN→0, <code>cos(lat)</code> longitude scaling.</td><td>Hard physical floor showing where straight-line motion breaks (30–60 min).</td></tr>
    <tr><td><b>Spark MLlib GBT</b><br><span class="dim">Distributed ML</span></td><td class="dim"><code>lossType="absolute"</code>, <code>maxDepth=5</code>, <code>maxIter=40</code>, 2 models (N/E), <code>250k</code> (16m) / <code>1M</code> (31m) rows.</td><td>Proves native distributed Spark ML end-to-end; capped to avoid 42 heavy single-node fits.</td></tr>
    <tr><td><b>LightGBM L1</b><br><span class="dim">Tabular testbed</span></td><td class="dim"><code>regression_l1</code>, <code>n_est=300</code>, <code>lr=0.05</code>, <code>leaves=127</code>, <code>min_child=20</code>, <code>sub=0.7</code>, <code>col=0.8</code>, <code>λ=1.0</code>.</td><td>Matches MAE directly (robust to outliers vs MSE), native categoricals, fast across all 7 sets.</td></tr>
    <tr><td><b>MLP Control</b><br><span class="dim">No-memory neural</span></td><td class="dim">Current step only <code>x[:,-1]</code> → <code>256→128→2</code>, ReLU, <code>dropout=0.1</code>, embeddings (10×6, 4×3).</td><td>Isolates the exact value of <b>30-min sequence memory</b> on identical features &amp; loss.</td></tr>
    <tr class="best"><td><b>FusionGRU</b><br><span>Sequence winner</span></td><td>2-layer GRU (<code>hidden=128</code>, 10×3-min steps) + ctx MLP + emb → <code>2</code>; <code>AdamW(1e-3, wd=1e-4)</code>, Cosine LR, <code>bs=2048</code>, <code>ep=15</code>, <code>fp64</code> Hav.</td><td>10-step sequences are short: smaller, faster &amp; less overfit-prone than Transformers or LSTMs.</td></tr>
    <tr><td><b>RQ2 Classifiers</b><br><span class="dim">Events (A vs E)</span></td><td class="dim">Spark <code>LogReg(reg=0.01)</code>, <code>RF(100 trees, d=8)</code>, <code>LGBM(leaves=63, 300 trees)</code>; class-weighted.</td><td>Handles 3.2% rare slow-downs with inverse-prevalence weights &amp; val-tuned F1 threshold.</td></tr>
  </tbody>
</table>
</div>

---
layout: deck
dense: true
section: 04 · Overfitting & Underfitting Verification
group: Part 04 · Models & Rigor
total: 34
deckTitle: Piraeus AIS · Complete Technical Walkthrough
---

# How we verified zero overfitting - and checked underfitting honestly

<p class="lead">Validation (Nov–Dec 2018) vs unseen Test (4 seasons 2019) at 60 min - <b>test error tracks validation within ~25–78 m</b></p>

<div class="body">
<div class="cols cols-chart" style="gap: 28px; align-items: center;">
  <ValTestChart />
  <div class="stats" style="gap: 13px;">
    <div class="card good" style="padding: 13px 16px;">
      <span class="k good">Regularization &amp; Early Stopping</span>
      <p style="font-size: 14.5px;"><b>LightGBM:</b> <code>subsample=0.7</code>, <code>colsample=0.8</code>, <code>reg_lambda=1.0</code>, <code>min_child=20</code>.<br><b>GRU/MLP:</b> <code>dropout=0.1</code>, <code>weight_decay=1e-4</code>, <code>grad_clip=1.0</code>, Cosine LR, <code>patience=3</code> (best epoch <b>13–15</b>).</p>
    </div>
    <div class="card hi" style="padding: 13px 16px;">
      <span class="k">3-Seed Stability &amp; Seen/Unseen Ships</span>
      <p style="font-size: 14.5px;">3-seed <code>GRU E</code> spread is tiny: <b>16 m</b> on 16m → just <b>6 m</b> on 31m (<code>1.634/1.640/1.637</code>). Transparent check: context lifts seen vessels <b>+1.2%</b> vs unseen <b>−0.4%</b> (memorizes some regular ferry routes).</p>
    </div>
    <div class="card bad" style="padding: 13px 16px;">
      <span class="k warn">Known Underfitting Control</span>
      <p style="font-size: 14.5px;"><b>Spark GBT</b> (<code>3.55 km</code> vs LightGBM <code>1.89 km</code>) deliberately uses shallower trees (<code>d=5, iter=40</code>) &amp; fewer rows (250k) - demonstrating distributed ML, not peak capacity.</p>
    </div>
  </div>
</div>
</div>

---
layout: section
number: "05"
kicker: Section 05 · Results & Findings
heading: "Empirical Results: Local 16m vs Colab 31m"
subtitle: Multi-horizon accuracy, context ablation, regime breakdowns, adaptive sampling, strict-future event warnings, and Spark vs DuckDB benchmarks.
topics: ["RQ1 Accuracy", "16m vs 31m", "Subgroups", "Adaptive Sampling", "RQ2 Events", "RQ3 Scaling"]
---

---
layout: deck
dense: true
section: 05 · RQ1 Main Results
group: Part 05 · Results & Findings
total: 34
deckTitle: Piraeus AIS · Complete Technical Walkthrough
---

# Context + sequence memory cut 60-min error to 1.69 km (16m) and 1.62 km (31m)

<p class="lead">Underway Haversine MAE on unseen 2019 data · 18,406 moving windows (16m) and 56,871 moving windows (31m)</p>

<div class="body">
<div class="cols cols-chart">
  <HorizonChart />
  <div class="stats" style="gap: 14px;">
    <div class="stat hi"><strong>1.62 km</strong><span>best 60-min error on Colab <code>full_31m</code> (FusionGRU E<sub>nowx</sub> · <b>4.95×</b> vs DR)</span></div>
    <div class="stat md"><strong>1.69 km</strong><span>best 60-min error on local <code>full_16m</code> (FusionGRU E<sub>nowx</sub> · <b>4.72×</b> vs DR)</span></div>
    <div class="stat lo md"><strong>8.03 km</strong><span>straight-line dead reckoning at 60 min (7.98 km on 16m)</span></div>
    <p class="small" style="font-size: 15.5px;">At every horizon (15 / 30 / 60 min), <code>FusionGRU</code> outperforms baselines, Spark GBT, LightGBM, and the no-memory MLP with 95% vessel-bootstrap confidence.</p>
  </div>
</div>
</div>

---
layout: deck
dense: true
section: 05 · RQ1 Context Ablation
group: Part 05 · Results & Findings
total: 34
deckTitle: Piraeus AIS · Complete Technical Walkthrough
---

# Which context actually matters? Resolution must match the forecast

<p class="lead">Metres of 60-min error removed vs motion only (LightGBM, <code>full_16m</code> with 95% vessel-level bootstrap intervals)</p>

<div class="body">
<div class="cols cols-chart">
  <ContributionChart />
  <div class="stats" style="gap: 14px;">
    <div class="point"><h3><span class="tag">B</span>Vessel type dominates (+118 / +120 m)</h3><p style="font-size: 16px;">Fast ferries, cargo ships, tankers, and tugs follow completely different speed &amp; turning physics.</p></div>
    <div class="point"><h3><span class="tag">T</span>Local time adds steady value (+29 m)</h3><p style="font-size: 16px;">Captures scheduled ferry departures and port congestion peaks consistently at both scales.</p></div>
    <div class="point"><h3><span class="tag">C</span>Geography helps locally (+7 / +2 m overall)</h3><p style="font-size: 16px;">Neutral averaged over open sea, but cuts error by <b>+3.4%</b> within 1 km of islands.</p></div>
    <div class="point"><h3><span class="tag">D</span>Coarse weather hurts at 60m (−23 / −21 m)</h3><p style="font-size: 16px;">45 points every 3 hours adds noise in calm weather (helps +1.4% in wind &gt;10 m/s).</p></div>
  </div>
</div>
</div>

---
layout: deck
dense: true
section: 05 · Local full_16m vs Colab full_31m
group: Part 05 · Results & Findings
total: 34
deckTitle: Piraeus AIS · Complete Technical Walkthrough
---

# Doubling the dataset on Colab improves every model and reveals 4 patterns

<p class="lead">Local <code>full_16m</code> (131.2M raw, 18.4k underway) vs Colab L4 <code>full_31m</code> (243.7M raw, 56.9k underway)</p>

<div class="body">
<div class="cols cols-chart" style="gap: 32px;">
  <Compare16v31Chart />
  <div class="stats" style="gap: 12px;">
    <div class="point"><h3 style="font-size: 19px;">1 · Universal accuracy gain</h3><p style="font-size: 16px;">Every model improves on <code>full_31m</code>: <code>FusionGRU E_nowx</code> drops <b>67 m</b> (1.690 → <b>1.623 km</b>) and <code>MLP E</code> drops <b>85 m</b> (1.855 → 1.770 km).</p></div>
    <div class="point"><h3 style="font-size: 19px;">2 · Sequence &amp; context gains widen</h3><p style="font-size: 16px;">GRU's context lift (<code>A → E</code>) nearly doubles (<b>+27 → +52 m</b>), and its lead over LightGBM widens from +184 m to <b>+252 m</b>.</p></div>
    <div class="point"><h3 style="font-size: 19px;">3 · Multi-year weather helps LightGBM</h3><p style="font-size: 16px;">With 2.5 years of seasons, LightGBM <code>E</code> beats <code>E_nowx</code> (1.886 vs 1.898 km), though <code>FusionGRU E_nowx</code> still wins overall.</p></div>
    <div class="point"><h3 style="font-size: 19px;">4 · Rock-solid seed stability</h3><p style="font-size: 16px;">3-seed <code>GRU E</code> spread shrinks from 16 m (16m) to just <b>6 m</b> (1.634 / 1.640 / 1.637 km) on 31m.</p></div>
  </div>
</div>
</div>

---
layout: deck
dense: true
section: 05 · Complete Model Ladder (16m vs 31m)
group: Part 05 · Results & Findings
total: 34
deckTitle: Piraeus AIS · Complete Technical Walkthrough
---

# Side-by-side results across all horizons and paired vessel bootstraps

<div class="body">
<div class="cols cols-2" style="gap: 32px;">
  <div>
    <p class="label">Underway MAE (km) · Local 16m vs Colab 31m</p>
    <table class="tbl dense" style="font-size: 14.5px;">
      <thead><tr><th>Model</th><th>Set</th><th class="num">16m 15m</th><th class="num">31m 15m</th><th class="num">16m 60m</th><th class="num">31m 60m</th></tr></thead>
      <tbody>
        <tr><td>Stay put</td><td class="dim">-</td><td class="num">2.334</td><td class="num">2.292</td><td class="num">3.208</td><td class="num">3.210</td></tr>
        <tr><td>Straight line (DR)</td><td class="dim">-</td><td class="num">1.481</td><td class="num">1.475</td><td class="num">7.983</td><td class="num">8.033</td></tr>
        <tr><td>Spark GBT</td><td class="dim">E</td><td class="num">1.034</td><td class="num">0.981</td><td class="num">3.552</td><td class="num">3.492</td></tr>
        <tr><td>LightGBM</td><td class="dim">A</td><td class="num">0.720</td><td class="num">0.714</td><td class="num">2.016</td><td class="num">2.015</td></tr>
        <tr><td>LightGBM</td><td class="dim">E<sub>nowx</sub></td><td class="num">0.673</td><td class="num">0.666</td><td class="num">1.887</td><td class="num">1.898</td></tr>
        <tr><td>LightGBM</td><td class="dim">E</td><td class="num">0.674</td><td class="num">0.663</td><td class="num">1.899</td><td class="num">1.886</td></tr>
        <tr><td>MLP (no mem)</td><td class="dim">E</td><td class="num">0.647</td><td class="num">0.606</td><td class="num">1.855</td><td class="num">1.770</td></tr>
        <tr><td>FusionGRU</td><td class="dim">A</td><td class="num">0.608</td><td class="num">0.570</td><td class="num">1.742</td><td class="num">1.686</td></tr>
        <tr class="best"><td>FusionGRU</td><td>E<sub>nowx</sub></td><td class="num">0.583</td><td class="num">0.551</td><td class="num">1.690</td><td class="num">1.623</td></tr>
        <tr><td>FusionGRU</td><td class="dim">E</td><td class="num">0.592</td><td class="num">0.552</td><td class="num">1.715</td><td class="num">1.634</td></tr>
      </tbody>
    </table>
  </div>
  <div>
    <p class="label">60-min Paired Vessel Bootstrap (positive = better)</p>
    <table class="tbl dense" style="font-size: 14.5px;">
      <thead><tr><th>Contrast</th><th class="num">16m Δ (m)</th><th class="num">31m Δ (m)</th><th class="num">31m 95% CI</th></tr></thead>
      <tbody>
        <tr><td>LGB A → +Time T</td><td class="num">+29</td><td class="num">+29</td><td class="num dim">[+22, +36]</td></tr>
        <tr><td>LGB A → +Vessel B</td><td class="num">+118</td><td class="num">+120</td><td class="num dim">[+97, +145]</td></tr>
        <tr><td>LGB A → +Geo C</td><td class="num">+7 ns</td><td class="num">+2 ns</td><td class="num dim">[−6, +10]</td></tr>
        <tr><td>LGB A → +Weather D</td><td class="num">−23</td><td class="num">−21</td><td class="num dim">[−32, −13]</td></tr>
        <tr><td>LGB A → E<sub>nowx</sub></td><td class="num">+130</td><td class="num">+117</td><td class="num dim">[+91, +145]</td></tr>
        <tr><td>LGB A → E</td><td class="num">+117</td><td class="num">+129</td><td class="num dim">[+105, +153]</td></tr>
        <tr class="best"><td>GRU A → GRU E</td><td class="num">+27</td><td class="num">+52</td><td class="num">[+35, +67]</td></tr>
        <tr class="best"><td>LGB E → GRU E</td><td class="num">+184</td><td class="num">+252</td><td class="num">[+217, +294]</td></tr>
        <tr><td>MLP A → GRU A</td><td class="num">+257</td><td class="num">+265</td><td class="num dim">[+225, +311]</td></tr>
      </tbody>
    </table>
  </div>
</div>
</div>

---
layout: deck
dense: true
section: 05 · Subgroup & Regime Analysis
group: Part 05 · Results & Findings
total: 34
deckTitle: Piraeus AIS · Complete Technical Walkthrough
---

# Context is not uniform: it shines where ships turn, dock, or fight wind

<p class="lead">Breakdown of context gain (Set <code>E</code> vs motion-only <code>A</code>) across vessel classes and physical regimes</p>

<div class="body">
<div class="card-grid" style="gap: 16px;">
  <div class="card hi" style="padding: 15px 18px;">
    <span class="k">Highest Gain · +6.6% to +7.1%</span>
    <h3><SIcon name="compass" :size="17" /> Manoeuvring ships</h3>
    <p>When ships actively turn or change speed (vs straight open-sea cruising at +1.7%), knowing ship class, port proximity, and timetable matters most.</p>
  </div>
  <div class="card" style="padding: 15px 18px;">
    <span class="k">Fleet Regimes · +4.1% to +5.6%</span>
    <h3><SIcon name="anchor" :size="17" /> Tankers, tugs, HSC &amp; ferries</h3>
    <p>Tugs (+4.9%), high-speed craft (+4.9%), tankers (+5.6%), and ferries (+4.1%) gain strongly; <code>unknown</code> registry type slightly loses (−2.0%).</p>
  </div>
  <div class="card indigo" style="padding: 15px 18px;">
    <span class="k indigo">Spatial Regime · +3.4%</span>
    <h3><SIcon name="globe" :size="17" /> Within 1 km of islands</h3>
    <p>Although geography averages neutral over open water, near-island navigation forces predictable avoidance turns captured by relative bearing.</p>
  </div>
  <div class="card good" style="padding: 15px 18px;">
    <span class="k good">Weather Regime · +1.4%</span>
    <h3><SIcon name="wind" :size="17" /> Strong wind (&gt; 10 m/s)</h3>
    <p>Coarse 3-hourly NOAA weather hurts in calm weather, but delivers measurable positive lift in gale conditions where headwind slows vessels.</p>
  </div>
</div>
<p class="callout push-down" style="margin-bottom: 14px; font-size: 16px;"><b>Practical takeaway:</b> Production maritime systems should gate or weight context by regime - especially vessel type, island proximity, and high-wind alerts.</p>
</div>

---
layout: deck
dense: true
section: 05 · Adaptive Training Sampling
group: Part 05 · Results & Findings
total: 34
deckTitle: Piraeus AIS · Complete Technical Walkthrough
---

# Smart adaptive sampling beats 6.7× more data - verified at both scales

<p class="lead">60-min LightGBM (Set E) on the untouched uniform 2019 test set · adaptive keeps 100% manoeuvres, 50% straight, 10% parked (train only)</p>

<div class="body">
<div class="cols cols-2" style="gap: 36px; align-items: center;">
  <div>
    <p class="label">Local full_16m (test n = 18.4k underway)</p>
    <SamplingBars />
    <p class="small" style="margin-top: 16px; font-size: 15.5px;">223k adaptive rows (8.2 s) cut error <b>−16.1%</b> vs matched random and <b>−10.7%</b> vs 1.5M uniform rows (5× faster).</p>
  </div>
  <div>
    <p class="label">Colab full_31m (test n = 56.9k underway)</p>
    <table class="tbl dense" style="font-size: 15px;">
      <thead><tr><th>Sampling</th><th class="num">Train Rows</th><th class="num">Time</th><th class="num">Underway</th></tr></thead>
      <tbody>
        <tr class="best"><td>Adaptive</td><td class="num">1.73M</td><td class="num">143 s</td><td class="num">1.888 km</td></tr>
        <tr><td>Uniform matched</td><td class="num">1.73M</td><td class="num">143 s</td><td class="num">2.232 km</td></tr>
        <tr><td>Uniform full</td><td class="num">11.52M</td><td class="num">697 s</td><td class="num">2.221 km</td></tr>
      </tbody>
    </table>
    <p class="callout" style="margin-top: 20px; font-size: 16px;">On 31m, <b>1.73M adaptive rows</b> beat <b>11.52M uniform rows</b> by <b>−15.0%</b> in <b>4.9× less training time</b>! In imbalanced big data, sample design beats brute-force scale.</p>
  </div>
</div>
</div>

---
layout: deck
dense: true
section: 05 · RQ2 Movement-Event Early Warning
group: Part 05 · Results & Findings
total: 34
deckTitle: Piraeus AIS · Complete Technical Walkthrough
---

# Strict-future event warnings spot rare slow-downs up to 21.2× random

<p class="lead">Parsed 12.1M (16m) and 24.0M (31m) Synopses annotations · strict-future window <code>(t+60 s, t+600 s]</code> prevents instantaneous leakage</p>

<div class="body">
<div class="cols cols-wide-left" style="gap: 32px;">
  <div>
    <div class="timeline" style="margin-bottom: 14px;">
      <div>now t</div>
      <div>+60 s guard gap</div>
      <div class="win">event starts in (t + 60 s, t + 600 s] → label = 1</div>
    </div>
    <table class="tbl dense" style="font-size: 14.5px;">
      <thead><tr><th>Event Class</th><th class="num">Base Rate</th><th class="num">16m PR-AUC</th><th class="num">31m PR-AUC</th><th class="num">31m × rand</th><th class="num">31m F1</th></tr></thead>
      <tbody>
        <tr><td>STOP</td><td class="num">13.8%</td><td class="num">0.524</td><td class="num">0.557</td><td class="num">4.0×</td><td class="num">0.551</td></tr>
        <tr><td>CHANGE_IN_SPEED</td><td class="num">16.1%</td><td class="num">0.577</td><td class="num">0.602</td><td class="num">3.7×</td><td class="num">0.585</td></tr>
        <tr class="best"><td>SLOW_MOTION</td><td class="num">3.2%</td><td class="num">0.642</td><td class="num">0.674</td><td class="num">21.2×</td><td class="num">0.651</td></tr>
      </tbody>
    </table>
    <p class="small" style="margin-top: 12px; font-size: 15px;"><b>Context lift (Macro-F1, A → E on 31m):</b> LogReg <code>0.351 → 0.401</code> · RF <code>0.537 → 0.540</code> · LightGBM <code>0.588 → 0.595</code> (1M train / 300k test).</p>
  </div>
  <div class="stats" style="gap: 14px;">
    <div class="stat hi"><strong>21.2×</strong><span>better than random at catching rare slow-downs 1–10 min ahead on 31m (19.9× on 16m)</span></div>
    <div class="panel" style="padding: 15px 18px;">
      <p class="label"><SIcon name="alert" :size="14" /> Audit note: why no GAP class?</p>
      <p class="small" style="font-size: 14.5px;">The Zenodo corpus has <b>209,241 <code>GAP_END</code></b> tags but <b>zero <code>GAP_START</code></b> tags. We documented and dropped <code>GAP</code> rather than fabricating labels.</p>
    </div>
  </div>
</div>
</div>

---
layout: deck
dense: true
section: 05 · RQ3 Scaling & Engine Benchmark
group: Part 05 · Results & Findings
total: 34
deckTitle: Piraeus AIS · Complete Technical Walkthrough
---

# Linear Spark ETL scaling + honest Spark SQL vs DuckDB core benchmark

<div class="body">
<div class="cols cols-chart" style="gap: 32px;">
  <div>
    <p class="label">Spark ETL wall time per month (local 16m: 14.6 min total)</p>
    <EtlScatter />
  </div>
  <div class="stats" style="gap: 14px;">
    <p class="label" style="margin-bottom: 0 !important;">Colab 31m · 31.09M Parquet rows (1 → 12 cores)</p>
    <table class="tbl dense" style="font-size: 14.5px;">
      <thead><tr><th>SQL Query</th><th class="num">DuckDB 12c</th><th class="num">Spark 12c</th><th class="num">Speedup</th></tr></thead>
      <tbody>
        <tr><td>count</td><td class="num">0.082 s</td><td class="num">0.217 s</td><td class="num">2.6×</td></tr>
        <tr><td>filter</td><td class="num">0.199 s</td><td class="num">0.755 s</td><td class="num">3.8×</td></tr>
        <tr><td>group by</td><td class="num">0.390 s</td><td class="num">1.266 s</td><td class="num">3.3×</td></tr>
      </tbody>
    </table>
    <p class="small" style="font-size: 15px;">On 16m clean Parquet (16.73M rows, 8 cores), DuckDB is <b>6.3×–7.3×</b> faster (0.012 / 0.037 / 0.072 s). DuckDB filter &amp; groupby scale ~5.8× from 1 → 12 cores.</p>
    <p class="callout" style="font-size: 15.5px;"><b>Right tool for the job:</b> Spark for out-of-core ETL, joins &amp; distributed ML; DuckDB for sub-second interactive analytics on finished Parquet.</p>
  </div>
</div>
</div>

---
layout: section
number: "06"
kicker: Section 06 · Reproducibility & Future
heading: Governance, Limitations & Future Roadmap
subtitle: Everything is audited, tested, reproducible from one Colab notebook - and ready for high-res marine weather, GNNs, and streaming.
topics: ["19 Tests & 31 Audits", "Colab Notebook", "4 Honest Limits", "Production Roadmap"]
---

---
layout: deck
dense: true
section: 06 · Reproducibility & Governance
group: Part 06 · Repro & Future
total: 34
deckTitle: Piraeus AIS · Complete Technical Walkthrough
---

# Audited, tested, and reproducible from a single Colab notebook

<div class="body">
<div class="cols cols-2" style="gap: 34px;">
  <div>
    <p class="label">Quality &amp; governance guarantees</p>
    <ul class="bullets tight" style="gap: 13px;">
      <li><b>19 automated tests:</b> Contract tests verify speed caps, GPS jumps, backward-only weather, circular resampling, <code>fp64</code> Haversine gradients, and leak-free event labels.</li>
      <li><b>31/31 monthly audits:</b> Every Parquet partition is checked for row counts, null rates, <code>zero_fake_speed_60</code>, and weather coverage (99.5–100%).</li>
      <li><b>Frozen JSON provenance:</b> Every chart and number in our reports, dashboard, and decks comes straight from frozen JSON artifacts - zero hand-copied estimates.</li>
      <li><b>Privacy &amp; licensing:</b> SHA-anonymized vessel IDs (no MMSI/IMO). Dataset licence: CC BY-NC-SA 4.0.</li>
    </ul>
  </div>
  <div class="panel accent-top" style="display: flex; flex-direction: column; gap: 14px; padding: 22px 24px;">
    <p class="label"><SIcon name="cpu" :size="14" /> Executed Google Colab Run (full_31m)</p>
    <h3 style="font-size: 20px;">Self-contained end-to-end notebook</h3>
    <p class="small" style="font-size: 15.5px;">Ran on Colab High-RAM CPU + NVIDIA L4 GPU (12 cores, 53 GB RAM). MD5-verifies all 7 Zenodo archives, runs all 31 Spark ETL months, trains baselines, LightGBM, Spark GBT, FusionGRU, MLP, bootstraps, RQ2 events, RQ3 scaling, and exports all figures &amp; reports.</p>
    <div style="margin-top: 4px;">
      <a class="link-pill" href="https://colab.research.google.com/drive/12TlRaZk9nlbFRS3hIqjnUEp0YG5WWIBb" target="_blank" rel="noopener"><SIcon name="link" :size="15" /> Open full_31m Colab Notebook</a>
    </div>
    <p class="micro">Deliverables for TA: Short 10-min deck (<code>index.html</code>), Complete walkthrough (<code>complete.html</code>), offline dashboard, and executed Colab notebook.</p>
  </div>
</div>
</div>

---
layout: deck
dense: true
section: 06 · Limitations & Future Work
group: Part 06 · Repro & Future
total: 34
deckTitle: Piraeus AIS · Complete Technical Walkthrough
---

# Honest limitations today, and high-impact directions for future work

<div class="body">
<div class="cols cols-2" style="gap: 32px;">
  <div class="panel" style="padding: 20px 22px;">
    <p class="label">Current Limitations</p>
    <ul class="bullets tight" style="gap: 12px;">
      <li><b>Coarse weather grid:</b> NOAA GFS at 45 pts / 3 hours cannot resolve local harbour gusts or sea-state currents.</li>
      <li><b>Algorithmic event labels:</b> Synopses tags come from an upstream rule engine, not human VTS operators, and lack <code>GAP_START</code>.</li>
      <li><b>Single basin &amp; coverage bias:</b> Trained solely on the Saronic Gulf (without June 2019); requiring 10 contiguous steps favours well-covered vessels.</li>
      <li><b>Single-node Spark:</b> Benchmarked on <code>local[8]</code> / Colab <code>local[12]</code> rather than a multi-node YARN / Kubernetes cluster.</li>
    </ul>
  </div>
  <div>
    <p class="label">Future Work &amp; Production Roadmap</p>
    <div class="takeaways" style="gap: 14px;">
      <div class="takeaway"><span class="k">01</span><div><h3 style="font-size: 18px;">High-res marine weather &amp; currents</h3><p style="font-size: 15px;">Fuse hourly ERA5 wind + Copernicus Marine surface currents &amp; wave height.</p></div></div>
      <div class="takeaway"><span class="k">02</span><div><h3 style="font-size: 18px;">Multi-vessel interaction graphs (GNN)</h3><p style="font-size: 15px;">Model nearby ships jointly to anticipate COLREGs give-way turns and port queues.</p></div></div>
      <div class="takeaway"><span class="k">03</span><div><h3 style="font-size: 18px;">Probabilistic uncertainty cones</h3><p style="font-size: 15px;">Replace point forecasts with mixture-density / quantile cones for VTS collision risk.</p></div></div>
      <div class="takeaway"><span class="k">04</span><div><h3 style="font-size: 18px;">Real-time streaming &amp; multi-port transfer</h3><p style="font-size: 15px;">Kafka + Spark Structured Streaming on a cluster; test zero-shot transfer to other hubs.</p></div></div>
    </div>
  </div>
</div>
</div>

---
layout: close
---

<p class="eyebrow kicker-bar">Piraeus AIS · Complete Technical Walkthrough</p>

# Thank you.

<p class="close-sub">Ready for TA questions on data fusion, spherical math, Spark/ZSTD scaling, model tuning, or the Colab <code>full_31m</code> run.</p>
<div style="margin-top: 28px;">
  <a class="link-pill" href="https://colab.research.google.com/drive/12TlRaZk9nlbFRS3hIqjnUEp0YG5WWIBb" target="_blank" rel="noopener"><SIcon name="link" :size="15" /> Open full_31m Colab Notebook</a>
</div>

::art::

<RouteTrace />
