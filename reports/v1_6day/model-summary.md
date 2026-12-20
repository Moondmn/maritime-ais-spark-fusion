# Modeling & Analytics Summary: Does Context Beat AIS Kinematics?

Generated from the JSON artifacts under `reports/` (`metrics_trajectory.json`, `events.json`, `anomalies.json`, `scaling.json`) on 2026-12-19T13:41:12Z.

## 1. Protocol and data

- **Data path used**: `/home/joe/Projects/bigData-AIS-project/data/work/samples/samples.parquet` (source: data/work)
- **Split**: May trains, June validates/tunes (hyperparameter grids for Ridge/LightGBM/HistGB/Spark GBT; early stopping for DL; threshold tuning for events); final models train May+June with frozen settings and evaluate July once. July is never used for tuning, threshold, epoch or feature choice. (seed 42).
- **Caps (identical rows across feature sets)**: LightGBM / Ridge / HistGB train=350,000, test=150,000; Spark GBT train=60,000, test=60,000; DL May-tune train=100,000, val=60,000, final train=300,000, test=150,000.
- **Feature sets**: additive per-group ablation (source: ais.config.set_features): A = kinematics (13); B = A + shiptype (14); C = A + geography (15: distance to harbour, territorial waters); D = A + weather (20: tmp_c, wspd, ugrd, vgrd, rh, prmsl, apcp); E = A + shiptype + geography + weather (23, union). Clean contrasts: A vs B (vessel), A vs C (geography), A vs D (weather), A vs E (all).
- **Fill rules**: medians fitted on May rows only, applied to all rows; shiptype missing -> -1; territorial waters -> int8. May fit rows: 521,503.

| Set | n | Features |
|---|---|---|
| A | 13 | speed, course, heading, dlat, dlon, dspeed, dcourse, dt_prev, speed_roll5, msg_idx, hour, lat, lon |
| B | 14 | speed, course, heading, dlat, dlon, dspeed, dcourse, dt_prev, speed_roll5, msg_idx, hour, lat, lon, shiptype |
| C | 15 | speed, course, heading, dlat, dlon, dspeed, dcourse, dt_prev, speed_roll5, msg_idx, hour, lat, lon, dist_nearest_harbour_km, in_territorial_waters |
| D | 20 | speed, course, heading, dlat, dlon, dspeed, dcourse, dt_prev, speed_roll5, msg_idx, hour, lat, lon, tmp_c, wspd, ugrd, vgrd, rh, prmsl, apcp |
| E | 23 | speed, course, heading, dlat, dlon, dspeed, dcourse, dt_prev, speed_roll5, msg_idx, hour, lat, lon, shiptype, dist_nearest_harbour_km, in_territorial_waters, tmp_c, wspd, ugrd, vgrd, rh, prmsl, apcp |

| Horizon | Train avail. | Test avail. | ML train/test | Spark train/test | DL tune train/val | DL train/test |
|---|---|---|---|---|---|---|
| p900 | 798,278 | 404,682 | 350,000/150,000 | 60,000/60,000 | 100,000/60,000 | 300,000/150,000 |
| p1800 | 730,551 | 368,771 | 350,000/150,000 | 60,000/60,000 | 100,000/60,000 | 300,000/150,000 |
| p3600 | 625,988 | 314,574 | 350,000/150,000 | 60,000/60,000 | 100,000/60,000 | 300,000/150,000 |

## 2. Baselines (July test rows, identical cap)

| Horizon (min) | Method | n | MAE all (km) | RMSE (km) | MAE moving (km) | MAE berthed (km) |
|---|---|---|---|---|---|---|
| 15 | stay | 150,000 | 0.943 | 2.259 | 3.353 | 0.104 |
| 15 | dr | 150,000 | 0.785 | 2.468 | 2.715 | 0.113 |
| 30 | stay | 150,000 | 1.171 | 2.973 | 4.444 | 0.259 |
| 30 | dr | 150,000 | 1.815 | 5.634 | 7.328 | 0.279 |
| 60 | stay | 150,000 | 0.994 | 2.896 | 4.095 | 0.390 |
| 60 | dr | 150,000 | 3.096 | 10.763 | 16.762 | 0.432 |

## 3. June validation: tuning and model selection

All hyperparameters below were tuned on June validation with models trained on May only; July was never used for tuning, early stopping or threshold choice.

| Family | Set / horizon | May/June rows | Chosen | June MAE (km) | Grid (candidate -> June MAE) |
|---|---|---|---|---|---|
| ridge | E / p1800 | 250,000/120,000 | {'alpha': 100.0} | 2.107 | alpha=0.1 -> 2.3621; alpha=1.0 -> 2.3584; alpha=10.0 -> 2.3229; alpha=100.0 -> 2.1071 |
| lightgbm | A / p1800 | 250,000/120,000 | {'num_leaves': 63, 'n_estimators': 300, 'learning_rate': 0.05} | 0.887 | num_leaves=63, n_estimators=300, learning_rate=0.05 -> 0.8867; num_leaves=127, n_estimators=300, learning_rate=0.05 -> 0.9710; num_leaves=127, n_estimators=450, learning_rate=0.04 -> 0.9779 |
| hist_gb | E / p1800 | 250,000/120,000 | {'max_leaf_nodes': 63, 'max_iter': 300, 'learning_rate': 0.05} | 1.208 | max_leaf_nodes=63, max_iter=300, learning_rate=0.05 -> 1.2079; max_leaf_nodes=127, max_iter=300, learning_rate=0.05 -> 1.2578; max_leaf_nodes=63, max_iter=450, learning_rate=0.04 -> 1.2113 |
| spark_gbt | A / p1800 | 50,000/30,000 | {'maxDepth': 5, 'maxIter': 50} | 1.101 | maxDepth=4, maxIter=30 -> 1.1188; maxDepth=5, maxIter=30 -> 1.1070; maxDepth=5, maxIter=50 -> 1.1014 |

### June validation metrics by family and set (May-trained)

| Horizon (min) | Family | Set | n train | n val | MAE (km) | RMSE (km) | MAE moving | MAE berthed |
|---|---|---|---|---|---|---|---|---|
| 15 | hist_gb | A | 200,000 | 100,000 | 0.441 | 1.064 | 1.114 | 0.223 |
| 15 | hist_gb | B | 200,000 | 100,000 | 0.451 | 1.052 | 1.091 | 0.243 |
| 15 | hist_gb | C | 200,000 | 100,000 | 0.480 | 1.142 | 1.150 | 0.262 |
| 15 | hist_gb | D | 200,000 | 100,000 | 0.473 | 1.082 | 1.148 | 0.254 |
| 15 | hist_gb | E | 200,000 | 100,000 | 0.536 | 1.095 | 1.130 | 0.343 |
| 15 | lightgbm | A | 200,000 | 100,000 | 0.407 | 0.844 | 1.005 | 0.213 |
| 15 | lightgbm | B | 200,000 | 100,000 | 0.399 | 0.804 | 0.959 | 0.218 |
| 15 | lightgbm | C | 200,000 | 100,000 | 0.429 | 0.859 | 0.996 | 0.245 |
| 15 | lightgbm | D | 200,000 | 100,000 | 0.427 | 0.852 | 1.025 | 0.233 |
| 15 | lightgbm | E | 200,000 | 100,000 | 0.444 | 0.839 | 0.976 | 0.271 |
| 15 | ridge | A | 200,000 | 100,000 | 0.818 | 1.832 | 2.332 | 0.326 |
| 15 | ridge | B | 200,000 | 100,000 | 0.821 | 1.832 | 2.331 | 0.330 |
| 15 | ridge | C | 200,000 | 100,000 | 0.818 | 1.832 | 2.332 | 0.326 |
| 15 | ridge | D | 200,000 | 100,000 | 0.889 | 1.849 | 2.325 | 0.422 |
| 15 | ridge | E | 200,000 | 100,000 | 0.898 | 1.853 | 2.324 | 0.434 |
| 15 | spark_gbt | A | 50,000 | 30,000 | 0.558 | 1.468 | 1.777 | 0.160 |
| 15 | spark_gbt | B | 50,000 | 30,000 | 0.509 | 1.244 | 1.575 | 0.161 |
| 15 | spark_gbt | C | 50,000 | 30,000 | 0.613 | 1.956 | 1.941 | 0.179 |
| 15 | spark_gbt | D | 50,000 | 30,000 | 0.562 | 1.480 | 1.781 | 0.164 |
| 15 | spark_gbt | E | 50,000 | 30,000 | 0.563 | 1.434 | 1.744 | 0.177 |
| 30 | hist_gb | A | 200,000 | 100,000 | 0.998 | 2.157 | 2.161 | 0.700 |
| 30 | hist_gb | B | 200,000 | 100,000 | 1.028 | 2.031 | 2.065 | 0.763 |
| 30 | hist_gb | C | 200,000 | 100,000 | 1.099 | 2.313 | 2.227 | 0.810 |
| 30 | hist_gb | D | 200,000 | 100,000 | 1.063 | 2.184 | 2.242 | 0.761 |
| 30 | hist_gb | E | 200,000 | 100,000 | 1.163 | 2.290 | 2.187 | 0.900 |
| 30 | lightgbm | A | 200,000 | 100,000 | 0.903 | 1.687 | 1.895 | 0.648 |
| 30 | lightgbm | B | 200,000 | 100,000 | 0.889 | 1.593 | 1.768 | 0.664 |
| 30 | lightgbm | C | 200,000 | 100,000 | 0.967 | 1.768 | 1.871 | 0.735 |
| 30 | lightgbm | D | 200,000 | 100,000 | 0.990 | 1.708 | 1.963 | 0.741 |
| 30 | lightgbm | E | 200,000 | 100,000 | 1.071 | 1.792 | 1.880 | 0.864 |
| 30 | ridge | A | 200,000 | 100,000 | 1.631 | 3.271 | 4.851 | 0.805 |
| 30 | ridge | B | 200,000 | 100,000 | 1.638 | 3.272 | 4.849 | 0.815 |
| 30 | ridge | C | 200,000 | 100,000 | 1.644 | 3.270 | 4.857 | 0.821 |
| 30 | ridge | D | 200,000 | 100,000 | 1.953 | 3.394 | 4.895 | 1.198 |
| 30 | ridge | E | 200,000 | 100,000 | 2.082 | 3.467 | 4.902 | 1.359 |
| 30 | spark_gbt | A | 50,000 | 30,000 | 1.101 | 3.620 | 4.138 | 0.324 |
| 30 | spark_gbt | B | 50,000 | 30,000 | 1.112 | 3.893 | 4.171 | 0.328 |
| 30 | spark_gbt | C | 50,000 | 30,000 | 1.115 | 3.681 | 4.173 | 0.332 |
| 30 | spark_gbt | D | 50,000 | 30,000 | 1.119 | 3.615 | 4.141 | 0.345 |
| 30 | spark_gbt | E | 50,000 | 30,000 | 1.103 | 3.505 | 4.053 | 0.347 |
| 60 | hist_gb | A | 200,000 | 100,000 | 1.461 | 3.171 | 3.309 | 1.141 |
| 60 | hist_gb | B | 200,000 | 100,000 | 1.462 | 3.055 | 3.252 | 1.151 |
| 60 | hist_gb | C | 200,000 | 100,000 | 1.670 | 3.545 | 3.447 | 1.362 |
| 60 | hist_gb | D | 200,000 | 100,000 | 1.440 | 3.124 | 3.357 | 1.108 |
| 60 | hist_gb | E | 200,000 | 100,000 | 1.786 | 3.538 | 3.466 | 1.495 |
| 60 | lightgbm | A | 200,000 | 100,000 | 1.359 | 2.718 | 3.127 | 1.053 |
| 60 | lightgbm | B | 200,000 | 100,000 | 1.384 | 2.607 | 3.019 | 1.101 |
| 60 | lightgbm | C | 200,000 | 100,000 | 1.467 | 2.868 | 3.090 | 1.186 |
| 60 | lightgbm | D | 200,000 | 100,000 | 1.555 | 2.752 | 3.213 | 1.267 |
| 60 | lightgbm | E | 200,000 | 100,000 | 1.770 | 3.146 | 3.268 | 1.511 |
| 60 | ridge | A | 200,000 | 100,000 | 2.430 | 5.343 | 9.535 | 1.198 |
| 60 | ridge | B | 200,000 | 100,000 | 2.461 | 5.343 | 9.519 | 1.237 |
| 60 | ridge | C | 200,000 | 100,000 | 2.474 | 5.331 | 9.510 | 1.254 |
| 60 | ridge | D | 200,000 | 100,000 | 3.353 | 5.627 | 9.978 | 2.204 |
| 60 | ridge | E | 200,000 | 100,000 | 2.646 | 5.361 | 9.604 | 1.439 |
| 60 | spark_gbt | A | 50,000 | 30,000 | 1.415 | 4.837 | 6.635 | 0.499 |
| 60 | spark_gbt | B | 50,000 | 30,000 | 1.451 | 5.063 | 6.849 | 0.504 |
| 60 | spark_gbt | C | 50,000 | 30,000 | 1.566 | 6.585 | 7.707 | 0.488 |
| 60 | spark_gbt | D | 50,000 | 30,000 | 1.379 | 4.804 | 6.541 | 0.473 |
| 60 | spark_gbt | E | 50,000 | 30,000 | 1.593 | 6.543 | 7.648 | 0.530 |

### June validation metrics for DL variants (May-trained, early-stopped)

| Horizon (min) | Model | Variant | Target | Best epoch | June MAE (km) | June moving MAE | Val loss |
|---|---|---|---|---|---|---|---|
| 15 | gru | ais_only | residual | 8 | 0.574 | 1.822 | 0.183 |
| 15 | gru | ais_only_direct | direct | 8 | 0.505 | 1.665 | 0.125 |
| 15 | gru | context | residual | 8 | 0.458 | 1.399 | 0.135 |
| 15 | gru | context_direct | direct | 8 | 0.430 | 1.307 | 0.093 |
| 15 | lstm | context | residual | 8 | 0.465 | 1.466 | 0.139 |
| 15 | mlp | ais_only | residual | 9 | 0.422 | 1.288 | 0.125 |
| 15 | mlp | ais_only_direct | direct | 14 | 0.369 | 1.125 | 0.079 |
| 15 | mlp | context | residual | 12 | 0.507 | 1.552 | 0.155 |
| 15 | mlp | context_direct | direct | 7 | 0.466 | 1.532 | 0.109 |
| 15 | tcn | context | residual | 8 | 0.454 | 1.411 | 0.139 |
| 30 | gru | ais_only | residual | 6 | 0.971 | 3.243 | 0.108 |
| 30 | gru | ais_only_direct | direct | 8 | 0.795 | 2.745 | 0.149 |
| 30 | gru | context | residual | 8 | 0.803 | 2.482 | 0.080 |
| 30 | gru | context_direct | direct | 7 | 0.673 | 2.019 | 0.108 |
| 30 | lstm | context | residual | 8 | 0.820 | 2.651 | 0.086 |
| 30 | mlp | ais_only | residual | 10 | 0.778 | 2.402 | 0.080 |
| 30 | mlp | ais_only_direct | direct | 12 | 0.633 | 1.882 | 0.101 |
| 30 | mlp | context | residual | 10 | 0.950 | 2.990 | 0.102 |
| 30 | mlp | context_direct | direct | 4 | 0.747 | 2.443 | 0.129 |
| 30 | tcn | context | residual | 8 | 0.790 | 2.448 | 0.079 |
| 60 | gru | ais_only | residual | 8 | 1.024 | 4.187 | 0.065 |
| 60 | gru | ais_only_direct | direct | 6 | 0.812 | 3.257 | 0.177 |
| 60 | gru | context | residual | 8 | 0.962 | 3.595 | 0.055 |
| 60 | gru | context_direct | direct | 7 | 0.773 | 2.566 | 0.146 |
| 60 | lstm | context | residual | 8 | 1.053 | 4.049 | 0.061 |
| 60 | mlp | ais_only | residual | 11 | 0.990 | 3.582 | 0.054 |
| 60 | mlp | ais_only_direct | direct | 6 | 0.709 | 2.376 | 0.139 |
| 60 | mlp | context | residual | 11 | 1.219 | 4.925 | 0.076 |
| 60 | mlp | context_direct | direct | 6 | 0.755 | 2.598 | 0.148 |
| 60 | tcn | context | residual | 8 | 0.976 | 3.530 | 0.055 |

### Selected best model per horizon (criterion: lowest June validation MAE)

| Horizon (min) | Selected (June best) | June MAE (km) | July MAE (km) | July moving MAE | Runner-up (June MAE) |
|---|---|---|---|---|---|
| 15 | mlp ais_only_direct (direct) | 0.369 | 0.335 | 0.908 | lightgbm set B (0.3994) |
| 30 | mlp ais_only_direct (direct) | 0.633 | 0.647 | 1.720 | gru context_direct (direct) (0.6734) |
| 60 | mlp ais_only_direct (direct) | 0.709 | 0.744 | 2.026 | mlp context_direct (direct) (0.7549) |

- Lowest June validation MAE (0.3693 km) among 30 tuned candidates; selected before looking at July. July test MAE 0.3352 km (moving 0.9085 km). Runner-up: lightgbm set B June validation 0.3994 km, July 0.3703 km.
- Lowest June validation MAE (0.6329 km) among 30 tuned candidates; selected before looking at July. July test MAE 0.6470 km (moving 1.7195 km). Runner-up: gru/context_direct (direct) June validation 0.6734 km, July 0.6919 km.
- Lowest June validation MAE (0.7087 km) among 30 tuned candidates; selected before looking at July. July test MAE 0.7437 km (moving 2.0262 km). Runner-up: mlp/context_direct (direct) June validation 0.7549 km, July 0.8383 km.

## 4. Tabular ML families: July test ablation

All families predict the DR correction (north/east km), reconstruct position as DR + correction and are scored with haversine error on identical July rows per horizon. Feature sets are additive: B adds only shiptype to A, C adds only geography, D adds only weather, and E is the union of all context groups.

### 4.1 LightGBM

| Horizon (min) | Set | Feat. | n train | n test | MAE (km) | RMSE (km) | MAE moving | MAE berthed |
|---|---|---|---|---|---|---|---|---|
| 15 | A | 13 | 350,000 | 150,000 | 0.373 | 0.773 | 0.895 | 0.191 |
| 15 | B | 14 | 350,000 | 150,000 | 0.370 | 0.751 | 0.855 | 0.202 |
| 15 | C | 15 | 350,000 | 150,000 | 0.369 | 0.768 | 0.883 | 0.190 |
| 15 | D | 20 | 350,000 | 150,000 | 0.401 | 0.807 | 0.942 | 0.213 |
| 15 | E | 23 | 350,000 | 150,000 | 0.378 | 0.756 | 0.885 | 0.202 |
| 30 | A | 13 | 350,000 | 150,000 | 0.786 | 1.543 | 1.758 | 0.516 |
| 30 | B | 14 | 350,000 | 150,000 | 0.767 | 1.489 | 1.672 | 0.514 |
| 30 | C | 15 | 350,000 | 150,000 | 0.785 | 1.530 | 1.747 | 0.516 |
| 30 | D | 20 | 350,000 | 150,000 | 0.907 | 1.641 | 1.892 | 0.633 |
| 30 | E | 23 | 350,000 | 150,000 | 0.876 | 1.545 | 1.755 | 0.631 |
| 60 | A | 13 | 350,000 | 150,000 | 1.014 | 2.165 | 2.736 | 0.678 |
| 60 | B | 14 | 350,000 | 150,000 | 1.058 | 2.155 | 2.679 | 0.742 |
| 60 | C | 15 | 350,000 | 150,000 | 1.069 | 2.145 | 2.670 | 0.756 |
| 60 | D | 20 | 350,000 | 150,000 | 1.246 | 2.409 | 2.907 | 0.922 |
| 60 | E | 23 | 350,000 | 150,000 | 1.224 | 2.341 | 2.806 | 0.915 |

### 4.2 Ridge (linear baseline, standardized features)

| Horizon (min) | Set | Feat. | n train | n test | MAE (km) | RMSE (km) | MAE moving | MAE berthed |
|---|---|---|---|---|---|---|---|---|
| 15 | A | 13 | 350,000 | 150,000 | 0.870 | 1.556 | 2.170 | 0.417 |
| 15 | B | 14 | 350,000 | 150,000 | 0.873 | 1.556 | 2.169 | 0.422 |
| 15 | C | 15 | 350,000 | 150,000 | 0.870 | 1.556 | 2.170 | 0.417 |
| 15 | D | 20 | 350,000 | 150,000 | 1.048 | 1.623 | 2.171 | 0.656 |
| 15 | E | 23 | 350,000 | 150,000 | 1.046 | 1.623 | 2.170 | 0.654 |
| 30 | A | 13 | 350,000 | 150,000 | 1.727 | 3.222 | 4.734 | 0.889 |
| 30 | B | 14 | 350,000 | 150,000 | 1.734 | 3.223 | 4.729 | 0.899 |
| 30 | C | 15 | 350,000 | 150,000 | 1.736 | 3.222 | 4.740 | 0.899 |
| 30 | D | 20 | 350,000 | 150,000 | 2.143 | 3.389 | 4.809 | 1.400 |
| 30 | E | 23 | 350,000 | 150,000 | 2.144 | 3.387 | 4.828 | 1.396 |
| 60 | A | 13 | 350,000 | 150,000 | 2.563 | 5.222 | 8.731 | 1.361 |
| 60 | B | 14 | 350,000 | 150,000 | 2.576 | 5.221 | 8.716 | 1.379 |
| 60 | C | 15 | 350,000 | 150,000 | 2.599 | 5.223 | 8.742 | 1.401 |
| 60 | D | 20 | 350,000 | 150,000 | 3.502 | 5.574 | 8.744 | 2.481 |
| 60 | E | 23 | 350,000 | 150,000 | 3.429 | 5.533 | 8.772 | 2.388 |

### 4.3 HistGradientBoosting (sklearn)

| Horizon (min) | Set | Feat. | n train | n test | MAE (km) | RMSE (km) | MAE moving | MAE berthed |
|---|---|---|---|---|---|---|---|---|
| 15 | A | 13 | 350,000 | 150,000 | 0.380 | 0.836 | 0.915 | 0.194 |
| 15 | B | 14 | 350,000 | 150,000 | 0.379 | 0.807 | 0.879 | 0.204 |
| 15 | C | 15 | 350,000 | 150,000 | 0.387 | 0.836 | 0.915 | 0.203 |
| 15 | D | 20 | 350,000 | 150,000 | 0.424 | 0.862 | 0.963 | 0.236 |
| 15 | E | 23 | 350,000 | 150,000 | 0.399 | 0.812 | 0.921 | 0.217 |
| 30 | A | 13 | 350,000 | 150,000 | 0.818 | 1.627 | 1.855 | 0.528 |
| 30 | B | 14 | 350,000 | 150,000 | 0.823 | 1.615 | 1.785 | 0.554 |
| 30 | C | 15 | 350,000 | 150,000 | 0.845 | 1.656 | 1.841 | 0.567 |
| 30 | D | 20 | 350,000 | 150,000 | 0.964 | 1.766 | 1.963 | 0.686 |
| 30 | E | 23 | 350,000 | 150,000 | 1.010 | 1.697 | 1.805 | 0.789 |
| 60 | A | 13 | 350,000 | 150,000 | 1.034 | 2.173 | 2.747 | 0.701 |
| 60 | B | 14 | 350,000 | 150,000 | 1.130 | 2.271 | 2.776 | 0.809 |
| 60 | C | 15 | 350,000 | 150,000 | 1.118 | 2.273 | 2.751 | 0.799 |
| 60 | D | 20 | 350,000 | 150,000 | 1.291 | 2.375 | 2.976 | 0.963 |
| 60 | E | 23 | 350,000 | 150,000 | 1.318 | 2.465 | 2.883 | 1.013 |

### 4.4 Spark MLlib GBTRegressor

Frozen settings: {'maxDepth': 5, 'maxIter': 50, 'seed': 42, 'lossType': 'absolute', 'master': 'local[4]', 'driver_memory': '3g', 'shuffle_partitions': 16}

| Horizon (min) | Set | Feat. | n train | n test | MAE (km) | RMSE (km) | MAE moving | MAE berthed |
|---|---|---|---|---|---|---|---|---|
| 15 | A | 13 | 60,000 | 60,000 | 0.566 | 1.659 | 1.738 | 0.159 |
| 15 | B | 14 | 60,000 | 60,000 | 0.576 | 1.675 | 1.744 | 0.170 |
| 15 | C | 15 | 60,000 | 60,000 | 0.514 | 1.171 | 1.492 | 0.174 |
| 15 | D | 20 | 60,000 | 60,000 | 0.562 | 1.642 | 1.739 | 0.153 |
| 15 | E | 23 | 60,000 | 60,000 | 0.506 | 1.135 | 1.450 | 0.178 |
| 30 | A | 13 | 60,000 | 60,000 | 0.997 | 2.301 | 3.263 | 0.365 |
| 30 | B | 14 | 60,000 | 60,000 | 1.145 | 3.350 | 3.885 | 0.380 |
| 30 | C | 15 | 60,000 | 60,000 | 1.019 | 2.394 | 3.291 | 0.384 |
| 30 | D | 20 | 60,000 | 60,000 | 1.041 | 2.540 | 3.357 | 0.394 |
| 30 | E | 23 | 60,000 | 60,000 | 0.999 | 2.324 | 3.228 | 0.377 |
| 60 | A | 13 | 60,000 | 60,000 | 1.362 | 4.437 | 5.888 | 0.485 |
| 60 | B | 14 | 60,000 | 60,000 | 1.338 | 4.500 | 5.720 | 0.489 |
| 60 | C | 15 | 60,000 | 60,000 | 1.325 | 4.018 | 5.639 | 0.488 |
| 60 | D | 20 | 60,000 | 60,000 | 1.364 | 4.427 | 5.825 | 0.499 |
| 60 | E | 23 | 60,000 | 60,000 | 1.310 | 3.770 | 5.400 | 0.518 |

## 5. Full comparison table per horizon (July test; sorted by July MAE)

### 15 min (p900)

| Rank | Family | Model | Config | June val MAE | July MAE | July RMSE | July moving MAE | July berthed MAE | n | Seeds |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | deep_learning | mlp | ais_only_direct (direct) | 0.369 | 0.335 | 0.833 | 0.908 | 0.136 | 150,000 | 3 |
| 2 | tabular_ml | lightgbm | set C | 0.429 | 0.369 | 0.768 | 0.883 | 0.190 | 150,000 | 1 |
| 3 | tabular_ml | lightgbm | set B | 0.399 | 0.370 | 0.751 | 0.855 | 0.202 | 150,000 | 1 |
| 4 | tabular_ml | lightgbm | set A | 0.407 | 0.373 | 0.773 | 0.895 | 0.191 | 150,000 | 1 |
| 5 | deep_learning | mlp | ais_only (residual) | 0.422 | 0.375 | 0.875 | 1.006 | 0.155 | 150,000 | 3 |
| 6 | deep_learning | gru | context_direct (direct) | 0.430 | 0.375 | 0.864 | 1.019 | 0.151 | 150,000 | 3 |
| 7 | tabular_ml | lightgbm | set E | 0.444 | 0.378 | 0.756 | 0.885 | 0.202 | 150,000 | 1 |
| 8 | tabular_ml | hist_gb | set B | 0.451 | 0.379 | 0.807 | 0.879 | 0.204 | 150,000 | 1 |
| 9 | tabular_ml | hist_gb | set A | 0.441 | 0.380 | 0.836 | 0.915 | 0.194 | 150,000 | 1 |
| 10 | deep_learning | tcn | context (residual) | 0.454 | 0.384 | 0.862 | 1.019 | 0.163 | 150,000 | 3 |
| 11 | tabular_ml | hist_gb | set C | 0.480 | 0.387 | 0.836 | 0.915 | 0.203 | 150,000 | 1 |
| 12 | deep_learning | gru | context (residual) | 0.458 | 0.388 | 0.873 | 1.030 | 0.164 | 150,000 | 3 |
| 13 | deep_learning | lstm | context (residual) | 0.465 | 0.396 | 0.885 | 1.043 | 0.171 | 150,000 | 1 |
| 14 | tabular_ml | hist_gb | set E | 0.536 | 0.399 | 0.812 | 0.921 | 0.217 | 150,000 | 1 |
| 15 | tabular_ml | lightgbm | set D | 0.427 | 0.401 | 0.807 | 0.942 | 0.213 | 150,000 | 1 |
| 16 | deep_learning | mlp | context_direct (direct) | 0.466 | 0.406 | 1.002 | 1.202 | 0.129 | 150,000 | 3 |
| 17 | deep_learning | mlp | context (residual) | 0.507 | 0.422 | 0.936 | 1.148 | 0.169 | 150,000 | 3 |
| 18 | tabular_ml | hist_gb | set D | 0.473 | 0.424 | 0.862 | 0.963 | 0.236 | 150,000 | 1 |
| 19 | deep_learning | gru | ais_only_direct (direct) | 0.505 | 0.473 | 1.100 | 1.374 | 0.159 | 150,000 | 3 |
| 20 | tabular_ml | spark_gbt | set E | 0.563 | 0.506 | 1.135 | 1.450 | 0.178 | 60,000 | 1 |
| 21 | tabular_ml | spark_gbt | set C | 0.613 | 0.514 | 1.171 | 1.492 | 0.174 | 60,000 | 1 |
| 22 | tabular_ml | spark_gbt | set D | 0.562 | 0.562 | 1.642 | 1.739 | 0.153 | 60,000 | 1 |
| 23 | tabular_ml | spark_gbt | set A | 0.558 | 0.566 | 1.659 | 1.738 | 0.159 | 60,000 | 1 |
| 24 | tabular_ml | spark_gbt | set B | 0.509 | 0.576 | 1.675 | 1.744 | 0.170 | 60,000 | 1 |
| 25 | deep_learning | gru | ais_only (residual) | 0.574 | 0.596 | 1.879 | 1.760 | 0.191 | 150,000 | 3 |
| 26 | baseline | dr | naive | - | 0.785 | 2.468 | 2.715 | 0.113 | 150,000 | 0 |
| 27 | tabular_ml | ridge | set A | 0.818 | 0.870 | 1.556 | 2.170 | 0.417 | 150,000 | 1 |
| 28 | tabular_ml | ridge | set C | 0.818 | 0.870 | 1.556 | 2.170 | 0.417 | 150,000 | 1 |
| 29 | tabular_ml | ridge | set B | 0.821 | 0.873 | 1.556 | 2.169 | 0.422 | 150,000 | 1 |
| 30 | baseline | stay | naive | - | 0.943 | 2.259 | 3.353 | 0.104 | 150,000 | 0 |
| 31 | tabular_ml | ridge | set E | 0.898 | 1.046 | 1.623 | 2.170 | 0.654 | 150,000 | 1 |
| 32 | tabular_ml | ridge | set D | 0.889 | 1.048 | 1.623 | 2.171 | 0.656 | 150,000 | 1 |

### 30 min (p1800)

| Rank | Family | Model | Config | June val MAE | July MAE | July RMSE | July moving MAE | July berthed MAE | n | Seeds |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | deep_learning | mlp | ais_only_direct (direct) | 0.633 | 0.647 | 1.599 | 1.720 | 0.348 | 150,000 | 3 |
| 2 | deep_learning | gru | context_direct (direct) | 0.673 | 0.692 | 1.608 | 1.823 | 0.377 | 150,000 | 3 |
| 3 | deep_learning | mlp | context_direct (direct) | 0.747 | 0.733 | 1.856 | 2.147 | 0.339 | 150,000 | 3 |
| 4 | deep_learning | mlp | ais_only (residual) | 0.778 | 0.763 | 1.680 | 2.032 | 0.409 | 150,000 | 3 |
| 5 | deep_learning | tcn | context (residual) | 0.790 | 0.764 | 1.636 | 1.942 | 0.436 | 150,000 | 3 |
| 6 | tabular_ml | lightgbm | set B | 0.889 | 0.767 | 1.489 | 1.672 | 0.514 | 150,000 | 1 |
| 7 | deep_learning | gru | context (residual) | 0.803 | 0.784 | 1.700 | 2.014 | 0.442 | 150,000 | 3 |
| 8 | tabular_ml | lightgbm | set C | 0.967 | 0.785 | 1.530 | 1.747 | 0.516 | 150,000 | 1 |
| 9 | tabular_ml | lightgbm | set A | 0.903 | 0.786 | 1.543 | 1.758 | 0.516 | 150,000 | 1 |
| 10 | deep_learning | gru | ais_only_direct (direct) | 0.795 | 0.796 | 1.909 | 2.403 | 0.348 | 150,000 | 3 |
| 11 | deep_learning | lstm | context (residual) | 0.820 | 0.811 | 1.724 | 2.045 | 0.467 | 150,000 | 1 |
| 12 | tabular_ml | hist_gb | set A | 0.998 | 0.818 | 1.627 | 1.855 | 0.528 | 150,000 | 1 |
| 13 | tabular_ml | hist_gb | set B | 1.028 | 0.823 | 1.615 | 1.785 | 0.554 | 150,000 | 1 |
| 14 | tabular_ml | hist_gb | set C | 1.099 | 0.845 | 1.656 | 1.841 | 0.567 | 150,000 | 1 |
| 15 | deep_learning | mlp | context (residual) | 0.950 | 0.851 | 1.813 | 2.384 | 0.424 | 150,000 | 3 |
| 16 | tabular_ml | lightgbm | set E | 1.071 | 0.876 | 1.545 | 1.755 | 0.631 | 150,000 | 1 |
| 17 | tabular_ml | lightgbm | set D | 0.990 | 0.907 | 1.641 | 1.892 | 0.633 | 150,000 | 1 |
| 18 | tabular_ml | hist_gb | set D | 1.063 | 0.964 | 1.766 | 1.963 | 0.686 | 150,000 | 1 |
| 19 | tabular_ml | spark_gbt | set A | 1.101 | 0.997 | 2.301 | 3.263 | 0.365 | 60,000 | 1 |
| 20 | tabular_ml | spark_gbt | set E | 1.103 | 0.999 | 2.324 | 3.228 | 0.377 | 60,000 | 1 |
| 21 | tabular_ml | hist_gb | set E | 1.163 | 1.010 | 1.697 | 1.805 | 0.789 | 150,000 | 1 |
| 22 | tabular_ml | spark_gbt | set C | 1.115 | 1.019 | 2.394 | 3.291 | 0.384 | 60,000 | 1 |
| 23 | tabular_ml | spark_gbt | set D | 1.119 | 1.041 | 2.540 | 3.357 | 0.394 | 60,000 | 1 |
| 24 | deep_learning | gru | ais_only (residual) | 0.971 | 1.135 | 3.549 | 3.493 | 0.478 | 150,000 | 3 |
| 25 | tabular_ml | spark_gbt | set B | 1.112 | 1.145 | 3.350 | 3.885 | 0.380 | 60,000 | 1 |
| 26 | baseline | stay | naive | - | 1.171 | 2.973 | 4.444 | 0.259 | 150,000 | 0 |
| 27 | tabular_ml | ridge | set A | 1.631 | 1.727 | 3.222 | 4.734 | 0.889 | 150,000 | 1 |
| 28 | tabular_ml | ridge | set B | 1.638 | 1.734 | 3.223 | 4.729 | 0.899 | 150,000 | 1 |
| 29 | tabular_ml | ridge | set C | 1.644 | 1.736 | 3.222 | 4.740 | 0.899 | 150,000 | 1 |
| 30 | baseline | dr | naive | - | 1.815 | 5.634 | 7.328 | 0.279 | 150,000 | 0 |
| 31 | tabular_ml | ridge | set D | 1.953 | 2.143 | 3.389 | 4.809 | 1.400 | 150,000 | 1 |
| 32 | tabular_ml | ridge | set E | 2.082 | 2.144 | 3.387 | 4.828 | 1.396 | 150,000 | 1 |

### 60 min (p3600)

| Rank | Family | Model | Config | June val MAE | July MAE | July RMSE | July moving MAE | July berthed MAE | n | Seeds |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | deep_learning | mlp | ais_only_direct (direct) | 0.709 | 0.744 | 2.108 | 2.026 | 0.494 | 150,000 | 3 |
| 2 | deep_learning | gru | context_direct (direct) | 0.773 | 0.826 | 2.129 | 2.218 | 0.555 | 150,000 | 3 |
| 3 | deep_learning | mlp | context_direct (direct) | 0.755 | 0.838 | 2.175 | 2.225 | 0.568 | 150,000 | 3 |
| 4 | deep_learning | gru | ais_only_direct (direct) | 0.812 | 0.853 | 2.394 | 2.820 | 0.470 | 150,000 | 3 |
| 5 | deep_learning | mlp | ais_only (residual) | 0.990 | 0.943 | 2.207 | 2.716 | 0.598 | 150,000 | 3 |
| 6 | deep_learning | gru | context (residual) | 0.962 | 0.974 | 2.281 | 2.670 | 0.643 | 150,000 | 3 |
| 7 | baseline | stay | naive | - | 0.994 | 2.896 | 4.095 | 0.390 | 150,000 | 0 |
| 8 | deep_learning | tcn | context (residual) | 0.976 | 1.003 | 2.263 | 2.764 | 0.660 | 150,000 | 3 |
| 9 | tabular_ml | lightgbm | set A | 1.359 | 1.014 | 2.165 | 2.736 | 0.678 | 150,000 | 1 |
| 10 | tabular_ml | hist_gb | set A | 1.461 | 1.034 | 2.173 | 2.747 | 0.701 | 150,000 | 1 |
| 11 | tabular_ml | lightgbm | set B | 1.384 | 1.058 | 2.155 | 2.679 | 0.742 | 150,000 | 1 |
| 12 | tabular_ml | lightgbm | set C | 1.467 | 1.069 | 2.145 | 2.670 | 0.756 | 150,000 | 1 |
| 13 | deep_learning | gru | ais_only (residual) | 1.024 | 1.077 | 2.692 | 3.564 | 0.592 | 150,000 | 3 |
| 14 | deep_learning | lstm | context (residual) | 1.053 | 1.093 | 2.438 | 2.948 | 0.731 | 150,000 | 1 |
| 15 | tabular_ml | hist_gb | set C | 1.670 | 1.118 | 2.273 | 2.751 | 0.799 | 150,000 | 1 |
| 16 | tabular_ml | hist_gb | set B | 1.462 | 1.130 | 2.271 | 2.776 | 0.809 | 150,000 | 1 |
| 17 | deep_learning | mlp | context (residual) | 1.219 | 1.137 | 2.464 | 3.397 | 0.697 | 150,000 | 3 |
| 18 | tabular_ml | lightgbm | set E | 1.770 | 1.224 | 2.341 | 2.806 | 0.915 | 150,000 | 1 |
| 19 | tabular_ml | lightgbm | set D | 1.555 | 1.246 | 2.409 | 2.907 | 0.922 | 150,000 | 1 |
| 20 | tabular_ml | hist_gb | set D | 1.440 | 1.291 | 2.375 | 2.976 | 0.963 | 150,000 | 1 |
| 21 | tabular_ml | spark_gbt | set E | 1.593 | 1.310 | 3.770 | 5.400 | 0.518 | 60,000 | 1 |
| 22 | tabular_ml | hist_gb | set E | 1.786 | 1.318 | 2.465 | 2.883 | 1.013 | 150,000 | 1 |
| 23 | tabular_ml | spark_gbt | set C | 1.566 | 1.325 | 4.018 | 5.639 | 0.488 | 60,000 | 1 |
| 24 | tabular_ml | spark_gbt | set B | 1.451 | 1.338 | 4.500 | 5.720 | 0.489 | 60,000 | 1 |
| 25 | tabular_ml | spark_gbt | set A | 1.415 | 1.362 | 4.437 | 5.888 | 0.485 | 60,000 | 1 |
| 26 | tabular_ml | spark_gbt | set D | 1.379 | 1.364 | 4.427 | 5.825 | 0.499 | 60,000 | 1 |
| 27 | tabular_ml | ridge | set A | 2.430 | 2.563 | 5.222 | 8.731 | 1.361 | 150,000 | 1 |
| 28 | tabular_ml | ridge | set B | 2.461 | 2.576 | 5.221 | 8.716 | 1.379 | 150,000 | 1 |
| 29 | tabular_ml | ridge | set C | 2.474 | 2.599 | 5.223 | 8.742 | 1.401 | 150,000 | 1 |
| 30 | baseline | dr | naive | - | 3.096 | 10.763 | 16.762 | 0.432 | 150,000 | 0 |
| 31 | tabular_ml | ridge | set E | 2.646 | 3.429 | 5.533 | 8.772 | 2.388 | 150,000 | 1 |
| 32 | tabular_ml | ridge | set D | 3.353 | 3.502 | 5.574 | 8.744 | 2.481 | 150,000 | 1 |

## 6. Is the context gain real? Paired bootstrap and subgroups

Vessel-level paired bootstrap (2000 vessel resamples, seed 42) of error(A) - error(E) on moving July rows (speed > 0.5 kn); positive delta means E is better. All-row results and A-vs-E bootstrap for the other tabular families are included.

| Horizon (min) | Moving delta (km) | 95% CI moving | Verdict (moving) | All-rows delta (km) | 95% CI all rows | Verdict (all rows) |
|---|---|---|---|---|---|---|
| 15 | 0.010 | [-0.0095, +0.0270] | no clear gain | -0.006 | [-0.0152, +0.0043] | no clear gain |
| 30 | 0.002 | [-0.0597, +0.0512] | no clear gain | -0.090 | [-0.1598, -0.0284] | A better |
| 60 | -0.070 | [-0.2001, +0.0506] | no clear gain | -0.210 | [-0.3310, -0.1123] | A better |

### A-vs-E bootstrap for every tabular family (moving vessels)

| Horizon (min) | Family | Delta (km) | 95% CI | Verdict |
|---|---|---|---|---|
| 15 | ridge | -0.000 | [-0.0221, +0.0202] | no clear gain |
| 15 | hist_gb | -0.006 | [-0.0471, +0.0222] | no clear gain |
| 15 | spark_gbt | 0.289 | [-0.0060, +0.8749] | no clear gain |
| 30 | ridge | -0.094 | [-0.1506, -0.0325] | A better |
| 30 | hist_gb | 0.050 | [-0.0149, +0.1394] | no clear gain |
| 30 | spark_gbt | 0.035 | [-0.0936, +0.1659] | no clear gain |
| 60 | ridge | -0.041 | [-0.1881, +0.0950] | no clear gain |
| 60 | hist_gb | -0.136 | [-0.3479, +0.0463] | no clear gain |
| 60 | spark_gbt | 0.488 | [+0.0788, +1.0542] | E better |

### Subgroup breakdown, set A vs set E (LightGBM)

#### 15 min (p900)

| Group | n | MAE A (km) | MAE E (km) | Delta % (E vs A) |
|---|---|---|---|---|
| all rows | 150,000 | 0.373 | 0.378 | -1.500 |
| moving | 38,760 | 0.895 | 0.885 | 1.100 |
| speed (0,1] | 2,430 | 0.847 | 0.870 | -2.800 |
| speed (1,4] | 6,463 | 0.991 | 0.989 | 0.200 |
| speed (4,8] | 9,771 | 0.952 | 0.911 | 4.300 |
| speed (8,12] | 8,091 | 1.011 | 0.967 | 4.300 |
| speed (12,25] | 9,096 | 0.698 | 0.697 | 0.200 |
| moving straight | 29,070 | 0.910 | 0.899 | 1.200 |
| moving turning | 9,690 | 0.847 | 0.841 | 0.700 |
| harbour (0,1] | 51,632 | 0.125 | 0.120 | 3.400 |
| harbour (1,3] | 72,273 | 0.475 | 0.487 | -2.400 |
| harbour (3,6] | 14,394 | 0.594 | 0.599 | -0.900 |
| harbour (6,100] | 11,701 | 0.560 | 0.575 | -2.600 |
| shiptype unknown | 4,901 | 0.930 | 0.958 | -3.000 |
| shiptype pleasure | 1,332 | 1.161 | 1.366 | -17.700 |
| shiptype high-speed craft | 2,259 | 0.809 | 0.836 | -3.400 |
| shiptype 49 | 2,124 | 0.813 | 0.812 | 0.100 |
| shiptype tug | 3,398 | 1.137 | 1.031 | 9.300 |
| shiptype passenger | 9,612 | 0.736 | 0.718 | 2.400 |
| shiptype 69 | 1,210 | 0.848 | 0.855 | -0.800 |
| shiptype cargo | 1,713 | 0.866 | 0.871 | -0.500 |
| shiptype cargo other | 1,254 | 0.924 | 0.902 | 2.400 |
| shiptype tanker | 5,718 | 0.967 | 0.949 | 1.900 |

#### 30 min (p1800)

| Group | n | MAE A (km) | MAE E (km) | Delta % (E vs A) |
|---|---|---|---|---|
| all rows | 150,000 | 0.786 | 0.876 | -11.400 |
| moving | 32,690 | 1.758 | 1.755 | 0.100 |
| speed (0,1] | 2,337 | 1.710 | 1.741 | -1.800 |
| speed (1,4] | 6,251 | 1.915 | 1.919 | -0.200 |
| speed (4,8] | 8,454 | 1.901 | 1.779 | 6.400 |
| speed (8,12] | 6,334 | 2.122 | 2.108 | 0.600 |
| speed (12,25] | 6,470 | 1.053 | 1.049 | 0.400 |
| moving straight | 24,517 | 1.812 | 1.811 | 0.000 |
| moving turning | 8,173 | 1.596 | 1.588 | 0.500 |
| harbour (0,1] | 55,390 | 0.270 | 0.337 | -25.000 |
| harbour (1,3] | 71,207 | 1.082 | 1.215 | -12.300 |
| harbour (3,6] | 12,795 | 1.010 | 1.025 | -1.500 |
| harbour (6,100] | 10,608 | 1.229 | 1.238 | -0.700 |
| shiptype unknown | 4,027 | 1.920 | 1.954 | -1.800 |
| shiptype pleasure | 1,216 | 2.405 | 3.056 | -27.100 |
| shiptype high-speed craft | 1,796 | 1.751 | 1.814 | -3.600 |
| shiptype 49 | 1,531 | 1.071 | 1.139 | -6.300 |
| shiptype tug | 3,560 | 1.733 | 1.565 | 9.700 |
| shiptype passenger | 7,884 | 1.268 | 1.258 | 0.800 |
| shiptype cargo | 1,326 | 2.121 | 2.140 | -0.900 |
| shiptype cargo other | 1,131 | 2.026 | 1.901 | 6.200 |
| shiptype tanker | 4,974 | 2.062 | 2.052 | 0.500 |

#### 60 min (p3600)

| Group | n | MAE A (km) | MAE E (km) | Delta % (E vs A) |
|---|---|---|---|---|
| all rows | 150,000 | 1.014 | 1.224 | -20.700 |
| moving | 24,468 | 2.736 | 2.806 | -2.600 |
| speed (0,1] | 2,198 | 1.966 | 2.173 | -10.500 |
| speed (1,4] | 5,092 | 2.254 | 2.347 | -4.100 |
| speed (4,8] | 5,754 | 2.541 | 2.553 | -0.500 |
| speed (8,12] | 4,403 | 2.785 | 2.771 | 0.500 |
| speed (12,25] | 5,465 | 2.439 | 2.392 | 1.900 |
| moving straight | 18,351 | 2.846 | 2.949 | -3.600 |
| moving turning | 6,117 | 2.405 | 2.379 | 1.100 |
| harbour (0,1] | 61,306 | 0.504 | 0.539 | -6.900 |
| harbour (1,3] | 69,587 | 1.287 | 1.652 | -28.400 |
| harbour (3,6] | 10,486 | 1.195 | 1.479 | -23.700 |
| harbour (6,100] | 8,621 | 2.209 | 2.321 | -5.100 |
| shiptype unknown | 2,902 | 2.410 | 2.604 | -8.100 |
| shiptype pleasure | 1,111 | 8.426 | 8.958 | -6.300 |
| shiptype 49 | 1,353 | 3.424 | 4.215 | -23.100 |
| shiptype tug | 3,807 | 1.994 | 1.865 | 6.500 |
| shiptype passenger | 6,641 | 2.222 | 2.130 | 4.100 |
| shiptype tanker | 3,415 | 2.655 | 2.889 | -8.800 |

Gains confined to one small group are leads, not conclusions.

## 7. Deep learning: MLP / GRU / LSTM / TCN

DL models predict either the DR residual or (``direct``) the future displacement from the current position; June validation early-stops epochs, May+June final fits evaluate July once. AIS-only and context-augmented models are matched on both target modes (``ais_only`` vs ``context`` for residual; ``ais_only_direct`` vs ``context_direct`` for direct), so context effects are not confounded with target-mode effects. All matched variants were repeated with seeds 42/43/44 (mean ± std reported across seeds); LSTM is single-seed (documented).

| Horizon (min) | Model | Variant | Target | Feat. set | Seeds | June val MAE | July MAE (mean ± std) | July RMSE | July moving | July berthed | Epochs | Train rows |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 15 | gru | ais_only | residual | seq | 3 | 0.574 | 0.5964 ± 0.0043 | 1.879 | 1.760 | 0.191 | 8 | 300,000 |
| 15 | gru | ais_only_direct | direct | seq | 3 | 0.505 | 0.4732 ± 0.0035 | 1.100 | 1.374 | 0.159 | 8 | 300,000 |
| 15 | gru | context | residual | seq | 3 | 0.458 | 0.3877 ± 0.0009 | 0.873 | 1.030 | 0.164 | 8 | 300,000 |
| 15 | gru | context_direct | direct | seq | 3 | 0.430 | 0.3752 ± 0.0023 | 0.864 | 1.019 | 0.151 | 8 | 300,000 |
| 15 | lstm | context | residual | seq | 1 | 0.465 | 0.3962 ± 0.0000 | 0.885 | 1.043 | 0.171 | 8 | 300,000 |
| 15 | mlp | ais_only | residual | A | 3 | 0.422 | 0.3751 ± 0.0049 | 0.875 | 1.006 | 0.155 | 9 | 300,000 |
| 15 | mlp | ais_only_direct | direct | A | 3 | 0.369 | 0.3352 ± 0.0007 | 0.833 | 0.908 | 0.136 | 14 | 300,000 |
| 15 | mlp | context | residual | E | 3 | 0.507 | 0.4224 ± 0.0048 | 0.936 | 1.148 | 0.169 | 12 | 300,000 |
| 15 | mlp | context_direct | direct | E | 3 | 0.466 | 0.4060 ± 0.0019 | 1.002 | 1.202 | 0.129 | 7 | 300,000 |
| 15 | tcn | context | residual | seq | 3 | 0.454 | 0.3841 ± 0.0056 | 0.862 | 1.019 | 0.163 | 8 | 300,000 |
| 30 | gru | ais_only | residual | seq | 3 | 0.971 | 1.1354 ± 0.0142 | 3.549 | 3.493 | 0.478 | 6 | 300,000 |
| 30 | gru | ais_only_direct | direct | seq | 3 | 0.795 | 0.7957 ± 0.0017 | 1.909 | 2.403 | 0.348 | 8 | 300,000 |
| 30 | gru | context | residual | seq | 3 | 0.803 | 0.7844 ± 0.0034 | 1.700 | 2.014 | 0.442 | 8 | 300,000 |
| 30 | gru | context_direct | direct | seq | 3 | 0.673 | 0.6919 ± 0.0047 | 1.608 | 1.823 | 0.377 | 7 | 300,000 |
| 30 | lstm | context | residual | seq | 1 | 0.820 | 0.8107 ± 0.0000 | 1.724 | 2.045 | 0.467 | 8 | 300,000 |
| 30 | mlp | ais_only | residual | A | 3 | 0.778 | 0.7628 ± 0.0138 | 1.680 | 2.032 | 0.409 | 10 | 300,000 |
| 30 | mlp | ais_only_direct | direct | A | 3 | 0.633 | 0.6470 ± 0.0064 | 1.599 | 1.720 | 0.348 | 12 | 300,000 |
| 30 | mlp | context | residual | E | 3 | 0.950 | 0.8508 ± 0.0146 | 1.813 | 2.384 | 0.424 | 10 | 300,000 |
| 30 | mlp | context_direct | direct | E | 3 | 0.747 | 0.7333 ± 0.0033 | 1.856 | 2.147 | 0.339 | 4 | 300,000 |
| 30 | tcn | context | residual | seq | 3 | 0.790 | 0.7643 ± 0.0023 | 1.636 | 1.942 | 0.436 | 8 | 300,000 |
| 60 | gru | ais_only | residual | seq | 3 | 1.024 | 1.0770 ± 0.0167 | 2.692 | 3.564 | 0.592 | 8 | 300,000 |
| 60 | gru | ais_only_direct | direct | seq | 3 | 0.812 | 0.8531 ± 0.0066 | 2.394 | 2.820 | 0.470 | 6 | 300,000 |
| 60 | gru | context | residual | seq | 3 | 0.962 | 0.9735 ± 0.0062 | 2.281 | 2.670 | 0.643 | 8 | 300,000 |
| 60 | gru | context_direct | direct | seq | 3 | 0.773 | 0.8262 ± 0.0013 | 2.129 | 2.218 | 0.555 | 7 | 300,000 |
| 60 | lstm | context | residual | seq | 1 | 1.053 | 1.0925 ± 0.0000 | 2.438 | 2.948 | 0.731 | 8 | 300,000 |
| 60 | mlp | ais_only | residual | A | 3 | 0.990 | 0.9434 ± 0.0160 | 2.207 | 2.716 | 0.598 | 11 | 300,000 |
| 60 | mlp | ais_only_direct | direct | A | 3 | 0.709 | 0.7437 ± 0.0045 | 2.108 | 2.026 | 0.494 | 6 | 300,000 |
| 60 | mlp | context | residual | E | 3 | 1.219 | 1.1373 ± 0.0085 | 2.464 | 3.397 | 0.697 | 11 | 300,000 |
| 60 | mlp | context_direct | direct | E | 3 | 0.755 | 0.8383 ± 0.0262 | 2.175 | 2.225 | 0.568 | 6 | 300,000 |
| 60 | tcn | context | residual | seq | 3 | 0.976 | 1.0028 ± 0.0095 | 2.263 | 2.764 | 0.660 | 8 | 300,000 |

### Matched target-mode context comparison (context vs ais_only)

| Horizon (min) | Model | Target mode | ais_only July MAE (mean ± std) | context July MAE (mean ± std) | Context gain % | Seeds ais/ctx |
|---|---|---|---|---|---|---|
| 15 | gru | residual | 0.5964 ± 0.0043 | 0.3877 ± 0.0009 | 35.000 | 3/3 |
| 15 | gru | direct | 0.4732 ± 0.0035 | 0.3752 ± 0.0023 | 20.700 | 3/3 |
| 15 | mlp | residual | 0.3751 ± 0.0049 | 0.4224 ± 0.0048 | -12.600 | 3/3 |
| 15 | mlp | direct | 0.3352 ± 0.0007 | 0.4060 ± 0.0019 | -21.100 | 3/3 |
| 30 | gru | residual | 1.1354 ± 0.0142 | 0.7844 ± 0.0034 | 30.900 | 3/3 |
| 30 | gru | direct | 0.7957 ± 0.0017 | 0.6919 ± 0.0047 | 13.000 | 3/3 |
| 30 | mlp | residual | 0.7628 ± 0.0138 | 0.8508 ± 0.0146 | -11.500 | 3/3 |
| 30 | mlp | direct | 0.6470 ± 0.0064 | 0.7333 ± 0.0033 | -13.300 | 3/3 |
| 60 | gru | residual | 1.0770 ± 0.0167 | 0.9735 ± 0.0062 | 9.600 | 3/3 |
| 60 | gru | direct | 0.8531 ± 0.0066 | 0.8262 ± 0.0013 | 3.200 | 3/3 |
| 60 | mlp | residual | 0.9434 ± 0.0160 | 1.1373 ± 0.0085 | -20.600 | 3/3 |
| 60 | mlp | direct | 0.7437 ± 0.0045 | 0.8383 ± 0.0262 | -12.700 | 3/3 |

Context gain % = 100 * (1 - context_MAE / ais_only_MAE), matched on target mode and July rows; positive means context helps. This is the confound-free test of whether shiptype + harbour distance/territorial-waters context improves on AIS inputs alone.

### Direct future-position vs DR-residual target (matched features)

| Horizon (min) | Model | Feature side | Residual MAE (km) | Direct MAE (km) | Delta direct vs residual % |
|---|---|---|---|---|---|
| 15 | gru | ais_only | 0.5964 | 0.4732 | 20.700 |
| 15 | gru | context | 0.3877 | 0.3752 | 3.200 |
| 15 | mlp | ais_only | 0.3751 | 0.3352 | 10.600 |
| 15 | mlp | context | 0.4224 | 0.4060 | 3.900 |
| 30 | gru | ais_only | 1.1354 | 0.7957 | 29.900 |
| 30 | gru | context | 0.7844 | 0.6919 | 11.800 |
| 30 | mlp | ais_only | 0.7628 | 0.6470 | 15.200 |
| 30 | mlp | context | 0.8508 | 0.7333 | 13.800 |
| 60 | gru | ais_only | 1.0770 | 0.8531 | 20.800 |
| 60 | gru | context | 0.9735 | 0.8262 | 15.100 |
| 60 | mlp | ais_only | 0.9434 | 0.7437 | 21.200 |
| 60 | mlp | context | 1.1373 | 0.8383 | 26.300 |

Delta % = 100 * (1 - direct_MAE / residual_MAE); positive means the direct future-position target is better.

### Seed variance for repeated DL variants (July MAE km)

| Horizon (min) | Model | Variant | Target | Seed | July MAE | July moving MAE | Epochs | Seconds |
|---|---|---|---|---|---|---|---|---|
| 15 | gru | ais_only | residual | 42 | 0.600 | 1.754 | 8 | 3.500 |
| 15 | gru | ais_only | residual | 43 | 0.599 | 1.776 | 8 | 3.500 |
| 15 | gru | ais_only | residual | 44 | 0.590 | 1.751 | 8 | 3.500 |
| 15 | gru | ais_only_direct | direct | 42 | 0.472 | 1.367 | 8 | 3.600 |
| 15 | gru | ais_only_direct | direct | 43 | 0.478 | 1.381 | 8 | 3.600 |
| 15 | gru | ais_only_direct | direct | 44 | 0.469 | 1.373 | 8 | 3.700 |
| 15 | gru | context | residual | 42 | 0.389 | 1.027 | 8 | 4.000 |
| 15 | gru | context | residual | 43 | 0.387 | 1.034 | 8 | 4.100 |
| 15 | gru | context | residual | 44 | 0.387 | 1.028 | 8 | 3.900 |
| 15 | gru | context_direct | direct | 42 | 0.376 | 1.019 | 8 | 4.100 |
| 15 | gru | context_direct | direct | 43 | 0.372 | 1.013 | 8 | 4.000 |
| 15 | gru | context_direct | direct | 44 | 0.378 | 1.025 | 8 | 4.100 |
| 15 | mlp | ais_only | residual | 42 | 0.372 | 1.001 | 9 | 1.800 |
| 15 | mlp | ais_only | residual | 43 | 0.382 | 1.012 | 9 | 1.800 |
| 15 | mlp | ais_only | residual | 44 | 0.372 | 1.004 | 9 | 1.800 |
| 15 | mlp | ais_only_direct | direct | 42 | 0.335 | 0.910 | 14 | 2.700 |
| 15 | mlp | ais_only_direct | direct | 43 | 0.336 | 0.909 | 14 | 2.800 |
| 15 | mlp | ais_only_direct | direct | 44 | 0.335 | 0.907 | 14 | 2.800 |
| 15 | mlp | context | residual | 42 | 0.425 | 1.154 | 12 | 2.500 |
| 15 | mlp | context | residual | 43 | 0.416 | 1.133 | 12 | 2.500 |
| 15 | mlp | context | residual | 44 | 0.426 | 1.159 | 12 | 2.500 |
| 15 | mlp | context_direct | direct | 42 | 0.404 | 1.197 | 7 | 1.500 |
| 15 | mlp | context_direct | direct | 43 | 0.406 | 1.198 | 7 | 1.500 |
| 15 | mlp | context_direct | direct | 44 | 0.409 | 1.210 | 7 | 1.500 |
| 15 | tcn | context | residual | 42 | 0.386 | 1.025 | 8 | 4.200 |
| 15 | tcn | context | residual | 43 | 0.389 | 1.023 | 8 | 4.200 |
| 15 | tcn | context | residual | 44 | 0.376 | 1.010 | 8 | 4.400 |
| 30 | gru | ais_only | residual | 42 | 1.116 | 3.438 | 6 | 2.800 |
| 30 | gru | ais_only | residual | 43 | 1.150 | 3.507 | 6 | 2.900 |
| 30 | gru | ais_only | residual | 44 | 1.140 | 3.532 | 6 | 2.900 |
| 30 | gru | ais_only_direct | direct | 42 | 0.798 | 2.411 | 8 | 3.900 |
| 30 | gru | ais_only_direct | direct | 43 | 0.794 | 2.403 | 8 | 4.000 |
| 30 | gru | ais_only_direct | direct | 44 | 0.795 | 2.395 | 8 | 4.000 |
| 30 | gru | context | residual | 42 | 0.788 | 2.005 | 8 | 4.400 |
| 30 | gru | context | residual | 43 | 0.780 | 2.016 | 8 | 4.400 |
| 30 | gru | context | residual | 44 | 0.785 | 2.021 | 8 | 4.500 |
| 30 | gru | context_direct | direct | 42 | 0.687 | 1.809 | 7 | 4.100 |
| 30 | gru | context_direct | direct | 43 | 0.698 | 1.833 | 7 | 4.200 |
| 30 | gru | context_direct | direct | 44 | 0.691 | 1.827 | 7 | 4.400 |
| 30 | mlp | ais_only | residual | 42 | 0.763 | 2.038 | 10 | 2.300 |
| 30 | mlp | ais_only | residual | 43 | 0.779 | 2.047 | 10 | 2.300 |
| 30 | mlp | ais_only | residual | 44 | 0.746 | 2.011 | 10 | 2.300 |
| 30 | mlp | ais_only_direct | direct | 42 | 0.638 | 1.705 | 12 | 2.700 |
| 30 | mlp | ais_only_direct | direct | 43 | 0.650 | 1.733 | 12 | 2.700 |
| 30 | mlp | ais_only_direct | direct | 44 | 0.653 | 1.720 | 12 | 2.700 |
| 30 | mlp | context | residual | 42 | 0.869 | 2.406 | 10 | 2.300 |
| 30 | mlp | context | residual | 43 | 0.850 | 2.362 | 10 | 2.400 |
| 30 | mlp | context | residual | 44 | 0.834 | 2.383 | 10 | 2.400 |
| 30 | mlp | context_direct | direct | 42 | 0.736 | 2.134 | 4 | 0.900 |
| 30 | mlp | context_direct | direct | 43 | 0.729 | 2.141 | 4 | 0.900 |
| 30 | mlp | context_direct | direct | 44 | 0.736 | 2.166 | 4 | 0.900 |
| 30 | tcn | context | residual | 42 | 0.761 | 1.942 | 8 | 5.700 |
| 30 | tcn | context | residual | 43 | 0.767 | 1.960 | 8 | 5.600 |
| 30 | tcn | context | residual | 44 | 0.765 | 1.925 | 8 | 5.500 |
| 60 | gru | ais_only | residual | 42 | 1.056 | 3.479 | 8 | 3.900 |
| 60 | gru | ais_only | residual | 43 | 1.097 | 3.646 | 8 | 4.000 |
| 60 | gru | ais_only | residual | 44 | 1.078 | 3.566 | 8 | 4.100 |
| 60 | gru | ais_only_direct | direct | 42 | 0.863 | 2.848 | 6 | 3.100 |
| 60 | gru | ais_only_direct | direct | 43 | 0.848 | 2.803 | 6 | 3.400 |
| 60 | gru | ais_only_direct | direct | 44 | 0.848 | 2.808 | 6 | 3.400 |
| 60 | gru | context | residual | 42 | 0.981 | 2.701 | 8 | 4.800 |
| 60 | gru | context | residual | 43 | 0.974 | 2.639 | 8 | 5.300 |
| 60 | gru | context | residual | 44 | 0.966 | 2.669 | 8 | 4.800 |
| 60 | gru | context_direct | direct | 42 | 0.828 | 2.210 | 7 | 5.000 |
| 60 | gru | context_direct | direct | 43 | 0.826 | 2.224 | 7 | 4.600 |
| 60 | gru | context_direct | direct | 44 | 0.825 | 2.220 | 7 | 4.600 |
| 60 | mlp | ais_only | residual | 42 | 0.941 | 2.679 | 11 | 2.600 |
| 60 | mlp | ais_only | residual | 43 | 0.964 | 2.778 | 11 | 2.600 |
| 60 | mlp | ais_only | residual | 44 | 0.925 | 2.689 | 11 | 2.600 |
| 60 | mlp | ais_only_direct | direct | 42 | 0.738 | 2.029 | 6 | 1.400 |
| 60 | mlp | ais_only_direct | direct | 43 | 0.749 | 2.020 | 6 | 1.400 |
| 60 | mlp | ais_only_direct | direct | 44 | 0.745 | 2.030 | 6 | 1.400 |
| 60 | mlp | context | residual | 42 | 1.141 | 3.386 | 11 | 2.600 |
| 60 | mlp | context | residual | 43 | 1.145 | 3.494 | 11 | 2.600 |
| 60 | mlp | context | residual | 44 | 1.125 | 3.311 | 11 | 2.600 |
| 60 | mlp | context_direct | direct | 42 | 0.823 | 2.210 | 6 | 1.500 |
| 60 | mlp | context_direct | direct | 43 | 0.817 | 2.173 | 6 | 1.400 |
| 60 | mlp | context_direct | direct | 44 | 0.875 | 2.292 | 6 | 1.400 |
| 60 | tcn | context | residual | 42 | 1.016 | 2.811 | 8 | 5.900 |
| 60 | tcn | context | residual | 43 | 0.997 | 2.768 | 8 | 5.900 |
| 60 | tcn | context | residual | 44 | 0.996 | 2.712 | 8 | 5.900 |

### Paired bootstrap: best DL model vs tabular references (moving July rows)

Best DL per horizon = lowest June validation MAE among DL variants; paired with the best tabular set-A model by June validation and with the June-selected tabular winner on identical July rows (150k cap). Bootstrap uses the matched seed-42 DL prediction table (2000 vessel resamples, seed 42); delta = tabular error - DL error, so a positive delta means the DL model is better. Moving rows have speed > 0.5 kn; the July MAE column shows the mean across seeds with seed 42 in parentheses.

| Horizon (min) | Best DL (June val) | DL June val | DL July MAE mean (seed42) | Tabular set-A ref (July MAE) | DL vs set-A moving delta [CI] verdict | June tabular winner | DL vs winner moving delta [CI] verdict | DL vs set-A all-rows delta verdict |
|---|---|---|---|---|---|---|---|---|
| 15 | mlp/ais_only_direct (direct) | 0.369 | 0.3352 (0.3348) | lightgbm set A (0.3726) | -0.0152 [-0.0496, +0.0208] no clear gain | lightgbm set B | -0.0551 [-0.0947, -0.0140] tabular better | +0.0378 DL better |
| 30 | mlp/ais_only_direct (direct) | 0.633 | 0.6470 (0.6381) | lightgbm set A (0.7863) | +0.0527 [-0.0423, +0.1733] no clear gain | lightgbm set B | -0.0328 [-0.1248, +0.0705] no clear gain | +0.1481 DL better |
| 60 | mlp/ais_only_direct (direct) | 0.709 | 0.7437 (0.7378) | lightgbm set A (1.0135) | +0.7073 [+0.2446, +1.3835] DL better | lightgbm set A (same) | +0.7073 [+0.2446, +1.3835] DL better | +0.2757 DL better |

## 8. Movement-event start classification

GAP: No GAP_START annotations exist in the corpus (only GAP_END); the GAP class is dropped.

Annotation census: CHANGE_IN_SPEED_START 536,930, CHANGE_IN_SPEED_END 535,508, STOP_START 407,435, STOP_END 392,549, SLOW_MOTION_START 70,142, SLOW_MOTION_END 68,997, GAP_END 32,469.

Counts: {'train_full': 944994, 'test_full': 482206, 'tune_train': 150000, 'tune_val': 150000, 'train': 250000, 'test': 150000}. Thresholds tuned on June validation (May-trained model), final May+June models tested on July only once.

| Class | Model | Prevalence | Threshold | Precision | Recall | F1 | PR-AUC | PR-AUC baseline | F1@0.5 |
|---|---|---|---|---|---|---|---|---|---|
| STOP | always_no | 0.340 | - | 0.000 | 0.000 | 0.000 | 0.340 | 0.340 | - |
| CHANGE_IN_SPEED | always_no | 0.427 | - | 0.000 | 0.000 | 0.000 | 0.427 | 0.427 | - |
| SLOW_MOTION | always_no | 0.121 | - | 0.000 | 0.000 | 0.000 | 0.121 | 0.121 | - |
| STOP | logreg | 0.340 | 0.384 | 0.403 | 0.932 | 0.563 | 0.431 | 0.340 | 0.556 |
| STOP | rf | 0.340 | 0.495 | 0.562 | 0.744 | 0.640 | 0.650 | 0.340 | 0.639 |
| STOP | lgbm | 0.340 | 0.461 | 0.612 | 0.785 | 0.688 | 0.758 | 0.340 | 0.688 |
| CHANGE_IN_SPEED | logreg | 0.427 | 0.405 | 0.476 | 0.945 | 0.634 | 0.558 | 0.427 | 0.622 |
| CHANGE_IN_SPEED | rf | 0.427 | 0.424 | 0.600 | 0.778 | 0.677 | 0.716 | 0.427 | 0.665 |
| CHANGE_IN_SPEED | lgbm | 0.427 | 0.346 | 0.604 | 0.851 | 0.706 | 0.782 | 0.427 | 0.703 |
| SLOW_MOTION | logreg | 0.121 | 0.594 | 0.306 | 0.577 | 0.400 | 0.267 | 0.121 | 0.392 |
| SLOW_MOTION | rf | 0.121 | 0.804 | 0.604 | 0.700 | 0.649 | 0.666 | 0.121 | 0.595 |
| SLOW_MOTION | lgbm | 0.121 | 0.729 | 0.659 | 0.682 | 0.670 | 0.719 | 0.121 | 0.646 |

Macro-F1 by model: {'always_no': 0.0, 'logreg': 0.5322, 'rf': 0.6553, 'lgbm': 0.6881}. Always-no baseline scores F1 = 0 and PR-AUC = prevalence.

Best learned model per class by PR-AUC: STOP: lgbm (0.7577 vs prev 0.3404), CHANGE_IN_SPEED: lgbm (0.7825 vs prev 0.4265), SLOW_MOTION: lgbm (0.7187 vs prev 0.1210).

Universe: every cleaned dynamic message; label = class start in the next 600 s; classifiers: Spark LR, Spark RF and LightGBM (inverse-prevalence class weights) plus always-no baseline; thresholds tuned on June validation, May+June final models, July test. No GAP_START annotations exist in the corpus (only GAP_END); the GAP class is dropped. Best ranking lift: SLOW_MOTION/lgbm PR-AUC 0.7187 vs prevalence 0.1210 (+0.5977). Synopses labels are algorithmic annotations derived from the trajectory, so predictability from the 10-minute pre-event kinematic window is expected and should not be read as human-annotated event semantics; the label join is index-preserving merge_asof on (vessel_id, t).

## 9. Anomalies and stop-point clustering (July test)

- **Scored prediction model**: set E, p3600 (lightgbm, July test; July MAE 1.2235 km) (150,000 July messages)
- **Top error tail**: 2,000 messages with error >= 9.33 km

| Detector | Params | Flagged | Overlap with tail | Share of tail % | Enrichment x |
|---|---|---|---|---|---|
| isolation_forest | {'n_estimators': 200, 'contamination': 0.005, 'random_state': 42, 'features': ['speed', 'dlat', 'dlon', 'dt_prev', 'dspeed', 'dcourse', 'dist_nearest_harbour_km', 'msg_idx']} | 750 | 290 | 14.500 | 29.000 |
| local_outlier_factor | {'n_neighbors': 20, 'contamination': 0.005, 'novelty': False, 'metric': 'euclidean', 'features': ['speed', 'dlat', 'dlon', 'dt_prev', 'dspeed', 'dcourse', 'dist_nearest_harbour_km', 'msg_idx']} | 750 | 268 | 13.400 | 26.800 |

IF vs LOF overlap: 105 rows (7.5% Jaccard).
- **Selected unsupervised detector**: isolation_forest
- **Reasoning**: Isolation Forest (200 trees, contamination=0.005) has the higher enrichment over the top-2000 prediction-error tail (29.0x vs LOF 26.8x) on the same 8 kinematic/context features and was selected as the unsupervised flagger. LOF (k=20) is reported as the second detector; the two methods overlap on 105 rows (7.5% Jaccard). The error tail is a supervised-proxy ranking from the best p3600 trajectory model; neither unsupervised detector sees future positions.
- **Top-30 plausibility**: 0 with implied speed > 60 kn, 25 within 3 km of a harbour, 30 moving; IF flags 3/30, LOF flags 12/30
- **Stop points (speed < 0.5 kn)**: 124,611; K-means on standardized lat/lon, silhouette by k: {'4': 0.5969, '6': 0.6181, '8': 0.6584, '12': 0.6878, '16': 0.7231}; best k = 16 (silhouette 0.7231)

Five worst-ranked cases for hand inspection (full table of 30 in `reports/anomalies.json`):

| Time (UTC) | Vessel | Type | Speed (kn) | Error (km) | Moved (km) | Implied (kn) | dt_prev (s) | Harbour km | IF | LOF |
|---|---|---|---|---|---|---|---|---|---|---|
| 07-05 05:27 | a5bc8a26b0be | 37.000 | 60.000 | 46.230 | 0.288 | 6.073 | 10.000 | 0.346 | no | no |
| 07-06 10:33 | bfca0e846b6d | 60.000 | 60.000 | 42.902 | 25.651 | 0.000 | 3.000 | 1.259 | no | no |
| 07-05 05:24 | a5bc8a26b0be | 37.000 | 60.000 | 42.444 | 0.611 | 4.105 | 10.000 | 0.637 | no | no |
| 07-05 04:02 | a5bc8a26b0be | 37.000 | 60.000 | 35.406 | 3.781 | 5.475 | 11.000 | 3.646 | no | no |
| 07-06 08:30 | 96e29c6d6171 | -1.000 | 60.000 | 34.681 | 0.004 | 0.000 | 10.000 | 1.938 | no | yes |

## 10. Spark vs DuckDB workload scaling

Workload: Parquet scan on clean AIS messages: count (full scan), filter (COUNT(*) WHERE speed > 5.0 AND lat > 37.8) and groupby (vessel_id, month -> COUNT(*), AVG(speed)). Same SQL semantics in DuckDB and Spark SQL; wall time includes execution and result collection.

### DuckDB threads (median of 3 reps, seconds)

| Rows | Cores/threads | count (s) | filter (s) | groupby (s) |
|---|---|---|---|---|
| 250,000 | 1 | 0.001 | 0.008 | 0.010 |
| 250,000 | 2 | 0.001 | 0.004 | 0.007 |
| 250,000 | 4 | 0.000 | 0.004 | 0.004 |
| 250,000 | 8 | 0.001 | 0.004 | 0.004 |
| 500,000 | 1 | 0.001 | 0.010 | 0.017 |
| 500,000 | 2 | 0.001 | 0.007 | 0.009 |
| 500,000 | 4 | 0.000 | 0.003 | 0.004 |
| 500,000 | 8 | 0.000 | 0.004 | 0.004 |
| 1,427,200 | 1 | 0.001 | 0.031 | 0.054 |
| 1,427,200 | 2 | 0.001 | 0.015 | 0.020 |
| 1,427,200 | 4 | 0.000 | 0.013 | 0.021 |
| 1,427,200 | 8 | 0.000 | 0.012 | 0.021 |

### Spark local[N] (median of 3 reps, seconds)

| Rows | Cores/threads | count (s) | filter (s) | groupby (s) |
|---|---|---|---|---|
| 250,000 | 1 | 0.117 | 0.144 | 0.187 |
| 250,000 | 2 | 0.066 | 0.075 | 0.123 |
| 250,000 | 4 | 0.046 | 0.066 | 0.101 |
| 250,000 | 8 | 0.054 | 0.056 | 0.105 |
| 500,000 | 1 | 0.068 | 0.116 | 0.157 |
| 500,000 | 2 | 0.067 | 0.081 | 0.117 |
| 500,000 | 4 | 0.047 | 0.063 | 0.097 |
| 500,000 | 8 | 0.065 | 0.070 | 0.105 |
| 1,427,200 | 1 | 0.077 | 0.113 | 0.263 |
| 1,427,200 | 2 | 0.053 | 0.092 | 0.205 |
| 1,427,200 | 4 | 0.052 | 0.082 | 0.197 |
| 1,427,200 | 8 | 0.061 | 0.082 | 0.201 |

Spark session startup overhead (excluded from query times): local[1]: 4.39s, local[2]: 0.04s, local[4]: 0.04s, local[8]: 0.04s.

Wall time = query execution + result collection, median of 3 repetitions after an untimed warm-up; Parquet subset creation and engine/session startup excluded (Spark session startup reported separately in session_start_seconds). Both engines read the same fixed-row Parquet files from OS page cache; Spark runs sequentially at local[1/2/4/8] with 16 shuffle partitions and 2g driver, DuckDB with threads=1/2/4/8; measured on a 14 GB shared laptop.

## 11. Context-group discussion: does each group help or hurt?

Additive sets isolate one group at a time: B vs A = vessel type (shiptype), C vs A = geography (harbour distance, territorial waters), D vs A = weather (7 GFS fields), E vs A = all context together. Each cell is the July MAE change vs A, `100 * (1 - MAE_group / MAE_A)` (positive = group reduces error, negative = group hurts), shown as all-rows / moving vessels.

| Horizon (min) | Family | A MAE (km) | Vessel +shiptype B (all/moving) | Geography +C (all/moving) | Weather +D (all/moving) | All context E (all/moving) |
|---|---|---|---|---|---|---|
| 15 | LightGBM | 0.3726 | +0.6% / +4.5% | +0.9% / +1.3% | -7.7% / -5.3% | -1.5% / +1.1% |
| 30 | LightGBM | 0.7863 | +2.5% / +4.9% | +0.2% / +0.6% | -15.4% / -7.6% | -11.4% / +0.1% |
| 60 | LightGBM | 1.0135 | -4.4% / +2.1% | -5.4% / +2.4% | -22.9% / -6.3% | -20.7% / -2.6% |
| 15 | Ridge | 0.8699 | -0.4% / +0.1% | -0.0% / +0.0% | -20.4% / -0.0% | -20.3% / -0.0% |
| 30 | Ridge | 1.7270 | -0.4% / +0.1% | -0.5% / -0.1% | -24.1% / -1.6% | -24.1% / -2.0% |
| 60 | Ridge | 2.5629 | -0.5% / +0.2% | -1.4% / -0.1% | -36.6% / -0.1% | -33.8% / -0.5% |
| 15 | HistGB | 0.3800 | +0.3% / +3.9% | -1.7% / +0.1% | -11.6% / -5.3% | -4.9% / -0.7% |
| 30 | HistGB | 0.8175 | -0.6% / +3.8% | -3.4% / +0.7% | -18.0% / -5.8% | -23.6% / +2.7% |
| 60 | HistGB | 1.0343 | -9.2% / -1.1% | -8.1% / -0.2% | -24.9% / -8.4% | -27.4% / -5.0% |
| 15 | Spark GBT | 0.5661 | -1.7% / -0.3% | +9.2% / +14.2% | +0.7% / -0.1% | +10.6% / +16.6% |
| 30 | Spark GBT | 0.9974 | -14.8% / -19.1% | -2.1% / -0.9% | -4.4% / -2.9% | -0.2% / +1.1% |
| 60 | Spark GBT | 1.3624 | +1.8% / +2.9% | +2.8% / +4.2% | -0.1% / +1.1% | +3.8% / +8.3% |

- **Vessel type (+shiptype, B vs A)** — mean change vs A over horizons: LightGBM: all-rows -0.4%, moving +3.8%; Ridge: all-rows -0.4%, moving +0.1%; HistGB: all-rows -3.2%, moving +2.2%; Spark GBT: all-rows -4.9%, moving -5.5%. Largest all-row gain: LightGBM 30 min (+2.5% all rows, +4.9% moving).
- **Geography (harbour distance + territorial waters, C vs A)** — mean change vs A over horizons: LightGBM: all-rows -1.4%, moving +1.4%; Ridge: all-rows -0.6%, moving -0.1%; HistGB: all-rows -4.4%, moving +0.2%; Spark GBT: all-rows +3.3%, moving +5.8%. Largest all-row gain: Spark GBT 15 min (+9.2% all rows, +14.2% moving).
- **Weather (tmp_c, wind, rh, prmsl, apcp, D vs A)** — mean change vs A over horizons: LightGBM: all-rows -15.3%, moving -6.4%; Ridge: all-rows -27.1%, moving -0.6%; HistGB: all-rows -18.1%, moving -6.5%; Spark GBT: all-rows -1.2%, moving -0.6%. Largest all-row gain: Spark GBT 15 min (+0.7% all rows, -0.1% moving).
- **All context (E vs A)** — mean change vs A over horizons: LightGBM: all-rows -11.2%, moving -0.4%; Ridge: all-rows -26.1%, moving -0.8%; HistGB: all-rows -18.7%, moving -1.0%; Spark GBT: all-rows +4.8%, moving +8.7%. Largest all-row gain: Spark GBT 15 min (+10.6% all rows, +16.6% moving).

How to read this: a positive mean means the single added group helps on average across horizons for that family; a negative mean means it hurts. Moving-vessel deltas describe ships under way, while all-row deltas are dominated by berthed messages (about 73% of rows), where weather/geography features perturb already small near-zero-error predictions. The paired A-vs-E bootstrap in section 6 is the confirmatory test for the all-context contrast.

## 12. Conclusions

- **15 min moving**: stay 3.353 km, DR 2.715 km; LightGBM A 0.895 km (-67.0% vs DR), E 0.885 km (-67.4% vs DR); E vs A +1.1%.
- **30 min moving**: stay 4.444 km, DR 7.328 km; LightGBM A 1.758 km (-76.0% vs DR), E 1.755 km (-76.0% vs DR); E vs A +0.1%.
- **60 min moving**: stay 4.095 km, DR 16.762 km; LightGBM A 2.736 km (-83.7% vs DR), E 2.806 km (-83.3% vs DR); E vs A -2.6%.
- **15 min validation selection**: mlp/ais_only_direct (direct) had the lowest June validation MAE (0.3693 km); July MAE 0.3352 km, moving 0.9085 km.
- **15 min July best overall**: mlp ais_only_direct (direct) at 0.3352 km MAE (moving 0.9085 km).
- **30 min validation selection**: mlp/ais_only_direct (direct) had the lowest June validation MAE (0.6329 km); July MAE 0.6470 km, moving 1.7195 km.
- **30 min July best overall**: mlp ais_only_direct (direct) at 0.6470 km MAE (moving 1.7195 km).
- **60 min validation selection**: mlp/ais_only_direct (direct) had the lowest June validation MAE (0.7087 km); July MAE 0.7437 km, moving 2.0262 km.
- **60 min July best overall**: mlp ais_only_direct (direct) at 0.7437 km MAE (moving 2.0262 km).
- **LightGBM 15 min E vs A**: all-row MAE 0.3726 -> 0.3783 km (-1.5%), moving 0.8946 -> 0.8848 km (+1.1%).
- **LightGBM 30 min E vs A**: all-row MAE 0.7863 -> 0.8761 km (-11.4%), moving 1.7577 -> 1.7553 km (+0.1%).
- **LightGBM 60 min E vs A**: all-row MAE 1.0135 -> 1.2235 km (-20.7%), moving 2.7358 -> 2.8062 km (-2.6%).
- **Ridge 15 min E vs A**: all-row MAE 0.8699 -> 1.0461 km (-20.3%), moving 2.1702 -> 2.1703 km (-0.0%).
- **Ridge 30 min E vs A**: all-row MAE 1.7270 -> 2.1436 km (-24.1%), moving 4.7336 -> 4.8277 km (-2.0%).
- **Ridge 60 min E vs A**: all-row MAE 2.5629 -> 3.4293 km (-33.8%), moving 8.7312 -> 8.7718 km (-0.5%).
- **HistGB 15 min E vs A**: all-row MAE 0.3800 -> 0.3988 km (-4.9%), moving 0.9152 -> 0.9212 km (-0.7%).
- **HistGB 30 min E vs A**: all-row MAE 0.8175 -> 1.0102 km (-23.6%), moving 1.8546 -> 1.8051 km (+2.7%).
- **HistGB 60 min E vs A**: all-row MAE 1.0343 -> 1.3182 km (-27.4%), moving 2.7465 -> 2.8826 km (-5.0%).
- **Spark GBT 15 min E vs A**: all-row MAE 0.5661 -> 0.5060 km (+10.6%), moving 1.7383 -> 1.4495 km (+16.6%).
- **Spark GBT 30 min E vs A**: all-row MAE 0.9974 -> 0.9989 km (-0.2%), moving 3.2627 -> 3.2279 km (+1.1%).
- **Spark GBT 60 min E vs A**: all-row MAE 1.3624 -> 1.3105 km (+3.8%), moving 5.8882 -> 5.3999 km (+8.3%).
- **Bootstrap 15 min (LightGBM A vs E)**: moving verdict **no clear gain** (delta +0.0098 km, 95% CI [-0.0095, +0.0270]); all rows **no clear gain** (delta -0.0056 km).
- **Bootstrap 30 min (LightGBM A vs E)**: moving verdict **no clear gain** (delta +0.0024 km, 95% CI [-0.0597, +0.0512]); all rows **A better** (delta -0.0898 km).
- **Bootstrap 60 min (LightGBM A vs E)**: moving verdict **no clear gain** (delta -0.0704 km, 95% CI [-0.2001, +0.0506]); all rows **A better** (delta -0.2100 km).
- **GRU 15 min (residual, matched)**: ais_only 0.5964 ± 0.0043 km vs context 0.3877 ± 0.0009 km -> context gain +35.0% (3 seeds).
- **GRU 15 min (direct, matched)**: ais_only 0.4732 ± 0.0035 km vs context 0.3752 ± 0.0023 km -> context gain +20.7% (3 seeds).
- **GRU 15 min direct vs residual (ais_only)**: residual 0.5964 km vs direct 0.4732 km (+20.7% direct vs residual).
- **GRU 15 min direct vs residual (context)**: residual 0.3877 km vs direct 0.3752 km (+3.2% direct vs residual).
- **MLP 15 min (residual, matched)**: ais_only 0.3751 ± 0.0049 km vs context 0.4224 ± 0.0048 km -> context gain -12.6% (3 seeds).
- **MLP 15 min (direct, matched)**: ais_only 0.3352 ± 0.0007 km vs context 0.4060 ± 0.0019 km -> context gain -21.1% (3 seeds).
- **MLP 15 min direct vs residual (ais_only)**: residual 0.3751 km vs direct 0.3352 km (+10.6% direct vs residual).
- **MLP 15 min direct vs residual (context)**: residual 0.4224 km vs direct 0.4060 km (+3.9% direct vs residual).
- **Alternative sequence archs 15 min**: LSTM context 0.3962 km, TCN context 0.3841 km (GRU context 0.3877 km).
- **GRU 30 min (residual, matched)**: ais_only 1.1354 ± 0.0142 km vs context 0.7844 ± 0.0034 km -> context gain +30.9% (3 seeds).
- **GRU 30 min (direct, matched)**: ais_only 0.7957 ± 0.0017 km vs context 0.6919 ± 0.0047 km -> context gain +13.0% (3 seeds).
- **GRU 30 min direct vs residual (ais_only)**: residual 1.1354 km vs direct 0.7957 km (+29.9% direct vs residual).
- **GRU 30 min direct vs residual (context)**: residual 0.7844 km vs direct 0.6919 km (+11.8% direct vs residual).
- **MLP 30 min (residual, matched)**: ais_only 0.7628 ± 0.0138 km vs context 0.8508 ± 0.0146 km -> context gain -11.5% (3 seeds).
- **MLP 30 min (direct, matched)**: ais_only 0.6470 ± 0.0064 km vs context 0.7333 ± 0.0033 km -> context gain -13.3% (3 seeds).
- **MLP 30 min direct vs residual (ais_only)**: residual 0.7628 km vs direct 0.6470 km (+15.2% direct vs residual).
- **MLP 30 min direct vs residual (context)**: residual 0.8508 km vs direct 0.7333 km (+13.8% direct vs residual).
- **Alternative sequence archs 30 min**: LSTM context 0.8107 km, TCN context 0.7643 km (GRU context 0.7844 km).
- **GRU 60 min (residual, matched)**: ais_only 1.0770 ± 0.0167 km vs context 0.9735 ± 0.0062 km -> context gain +9.6% (3 seeds).
- **GRU 60 min (direct, matched)**: ais_only 0.8531 ± 0.0066 km vs context 0.8262 ± 0.0013 km -> context gain +3.2% (3 seeds).
- **GRU 60 min direct vs residual (ais_only)**: residual 1.0770 km vs direct 0.8531 km (+20.8% direct vs residual).
- **GRU 60 min direct vs residual (context)**: residual 0.9735 km vs direct 0.8262 km (+15.1% direct vs residual).
- **MLP 60 min (residual, matched)**: ais_only 0.9434 ± 0.0160 km vs context 1.1373 ± 0.0085 km -> context gain -20.6% (3 seeds).
- **MLP 60 min (direct, matched)**: ais_only 0.7437 ± 0.0045 km vs context 0.8383 ± 0.0262 km -> context gain -12.7% (3 seeds).
- **MLP 60 min direct vs residual (ais_only)**: residual 0.9434 km vs direct 0.7437 km (+21.2% direct vs residual).
- **MLP 60 min direct vs residual (context)**: residual 1.1373 km vs direct 0.8383 km (+26.3% direct vs residual).
- **Alternative sequence archs 60 min**: LSTM context 1.0925 km, TCN context 1.0028 km (GRU context 0.9735 km).
- **DL vs tabular bootstrap 15 min**: best DL mlp/ais_only_direct (direct) July 0.3352 km vs lightgbm set A 0.3726 km: moving delta -0.0152 km [-0.0496, +0.0208] -> **no clear gain**; all rows **DL better** (delta +0.0378 km). vs June tabular winner: lightgbm set B -> moving **tabular better**.
- **DL vs tabular bootstrap 30 min**: best DL mlp/ais_only_direct (direct) July 0.6470 km vs lightgbm set A 0.7863 km: moving delta +0.0527 km [-0.0423, +0.1733] -> **no clear gain**; all rows **DL better** (delta +0.1481 km). vs June tabular winner: lightgbm set B -> moving **no clear gain**.
- **DL vs tabular bootstrap 60 min**: best DL mlp/ais_only_direct (direct) July 0.7437 km vs lightgbm set A 1.0135 km: moving delta +0.7073 km [+0.2446, +1.3835] -> **DL better**; all rows **DL better** (delta +0.2757 km). vs June tabular winner: same model -> moving **DL better**.
- **Events**: best PR-AUC lift over prevalence is +0.5977 across 9 learned model/class combinations; macro-F1 {'always_no': 0.0, 'logreg': 0.5322, 'rf': 0.6553, 'lgbm': 0.6881}. Some ranking lift over prevalence is present; see table.
- **Anomalies**: isolation_forest: enrichment 29.0x, 14.5% of tail; local_outlier_factor: enrichment 26.8x, 13.4% of tail; selected detector isolation_forest. Best stop-cluster k=16 (silhouette 0.7231).
- **Scaling (1,427,200 rows, 8 threads/local[8])**: DuckDB count/filter/groupby = 0.0004/0.0119/0.0207 s; Spark = 0.0615/0.0816/0.2013 s (Spark session startup excluded and reported separately).

