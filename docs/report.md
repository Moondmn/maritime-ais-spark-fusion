# Scalable Maritime Data Fusion & Vessel Trajectory Prediction — v2 Report (`full_16m`)

*Generated automatically by `src/ais/report_v2.py` from frozen JSON artifacts under `reports/`.*

## Executive Overview

- **Profile:** `full_16m` (16/16 months processed)
- **Raw AIS → Cleaned → 3-min Resampled:** 131,202,282 → 79,111,204 → 15,535,476 rows (8.45× compression, 3303.23 MB ZSTD Parquet)
- **Static Vessel Registry:** 6,228 unique vessels (corrected from v1 doc typo)
- **All ETL Invariants Passed:** `True`

## Generated Figures

![v2-etl-monthly.png](figures/v2-etl-monthly.png)

![v2-ablation.png](figures/v2-ablation.png)

![v2-model-comparison.png](figures/v2-model-comparison.png)

![v2-feature-importance.png](figures/v2-feature-importance.png)

![v2-bootstrap.png](figures/v2-bootstrap.png)

![v2-subgroups.png](figures/v2-subgroups.png)

![v2-regime-heatmap.png](figures/v2-regime-heatmap.png)

![v2-events-pr-auc.png](figures/v2-events-pr-auc.png)

![v2-scaling.png](figures/v2-scaling.png)

![v2-v1-vs-v2.png](figures/v2-v1-vs-v2.png)

---

# Piraeus AIS v2 Modeling Summary (`full_16m`)

Generated: 2026-12-20T15:21:48Z

**Primary Metric:** Underway vessels (`speed > 0.5 kn`) Haversine MAE (km) on untouched uniform non-overlapping test windows (3-min grid, 10-step / 30-min history, unified DR-residual target).

## 1. Baselines

| Horizon | Method | Underway MAE (km) | All MAE (km) | Berthed MAE (km) | n (underway) |
|---|---|---:|---:|---:|---:|
| p900 (15m) | stay | 2.3340 | 0.2305 | 0.0418 | 26,929 |
| p900 (15m) | dr | 1.4808 | 0.1691 | 0.0514 | 26,929 |
| p1800 (30m) | stay | 3.2386 | 0.3320 | 0.1059 | 23,026 |
| p1800 (30m) | dr | 3.5167 | 0.3716 | 0.1269 | 23,026 |
| p3600 (60m) | stay | 3.2078 | 0.3628 | 0.1811 | 18,406 |
| p3600 (60m) | dr | 7.9825 | 0.6918 | 0.2260 | 18,406 |

## 2. LightGBM L1 Ablation (A..E_nowx)

| Horizon | Set | Underway MAE | All MAE | Berthed MAE | RMSE | Val Underway |
|---|---|---:|---:|---:|---:|---:|
| p900 | A | 0.7197 | 0.0983 | 0.0425 | 0.4442 | 0.7504 |
| p900 | A_T | 0.7110 | 0.0971 | 0.0421 | 0.4411 | 0.7438 |
| p900 | B | 0.6746 | 0.0948 | 0.0428 | 0.4207 | 0.7079 |
| p900 | C | 0.7081 | 0.0977 | 0.0430 | 0.4399 | 0.7425 |
| p900 | D | 0.7230 | 0.0988 | 0.0428 | 0.4463 | 0.7509 |
| p900 | E_nowx | 0.6727 | 0.0953 | 0.0435 | 0.4193 | 0.7046 |
| p900 | E | 0.6740 | 0.0949 | 0.0429 | 0.4203 | 0.7028 |
| p1800 | A | 1.3937 | 0.1917 | 0.0982 | 0.9058 | 1.4528 |
| p1800 | A_T | 1.3808 | 0.1902 | 0.0976 | 0.9012 | 1.4437 |
| p1800 | B | 1.3091 | 0.1868 | 0.0995 | 0.8731 | 1.3556 |
| p1800 | C | 1.3867 | 0.1914 | 0.0984 | 0.9051 | 1.4450 |
| p1800 | D | 1.4089 | 0.1932 | 0.0987 | 0.9086 | 1.4534 |
| p1800 | E_nowx | 1.2986 | 0.1871 | 0.1007 | 0.8699 | 1.3472 |
| p1800 | E | 1.3045 | 0.1866 | 0.0996 | 0.8720 | 1.3464 |
| p3600 | A | 2.0163 | 0.2870 | 0.1765 | 1.3918 | 2.0720 |
| p3600 | A_T | 1.9871 | 0.2848 | 0.1760 | 1.3899 | 2.0549 |
| p3600 | B | 1.8979 | 0.2818 | 0.1786 | 1.3575 | 1.9465 |
| p3600 | C | 2.0095 | 0.2892 | 0.1793 | 1.3916 | 2.0776 |
| p3600 | D | 2.0389 | 0.2896 | 0.1778 | 1.3982 | 2.0293 |
| p3600 | E_nowx | 1.8868 | 0.2837 | 0.1813 | 1.3533 | 1.9443 |
| p3600 | E | 1.8989 | 0.2844 | 0.1813 | 1.3559 | 1.9240 |

## 3. Spark MLlib GBTRegressor (A vs E)

| Horizon | Set | Underway MAE | All MAE | Berthed MAE | n_train |
|---|---|---:|---:|---:|---:|
| p900 | A | 1.0178 | 0.1876 | 0.1132 | 250,000 |
| p900 | E | 1.0341 | 0.1887 | 0.1129 | 250,000 |
| p1800 | A | 2.2000 | 0.3273 | 0.1816 | 250,000 |
| p1800 | E | 2.1586 | 0.3044 | 0.1602 | 250,000 |
| p3600 | A | 3.5961 | 0.4542 | 0.2535 | 250,000 |
| p3600 | E | 3.5520 | 0.4510 | 0.2529 | 250,000 |

## 4. Deep Learning (FusionGRU & MLPControl, fp32 + fp64 Haversine Loss)

| Horizon | Model | Set | Seed | Underway MAE | All MAE | Berthed MAE | Epoch |
|---|---|---|---:|---:|---:|---:|---:|
| p900 | gru | A | 42 | 0.6079 | 0.0888 | 0.0422 | 14 |
| p900 | gru | A_T | 42 | 0.6057 | 0.0888 | 0.0425 | 14 |
| p900 | gru | B | 42 | 0.5879 | 0.0862 | 0.0412 | 14 |
| p900 | gru | C | 42 | 0.6044 | 0.0872 | 0.0408 | 14 |
| p900 | gru | D | 42 | 0.6091 | 0.0882 | 0.0414 | 14 |
| p900 | gru | E_nowx | 42 | 0.5830 | 0.0847 | 0.0400 | 14 |
| p900 | gru | E | 42 | 0.5922 | 0.0856 | 0.0401 | 15 |
| p900 | mlp | A | 42 | 0.7107 | 0.1017 | 0.0470 | 14 |
| p900 | mlp | E | 42 | 0.6473 | 0.0960 | 0.0465 | 13 |
| p1800 | gru | A | 42 | 1.1543 | 0.1760 | 0.0999 | 13 |
| p1800 | gru | A_T | 42 | 1.1491 | 0.1766 | 0.1009 | 15 |
| p1800 | gru | B | 42 | 1.1283 | 0.1741 | 0.0999 | 13 |
| p1800 | gru | C | 42 | 1.1582 | 0.1761 | 0.0997 | 13 |
| p1800 | gru | D | 42 | 1.1672 | 0.1781 | 0.1011 | 13 |
| p1800 | gru | E_nowx | 42 | 1.1110 | 0.1722 | 0.0992 | 15 |
| p1800 | gru | E | 42 | 1.1264 | 0.1735 | 0.0994 | 15 |
| p1800 | mlp | A | 42 | 1.3768 | 0.2079 | 0.1169 | 14 |
| p1800 | mlp | E | 42 | 1.2448 | 0.1899 | 0.1078 | 15 |
| p3600 | gru | A | 42 | 1.7421 | 0.2734 | 0.1796 | 14 |
| p3600 | gru | A_T | 42 | 1.7389 | 0.2740 | 0.1804 | 13 |
| p3600 | gru | B | 42 | 1.7014 | 0.2690 | 0.1775 | 14 |
| p3600 | gru | C | 42 | 1.7432 | 0.2727 | 0.1788 | 13 |
| p3600 | gru | D | 42 | 1.7545 | 0.2737 | 0.1792 | 14 |
| p3600 | gru | E_nowx | 42 | 1.6898 | 0.2682 | 0.1774 | 14 |
| p3600 | gru | E | 42 | 1.7152 | 0.2689 | 0.1765 | 14 |
| p3600 | gru | A | 43 | 1.7332 | 0.2731 | 0.1798 | 13 |
| p3600 | gru | A | 44 | 1.7461 | 0.2726 | 0.1784 | 15 |
| p3600 | gru | E | 43 | 1.7074 | 0.2681 | 0.1761 | 14 |
| p3600 | gru | E | 44 | 1.7229 | 0.2695 | 0.1767 | 15 |
| p3600 | mlp | A | 42 | 1.9987 | 0.2976 | 0.1889 | 14 |
| p3600 | mlp | E | 42 | 1.8547 | 0.2906 | 0.1906 | 14 |

## 5. Adaptive vs Uniform Training Sampling (60m Set E, LightGBM)

| Sampling | Train Rows | Underway MAE | All MAE | Berthed MAE |
|---|---:|---:|---:|---:|
| adaptive | 0 | 1.9719 | 0.2899 | 0.1824 |
| uniform_matched | 0 | 2.3515 | 0.3065 | 0.1758 |
| uniform_full | 0 | 2.2071 | 0.2963 | 0.1743 |

## 6. Vessel-Level Paired Bootstrap (Positive Delta = Context Better)

| Horizon | Family | Contrast | Underway Δ (km) | 95% CI | Verdict |
|---|---|---|---:|---|---|
| p900 | lightgbm | A vs A_T | +0.0087 | [+0.0059, +0.0119] | **A_T better** |
| p900 | lightgbm | A vs B | +0.0450 | [+0.0326, +0.0576] | **B better** |
| p900 | lightgbm | A vs C | +0.0116 | [+0.0083, +0.0151] | **C better** |
| p900 | lightgbm | A vs D | -0.0033 | [-0.0060, -0.0006] | **A better** |
| p900 | lightgbm | A vs E_nowx | +0.0470 | [+0.0352, +0.0590] | **E_nowx better** |
| p900 | lightgbm | A vs E | +0.0457 | [+0.0345, +0.0568] | **E better** |
| p900 | gru | A vs E | +0.0157 | [+0.0101, +0.0217] | **E better** |
| p1800 | lightgbm | A vs A_T | +0.0129 | [+0.0084, +0.0173] | **A_T better** |
| p1800 | lightgbm | A vs B | +0.0846 | [+0.0548, +0.1154] | **B better** |
| p1800 | lightgbm | A vs C | +0.0071 | [+0.0012, +0.0133] | **C better** |
| p1800 | lightgbm | A vs D | -0.0152 | [-0.0214, -0.0078] | **A better** |
| p1800 | lightgbm | A vs E_nowx | +0.0952 | [+0.0669, +0.1261] | **E_nowx better** |
| p1800 | lightgbm | A vs E | +0.0892 | [+0.0623, +0.1171] | **E better** |
| p1800 | gru | A vs E | +0.0279 | [+0.0133, +0.0411] | **E better** |
| p3600 | lightgbm | A vs A_T | +0.0292 | [+0.0193, +0.0388] | **A_T better** |
| p3600 | lightgbm | A vs B | +0.1184 | [+0.0872, +0.1500] | **B better** |
| p3600 | lightgbm | A vs C | +0.0068 | [-0.0024, +0.0158] | **no clear gain** |
| p3600 | lightgbm | A vs D | -0.0226 | [-0.0359, -0.0098] | **A better** |
| p3600 | lightgbm | A vs E_nowx | +0.1295 | [+0.0998, +0.1594] | **E_nowx better** |
| p3600 | lightgbm | A vs E | +0.1174 | [+0.0876, +0.1476] | **E better** |
| p3600 | gru | A vs E | +0.0268 | [+0.0040, +0.0485] | **E better** |

