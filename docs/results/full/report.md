# Walk-forward backtest report

Test set: prints of bonds that had not traded for ≥ 7 days (or never), valued as of the start of their trade
date with only earlier data. Errors are in basis points of yield against the curve known before that day; ₹ errors are per ₹100
face value (clean). Coverage figures carry Wilson 95% confidence intervals.

## Headline

| metric | value |
|---|---|
| test_prints | 65549 |
| bonds | 7275 |
| cov50 | 0.483 [0.479, 0.487] |
| cov80 | 0.781 [0.778, 0.784] |
| cov90 | 0.886 [0.883, 0.888] |
| cov90_aci | 0.899 [0.896, 0.901] |
| width90_median_bp | 72.82 |
| crps_bp | 19.26 |
| common_rows | 59151 |
| mae_model_bp | 24.17 |
| rmse_model_bp | 58.15 |
| mae_last_spread_bp | 26.47 |
| mae_peer_bp | 61.34 |
| mae_last_price_yield_bp | 78.313 |
| mae_model_price | 0.718 |
| mae_last_price | 0.782 |
| mae_last_spread_price | 0.767 |
| mae_peer_price | 1.710 |

![calibration](calibration.png) ![pit](pit.png)

## Accuracy vs baselines

On the 59,151 test prints where every baseline exists (the bond had traded before):

| method | MAE bp | RMSE bp | MAE ₹/100 |
|---|---|---|---|
| model (anchor + GBM) | 24.17 | 58.15 | 0.718 |
| anchor only | 26.22 | 62.32 | – |
| last spread | 26.47 | 62.65 | 0.767 |
| last price | 78.31 | 498.82 | 0.782 |
| peer median | 61.34 | 107.04 | 1.710 |

## By year

| year | n | model MAE bp | n common | model MAE bp (common) | last-spread MAE bp (common) | 90% cov | 90% cov ACI |
|---|---|---|---|---|---|---|---|
| 2022 | 9898 | 44.66 | 8664 | 29.40 | 31.57 | 0.886 [0.880, 0.892] | 0.901 [0.895, 0.907] |
| 2023 | 11240 | 26.92 | 10069 | 22.08 | 23.64 | 0.895 [0.890, 0.901] | 0.897 [0.891, 0.903] |
| 2024 | 13670 | 25.28 | 12412 | 20.99 | 22.99 | 0.898 [0.893, 0.903] | 0.901 [0.895, 0.905] |
| 2025 | 16009 | 26.79 | 14750 | 22.44 | 24.91 | 0.878 [0.873, 0.883] | 0.895 [0.891, 0.900] |
| 2026 | 14732 | 32.73 | 13256 | 27.23 | 30.26 | 0.876 [0.870, 0.881] | 0.901 [0.896, 0.906] |

## By rating source

`snapshot_*` ratings come from today's NSDL snapshot and may leak future rating changes into older years; `pit_*` are dated NSE CF-CRD events.

| rating_source | n | model MAE bp | n common | model MAE bp (common) | last-spread MAE bp (common) | 90% cov | 90% cov ACI |
|---|---|---|---|---|---|---|---|
| pit_bond | 7153 | 34.39 | 6842 | 32.98 | 36.11 | 0.874 [0.866, 0.882] | 0.886 [0.879, 0.894] |
| pit_issuer | 5223 | 22.64 | 4652 | 20.24 | 21.99 | 0.886 [0.878, 0.895] | 0.903 [0.895, 0.911] |
| snapshot_bond | 31556 | 24.55 | 28699 | 19.77 | 22.00 | 0.885 [0.881, 0.888] | 0.899 [0.896, 0.903] |
| snapshot_issuer | 18867 | 32.50 | 17289 | 27.91 | 30.38 | 0.888 [0.884, 0.893] | 0.898 [0.893, 0.902] |
| unknown | 2750 | 90.61 | 1669 | 35.79 | 35.69 | 0.914 [0.903, 0.924] | 0.923 [0.913, 0.933] |

## Rating-leakage audit

Share of test prints whose snapshot grade differs from the point-in-time grade, where both exist (an upper bound on leakage; agencies also disagree).

| year | test prints | with PIT and snapshot | snapshot != PIT | share | snapshot-rated share |
|---|---|---|---|---|---|
| 2022 | 9898 | 96 | 30 | 0.31 | 0.87 |
| 2023 | 11240 | 492 | 119 | 0.24 | 0.82 |
| 2024 | 13670 | 1594 | 301 | 0.19 | 0.74 |
| 2025 | 16009 | 2742 | 595 | 0.22 | 0.74 |
| 2026 | 14732 | 3515 | 455 | 0.13 | 0.72 |

## By staleness

| staleness | n | model MAE bp | n common | model MAE bp (common) | last-spread MAE bp (common) | 90% cov | 90% cov ACI |
|---|---|---|---|---|---|---|---|
| 180d+ | 3965 | 48.58 | 3957 | 48.32 | 56.83 | 0.862 [0.851, 0.873] | 0.869 [0.858, 0.879] |
| 30-90d | 13077 | 26.33 | 13049 | 26.33 | 28.68 | 0.881 [0.875, 0.886] | 0.895 [0.889, 0.900] |
| 7-30d | 37872 | 19.86 | 37821 | 19.84 | 21.33 | 0.890 [0.887, 0.893] | 0.905 [0.902, 0.907] |
| 90-180d | 4324 | 33.39 | 4324 | 33.39 | 36.93 | 0.868 [0.857, 0.877] | 0.883 [0.873, 0.892] |
| never traded | 6311 | 90.01 | 0 | – | – | 0.899 [0.892, 0.907] | 0.903 [0.896, 0.910] |

![error by staleness](error_by_staleness.png)

## By anchor kind

| anchor_kind | n | model MAE bp | n common | model MAE bp (common) | last-spread MAE bp (common) | 90% cov | 90% cov ACI |
|---|---|---|---|---|---|---|---|
| issuer | 5559 | 53.72 | 282 | 52.94 | 86.62 | 0.900 [0.892, 0.908] | 0.904 [0.896, 0.912] |
| own | 58926 | 24.01 | 58840 | 23.98 | 26.14 | 0.885 [0.882, 0.887] | 0.898 [0.896, 0.901] |
| peer | 1064 | 270.70 | 29 | 120.90 | 102.84 | 0.884 [0.864, 0.902] | 0.888 [0.868, 0.906] |

## By ticket bucket

| bucket | n | mean actual spread bp | mean predicted bp | model MAE bp | 90% cov |
|---|---|---|---|---|---|
| inst | 45230 | 121.49 | 117.41 | 24.72 | 0.885 [0.883, 0.888] |
| mid | 12945 | 205.76 | 200.03 | 42.17 | 0.891 [0.886, 0.897] |
| retail | 7374 | 394.61 | 396.28 | 45.76 | 0.879 [0.871, 0.886] |

![coverage by group](coverage_by_group.png)

## Environment

- generated: 2026-12-04T18:05:02
- python 3.12.13 on Windows-11-10.0.26300-SP0, 16 logical CPUs (Intel64 Family 6 Model 186 Stepping 2, GenuineIntel)
- packages: numpy 2.5.5, pandas 3.1.2, lightgbm 4.7.0, scipy 1.18.1, numba 0.68.1
- data: prints 2020-12-31 → 2026-12-03 (270,183 prints, 7,931 bonds)
- config: {"test_start": "2022-01-01", "test_end": "2026-11-30", "retrain_months": 3, "calib_months": 1, "illiquid_min_days": 7, "fast": false, "max_train_rows": null, "aci": true}
- test window: 2022-01-03 → 2026-11-30; folds: 59
