# Walk-forward backtest report

Test set: prints of bonds that had not traded for ≥ 7 days (or never), valued as of the start of their trade
date with only earlier data. Errors are in basis points of yield against the curve known before that day; ₹ errors are per ₹100
face value (clean). Coverage figures carry Wilson 95% confidence intervals.

## Headline

| metric | value |
|---|---|
| test_prints | 66467 |
| bonds | 7364 |
| cov50 | 0.496 [0.492, 0.500] |
| cov80 | 0.792 [0.789, 0.795] |
| cov90 | 0.892 [0.890, 0.895] |
| cov90_aci | 0.899 [0.896, 0.901] |
| cov90_price | 0.866 [0.864, 0.869] |
| cov90_price_where_conventions_fit | 0.894 [0.892, 0.897] |
| share_convention_mismatch | 0.14 |
| cov90_day_bootstrap | [0.888, 0.897] |
| mae_model_bp_all_rows | 30.81 |
| median_abs_err_bp_all_rows | 11.83 |
| mae_gain_vs_last_spread_bp | -2.16 [-2.34, -1.97] |
| win_rate_vs_last_spread | 0.55 |
| width90_median_bp | 74.82 |
| crps_bp | 19.54 |
| common_rows | 59996 |
| mae_model_bp | 24.35 |
| rmse_model_bp | 58.28 |
| mae_last_spread_bp | 26.51 |
| mae_peer_bp | 61.44 |
| mae_last_price_yield_bp | 77.407 |
| mae_model_price | 0.709 |
| mae_last_price | 0.772 |
| mae_last_spread_price | 0.754 |
| mae_peer_price | 1.707 |

![calibration](calibration.png) ![pit](pit.png)

## Accuracy vs baselines

On the 59,996 test prints where every baseline exists (the bond had traded before):

| method | MAE bp | RMSE bp | MAE ₹/100 |
|---|---|---|---|
| model (anchor + GBM) | 24.35 | 58.28 | 0.709 |
| anchor only | 26.26 | 62.22 | – |
| last spread | 26.51 | 62.56 | 0.754 |
| last price | 77.41 | 490.61 | 0.772 |
| peer median | 61.44 | 107.26 | 1.707 |

## By year

| year | n | model MAE bp | n common | model MAE bp (common) | last-spread MAE bp (common) | 90% cov | 90% cov ACI |
|---|---|---|---|---|---|---|---|
| 2021 | 807 | 34.66 | 705 | 22.81 | 24.61 | 0.911 [0.889, 0.929] | 0.902 [0.880, 0.921] |
| 2022 | 9898 | 44.98 | 8664 | 29.51 | 31.61 | 0.888 [0.881, 0.894] | 0.901 [0.895, 0.907] |
| 2023 | 11238 | 27.26 | 10069 | 22.46 | 23.75 | 0.903 [0.898, 0.909] | 0.898 [0.892, 0.903] |
| 2024 | 13651 | 25.48 | 12412 | 21.25 | 23.02 | 0.905 [0.900, 0.910] | 0.901 [0.896, 0.906] |
| 2025 | 15980 | 26.92 | 14754 | 22.55 | 24.95 | 0.889 [0.884, 0.894] | 0.895 [0.890, 0.899] |
| 2026 | 14893 | 32.93 | 13392 | 27.38 | 30.35 | 0.879 [0.873, 0.884] | 0.900 [0.895, 0.905] |

## By rating source

`snapshot_*` ratings come from today's NSDL snapshot and may leak future rating changes into older years; `pit_*` are dated NSE CF-CRD events.

| rating_source | n | model MAE bp | n common | model MAE bp (common) | last-spread MAE bp (common) | 90% cov | 90% cov ACI |
|---|---|---|---|---|---|---|---|
| pit_bond | 7181 | 34.58 | 6872 | 33.17 | 36.17 | 0.877 [0.869, 0.884] | 0.885 [0.878, 0.892] |
| pit_issuer | 5257 | 22.78 | 4684 | 20.41 | 22.03 | 0.896 [0.887, 0.904] | 0.901 [0.892, 0.908] |
| snapshot_bond | 31950 | 24.66 | 29047 | 19.84 | 21.97 | 0.892 [0.888, 0.895] | 0.900 [0.896, 0.903] |
| snapshot_issuer | 19250 | 32.76 | 17672 | 28.16 | 30.47 | 0.895 [0.890, 0.899] | 0.898 [0.894, 0.902] |
| unknown | 2829 | 92.46 | 1721 | 36.84 | 36.26 | 0.921 [0.910, 0.930] | 0.921 [0.910, 0.930] |

## Rating-leakage audit

Share of test prints whose snapshot grade differs from the point-in-time grade, where both exist (an upper bound on leakage; agencies also disagree).

| year | test prints | with PIT and snapshot | snapshot != PIT | share | snapshot-rated share |
|---|---|---|---|---|---|
| 2021 | 807 | 7 | 4 | 0.57 | 0.88 |
| 2022 | 9898 | 96 | 30 | 0.31 | 0.87 |
| 2023 | 11238 | 492 | 119 | 0.24 | 0.82 |
| 2024 | 13651 | 1587 | 301 | 0.19 | 0.74 |
| 2025 | 15980 | 2742 | 595 | 0.22 | 0.74 |
| 2026 | 14893 | 3566 | 459 | 0.13 | 0.71 |

## By staleness

| staleness | n | model MAE bp | n common | model MAE bp (common) | last-spread MAE bp (common) | 90% cov | 90% cov ACI |
|---|---|---|---|---|---|---|---|
| 180d+ | 4013 | 49.63 | 4003 | 49.33 | 56.74 | 0.877 [0.867, 0.887] | 0.883 [0.873, 0.892] |
| 30-90d | 13270 | 26.38 | 13267 | 26.38 | 28.68 | 0.891 [0.885, 0.896] | 0.898 [0.893, 0.903] |
| 7-30d | 38329 | 19.95 | 38328 | 19.95 | 21.41 | 0.892 [0.889, 0.895] | 0.899 [0.896, 0.902] |
| 90-180d | 4399 | 33.90 | 4398 | 33.89 | 36.96 | 0.900 [0.890, 0.908] | 0.905 [0.896, 0.913] |
| never traded | 6456 | 90.62 | 0 | – | – | 0.902 [0.894, 0.909] | 0.904 [0.896, 0.911] |

![error by staleness](error_by_staleness.png)

## By anchor kind

| anchor_kind | n | model MAE bp | n common | model MAE bp (common) | last-spread MAE bp (common) | 90% cov | 90% cov ACI |
|---|---|---|---|---|---|---|---|
| issuer | 5694 | 54.35 | 285 | 53.15 | 86.64 | 0.904 [0.896, 0.911] | 0.904 [0.897, 0.912] |
| own | 59696 | 24.19 | 59682 | 24.17 | 26.19 | 0.892 [0.889, 0.894] | 0.898 [0.896, 0.901] |
| peer | 1077 | 273.33 | 29 | 119.47 | 103.00 | 0.876 [0.855, 0.894] | 0.883 [0.862, 0.901] |

## By ticket bucket

| bucket | n | mean actual spread bp | mean predicted bp | model MAE bp | 90% cov |
|---|---|---|---|---|---|
| inst | 45944 | 120.95 | 116.62 | 24.98 | 0.894 [0.891, 0.896] |
| mid | 13119 | 205.12 | 199.56 | 42.61 | 0.895 [0.890, 0.900] |
| retail | 7404 | 393.69 | 395.49 | 46.10 | 0.881 [0.874, 0.888] |

![coverage by group](coverage_by_group.png)

## Environment

- generated: 2026-12-04T19:41:23
- python 3.12.13 on Windows-11-10.0.26300-SP0, 16 logical CPUs (Intel64 Family 6 Model 186 Stepping 2, GenuineIntel)
- packages: numpy 2.5.5, pandas 3.1.2, lightgbm 4.7.0, scipy 1.18.1, numba 0.68.1
- data: prints 2020-12-31 → 2026-12-03 (269,577 prints, 7,931 bonds)
- config: {"test_start": null, "test_end": null, "retrain_months": 3, "calib_months": 3, "illiquid_min_days": 7, "fast": false, "max_train_rows": null, "aci": true}
- test window: 2021-12-01 → 2026-12-03; folds: 61
