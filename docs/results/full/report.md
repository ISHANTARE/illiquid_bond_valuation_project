# Walk-forward backtest report

Test set: prints of bonds that had not traded for ≥ 7 days (or never), valued as of the start of their trade
date with only earlier data. Errors are in basis points of yield against the curve known before that day; ₹ errors are per ₹100
face value (clean). Coverage figures carry Wilson 95% confidence intervals.

## Headline

| metric | value |
|---|---|
| test_prints | 80733 |
| bonds | 9037 |
| cov50 | 0.495 [0.492, 0.499] |
| cov80 | 0.792 [0.789, 0.794] |
| cov90 | 0.892 [0.890, 0.894] |
| cov90_aci | 0.899 [0.897, 0.901] |
| cov90_price | 0.883 [0.880, 0.885] |
| cov90_price_where_conventions_fit | 0.908 [0.906, 0.910] |
| share_convention_mismatch | 0.20 |
| cov90_day_bootstrap | [0.888, 0.896] |
| mae_model_bp_all_rows | 33.01 |
| median_abs_err_bp_all_rows | 12.70 |
| mae_gain_vs_last_spread_bp | -2.18 [-2.35, -2.01] |
| win_rate_vs_last_spread | 0.55 |
| width90_median_bp | 82.73 |
| crps_bp | 20.91 |
| common_rows | 72703 |
| mae_model_bp | 25.69 |
| rmse_model_bp | 59.97 |
| mae_last_spread_bp | 27.87 |
| mae_peer_bp | 69.08 |
| mae_last_price_yield_bp | 90.340 |
| mae_model_price | 0.794 |
| mae_last_price | 0.823 |
| mae_last_spread_price | 0.841 |
| mae_peer_price | 1.877 |

![calibration](calibration.png) ![pit](pit.png)

## Accuracy vs baselines

On the 72,703 test prints where every baseline exists (the bond had traded before):

| method | MAE bp | RMSE bp | MAE ₹/100 |
|---|---|---|---|
| model (anchor + GBM) | 25.69 | 59.97 | 0.794 |
| anchor only | 27.76 | 64.29 | – |
| last spread | 27.87 | 64.54 | 0.841 |
| last price | 90.34 | 521.60 | 0.823 |
| peer median | 69.08 | 117.16 | 1.877 |

## By year

| year | n | model MAE bp | n common | model MAE bp (common) | last-spread MAE bp (common) | 90% cov | 90% cov ACI |
|---|---|---|---|---|---|---|---|
| 2021 | 988 | 40.87 | 857 | 27.43 | 28.76 | 0.901 [0.881, 0.918] | 0.898 [0.877, 0.915] |
| 2022 | 11933 | 45.61 | 10389 | 30.98 | 33.42 | 0.890 [0.884, 0.895] | 0.901 [0.895, 0.906] |
| 2023 | 14181 | 30.23 | 12634 | 24.12 | 25.47 | 0.905 [0.900, 0.910] | 0.898 [0.893, 0.903] |
| 2024 | 16777 | 27.91 | 15229 | 22.62 | 24.26 | 0.902 [0.898, 0.907] | 0.901 [0.896, 0.905] |
| 2025 | 19262 | 28.80 | 17754 | 23.53 | 25.97 | 0.887 [0.882, 0.891] | 0.896 [0.891, 0.900] |
| 2026 | 17592 | 35.75 | 15840 | 28.75 | 31.69 | 0.878 [0.873, 0.883] | 0.900 [0.895, 0.904] |

## By rating source

`snapshot_*` ratings come from today's NSDL snapshot and may leak future rating changes into older years; `pit_*` are dated NSE CF-CRD events.

| rating_source | n | model MAE bp | n common | model MAE bp (common) | last-spread MAE bp (common) | 90% cov | 90% cov ACI |
|---|---|---|---|---|---|---|---|
| pit_bond | 8608 | 34.87 | 8253 | 33.60 | 36.82 | 0.882 [0.875, 0.888] | 0.890 [0.883, 0.896] |
| pit_issuer | 6172 | 24.47 | 5515 | 22.19 | 23.99 | 0.898 [0.890, 0.905] | 0.903 [0.896, 0.911] |
| snapshot_bond | 38010 | 25.32 | 34576 | 21.04 | 23.15 | 0.890 [0.887, 0.893] | 0.900 [0.897, 0.903] |
| snapshot_issuer | 23250 | 34.14 | 21348 | 29.98 | 32.35 | 0.894 [0.890, 0.898] | 0.897 [0.893, 0.901] |
| unknown | 4693 | 97.55 | 3011 | 33.46 | 32.87 | 0.911 [0.902, 0.919] | 0.910 [0.902, 0.918] |

## Rating-leakage audit

Share of test prints whose snapshot grade differs from the point-in-time grade, where both exist (an upper bound on leakage; agencies also disagree).

| year | test prints | with PIT and snapshot | snapshot != PIT | share | snapshot-rated share |
|---|---|---|---|---|---|
| 2021 | 988 | 8 | 5 | 0.62 | 0.83 |
| 2022 | 11933 | 110 | 44 | 0.40 | 0.85 |
| 2023 | 14181 | 584 | 131 | 0.22 | 0.79 |
| 2024 | 16777 | 1880 | 362 | 0.19 | 0.72 |
| 2025 | 19262 | 3015 | 654 | 0.22 | 0.74 |
| 2026 | 17592 | 3976 | 538 | 0.14 | 0.72 |

## By staleness

| staleness | n | model MAE bp | n common | model MAE bp (common) | last-spread MAE bp (common) | 90% cov | 90% cov ACI |
|---|---|---|---|---|---|---|---|
| 180d+ | 4788 | 51.86 | 4775 | 51.67 | 59.21 | 0.876 [0.866, 0.885] | 0.877 [0.867, 0.886] |
| 30-90d | 15941 | 28.03 | 15936 | 27.99 | 30.18 | 0.886 [0.881, 0.891] | 0.897 [0.892, 0.901] |
| 7-30d | 46705 | 21.13 | 46704 | 21.13 | 22.62 | 0.895 [0.892, 0.898] | 0.901 [0.899, 0.904] |
| 90-180d | 5289 | 35.62 | 5288 | 35.62 | 38.95 | 0.895 [0.886, 0.903] | 0.902 [0.894, 0.910] |
| never traded | 8010 | 99.22 | 0 | – | – | 0.895 [0.888, 0.901] | 0.899 [0.892, 0.905] |

![error by staleness](error_by_staleness.png)

## By anchor kind

| anchor_kind | n | model MAE bp | n common | model MAE bp (common) | last-spread MAE bp (common) | 90% cov | 90% cov ACI |
|---|---|---|---|---|---|---|---|
| issuer | 6831 | 54.72 | 334 | 52.94 | 82.71 | 0.898 [0.890, 0.904] | 0.901 [0.894, 0.908] |
| own | 72353 | 25.54 | 72335 | 25.51 | 27.56 | 0.892 [0.890, 0.894] | 0.899 [0.897, 0.901] |
| peer | 1549 | 286.47 | 34 | 146.80 | 151.36 | 0.868 [0.851, 0.884] | 0.873 [0.856, 0.889] |

## By ticket bucket

| bucket | n | mean actual spread bp | mean predicted bp | model MAE bp | 90% cov |
|---|---|---|---|---|---|
| inst | 52798 | 129.47 | 125.83 | 27.56 | 0.894 [0.892, 0.897] |
| mid | 18283 | 220.77 | 216.76 | 41.28 | 0.895 [0.890, 0.899] |
| retail | 9652 | 391.52 | 394.68 | 47.15 | 0.875 [0.868, 0.881] |

![coverage by group](coverage_by_group.png)

## Environment

- generated: 2026-12-04T23:27:08
- python 3.12.13 on Windows-11-10.0.26300-SP0, 16 logical CPUs (Intel64 Family 6 Model 186 Stepping 2, GenuineIntel)
- packages: numpy 2.5.5, pandas 3.1.2, lightgbm 4.7.0, scipy 1.18.1, numba 0.68.1
- data: prints 2020-12-31 → 2026-12-03 (337,207 prints, 9,683 bonds)
- config: {"test_start": null, "test_end": null, "retrain_months": 3, "calib_months": 3, "illiquid_min_days": 7, "fast": false, "max_train_rows": null, "aci": true}
- test window: 2021-12-01 → 2026-12-03; folds: 61
