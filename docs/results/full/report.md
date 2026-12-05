# Walk-forward backtest report

Test set: prints of bonds that had not traded for ≥ 7 days (or never), valued as of the start of their trade
date with only earlier data. Errors are in basis points of yield against the curve known before that day; ₹ errors are per ₹100
face value (clean). Coverage figures carry Wilson 95% confidence intervals.

## Headline

| metric | value |
|---|---|
| test_prints | 80481 |
| bonds | 8866 |
| cov50 | 0.532 [0.529, 0.536] |
| cov80 | 0.810 [0.808, 0.813] |
| cov90 | 0.904 [0.902, 0.906] |
| cov90_cqr | 0.893 [0.890, 0.895] |
| cov90_aci | 0.899 [0.897, 0.901] |
| share_refused_range_too_wide | 0.03 |
| cov90_where_served | 0.905 [0.903, 0.907] |
| cov90_price | 0.896 [0.894, 0.898] |
| cov90_price_where_conventions_fit | 0.919 [0.917, 0.921] |
| cov90_price_retail | 0.875 [0.868, 0.881] |
| share_convention_mismatch | 0.20 |
| cov90_day_bootstrap | [0.900, 0.908] |
| mae_model_bp_all_rows | 32.11 |
| median_abs_err_bp_all_rows | 12.61 |
| mae_gain_vs_last_spread_bp | -2.22 [-2.38, -2.05] |
| win_rate_vs_last_spread | 0.55 |
| width90_median_bp | 88.69 |
| crps_bp | 20.37 |
| common_rows | 72633 |
| mae_model_bp | 25.65 |
| rmse_model_bp | 60.10 |
| mae_last_spread_bp | 27.86 |
| mae_peer_bp | 69.06 |
| mae_last_price_yield_bp | 89.373 |
| mae_model_price | 0.774 |
| mae_last_price | 0.823 |
| mae_last_spread_price | 0.822 |
| mae_peer_price | 1.862 |

![calibration](calibration.png) ![pit](pit.png)

## Accuracy vs baselines

On the 72,633 test prints where every baseline exists (the bond had traded before):

| method | MAE bp | RMSE bp | MAE ₹/100 |
|---|---|---|---|
| model (anchor + GBM) | 25.65 | 60.10 | 0.774 |
| anchor only | 27.75 | 64.49 | – |
| last spread | 27.86 | 64.55 | 0.822 |
| last price | 89.37 | 523.38 | 0.823 |
| peer median | 69.06 | 117.28 | 1.862 |

## By year

| year | n | model MAE bp | n common | model MAE bp (common) | last-spread MAE bp (common) | 90% cov | 90% cov ACI |
|---|---|---|---|---|---|---|---|
| 2021 | 987 | 40.60 | 857 | 27.71 | 28.76 | 0.913 [0.894, 0.929] | 0.903 [0.883, 0.920] |
| 2022 | 11896 | 42.89 | 10389 | 31.02 | 33.42 | 0.904 [0.899, 0.909] | 0.900 [0.894, 0.905] |
| 2023 | 14177 | 30.04 | 12634 | 24.11 | 25.47 | 0.908 [0.903, 0.912] | 0.898 [0.893, 0.903] |
| 2024 | 16761 | 27.74 | 15223 | 22.57 | 24.27 | 0.913 [0.909, 0.917] | 0.901 [0.896, 0.905] |
| 2025 | 19207 | 28.01 | 17741 | 23.45 | 25.98 | 0.894 [0.890, 0.899] | 0.896 [0.891, 0.900] |
| 2026 | 17453 | 34.69 | 15789 | 28.67 | 31.66 | 0.904 [0.900, 0.908] | 0.900 [0.895, 0.904] |

## By rating source

`snapshot_*` ratings come from today's NSDL snapshot and may leak future rating changes into older years; `pit_*` are dated NSE CF-CRD events.

| rating_source | n | model MAE bp | n common | model MAE bp (common) | last-spread MAE bp (common) | 90% cov | 90% cov ACI |
|---|---|---|---|---|---|---|---|
| pit_bond | 8599 | 34.86 | 8253 | 33.69 | 36.81 | 0.893 [0.887, 0.900] | 0.888 [0.881, 0.894] |
| pit_issuer | 6156 | 24.35 | 5502 | 22.12 | 23.93 | 0.906 [0.898, 0.913] | 0.904 [0.897, 0.911] |
| snapshot_bond | 37856 | 24.03 | 34521 | 20.94 | 23.14 | 0.905 [0.902, 0.908] | 0.900 [0.897, 0.903] |
| snapshot_issuer | 23245 | 34.05 | 21348 | 29.98 | 32.35 | 0.904 [0.900, 0.908] | 0.897 [0.893, 0.901] |
| unknown | 4625 | 93.77 | 3009 | 33.26 | 32.88 | 0.918 [0.910, 0.926] | 0.914 [0.905, 0.921] |

## Rating-leakage audit

Share of test prints whose snapshot grade differs from the point-in-time grade, where both exist (an upper bound on leakage; agencies also disagree).

| year | test prints | with PIT and snapshot | snapshot != PIT | share | snapshot-rated share |
|---|---|---|---|---|---|
| 2021 | 987 | 8 | 5 | 0.62 | 0.83 |
| 2022 | 11896 | 110 | 44 | 0.40 | 0.85 |
| 2023 | 14177 | 583 | 130 | 0.22 | 0.79 |
| 2024 | 16761 | 1875 | 361 | 0.19 | 0.73 |
| 2025 | 19207 | 3015 | 654 | 0.22 | 0.74 |
| 2026 | 17453 | 3957 | 538 | 0.14 | 0.72 |

## By staleness

| staleness | n | model MAE bp | n common | model MAE bp (common) | last-spread MAE bp (common) | 90% cov | 90% cov ACI |
|---|---|---|---|---|---|---|---|
| 180d+ | 4785 | 51.79 | 4774 | 51.63 | 59.21 | 0.884 [0.875, 0.893] | 0.876 [0.866, 0.885] |
| 30-90d | 15927 | 28.01 | 15922 | 27.97 | 30.19 | 0.904 [0.900, 0.909] | 0.899 [0.894, 0.904] |
| 7-30d | 46652 | 21.08 | 46651 | 21.08 | 22.61 | 0.906 [0.904, 0.909] | 0.901 [0.898, 0.903] |
| 90-180d | 5287 | 35.54 | 5286 | 35.54 | 38.95 | 0.903 [0.895, 0.911] | 0.899 [0.891, 0.907] |
| never traded | 7830 | 91.86 | 0 | – | – | 0.905 [0.899, 0.912] | 0.901 [0.894, 0.907] |

![error by staleness](error_by_staleness.png)

## By anchor kind

| anchor_kind | n | model MAE bp | n common | model MAE bp (common) | last-spread MAE bp (common) | 90% cov | 90% cov ACI |
|---|---|---|---|---|---|---|---|
| issuer | 6764 | 54.00 | 334 | 52.57 | 82.71 | 0.907 [0.900, 0.914] | 0.903 [0.896, 0.910] |
| own | 72281 | 25.50 | 72265 | 25.47 | 27.55 | 0.905 [0.902, 0.907] | 0.899 [0.897, 0.901] |
| peer | 1436 | 262.04 | 34 | 136.48 | 151.36 | 0.881 [0.863, 0.897] | 0.877 [0.859, 0.893] |

## By ticket bucket

| bucket | n | mean actual spread bp | mean predicted bp | model MAE bp | 90% cov | 90% ₹ cov |
|---|---|---|---|---|---|---|
| inst | 52614 | 127.82 | 124.18 | 26.39 | 0.904 [0.901, 0.906] | 0.905 [0.903, 0.908] |
| mid | 18252 | 220.01 | 216.72 | 40.79 | 0.908 [0.904, 0.912] | 0.881 [0.876, 0.885] |
| retail | 9615 | 390.89 | 393.82 | 46.98 | 0.900 [0.894, 0.906] | 0.875 [0.868, 0.881] |

![coverage by group](coverage_by_group.png)

## Rupee accuracy by convention fit and ticket size

On common rows. Where our inferred coupon schedule doesn't reproduce NSE's own price for the bond ("don't fit"), the model's
yield is converted to ₹ with that schedule and loses to the bond's last traded price; where it fits, the model wins.
Valuations of bonds whose latest print doesn't fit are flagged `price_conventions_unverified`; treat their ₹ figures with care.

| conventions | ticket | tenor | n | model MAE ₹/100 | last price MAE ₹/100 | 90% ₹ cov |
|---|---|---|---|---|---|---|
| conventions don't fit | inst | < 1 year | 2510 | 0.374 | 0.591 | 0.921 [0.909, 0.931] |
| conventions don't fit | inst | >= 1 year | 4902 | 1.100 | 0.666 | 0.774 [0.762, 0.785] |
| conventions don't fit | mid | < 1 year | 1616 | 1.610 | 2.195 | 0.702 [0.679, 0.724] |
| conventions don't fit | mid | >= 1 year | 2902 | 2.596 | 1.420 | 0.808 [0.793, 0.822] |
| conventions don't fit | retail | < 1 year | 862 | 2.194 | 1.898 | 0.771 [0.742, 0.798] |
| conventions don't fit | retail | >= 1 year | 1440 | 3.411 | 1.396 | 0.762 [0.740, 0.784] |
| conventions fit NSE | inst | < 1 year | 8546 | 0.098 | 0.389 | 0.911 [0.905, 0.917] |
| conventions fit NSE | inst | >= 1 year | 31439 | 0.531 | 0.718 | 0.924 [0.921, 0.927] |
| conventions fit NSE | mid | < 1 year | 1265 | 0.295 | 0.855 | 0.939 [0.925, 0.951] |
| conventions fit NSE | mid | >= 1 year | 10885 | 1.019 | 1.140 | 0.917 [0.912, 0.922] |
| conventions fit NSE | retail | < 1 year | 1769 | 0.282 | 0.611 | 0.894 [0.879, 0.908] |
| conventions fit NSE | retail | >= 1 year | 4497 | 0.763 | 0.723 | 0.920 [0.911, 0.927] |


## Environment

- generated: 2026-12-05T23:08:22
- python 3.12.13 on Windows-11-10.0.26300-SP0, 16 logical CPUs (Intel64 Family 6 Model 186 Stepping 2, GenuineIntel)
- packages: numpy 2.5.5, pandas 3.1.2, lightgbm 4.7.0, scipy 1.18.1, numba 0.68.1
- data: prints 2020-12-31 → 2026-12-03 (335,539 prints, 9,509 bonds)
- config: {"test_start": null, "test_end": null, "test_months": null, "retrain_months": 3, "calib_months": 3, "illiquid_min_days": 7, "fast": false, "max_train_rows": null, "aci": true}
- test window: 2021-12-01 → 2026-12-03; folds: 61
