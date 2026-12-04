# Anchor sensitivity to the peer-move constant τ

Anchor-only MAE (bp of yield) on illiquid prints (no trade for ≥ 7 days) whose anchor is the bond's own last trade, per year.
The production value is τ = 120 days, chosen during development on 2023–26. **Choosing on 2022 alone picks `τ=480`.**

| year | n | no move | τ=15 | τ=30 | τ=60 | τ=120 | τ=240 | τ=480 | full move |
|---|---|---|---|---|---|---|---|---|---|
| 2021 | 8,014 | 29.07 | 34.60 | 32.73 | 31.17 | 30.09 | 29.45 | 29.15 | 40.72 |
| 2022 | 10,393 | 33.44 | 38.37 | 36.68 | 35.23 | 34.13 | 33.47 | 33.20 | 43.54 |
| 2023 | 12,590 | 25.32 | 29.01 | 27.72 | 26.67 | 25.93 | 25.47 | 25.24 | 33.36 |
| 2024 | 15,127 | 23.82 | 27.19 | 25.87 | 24.78 | 24.04 | 23.68 | 23.57 | 31.30 |
| 2025 | 17,642 | 25.38 | 27.60 | 26.61 | 25.82 | 25.33 | 25.08 | 25.01 | 31.05 |
| 2026 | 15,744 | 31.23 | 31.80 | 31.17 | 30.75 | 30.57 | 30.59 | 30.72 | 34.49 |

Across τ ∈ [60, 240] the anchor MAE moves by at most 1.76 bp in any year, so the conclusions do not hinge on the exact value.
The GBM correction on top of the anchor is retrained walk-forward and never sees test months.
