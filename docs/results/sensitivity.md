# Anchor sensitivity to the peer-move constant τ

Anchor-only MAE (bp of yield) on illiquid prints (no trade for ≥ 7 days) whose anchor is the bond's own last trade, per year.
The production value is τ = 120 days, chosen during development on 2023–26. **Choosing on 2022 alone picks `τ=480`.**

| year | n | no move | τ=15 | τ=30 | τ=60 | τ=120 | τ=240 | τ=480 | full move |
|---|---|---|---|---|---|---|---|---|---|
| 2021 | 6,856 | 26.72 | 32.62 | 30.62 | 28.95 | 27.79 | 27.10 | 26.78 | 38.95 |
| 2022 | 8,668 | 31.63 | 36.85 | 35.16 | 33.63 | 32.48 | 31.76 | 31.42 | 41.88 |
| 2023 | 10,031 | 23.61 | 26.18 | 25.25 | 24.46 | 23.91 | 23.56 | 23.39 | 29.14 |
| 2024 | 12,327 | 22.67 | 25.12 | 24.03 | 23.14 | 22.56 | 22.30 | 22.27 | 28.57 |
| 2025 | 14,661 | 24.30 | 25.77 | 24.98 | 24.40 | 24.07 | 23.95 | 23.96 | 28.65 |
| 2026 | 13,304 | 29.92 | 30.33 | 29.75 | 29.37 | 29.22 | 29.28 | 29.42 | 32.78 |

Across τ ∈ [60, 240] the anchor MAE moves by at most 1.87 bp in any year, so the conclusions do not hinge on the exact value.
The GBM correction on top of the anchor is retrained walk-forward and never sees test months.
