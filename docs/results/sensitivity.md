# Anchor sensitivity to the peer-move constant τ

Anchor-only MAE (bp of yield) on illiquid prints (no trade for ≥ 7 days) whose anchor is the bond's own last trade, per year.
The production value is τ = 120 days, chosen during development on 2023–26. **Choosing on 2022 alone picks `τ=480`.**

| year | n | no move | τ=15 | τ=30 | τ=60 | τ=120 | τ=240 | τ=480 | full move |
|---|---|---|---|---|---|---|---|---|---|
| 2021 | 8,014 | 29.07 | 34.60 | 32.73 | 31.17 | 30.09 | 29.45 | 29.15 | 40.72 |
| 2022 | 10,393 | 33.44 | 38.37 | 36.68 | 35.23 | 34.14 | 33.47 | 33.20 | 43.53 |
| 2023 | 12,590 | 25.32 | 29.01 | 27.72 | 26.67 | 25.93 | 25.47 | 25.24 | 33.36 |
| 2024 | 15,121 | 23.83 | 27.20 | 25.88 | 24.78 | 24.05 | 23.69 | 23.58 | 31.31 |
| 2025 | 17,629 | 25.39 | 27.53 | 26.56 | 25.79 | 25.30 | 25.07 | 25.00 | 30.93 |
| 2026 | 15,691 | 31.19 | 31.82 | 31.18 | 30.75 | 30.57 | 30.58 | 30.71 | 34.52 |

Across τ ∈ [60, 240] the anchor MAE moves by at most 1.76 bp in any year, so the conclusions do not hinge on the exact value.
The peer move itself adds nothing: leaving the last spread unmoved beats the production τ in 4 of 6 years (2021, 2022, 2023, 2024); averaged over years it is 0.30 bp worse than no move. The full, undamped move is clearly worse: day-to-day changes in a peer median mostly reflect which bonds happened to trade.
The 2021–26 window doubled as development data: τ was chosen on it, as were the 3-month calibration window and the CQR fallback order.
The GBM correction on top of the anchor is retrained walk-forward and never sees test months.
