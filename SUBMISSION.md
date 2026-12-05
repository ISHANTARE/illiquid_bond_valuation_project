**Submission Header:** Problem 2 – Illiquid Asset Valuation & Uncertainty Calibration
**Candidate Name:** Ishan Tare
**Institution & Roll Identifier:** VIT Vellore | 23BCE0603 (NeoPAT ID: A7M7Z2V6)
**GitHub Repository Link:** https://github.com/ISHANTARE/illiquid_bond_valuation_project
**Target Commit Hash:** [SHA]

## 1. Problem Definition

Most Indian corporate bonds, especially the retail NCDs Yubi Wealth sells, trade rarely. A platform must still quote a fair price today, for a given ticket size, with a range whose stated confidence holds on unseen real trades.

## 2. Solution Approach with usecase

1. The user enters an ISIN, a ticket (₹ lakh) and a date.
2. **Anchor:** the bond's last spread over government yields plus a damped peer move; else its issuer's other bonds; else the rating × maturity peer level.
3. LightGBM corrects it for ticket size, staleness, rating and liquidity.
4. Conformal calibration produces 50/80/90% ranges.
5. Exact bond maths converts spread → yield → clean price; bad inputs, inactive ISINs and ranges wider than 500 bp get typed refusals.

Trade-offs: explainable anchor plus residual over a black box; spread target (comparable across bonds); real data only (4.5 M NSE trades, 2021–26).

## 3. User Interface Design

`bondval serve`, six views. One bond: price within its 90% range, a 60-day fan chart over real trades coloured by ticket size, the anchor → correction → range → price steps, drivers and plain-language flags (in-sample past dates labelled). Also many bonds (CSV), backtests, benchmarks, data quality, independent checks.

## 4. System Architecture & Technical Approach

- **Data:** tolerant CBRICS reader; dedupe by maximum per-file multiplicity; coupon conventions inferred per ISIN by reproducing NSE's (price, yield) pairs, tiered by fit (exact, ₹0.10, ₹0.50); no zero-coupon fits when NSDL lists periodic coupons.
- **No market look-ahead:** models read only `MarketStore.as_of(d)`. Caveats: static terms come from latest trades; 8% of trades (unreconciled) are excluded; NSDL snapshots back-fill ratings (audited).
- **Model:** causal EWMA peer index; deterministic LightGBM (L1 point + seven quantiles); Mondrian CQR by rating × staleness × ticket size (3-month window); each band's miscoverage frozen monthly from adaptive (ACI) paths, never below plain CQR. The backtest scores exactly this served policy.
- **Runtime:** Numba pricing kernels, FastAPI, uv lockfile, digest-pinned Docker.

## 5. Invariants, Concurrency & Edge Conditions

Tested (300+ tests): price(yield(p)) = p; price decreasing in yield; par on coupon dates; NSE conventions on real trades; monotone quantiles; **no look-ahead** (poisoning data dated ≥ *d* leaves valuations as of *d* bit-identical). Hypothesis fuzzes ISINs, any date and NaN/∞ tickets: always a valuation or `Unpriceable`, never a 500. `make run` derives window, date and demo bonds from the data (checked on a 2023-only store). Concurrency: read-only engine, idempotent caches, one background job at a time. `tools/verify.py` re-derives ingest, pricing, curves and ratings independently.

## 6. Empirical Benchmarks & Performance Metrics

Walk-forward 2021-12 → 2026-12, quarterly retraining; 80,481 test prints (8,866 bonds) idle 7+ days, scored on the served ranges.

| | result |
|---|---|
| 90% coverage | 0.904 [0.902, 0.906]; day-bootstrap [0.900, 0.908]; plain CQR 0.893 |
| 80% / 50% | 0.810 / 0.532 |
| 90% by ticket | inst 0.904, mid 0.908, retail 0.900 |
| 90% ₹ coverage | 0.919 where conventions fit NSE (80% of prints); 0.896 overall; retail 0.875 |
| MAE bp, 72,633 common rows | model 25.65; last spread 27.86; peer 69.06; last price 89.37 |
| paired gain vs last spread | -2.22 bp [-2.38, -2.05]; all-rows MAE 32.11, median 12.61 |
| MAE ₹/100 | model 0.774; last price 0.823 |

The model beats last spread every year and staleness bucket. Serving refuses the ~3% of prints whose range exceeds 500 bp. Speed (16-thread laptop, full store): valuation p50 59.3 ms; 3,456 live bonds in 3.91 s; `make run` 43 s; CI Docker build+run 98 s.

## 7. Trade-Off Analysis & Scalability Limits

- 2021–26 doubled as development data (τ, calibration window, fallbacks); an unmoved last spread scores slightly better than the damped peer move.
- 20% of prints don't fit our conventions: their ₹ figures are flagged, and there the last traded price is more accurate.
- Not modelled: instalment redemptions, record-date (ex-interest) periods, call schedules (last quoted call date used).
- **10× bottlenecks:** convention inference (make incremental), full re-aggregation per build (month-partitioned Parquet), GBM training (subsample).

## 8. AI Assistance Audit Log

Tool: Claude Code (Claude Opus). `docs/ai-log.md` logs fourteen real AI-introduced flaws, e.g.:

- **Wrong yield convention:** "≤ 1 year → simple yield" reconciled 22.8% of trades; NSE uses simple yield only in the final coupon period.
- **Coupon bonds fitted as zero coupons:** a solved redemption accidentally fitted 457 coupon bonds (₹ errors up to ₹17); found by a fresh-context review.
- **Served ranges weren't the validated ones:** serving used the last adaptive state, 90% band only; now the backtest scores the served policy.
