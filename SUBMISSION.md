**Submission Header:** Problem 2 – Illiquid Asset Valuation & Uncertainty Calibration
**Candidate Name:** Ishan Tare
**Institution & Roll Identifier:** VIT Vellore | 23BCE0603 (NeoPAT ID: A7M7Z2V6)
**GitHub Repository Link:** https://github.com/ISHANTARE/yubi-challenge-ishan-tare
**Target Commit Hash:** 5ac2eebb4f62bda8c8c678aed4512ae8483c4c35

## 1. Problem Definition

Most Indian corporate bonds, especially Yubi Wealth's retail NCDs, trade rarely; a platform must still quote a fair price for any ticket size, with a range whose confidence holds on unseen trades.

## 2. Solution Approach with usecase

1. The user enters an ISIN, a ticket (₹ lakh) and a date.
2. **Anchor:** last spread over government yields plus a damped peer move; else the issuer's bonds; else rating × maturity peers.
3. LightGBM corrects it for ticket size, staleness, rating and liquidity.
4. Conformal calibration produces 50/80/90% ranges.
5. Exact bond maths converts spread → yield → clean price; unpriceable cases get typed refusals.

Trade-offs: explainable anchor plus residual over a black box; spread target (comparable across bonds); real data only.

## 3. User Interface Design

`bondval serve`, six views: one bond's price within its 90% range, a 60-day fan chart over real trades by ticket size, the price build-up, drivers and flags; batch; backtests; speed; data; checks.

## 4. System Architecture & Technical Approach

- **Formulation:** spread s = y − r_FBIL(T), T = years to workout. Per bond, day d, ticket: ŝ = a + ĉ, with anchor a and ĉ a LightGBM fit of s − a on features dated before d; seven quantile models (pinball loss) give q_α. CQR scores E = max(q_lo − r, r − q_hi) over the last 3 months per rating × staleness × ticket group; served band [q_lo − Q̂, q_hi + Q̂], Q̂ the ⌈(n+1)(1−α)⌉-th score, α frozen monthly from ACI, never above nominal. Price P = Σ CF/(1+y)^t − accrued (simple yield in the final coupon period).
- **Data:** tolerant CBRICS reader; per-file multiplicity dedupe; conventions inferred per ISIN by reproducing NSE's (price, yield) pairs, tiered (exact, ₹0.10, ₹0.50). Models read only `MarketStore.as_of(d)`; caveats: terms from latest trades, 8% of trades excluded, NSDL snapshots back-fill ratings.
- **Why these tools:** Numba prices millions of cash flows a second; LightGBM handles mixed tabular features, quantile loss, millisecond inference; Parquet plus a per-bond row index give columnar loads and O(1) lookups; FastAPI is typed.

## 5. Invariants, Concurrency & Edge Conditions

Tested (300+ tests): price(yield(p)) = p; par on coupon dates; NSE conventions on real trades; monotone quantiles; **no look-ahead** (poisoning data dated ≥ *d* leaves valuations as of *d* bit-identical). Hypothesis fuzzes ISINs, any date and NaN/∞ tickets: always a valuation or `Unpriceable`, never a 500. `make run` derives window, date and demo bonds from the data (tested on 2023-only data). Concurrency: read-only engine; at most one job, two batches and four histories at once, others get instant 429s; bodies over 1 MB refused. Under 8 parallel batches, worst `/value` latency fell 5.1 s → 0.53 s.

## 6. Empirical Benchmarks & Performance Metrics

Walk-forward 2021-12 → 2026-12, quarterly retraining; 80,481 test prints (8,866 bonds) idle 7+ days, scored on the served ranges. Baselines: last traded spread or price carried forward; rating × tenor peer median.

| | result |
|---|---|
| 90% coverage | 0.904 [0.902, 0.906]; day-bootstrap [0.900, 0.908]; plain CQR 0.893 |
| 80% / 50% | 0.810 / 0.532 |
| 90% by ticket | inst 0.904, mid 0.908, retail 0.900 |
| 90% ₹ coverage | 0.919 where conventions fit NSE (80% of prints); 0.896 overall; retail 0.875 |
| MAE bp, 72,633 common rows | model 25.65; last spread 27.86; peer 69.06; last price 89.37 |
| MAE ₹/100 | model 0.774; last price 0.823 |

The model beats last spread every year and staleness bucket; ~3% of prints are refused (range > 500 bp). Environment: Windows 11, 16-thread Intel laptop, Python 3.12.13, numpy 2.5.5, pandas 3.1.2, LightGBM 4.7.0; NSE prints 2020-12-31 → 2026-12-03 (335,539 prints, 9,509 bonds). Speed: valuation p50 59.3 ms; 3,456 live bonds in 3.91 s; CI Docker (Linux, Python 3.12.8) build+run 98 s.

## 7. Trade-Off Analysis & Scalability Limits

- **Space for speed:** a committed 18 MB store and per-bond row index buy a 3-minute run without raw data, and fast lookups.
- 2021–26 doubled as development data (τ, calibration window, fallbacks).
- 20% of prints don't fit our conventions: ₹ figures flagged; there the last traded price is more accurate.
- Not modelled: instalments, record dates, call schedules.
- **10× bottlenecks:** convention inference (make incremental), full re-aggregation per build (month-partitioned Parquet), GBM training (subsample).

## 8. AI Assistance Audit Log

Tool: Claude Code (Claude Opus). `docs/ai-log.md` logs fourteen real AI-introduced flaws, e.g.:

- **Coupon bonds fitted as zero coupons:** a solved redemption accidentally fitted 457 coupon bonds (₹ errors up to ₹17); found by a fresh-context review.
