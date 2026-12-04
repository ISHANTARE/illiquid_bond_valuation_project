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
5. Exact bond maths converts spread → yield → clean price; bad inputs get a typed refusal.

Trade-offs: explainable anchor plus residual over a black box; spread as the target (comparable across bonds); real data only (4.5 M NSE trades, 2021–26).

## 3. User Interface Design

`bondval serve`: the price bracketed by its 90% range, a fan chart of daily valuations over real trades coloured by ticket size (retail visibly pays up), the anchor → correction → range → price steps, top drivers and plain-language flags.

## 4. System Architecture & Technical Approach

- **Data:** tolerant CBRICS reader; dedupe by maximum per-file multiplicity; coupon conventions inferred per ISIN by reproducing NSE's (price, yield) pairs, tiered by fit (exact, ₹0.10, ₹0.50). A print's yield is the one implied by its exact price when that matches NSE's (often rounded) yield, else NSE's.
- **No market look-ahead:** models read only `MarketStore.as_of(d)`. Caveats: static terms are inferred from each bond's latest trades, 7% of trades (unreconciled conventions) are excluded, and NSDL rating snapshots back-fill dated ratings (audited per year).
- **Model:** causal EWMA peer index; deterministic LightGBM (L1 point + seven quantiles); Mondrian CQR by rating × staleness (fallback staleness → rating → global, 3-month window) plus Adaptive Conformal Inference, whose final state is served.
- **Runtime:** Numba yield solving in the build, FastAPI, uv lockfile, Docker.

## 5. Invariants, Concurrency & Edge Conditions

Tested (240+ tests): price(yield(p)) = p; price decreasing in yield; par on coupon dates; accrued bounds; NSE conventions on real trades; monotone quantiles with the median inside every interval and ₹ quantiles mirroring yield quantiles, widened by the fit tier; determinism; **no look-ahead** (poisoning data dated ≥ *d* leaves valuations as of *d* bit-identical, also on real data). Hypothesis fuzzes ISINs, dates and NaN/∞ tickets: always a valuation or `Unpriceable`. Concurrency: the API serves a read-only engine with idempotent caches. `tools/verify.py` re-derives ingest, pricing, curves, prints and ratings independently (`docs/verification.md`).

## 6. Empirical Benchmarks & Performance Metrics

Walk-forward 2021-12 → 2026-12, quarterly retraining; 80,733 test prints (9,037 bonds) idle 7+ days.

| | result |
|---|---|
| 90% coverage | 0.892 [0.890, 0.894]; day-bootstrap [0.888, 0.896]; ACI 0.899 |
| 80% / 50% | 0.792 / 0.495 |
| 90% ₹ coverage | 0.908 where conventions fit NSE (80% of prints); 0.883 overall |
| MAE bp, 72,703 common rows | model 25.69; last spread 27.87; peer 69.08; last price 90.34 |
| paired gain vs last spread | -2.18 bp [-2.35, -2.01]; all-rows MAE 33.01, median 12.70 |
| MAE ₹/100 | model 0.794; last price 0.823 |

The model beats last spread every year and in every staleness bucket. Speed (Windows laptop, 16 threads): Numba 5,563,697 yield solves/s; 3,546-bond universe in 2.92 s; single valuation p50 119.5 ms; `make run` 40 s; Docker build+run 113 s in CI.

## 7. Trade-Off Analysis & Scalability Limits

- No DuckDB: pandas + Parquet suffices.
- The peer-move constant τ was chosen on 2023–26, but anchor MAE moves ≤ 1.9 bp/year across τ ∈ [60, 240] (`docs/results/sensitivity.md`).
- 20% of test prints don't fit our inferred conventions exactly; their ₹ range adds the fit tolerance (up to ₹0.50) and is flagged when served.
- Callables use the last quoted call date (no published call schedules).
- **10× bottlenecks:** per-ISIN convention inference (make incremental), full re-aggregation per build (month-partitioned Parquet), per-request pandas lookups (precomputed per-bond state).

## 8. AI Assistance Audit Log

Tool: Claude Code (Claude Opus). `docs/ai-log.md` logs ten real AI-introduced flaws, e.g.:

- **Wrong yield convention:** "≤ 1 year → simple yield" reconciled only 22.8% of trades; a convention grid search and a real three-flow trade showed NSE uses simple yield only in the final coupon period.
- **Anchor worse than the baseline** (39.2 vs 31.9 bp): component isolation exposed peer-move noise.
- **Overclaimed coverage:** a fresh-context AI critique found the served ₹ range covered 85.8%, not 90% (rounded NSE yields, unserved ACI); fixed with price-implied yields and served ACI state.
