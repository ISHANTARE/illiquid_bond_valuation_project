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

- **Data:** tolerant CBRICS reader; dedupe by maximum per-file multiplicity (keeps genuine identical retail trades); coupon conventions inferred per ISIN by reproducing NSE's (price, yield) pairs. A print's yield is the one implied by its exact price when that matches NSE's (often rounded) yield, else NSE's.
- **No market look-ahead:** models read only `MarketStore.as_of(d)`. Caveats: static terms are inferred from each bond's latest trades, 18% of trades (unreconciled conventions) are excluded, and NSDL rating snapshots back-fill dated ratings (audited per year).
- **Model:** causal EWMA peer index; deterministic LightGBM (L1 point + seven quantiles); Mondrian CQR by rating × staleness (fallback staleness → rating → global, 3-month window) plus Adaptive Conformal Inference, whose final state is served.
- **Runtime:** Numba yield solving in the build, FastAPI, uv lockfile, Docker.

## 5. Invariants, Concurrency & Edge Conditions

Tested (240+ tests): price(yield(p)) = p; price decreasing in yield; par on coupon dates; accrued bounds; NSE conventions on real trades; monotone quantiles with the median inside every interval and ₹ quantiles mirroring yield quantiles; determinism; **no look-ahead** (poisoning data dated ≥ *d* leaves valuations as of *d* bit-identical, also on real data). Hypothesis fuzzes ISINs, dates and NaN/∞ tickets: always a valuation or `Unpriceable`. Concurrency: the API serves a read-only engine with idempotent caches. `tools/verify.py` re-derives ingest, pricing, curves, prints and ratings independently (`docs/verification.md`).

## 6. Empirical Benchmarks & Performance Metrics

Walk-forward 2021-12 → 2026-12, quarterly retraining; 66,467 test prints of bonds idle 7+ days.

| | result |
|---|---|
| 90% coverage | 0.893 [0.890, 0.895]; day-bootstrap [0.888, 0.897]; ACI 0.899 |
| 80% / 50% | 0.792 / 0.496 |
| 90% ₹ coverage | 0.894 where conventions fit NSE (86% of prints); 0.867 overall |
| MAE bp, 59,996 common rows | model 24.35; last spread 26.51; peer 61.44; last price 77.41 |
| paired gain vs last spread | -2.16 bp [-2.34, -1.96]; all-rows MAE 30.81, median 11.83 |
| MAE ₹/100 | model 0.709; last price 0.772 |

The model beats last spread every year and in every staleness bucket. Speed (Windows laptop, 16 threads): Numba 9,905,256 yield solves/s; 3,039-bond universe in 1.50 s; single valuation p50 87.5 ms; `make run` about 45 s; Docker run 33 s.

## 7. Trade-Off Analysis & Scalability Limits

- No DuckDB: pandas + Parquet suffices.
- The peer-move constant τ was chosen on 2023–26; choosing on 2022 alone picks a weaker move, but anchor MAE moves ≤ 1.9 bp/year across τ ∈ [60, 240] (`docs/results/sensitivity.md`); the edge comes from the walk-forward GBM.
- 14% of test prints don't fit our inferred conventions; their ₹ range is weaker (flagged when served).
- Callables use the last quoted call date (no published call schedules).
- **10× bottlenecks:** per-ISIN convention inference (make incremental), full re-aggregation per build (month-partitioned Parquet), per-request pandas lookups (precomputed per-bond state).

## 8. AI Assistance Audit Log

Tool: Claude Code (Claude Opus). `docs/ai-log.md` logs nine real AI-introduced flaws, e.g.:

- **Wrong yield convention:** "≤ 1 year → simple yield" reconciled only 22.8% of trades; a convention grid search and a real three-flow trade showed NSE uses simple yield only in the final coupon period.
- **Anchor worse than the baseline** (39.2 vs 31.9 bp): component isolation exposed peer-move noise.
- **Overclaimed coverage:** a fresh-context AI critique found the served ₹ range covered 85.8%, not 90% (rounded NSE yields, unserved ACI); fixed with price-implied yields and served ACI state.
