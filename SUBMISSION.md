**Submission Header:** Problem 2 – Illiquid Asset Valuation & Uncertainty Calibration
**Candidate Name:** [Full Name]
**Institution & Roll Identifier:** [College Name | Roll Number]
**GitHub Repository Link:** https://github.com/ISHANTARE/illiquid_bond_valuation_project
**Target Commit Hash:** [SHA]

## 1. Problem Definition

Most Indian corporate bonds, especially the retail NCDs Yubi Wealth sells, trade rarely. A platform must still quote a fair price today, for a given ticket size, with a range whose stated confidence holds on out-of-sample real trades.

## 2. Solution Approach with usecase

1. The user enters an ISIN, a ticket (₹ lakh) and a date.
2. An explainable **anchor**: the bond's last spread over government yields plus a damped peer move; else the issuer's other bonds; else the rating × maturity peer level.
3. LightGBM corrects it for ticket size, staleness, rating and liquidity.
4. Conformal calibration produces ranges with measured coverage.
5. Exact bond maths converts spread → yield → clean price; bad inputs get a typed refusal.

Trade-offs: an anchor plus residual rather than a black box, so prices decompose; spread as the target because it is comparable across bonds; real data only (4.5 M NSE trades, 2021–2026).

## 3. User Interface Design

`bondval serve` shows the price bracketed by its 90% range, a fan chart of daily as-of valuations with real trades coloured by ticket size (retail visibly pays up), the anchor → correction → range → price steps, and the model's top drivers.

## 4. System Architecture & Technical Approach

- **Data:** a tolerant CBRICS reader; dedupe by maximum per-file multiplicity (keeps genuine identical retail trades); coupon conventions inferred per ISIN by reproducing NSE's own (price, yield) pairs (50.0% of trades exact, 30.8% within ₹0.10); point-in-time ratings from NSE CF-CRD, else the NSDL snapshot, flagged.
- **No look-ahead:** models read only through `MarketStore.as_of(d)` (data dated before *d*).
- **Model:** causal EWMA peer index of weighted median spreads; deterministic LightGBM (L1 point + seven quantiles); Mondrian CQR by rating × staleness with parent fallback, plus Adaptive Conformal Inference.
- **Runtime:** Numba-parallel pricing kernels, FastAPI, uv lockfile, Docker.

## 5. Invariants, Concurrency & Edge Conditions

Tested invariants (220+ tests): price(yield(p)) = p; price strictly decreasing in yield; par on coupon dates; accrued bounds; NSE conventions reproduced on real trades to ₹0.002; monotone quantiles with the median inside every interval and price quantiles exactly mirroring yield quantiles; determinism; and **no look-ahead**: poisoning all data dated on or after *d* leaves views, anchors and valuations as of *d* bit-identical.

Edge cases: Hypothesis feeds random ISINs, dates and NaN/∞ tickets (always a sound valuation or `Unpriceable`, never an exception); matured bonds, weekends, missing curves, bucket boundaries, new issues, sentinel-maturity perpetuals, malformed CSVs.

## 6. Empirical Benchmarks & Performance Metrics

Walk-forward, monthly folds 2022-01 → 2026-11, quarterly retraining; 65,549 test prints of bonds idle for 7+ days.

| | result |
|---|---|
| 90% coverage | 0.886 [0.883, 0.888]; ACI 0.899 [0.896, 0.901] |
| 80% / 50% | 0.781 / 0.483 |
| MAE, bp of yield (59,151 common rows) | model 24.17; last spread 26.47; peer 61.34; last price 78.31 |
| MAE, ₹ per ₹100 | model 0.718; last price 0.782 |
| median 90% width; CRPS | 72.82 bp; 19.26 bp |

The model beats last spread in every year. Speed (Windows laptop, 16 threads, Python 3.12):

| | result |
|---|---|
| Numba pricing | 29,733,764 bonds/s |
| Yield solves | 6,220,890 per second |
| Universe batch | 3,039 bonds in 2.40 s |
| Single valuation latency | p50 104.9 ms, p99 121.9 ms |
| API latency | p50 120.9 ms |
| `make run` | about 45 s |

## 7. Trade-Off Analysis & Scalability Limits

- No DuckDB: pandas over Parquet suffices at 270 k prints.
- Mondrian groups buy per-group guarantees at the cost of width; thin groups fall back to their parent.
- NSDL rating snapshots can leak future grades (13–31% disagree with point-in-time grades yearly); reported per year and source.
- Callables use the last quoted call workout, because NSE publishes no call schedules.
- **10× bottlenecks:** per-ISIN convention inference (make incremental), full re-aggregation per build (month-partitioned Parquet), single-row LightGBM latency (batch requests or compile trees with treelite).

## 8. AI Assistance Audit Log

Tool: Claude Code (Claude Opus). Eight real AI-introduced flaws are logged in `docs/ai-log.md`, for example:

- **Wrong yield convention:** the AI encoded "≤ 1 year → simple yield". The reconciliation checkpoint showed only 22.8% of trades reconciled; a convention grid search and a real three-flow trade proved NSE uses simple yield only in the final coupon period (now 50.0% exact, 30.8% within ₹0.10).
- **Silently dropped files:** a strict CSV parser lost 81 files to an unquoted comma; fixed with a tolerant reader.
- **Anchor worse than the baseline:** 39.2 bp vs last spread's 31.9 bp on the first real run; component isolation exposed peer-move noise; a damped move fixed it.
