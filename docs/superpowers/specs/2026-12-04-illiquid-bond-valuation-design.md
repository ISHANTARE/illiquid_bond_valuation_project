> **Historical document:** the design as written on 2026-12-04, before the build. Some choices changed during and after it (for example the calibration groups, the served adaptive alpha and the refusals). The current design is in [README.md](../../../README.md) and [SUBMISSION.md](../../../SUBMISSION.md); what changed and why is in [docs/ai-log.md](../../ai-log.md).

# Illiquid Corporate Bond Valuation & Uncertainty Calibration — Design

**Date:** 2026-12-04 · **Problem:** Yubi Engineering Campus Challenge, Problem 2 · **Hard deadline:** Sunday 2026-12-06 17:00 IST (commit freeze)

## 1. Intent

Build an engine that answers the question a retail bond platform like Yubi's Aspero faces every day: *this corporate bond hasn't traded in weeks — what is it worth today, for this ticket size, and how sure are we?* The output is a fair price plus a full predictive distribution (5th–95th percentiles) whose stated confidence is **provably honest on real Indian market data**.

Two audiences:
- **Yubi's evaluators** (company submission): must satisfy the challenge brief exactly (repo layout, one-command run, pinned deps, invariant tests, ≤800-word SUBMISSION.md, live defense).
- **The candidate as a personal project**: depth and quality matter beyond the minimum; the candidate must understand and be able to defend every layer live.

Why this problem: Yubi Wealth (Aspero) sells high-yield (9–13.5%) Indian corporate bonds that rarely trade after issue. Valuing them between trades is a core, unsolved-by-lookup problem for that business.

## 2. Goals, non-goals, anti-goals

**Goals**
1. Price illiquid Indian corporate bonds from **real data only** (NSE trades, FBIL government curve, NSDL reference data). No synthetic market data.
2. Predictive intervals whose empirical coverage matches nominal coverage (e.g. 90% → ~90%) on out-of-sample, walk-forward tests, overall and per rating/staleness group.
3. Beat simple baselines on "illiquid events" (bonds that had gone quiet) by a clear margin.
4. Fair price **for a given ticket size** (retail vs institutional).
5. Every valuation is explainable: anchor + correction + interval + comparables + top drivers.
6. Exact, tested fixed-income math (schedules, day count, accrued, price↔yield, yield-to-worst).
7. Fast: whole-universe batch valuation and low-latency single valuations, benchmarked.
8. Full compliance with the challenge's repository and submission mandates.

**Non-goals**
- Floating-rate bonds, market-linked debentures (MLDs), convertibles/OCDs, partly-paid instruments — detected and refused, not priced.
- Pricing G-Secs/SDLs (they form the risk-free curve, not the target).
- Intraday/live pricing or a live data feed; valuation is end-of-day ("as of start of day d, using data through d−1").
- Complete historical rating reconstruction: point-in-time ratings come only from NSE CF-CRD disclosures where available; elsewhere the NSDL snapshot is used and flagged (§6.3).
- Liquidity / time-to-next-trade forecasting and distress-regime detection (possible later work).

**Anti-goals** (failure even if it "works")
- Any look-ahead leakage in features, calibration or evaluation.
- Over-confident intervals (coverage well below nominal) presented as sound.
- Black-box answers with no breakdown.
- Hardcoded per-bond values or lookup tables (explicitly disqualifying in the brief).
- A one-command run that fails on a clean machine or exceeds 3 minutes.
- Any commit to the submitted branch after the deadline.

## 3. Constraints

- **Repo layout (mandated):** `README.md`, `SUBMISSION.md`, `Dockerfile`, `src/`, `tests/` at the root.
- **One command** in README (`make run` and/or `docker run …`) builds and runs end-to-end on bundled sample data in **≤ 3 minutes**.
- **Strict pinning:** lockfile with exact versions (and hashes) — unpinned or failing builds are instant failure.
- **Invariant tests** must demonstrate core guarantees.
- **SUBMISSION.md ≤ 800 words**, following the brief's 8-section template, including the mandatory AI-assistance audit log with at least one real AI-introduced bug, its diagnosis and fix.
- **Data licensing:** NSE/FBIL/CCIL restrict commercial use. This is a non-commercial academic submission; ship a modest processed snapshot plus the scripts that rebuild it.
- GitHub file size limit 100 MB; keep the committed snapshot well under that and avoid Git LFS (evaluator clones may not fetch LFS objects).

## 4. Data (already collected)

| Dataset | Location | Content |
|---|---|---|
| NSE CBRICS trades | `BricsOnlineNSEIndia/*.csv` (310 files, 1.1 GB, manual downloads 2021-01-01 → 2026-12-04) | Per trade: deal types, ISIN, listed flag, issuer, coupon, description, **clean price per ₹100 FV**, **yield**, yield type (YTM/YTC/YTP), put/call date, trade value (₹ lakh), timestamp, settlement date, Reported vs RFQ, settlement status |
| FBIL G-Sec daily file | `data/raw/fbil/fbil_gsec_YYYY-MM-DD.xlsx` (`tools/fetch_fbil.py`) | Sheet "Par Yield": ~200 tenors, YTM semi-annual and annualised; sheet "G-Sec": every G-Sec price/YTM |
| NSE credit-rating disclosures (CF-CRD) | `CF-CRD-*.csv` (project root, 6 yearly files, 2021 → 2026-12-04; manual download from NSE corporate filings) | Issuer filings of rating actions per ISIN: agency, rating, outlook, action (New/Reaffirm/Upgrade/Downgrade), **date of credit rating**, filing date, earlier-rating columns. 213 k rows → 15.6 k distinct dated events on 3,176 ISINs; meaningful from 2023 |
| NSDL reference | `data/raw/nsdl/List_of_securitites*.xlsx` (Active + Matured), `IssuerWise_*`, `RestructuringDetails_*` | Per ISIN: issuer, face value, issue size, allotment/redemption dates, coupon rate & type (simple/compounding), **interest frequency**, **current credit rating string**, sector, PSU flag, issuer nature, status; old→new ISIN map |

**Facts established during profiling** (drive design decisions):
- 5.34 M raw rows → **3.68 M unique trades**, 13,307 ISINs; coverage has no gaps beyond market holidays.
- One bond's description contains an unquoted comma (`FVRS 250,000.00`): rows have 19 fields. The ingest must rejoin column 6 (description); a strict CSV parser silently drops 81 files.
- Overlapping download windows create duplicates. Plain exact-row dedupe can also delete genuinely identical trades (same bond, price, minute, size). **Correct dedupe:** for each identical row, keep the *maximum multiplicity observed within any single file*, not 1.
- Volume: 60 k trades (2021) → 2.37 M (2026); RFQ dominates recent years.
- Outliers: ~133 price ≤ 0, ~13 k price > 200, ~3.2 k yield ≤ 0, ~560 yield > 30.
- ~12% of trades are on coupon = 0 bonds (zero-coupon / cumulative with redemption premium); ~22 k perpetual-bond trades (quoted to call).
- NSDL coverage of ISINs traded 2025+: 73.5% of bonds in the securities list; bond-level rating for 58% of bonds / 88% of trades; adding issuer-level rating (sibling bond) → **98.2% of trades**. Ratings span AAA … D.

## 5. Approaches considered

| | Approach | Trade-off |
|---|---|---|
| A | Structural hierarchical spread model (rating×tenor curves + sector + issuer + bond effects, Kalman-tracked) | Highly explainable, classic quant; interval honesty depends on Gaussian assumptions that real Indian credit data (fat tails, jumps) violates |
| B | Pure LightGBM on spread + conformal prediction | Best accuracy, distribution-free coverage guarantee; weak to defend ("the model said so") |
| **C (chosen)** | **Explainable anchor → LightGBM residual correction → conformalized quantile intervals** | Every price decomposes into a trader-legible anchor plus a learned correction; conformal gives the provable coverage the brief asks for; each layer independently testable |

**Chosen: C**, plus these enhancements (agreed): ticket-size-aware pricing; an as-of data layer that makes look-ahead impossible; full quantile distribution with calibration curves and proper scoring; proper handling of callable/puttable bonds and zero-coupon-with-premium bonds; per-valuation explanation; adversarial input robustness with property-based tests; Numba-accelerated batch performance with benchmarks; a small web UI.

Rejected extras: deep learning/transformers (little gain on tabular data, hurts defensibility); LLMs (no pricing value); issuer graph models (sparse relationship data).

## 6. Design

### 6.1 Observation unit and target

- **Valuation clock:** end-of-day. A valuation "as of day *d*" may use only data with trade date ≤ *d−1*. (Intraday ordering is not modelled; this removes all same-day leakage questions.)
- **Observation (a "print"):** (ISIN, trade date, size bucket) with value-weighted average yield and clean price, trade count and total value. Size buckets by trade value: **retail** < ₹10 lakh, **mid** ₹10 lakh–₹1 crore, **institutional** ≥ ₹1 crore (exact boundaries: builder may tune after looking at the distribution, but must be fixed before evaluation).
- **Modelled quantity: spread** = bond yield (as reported by NSE, annualised) − FBIL annualised par yield interpolated at the bond's remaining life to the relevant workout date (maturity, or call/put date for YTC/YTP). Spread, not price, is modelled because it is comparable across bonds and maturities; the pricing core converts spread → yield → price.

### 6.2 Data pipeline (`src/…/data`)

1. **Ingest NSE:** tolerant CSV parser (rejoin description field on extra commas; reject and count any other malformed row), per-file max-multiplicity dedupe, typed columns, parquet output.
2. **Clean:** keep Settled trades; drop Inter Scheme Transfer and BuyBack deal types; drop price ≤ 0, yield ≤ 0 or > 50%; drop instruments out of scope (floating, MLD — detected from rating strings like `PP-MLD` and description keywords, convertibles/OCD, partly paid); map restructured old ISINs to new. Every drop is counted by reason in a data-quality report (no silent filtering).
3. **Ingest FBIL:** par-yield curve per date (annualised column), stored long-form (date, tenor, yield).
4. **Ingest NSDL:** union Active + Matured lists; parse rating string → agency list, best/worst rating notch (AAA=1 … D=max), outlook; parse frequency, coupon type, dates, face value, issue size, sector, PSU, issuer nature. Issuer-level rating fallback from sibling bonds (flagged as such).
5. **Convention inference by reconciliation:** for each ISIN, NSE gives (price, yield) pairs. Try candidate conventions (frequency ∈ {annual, semi-annual, quarterly, monthly, at-maturity}; for coupon-0 bonds, solve for the implied redemption amount) and keep the one that reproduces reported prices from reported yields within tolerance across that bond's trades. Bonds that cannot be reconciled are flagged and excluded from training (counted in the data-quality report). The **reconciliation rate** is itself a reported validation of the pricing core on real data.
6. **Processed store:** Parquet files queried through DuckDB.

### 6.3 As-of data layer (no look-ahead, by construction)

All model code reads market data through a single interface, e.g. `store.as_of(d)`, which only exposes rows with trade date < *d*. Feature builders, the peer index, the calibration window and the explanation's "comparables" all go through it. A test poisons all data on/after *d* (e.g. sets yields to 999) and asserts valuations as of *d* are bit-identical — the leakage invariant.

**Rating policy (point-in-time first):**
1. **Issuer key** = ISIN characters 4–7 (e.g. `INE`**`115A`**`07RE1` → `115A`), which is more robust than matching issuer names across sources.
2. Rating used for a valuation as of *d* = the latest **dated** rating event (CF-CRD) with rating date < *d* for the bond; else for the issuer; else the **NSDL current snapshot**, flagged `rating_source=snapshot`.
3. Point-in-time CF-CRD events also give features: days since the last rating action and the type of the last action (upgrade/downgrade), known only from their dates onward.
4. **Leakage audit (reported):** where both exist for 2025+ trades, the snapshot rating differs from the point-in-time rating on **8.3%** of trades. That is an upper bound on snapshot leakage, since part of the difference is just different agencies' ratings. The backtest reports accuracy and coverage separately for `rating_source=point-in-time` and `rating_source=snapshot`.
5. **Data window (candidate's decision): the full 2021-01-01 → 2026-12-04 history** (~3.68 M trades, ~13 k bonds). Point-in-time coverage is thin before 2024, so snapshot leakage risk grows the further back a trade is. Handling: every metric is also reported **per calendar year** and **per `rating_source`**. The leakage audit (snapshot vs point-in-time mismatch rate) is computed per year. Bonds that matured before the NSDL snapshot and are absent from it get issuer-level or point-in-time ratings only, else `rating=unknown`, which is a feature value, not a drop. The residual limitation is stated in SUBMISSION.md.

Measured point-in-time coverage (trade-weighted, bond-or-issuer level): 22% of 2024 trades, 17.5% of 2025, 16.4% of 2026. The snapshot remains the main source, and CF-CRD corrects it and exposes rating changes.

### 6.4 Pricing core (`src/…/core`)

- **Conventions:** SEBI-standard Actual/Actual day count (365, or 366 when the period includes 29 Feb) for interest and accrual; yields annualised (XIRR-style, NSE convention); clean price quoted per ₹100 face value; accrued interest from last coupon date to settlement date.
- **Schedule:** generated backward from maturity at the inferred frequency. Simplification (builder's call, must be documented): holiday/business-day shifts may be ignored if reconciliation shows the error is negligible.
- **Functions:** cash-flow schedule, accrued interest, dirty/clean price from yield, yield from price (robust root-finding — Newton with bisection fallback), yield-to-worst over call/put dates, spread to curve.
- **Implementation:** vectorised NumPy/Numba kernels for batch use (millions of price↔yield solves per second is the target, measured not promised).

### 6.5 Peer index

Daily robust spread level per **peer group = rating bucket × tenor bucket** (rating buckets e.g. AAA, AA+/AA/AA−, A+/A/A−, BBB band, sub-investment-grade; tenor buckets e.g. <1y, 1–3y, 3–5y, 5–10y, >10y — final boundaries are the builder's call), computed from as-of data as a trade-value-weighted robust median, smoothed over time (EWMA or local-level Kalman; builder's call). Used for: anchor adjustment, a fallback anchor, and features. Its change between two dates, Δ_peer, measures "how the market moved for bonds like this one".

### 6.6 Anchor (explainable layer)

For bond *b*, as of *d*, ticket bucket *k*:
1. **Own history:** last observed spread of *b* (preferring the same size bucket) at date *t₀* within a lookback window (e.g. 180 days) → `anchor = s_b(t₀) + Δ_peer(t₀ → d)`.
2. **Issuer:** else the issuer's other bonds' latest spreads, each adjusted by Δ_peer and by the peer-curve tenor difference, combined by recency weighting.
3. **Peer:** else the peer index level for *b*'s group at *d*.

Anchor type (own/issuer/peer), its age and its source trades are retained for features and explanation.

### 6.7 Residual model

LightGBM regression of `realised spread − anchor spread`. Feature families (final list: builder's call): anchor type and age (staleness); rating notch, agency count, issuer-level-fallback flag; remaining tenor; coupon, frequency, zero-coupon/premium flag, workout type (YTM/YTC/YTP); sector, PSU, issuer nature, secured/unsecured where available; issue size, face value; **ticket size bucket and log trade value**; recent liquidity (bond and issuer trade counts, last 30 days); peer-group dispersion and recent Δ_peer; days since issue. Determinism: fixed seeds, `deterministic=True`, fixed thread count.

### 6.8 Predictive distribution (conformal layer)

- LightGBM quantile models for the residual at α ∈ {0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95}; quantile crossing removed by sorting (monotone rearrangement).
- **Conformalized quantile regression (CQR)** with a **time-respecting calibration window** (the most recent block of data before the test block, never after), **Mondrian** groups = rating bucket × staleness bucket, so each group gets its own coverage guarantee.
- Mondrian groups with too few calibration points (builder sets the minimum, e.g. 200) fall back to their parent group (rating bucket only, then global) — recorded in the valuation's flags.
- **Adaptive Conformal Inference** (online α adjustment) across the walk-forward sequence to keep coverage under drift. Report coverage with and without ACI.
- Spread quantiles map to yield quantiles, and then to **price quantiles in reverse order** (price is strictly decreasing in yield), so the transformation is exact.

### 6.9 Valuation output

`value(isin, as_of, ticket_size)` returns either a **Valuation** or a typed **Unpriceable(reason)** (unknown ISIN, matured, out-of-scope instrument, no curve for date, unreconcilable conventions…). A Valuation contains: clean & dirty price, yield, spread, accrued; quantiles of spread/yield/price; anchor (type, value, age, source trades); model correction; top feature contributions (LightGBM's built-in SHAP-style contributions); comparables used; data-quality flags (issuer-level rating used, etc.).

### 6.10 Evaluation protocol

- **Walk-forward:** expanding training window starting 2021-01; monthly test folds from 2022-01 to 2026-11 (the first year is training-only warm-up). Train on data before the fold, calibrate on the block just before the test month, test on the month. The full run may retrain quarterly and roll calibration monthly if monthly retraining is too slow (builder's call; documented). A fast mode with fewer folds runs within the 3-minute budget; the full run is a separate command.
- **Training uses all in-scope prints** (liquid and illiquid); only the *test* set is restricted.
- **Test set = illiquid events:** prints of bonds with no trade in ≥ 7 days before the valuation date; report slices ≥ 7, ≥ 30, ≥ 90 days and "issuer-only" / "peer-only" anchor cases.
- **Baselines:** (1) last traded price, (2) last spread carried forward unchanged, (3) peer-group median spread.
- **Metrics:** MAE/RMSE in bp of yield and in ₹ per ₹100; coverage at 50/80/90% with binomial confidence intervals, overall and per Mondrian group; mean interval width; pinball loss and CRPS; PIT histogram and calibration curve plots; ticket-size effect (retail vs institutional spread difference). Environment and data assumptions recorded with every report.
- **Performance benchmarks:** price↔yield kernel throughput; full-universe batch valuation time; single-valuation API latency p50/p95/p99.

### 6.11 Invariants (tested)

1. **Pricing math:** `price(yield(p)) == p` within 1e-8; price strictly decreasing in yield; a bond priced at its coupon rate on a coupon date (matching convention) is at par; 0 ≤ accrued ≤ one period's coupon; yield-to-worst ≤ yield-to-maturity for callables.
2. **Distribution sanity:** quantiles monotone; median within every central interval; all price quantiles > 0; price quantiles are exactly the reversed mapping of yield quantiles.
3. **No look-ahead:** poisoning future data leaves every valuation bit-identical.
4. **Determinism:** same data + config → identical outputs.
5. **Input safety:** malformed or adversarial inputs (NaN, extreme yields, unknown/matured ISIN, missing rating, date with no curve) → `Unpriceable` with reason or a flagged widened interval; never an exception, NaN or silently confident answer. Property-based tests (Hypothesis) generate such inputs.
6. **Ingest correctness:** comma-in-description rows parsed; dedupe preserves genuine identical trades within a file.

Coverage matching nominal is an **empirical acceptance criterion** (reported with confidence intervals), not a unit invariant.

### 6.12 Interfaces

- **CLI:** `build` (ingest + clean + store), `backtest [--fast|--full]`, `value ISIN --as-of --ticket`, `bench`, `serve`.
- **Out-of-sample input contract:** the brief says solutions will be run on unseen data. `build` therefore accepts *any* folder of NSE CBRICS exports in the standard 18-column format (plus FBIL/NSDL files), and `backtest`/`value` run on whatever was built. README documents the expected input formats, so evaluators can drop in a different date range.
- **API:** FastAPI — `GET /value?isin=&as_of=&ticket=`, `GET /bond/{isin}` (reference + recent prints), `GET /health`.
- **UI:** one static page served by the API, no front-end build step: ISIN search, ticket size and as-of date inputs; price/yield/spread headline; fan chart of the quantiles over recent history with actual trades overlaid; anchor/correction/interval breakdown; comparables table.

### 6.13 Repository & delivery

```
README.md            run commands, architecture/execution flow
SUBMISSION.md        ≤800 words, the brief's 8-section template
Dockerfile           pinned base image; runs the fast end-to-end pipeline
Makefile             run / full / test / bench / serve
pyproject.toml + lockfile (exact pins with hashes)
src/<package>/       data/ core/ model/ eval/ api/ cli
tests/               unit, invariant, property-based, leakage, adversarial, ingest
tools/               data fetch scripts (fetch_fbil.py)
data/sample/         committed processed snapshot used by the one-command run
data/SOURCES.md      provenance, gaps, terms
docs/                this design, AI-assistance log, benchmark reports
```

- Raw data (1.1 GB NSE, FBIL xlsx) is **not** committed; the processed sample snapshot is (target < 50 MB total).
- `make run` / `docker run`: load sample → fast walk-forward backtest → print headline metrics and write a report (markdown + plots) — must finish in ≤ 3 min on a typical laptop, including the image build.
- Numbers quoted in SUBMISSION.md come from the **full** run on all 2021–2026 data; the fast run reproduces a stated subset and its numbers are labelled as such.
- **Runtime:** Python 3.12 (`python:3.12-slim` base image), dependencies locked with `uv` (`uv.lock`, exact versions and hashes).
- **Docker verification:** Docker is not installed on the development machine. The Dockerfile is verified by a GitHub Actions workflow that builds the image and runs the one-command pipeline, timing it against the 3-minute budget, before the freeze. Local development runs natively with `uv`.
- An **AI-assistance log** (`docs/ai-log.md`) is kept throughout; first entry: the comma-in-description parsing failure that silently dropped 81 files and its fix.

## 7. Open questions for the candidate

1. **Repo visibility vs data terms:** a public repo would publish an NSE/FBIL-derived data snapshot. The brief also allows a private repo with access for Yubi's reviewers. Which one?
2. **GitHub account and repo name** to use (and the candidate's name and roll number for the SUBMISSION header, filled in by the candidate).

## 8. Decided vs left to the builder

**Decided:** Approach C with the listed enhancements; real data only; end-of-day as-of semantics; spread as modelled quantity; print-level aggregation with three ticket buckets; full 2021–2026 window with point-in-time-first ratings and per-year / per-rating-source reporting; CQR + Mondrian (rating × staleness) + ACI; the invariant list; LightGBM; Python; FastAPI + static UI; repo layout per brief.

**Left to the builder:** package name; exact bucket boundaries (rating, tenor, staleness, ticket) and lookback windows; peer-index smoothing method; final feature list and hyperparameters; fold sizes and calibration-window length; chart library for the UI; dependency/lock tooling (must pin exactly with hashes); curve interpolation method (must be documented); whether holiday shifts in schedules matter (decide from reconciliation results).
