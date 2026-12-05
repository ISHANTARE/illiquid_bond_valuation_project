# AI-assistance audit log

Every entry records a flaw introduced or missed by the AI assistant (Claude, via Claude Code), how it was found, and the fix. Entries are real, in date order.

## 1. CSV parser silently dropped 81 files (2026-12-04, Claude Code)
- **Flaw:** the first NSE CBRICS profiler read each CSV with a strict parser (pyarrow) inside a broad `try/except` that skipped unreadable files. One bond (`INE540P07244`) has an unquoted comma in its description (`FVRS 250,000.00`), giving 19 fields; every file containing that bond raised, and 81 whole files vanished without a trace.
- **Diagnosis:** the coverage profile showed ~450 missing weekdays instead of the ~112 market holidays expected. Re-reading one "missing" day by hand showed the 19-field row.
- **Fix:** a tolerant reader that rejoins the extra fields into the description column (column 6) and counts (never swallows) any other malformed row. Pinned by `tests/data/test_nse.py::test_comma_in_description_rejoined`.

## 2. FBIL fetcher rejected legacy `.xls` files (2026-12-04, Claude Code)
- **Flaw:** `tools/fetch_fbil.py` validated downloads by the ZIP magic number (`PK`) of `.xlsx`. FBIL's files before 2023 are legacy OLE2 `.xls` (`D0 CF 11 E0`), so 534 valid files were logged as failures, which looked like an FBIL outage.
- **Diagnosis:** inspecting the first bytes of a "failed" response showed an OLE2 header, not an HTML error page.
- **Fix:** accept both magic numbers and save with the matching extension; the loader reads `.xls` with `xlrd` and `.xlsx` with `openpyxl`.

## 3. Wrong yield convention assumed for short bonds (2026-12-04, Claude Code)
- **Flaw:** the first hand reconciliation priced a 3-month bond with compound yield `(1+y)^(d/365)` and was off by 0.065 per ₹100.
- **Diagnosis:** NSE quotes bonds with ≤ 1 year residual life on a simple (money-market) yield basis `1 + y·d/365`; this reproduces NSE's clean prices exactly (LIC HF 7.73% 2027: 99.8180 and 99.8016).
- **Fix:** `basis="auto"` in the pricing core (simple ≤ 365 days, compound beyond), pinned by `tests/core/test_pricing.py` on real trades.

## 4. Wrong expected trade count would have endorsed deleting 830 k real trades (2026-12-04, Claude Code)
- **Flaw:** the build plan stated the deduped CBRICS total should be "about 3.68 M, slightly more than exact-dedupe's 3,684,357". The correct per-file max-multiplicity dedupe gives **4,511,643** (+22%). Had the plan's number been trusted, the obvious "fix" was to fall back to exact dedupe, deleting ~827 k genuine trades.
- **Diagnosis:** compared multiplicities of identical rows across overlapping, independently downloaded files: of 660,074 rows present in more than one file, only 2 differ in within-file multiplicity. NSE's export reproduces the repeats deterministically, so they are real trades: 97% RFQ, median ticket ₹0.2 lakh (many retail clients filling at the same price in the same minute).
- **Fix:** kept the max-multiplicity rule; corrected the expectation; the duplicate-preservation behaviour is pinned by `tests/data/test_nse.py::test_duplicate_within_file_preserved`. Retail-ticket pricing depends on these prints.

## 5. The "fix" for entry 3 was itself wrong: simple yield applies to the final coupon period, not to "under a year" (2026-12-04, Claude Code)
- **Flaw:** after entry 3, the assistant encoded the rule "residual life ≤ 1 year → simple yield". It matched the one bond it was checked on (a single remaining annual coupon), so it looked verified.
- **Diagnosis:** the convention-inference checkpoint on all 13 k ISINs reconciled only **22.8%** of trades. The largest failures were monthly-coupon retail NCDs with < 1 year left but several flows remaining. A grid search over conventions on the 300 most-traded bonds preferred "simple only when one flow is left" for 203 bonds vs 4 for "≤ 1 year"; a real 87-day, three-flow Muthoot MCRED trade reproduces NSE's price to 0.0012 only with compound discounting.
- **Fix:** `basis="auto"` = simple iff exactly one cash flow remains and it is within a year; per-bond basis candidates (auto/compound/simple) because NSE's data mixes quoting conventions; an `approx` tier (≤ ₹0.10 per ₹100) for bonds whose unpublished coupon schedules leave small residuals. Trade-weighted reconciliation: 22.8% → 50.0% exact + 30.8% approx. Pinned by `tests/core/test_pricing.py::test_short_multi_flow_bond_compound_matches_nse`.

## 6. A plausible anchor design lost to the naive baseline (2026-12-04, Claude Code)
- **Flaw:** the design (written with AI help) rolled a bond's last spread forward by the full change in its peer-group index and preferred an older same-ticket-size print over a fresher one. It sounded right; it was worse than doing nothing.
- **Diagnosis:** the first real walk-forward run scored the model at 39.2 bp MAE against 31.9 bp for "last spread unchanged". Isolating components on 13,410 illiquid 2026 prints: last spread alone 30.3 bp, plus the full peer move 32.9 bp. A daily peer median mixes whichever bonds traded that day, so short-horizon moves are mostly composition noise; the same-bucket rule had picked a staler print 1,651 times.
- **Fix:** damp the peer move with a credibility weight β = age/(age+120 days) (chosen on 2023–26 data: 25.6 → 25.4 bp), anchor on the bond's latest trading day, extend the own-print lookback to 730 days, and add mean-reversion and momentum features. Also found that the comparison itself was unfair: `mae()` drops NaN rows, so the baseline was scored only on bonds with history; baselines are now compared on common rows. Full run: model 24.17 bp vs last spread 26.47 bp, better in every year 2022–26.

## 7. Two tables, one column name: silent `_x`/`_y` suffixes (2026-12-04, Claude Code)
- **Flaw:** the bond reference table was built by outer-merging NSDL data with inferred conventions; both had a `frequency` column, so pandas renamed them `frequency_x`/`frequency_y` and the engine raised `KeyError: 'frequency'` on the first real bond. The hand-built test fixture had only one such column, so every unit test passed.
- **Fix:** NSDL's column is renamed `nsdl_frequency` (the reconciled frequency wins); regression test `tests/data/test_build.py::test_bonds_columns_have_no_merge_suffixes` builds the table the way the real build does.

## 8. A crash after 37 minutes of compute (2026-12-04, Claude Code)
- **Flaw:** the report's rating-leakage audit compared grades with `!=` on arrays holding pandas `NA`, which raises "boolean value of NA is ambiguous". The tiny test store never produced a missing grade, so the bug surfaced only at the end of the first full backtest.
- **Diagnosis/fix:** the results file is written before the report, so nothing was lost: the audit was rewritten with NA-aware string comparisons, `bondval report` regenerates the report from saved results, and `tests/eval/test_backtest.py::test_leakage_audit_handles_missing_grades` pins it.

## 9. Coverage claimed in spread space, shown to users in ₹ (2026-12-04, found by a fresh-context AI critique)
- **Flaw:** the assistant reported 90% coverage in *spread* space (0.886) and labelled the UI range "9 times out of 10", while the UI shows a *₹* range. A separate reviewer agent computed ₹ coverage from the saved backtest results: 85.8%. Adaptive conformal (ACI) also appeared in the headline (0.899) but wasn't used when serving.
- **Diagnosis:** NSE sometimes prints yields rounded to whole percent while the price is exact; 5% of prints had > 20 bp between NSE's yield and the yield implied by its price, and 1% > 259 bp. Independent verification then showed inferred conventions reproduce NSE on 98.3% of the trades used to infer them but 78.3% of older trades, worst for zero-coupon/cumulative bonds.
- **Fix:** a print's yield is the price-implied yield when it matches NSE's within the printed rounding, else NSE's own (`yield_source`); ₹ and spread ranges then mirror exactly. ₹ coverage is reported overall (0.867) and where conventions fit (0.894, 86% of prints); bonds whose latest print doesn't fit are flagged when served. The backtest's final ACI state is saved and served, CQR falls back to staleness before rating with a 3-month window, and the report adds day-clustered bootstrap CIs and all-rows MAE.

## 10. A third of NSE's bonds refused: zero coupons that weren't zero (2026-12-04, found by testing the UI with a real NSE file)
- **Flaw:** convention inference took the coupon as the *most common* value in NSE's coupon field. NSE reports 0.0 on many trades of coupon-paying bonds (AKME Fintrade 12% NCD: 3,101 trades, mostly coupon 0.0), so these bonds were treated as zero-coupon, nothing reconciled, and they were refused. Maturity came only from NSDL or a description token, so bonds with no NSDL row and a date glued to text ("7.05NCD01DC31") had no terms at all. Candidate ranking also compared "trades within ₹0.10" before tiers, so a fit with one close trade beat a fit with every trade within ₹0.50.
- **Diagnosis:** the user tried ISINs from an NSE file in the UI and many were refused; valuing all 488 ISINs of that file showed 37% failing on conventions, and a per-bond replay showed the zero-coupon and missing-maturity cases. 33% of traded ISINs (18% of trades) were excluded.
- **Fix:** try every coupon the data suggests (NSE's most common *positive* value, NSDL's, the description's) and let reconciliation choose; take maturity from NSE's Put/Call Date on YTM trades when NSDL has none (agrees with NSDL for 99.6% of bonds); rank candidates by tier first; add a "rough" tier (90% of trades within ₹0.50, mostly high-yield retail NCDs with unpublished schedules) that is priced and flagged instead of refused. Excluded trades fell from 18% to 7%; tests `test_zero_reported_coupon_falls_back_to_nsdl_coupon`, `test_maturity_from_nse_put_call_date_when_description_unparseable`, `test_rough_tier_for_errors_up_to_half_a_rupee`, `test_rough_conventions_are_priced_and_flagged`.

## 11. A chart for the wrong period, and a speed-up that slowed things down (2026-12-05, found by using the UI on the full store)
- **Flaw:** the valuation chart always showed the 60 days before the *end of the data*, whatever date was being valued; with the sample (recent dates only) nobody noticed, but valuing a 2023 bond on the full store drew Oct–Dec 2026. Separately, the new per-bond row index rebuilt its key array (337 k ISINs) as a function argument on every call, before checking its cache, making valuations slower (98 → 138 ms) instead of faster.
- **Diagnosis:** the first came from looking at the chart for a 2023 valuation in the browser; the second from timing every change and profiling the regression (the cached lookup was 23 ms per call).
- **Fix:** `/history` takes the valuation date as the window's end (`tests/api/test_app.py::test_history_window_ends_at_the_requested_day`), and the index takes a function that is called only when the index is first built. Valuation latency on the full store is now 48 ms (p50); every speed change was checked to leave backtest results identical (full run: only a baseline column differs, by 1e-13).
