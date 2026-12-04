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
