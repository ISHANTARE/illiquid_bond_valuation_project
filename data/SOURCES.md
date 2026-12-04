# Data sources (all real, all public)

| Dataset | Source | How we get it | What it gives us |
|---|---|---|---|
| Corporate bond trades (the target we predict) | NSE CBRICS public trade report — `bricsonline.nseindia.com/bondsnew/rest/public?r=sebiannexure1` | **Manual** download (CAPTCHA, max 7-day window) → `data/raw/nse/`. See `NSE_DOWNLOAD_CHECKLIST.md`. | Every reported OTC trade: ISIN, issuer, coupon, price, yield, yield type, put/call date, trade value, timestamp, settlement date |
| Government (risk-free) curve | FBIL daily "GOI Prices including Par Yield" archive — `fbil.org.in` | `tools/fetch_fbil.py` (public archive endpoints, rate-limited) → `data/raw/fbil/` | Par-yield curve (~200 tenors, semi-annual + annualised) and price/YTM of every G-Sec, per business day |
| Bond terms & ratings | NSDL India Bond Info bulk reports — `indiabondinfo.nsdl.com/CBDServices/#/data-reports/download-reports` | **Manual** download of "List of Securities" (Active + Matured), Issuer-wise, Restructuring → `data/raw/nsdl/` (the site's firewall rejects automated access) | Per ISIN: issuer, face value, issue size, allotment & redemption dates, coupon rate & type, **interest frequency**, **current credit rating**, business sector, PSU/non-PSU, issuer nature. Restructuring report maps old→new ISINs |
| Dated rating actions | NSE corporate filings → Credit Rating disclosures (CF-CRD) | **Manual** download, yearly CSVs `CF-CRD-*.csv` (project root) | Per ISIN: agency, rating, outlook, action (New/Reaffirm/Upgrade/Downgrade), date of rating, filing date. 15.6 k distinct dated events on 3,176 ISINs, mostly 2023+. Used for point-in-time ratings and the rating-leakage audit |
| Cross-check only | BSE debt trade report — `bseindia.com/markets/debt/tradereport` | Spot checks | Current day only; per-bond pages show today's trades + rating. No history, so not used for training |

## Not usable
- **CCIL tenor-wise yields**: site returns "Access Denied" to automated clients.
- **BSE history**: per-bond pages show only the current day.

## Known gaps and how we handle them
- **Ratings are a current snapshot (as of 04-12-2026), not point-in-time.** Using them on 2021 trades would leak future information (e.g. a later downgrade). The backtest therefore focuses on 2025-2026, and the limitation is stated explicitly.
- **Coverage (bonds traded 2025+):** 57.6% of bonds have their own rating (88.0% of trades); adding the issuer's rating from a sibling bond lifts this to 76.2% of bonds / **98.2% of trades**.
- The NSDL matured-securities list is partial: 46% of all bonds traded since 2021 are in NSDL's lists (83% of trades).
- **Coupon frequency / day count** are often missing in NSDL. NSE reports *both* price and yield per trade, so we infer frequency by checking which convention (annual / semi-annual / quarterly / monthly; SEBI-standard Actual/Actual day count) reproduces the reported yield. A failure to reproduce is flagged as a data-quality issue, not silently accepted.

## Terms of use
FBIL, NSE and CCIL restrict commercial use of their data. This is a non-commercial academic submission; the repo ships a modest snapshot plus the scripts that rebuild it.
