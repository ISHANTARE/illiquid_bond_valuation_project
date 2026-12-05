# Data sources (all real, all public)

| Dataset | Source | How we get it | What it gives us |
|---|---|---|---|
| Corporate bond trades (the target we predict) | NSE CBRICS public trade report — `bricsonline.nseindia.com/bondsnew/rest/public?r=sebiannexure1` | **Manual** download (CAPTCHA, max 7-day window) → `data/raw/nse/` (310 CSVs, 2021-01-01 → 2026-12-04; 5.34 M raw rows → 4.51 M trades after per-file multiplicity dedupe). | Every reported OTC trade: ISIN, issuer, coupon, price, yield, yield type, put/call date, trade value, timestamp, settlement date |
| Government (risk-free) curve | FBIL daily "GOI Prices including Par Yield" archive — `fbil.org.in` | `tools/fetch_fbil.py` (public archive endpoints, rate-limited) → `data/raw/fbil/` | Par-yield curve (~200 tenors, semi-annual + annualised) and price/YTM of every G-Sec, per business day |
| Bond terms & ratings | NSDL India Bond Info bulk reports — `indiabondinfo.nsdl.com/CBDServices/#/data-reports/download-reports` | **Manual** download of "List of Securities" (Active + Matured), Issuer-wise, Restructuring → `data/raw/nsdl/` (the site's firewall rejects automated access) | Per ISIN: issuer, face value, issue size, allotment & redemption dates, coupon rate & type, **interest frequency**, **current credit rating**, business sector, PSU/non-PSU, issuer nature. Restructuring report maps old→new ISINs |
| Dated rating actions | NSE corporate filings → Credit Rating disclosures (CF-CRD) | **Manual** download, yearly CSVs → `data/raw/crd/CF-CRD-*.csv` | Per ISIN: agency, rating, outlook, action (New/Reaffirm/Upgrade/Downgrade), date of rating, filing date. 14,747 dated long-term rating events on 2,845 ISINs (short-term grades such as A1+ excluded), mostly 2023+. Used for point-in-time ratings and the rating-leakage audit |
| Cross-check only | BSE debt trade report — `bseindia.com/markets/debt/tradereport` | Spot checks | Current day only; per-bond pages show today's trades + rating. No history, so not used for training |

## Not usable
- **CCIL tenor-wise yields**: site returns "Access Denied" to automated clients.
- **BSE history**: per-bond pages show only the current day.

## Known gaps and how we handle them
- **NSDL ratings are a current snapshot (as of 04-12-2026), not point-in-time.** Using them on older trades can leak future information (e.g. a later downgrade). bondval uses dated NSE CF-CRD rating events first (bond, then issuer) and falls back to the snapshot only when no dated event exists, flagging the source. The backtest reports every metric per year and per rating source, and a leakage audit (share of prints where snapshot and point-in-time grades differ) per year: see `docs/results/full/report.md`.
- **Coverage (bonds traded 2025+):** 57.6% of bonds have their own rating (88.0% of trades); adding the issuer's rating from a sibling bond lifts this to 76.2% of bonds / **98.2% of trades**.
- The NSDL matured-securities list is partial: 46% of all bonds traded since 2021 are in NSDL's lists (83% of trades).
- **Coupon frequency / day count / yield basis** are often missing or ambiguous. NSE reports *both* price and yield per trade, so the convention (frequency; fixed or act/365 coupons; simple yield in the final coupon period vs compound) is inferred per ISIN by reproducing NSE's reported prices. Trade-weighted: 48.9% reconcile exactly, 31.4% within ₹0.10 per ₹100 (`approx`, flagged), 11.6% within ₹0.50 (`rough`, flagged, wider ₹ range), 8.1% don't (excluded, counted in `dq_report.json`). A bond is never fitted as zero-coupon when NSDL lists periodic coupons.

## Terms of use
FBIL, NSE and CCIL restrict commercial use of their data. This is a non-commercial academic submission; raw files are never committed. The repo ships the processed store (`data/processed/`, 18 MB: price points aggregated per bond, day and ticket size; reference terms; daily FBIL par-yield curves; dated rating events) so the UI and backtests work on all five years out of the box, a smaller sample cut from it (`data/sample/`, 10 MB), and the scripts that rebuild both from raw.
