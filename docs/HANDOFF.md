> **Historical document** (start of the build, 2026-12-04). Since then the code was built per the plan, and raw data moved to `data/raw/` (`nse/`, `crd/`, `fbil/`, `nsdl/`, `brief/`). Current status: [README.md](../README.md), [SUBMISSION.md](../SUBMISSION.md).

# Handoff — Yubi Challenge, Problem 2 (Illiquid Bond Valuation)

*Written 2026-12-04, at the end of the design/planning session. Read this first, then the spec and plan it links.*

## 1. Goal

Build **`bondval`**, an engine that values **illiquid Indian corporate bonds** (bonds that haven't traded recently) from **real market data**. It returns a ticket-size-aware fair price plus a **conformally calibrated predictive distribution** (5th–95th percentiles), an explanation of each price, and a walk-forward backtest proving accuracy and honest coverage.

- **Why:** the Yubi Engineering Campus Challenge (`VIT X Yubi Assignment  (1).pdf`), **Problem 2 – Illiquid Asset Valuation & Uncertainty Calibration**. Yubi Wealth's retail bond platform (Aspero) sells high-yield corporate bonds that rarely trade, so this problem is their core business.
- **The user also treats it as a personal project.** Aim for depth and quality, while still meeting the company's format exactly.
- **Hard deadline: Sunday 2026-12-06, 17:00 IST.** No commits to the submitted branch after that. The plan freezes by 15:00 IST.
- **Submission mandates** (from the PDF):
  - root must contain `README.md`, `SUBMISSION.md` (≤ 800 words, an 8-section template that includes an AI-assistance audit log with at least one real AI-introduced bug), `Dockerfile`, `src/`, `tests/`;
  - one command (`make run` / `docker run`) runs end-to-end on sample data in **≤ 3 minutes**;
  - strict dependency pinning;
  - invariant tests;
  - no hardcoded lookups (they will run it on out-of-sample data);
  - live defense of the design.
- **Scoring:** correctness/invariants 35%, engineering rigor 25%, performance/quant depth 20%, defense 20%.

## 2. User preferences (firm decisions — don't relitigate)

- **Real data only. No synthetic market data**, ever, for model training or evaluation. Unit tests may use small hand-built bonds.
- **Use the full 2021-01-01 → 2026-12-04 history**, not just 2025–26. Older ratings are mostly today's snapshot, so this is handled by reporting every result per year and per rating source.
- **Don't worry about the user's time budget**; build for quality, within the deadline.
- **Approach C plus all 8 enhancements** (see §5).
- The user is a strong Python engineer (NumPy/SciPy/Numba, Monte Carlo, PuLP, FastAPI, LLMs) without a finance background. Explain finance concepts; don't assume them.
- Don't bypass CAPTCHAs, rate limits or site firewalls. That was refused earlier and should stay refused.

## 3. Where things stand

| Area | Status |
|---|---|
| Problem chosen | ✅ Problem 2 |
| Data collected | ✅ All of it (see §4) |
| Design doc | ✅ Approved (user said "write the build plan"). `docs/superpowers/specs/2026-12-04-illiquid-bond-valuation-design.md` |
| Build plan | ✅ Written, 18 tasks. `docs/superpowers/plans/2026-12-04-illiquid-bond-valuation.md` |
| Execution method | ⏳ **Not chosen yet.** Recommendation: **Native** (one builder for tightly chained tasks under deadline, then one whole-branch review). Alternative: subagent-driven |
| Code (`src/`, `tests/`) | ❌ None yet. Next step is plan Task 0 |
| Git repo | ⚠️ Exists, and **raw data is committed and pushed** (see §7) |

## 4. Data inventory (all real, all on disk)

| Data | Location | Notes |
|---|---|---|
| **NSE CBRICS corporate-bond trades** | `BricsOnlineNSEIndia/*.csv` (310 CSVs, ~1.1 GB, plus `new 1.txt`, which is junk JS from the NSE page) | Downloaded manually by the user (the site has a CAPTCHA and a 7-day window). 5.34 M raw rows → **3.68 M unique trades, 13,307 ISINs**, 2021-01-01 → 2026-12-04. No gaps except market holidays. 18 columns: deal types, ISIN, listed, issuer, coupon, description, **clean price per ₹100**, **yield %**, yield type (YTM/YTC/YTP), put/call date, trade value (₹ lakh), timestamp, settlement date, Reported/RFQ, remarks, settlement status |
| **FBIL G-Sec daily files** (risk-free curve) | `data/raw/fbil/fbil_gsec_YYYY-MM-DD.xlsx` and `.xls` (1,449 files, Dec 2020 → 2026-11-27+) | Fetched by `tools/fetch_fbil.py` from FBIL's public archive. Files before 2023 are legacy `.xls` (OLE2; needs `xlrd`). Sheet "Par Yield": ~200 tenors; **use the annualised column (3rd)**. Sheet "G-Sec": every G-Sec's price/YTM |
| **NSDL reference data** | `data/raw/nsdl/` | Downloaded manually by the user. The useful files are `List_of_securitites.xlsx` (Active, 30,040 rows) and `List_of_securitites (1).xlsx` (Matured, 4,744 rows). Per ISIN they give: issuer, face value, issue size, allotment and redemption dates, coupon rate & type, **interest frequency**, **current credit rating string**, sector, PSU flag, issuer nature, status. `RestructuringDetails_*.xlsx` maps old → new ISINs. `IssuerWise`, `IssuerTypeWise`, `InterestRateWise`, `CreditRatingWise (1)` are only aggregate counts and not needed. `CreditRatingWise_04-12-2026.xlsx` (244 B) is an HTML error page and can be ignored or deleted |
| **NSE credit-rating disclosures (CF-CRD)** | `CF-CRD-*.csv` in the project root (6 yearly files; 2021's is empty, and 2023's is 80 MB of mostly duplicates) | Downloaded manually by the user. 213 k rows → **15,568 distinct dated rating events on 3,176 ISINs**, mostly 2023+. Fields: agency, rating, outlook, action (New/Reaffirm/Upgrade/Downgrade), **DATE OF CREDIT RATING**, filing DATE |
| Provenance notes | `data/SOURCES.md` | Sources, gaps, terms of use |
| NSE checklist | `data/NSE_DOWNLOAD_CHECKLIST.md` | Obsolete; the user downloaded everything |

**Sources that don't work, so don't retry:**
- **CCIL:** "Access Denied" to automation.
- **BSE debt pages:** current day only.
- **NSDL JSON API:** its firewall started rejecting the browser pane after endpoint probing.
- **NSE CBRICS:** CAPTCHA plus a 7-day window; manual only.

## 5. The design in brief (approach C plus upgrades)

- **Shared base:** an exact pricing core on top of the FBIL curve.
  - The model predicts **spread (bp) = bond yield − FBIL annualised par yield at the bond's remaining life** to its workout date (maturity, or call/put date).
  - The core converts spread → yield → price.
- **Valuation clock:** end-of-day. "As of *d*" uses only data with date **< d**. Settlement = *d* + 1 weekday.
- **Observation unit:** a *print* = (ISIN, date, size bucket), value-weighted.
  - Buckets are half-open: retail `< ₹10 lakh`, mid `[10, 100)`, inst `≥ ₹100 lakh`.
- **Layers:**
  1. **Anchor:** the bond's own last spread plus how its peer group (rating bucket × tenor bucket) has moved since. Failing that, the issuer's other bonds (issuer key = **ISIN chars 4–7**, e.g. `INE`**`115A`**`07RE1`). Failing that, the peer level. The lookback is 180 days.
  2. **LightGBM correction:** it predicts *realised − anchor*. Point model: L1 objective; plus 7 quantile models.
  3. **Conformal ranges:** Mondrian CQR by rating bucket × staleness bucket (minimum 200 points per group, with parent fallback), plus Adaptive Conformal Inference for drift.
  4. **Price mapping:** price quantiles are exactly the mirrored mapping of the yield quantiles.
- **Ratings, point-in-time first:**
  1. the latest CF-CRD event dated before *d* (bond, then issuer);
  2. else the NSDL snapshot (bond, then issuer), flagged;
  3. else unknown. When agencies disagree, take the worst.
  - A leakage audit is reported per year.
- **The 8 agreed upgrades:** ticket-size pricing; an as-of data layer with a poisoning test proving no look-ahead; a full quantile distribution with calibration curves, PIT and CRPS; YTW for callables and solved redemption for zero-coupon bonds; per-price explanation (anchor, correction, interval, comparables, top drivers); typed refusals (`Unpriceable(reason)`) plus Hypothesis property tests; Numba batch speed with benchmarks; a FastAPI service with a static SVG UI.
- **Out of scope (refused with a reason):** floating-rate bonds, market-linked debentures (MLDs), convertibles/OCDs, partly-paid instruments.
- **Evaluation:**
  - expanding window from 2021, monthly test folds 2022-01 → 2026-11;
  - test set = "illiquid events" (no trade in ≥ 7 days, or never traded before);
  - baselines: last price, last spread, peer median;
  - breakdowns per year, rating source, staleness and ticket bucket.

## 6. Verified technical facts (the plan relies on these)

- **NSE yield convention, verified on real trades:**
  - **Residual life ≤ 1 year → simple (money-market) yield.** LIC HF 7.73% 18-Mar-2027 (`INE115A07RE1`), annual coupon: settle 03-12-2026 at y = 7.94% → clean **99.8180**; settle 04-12-2026 at y = 8.00% → **99.8016**. Both match exactly. Compound would give 99.88.
  - **Longer bonds → compound yield, `(1+y)^(days/365)`.** Reliance 7.79% 10-Nov-2033 (`INE002A07809`), settle 25-09-2026, y = 7.80%, NSE clean 99.9115:
    - with act/365 coupon amounts → 99.9131 (Δ 0.0016);
    - with fixed coupons → 99.8814 (Δ 0.03).
    Both are within the yield's rounding, so convention inference tries both coupon variants. The tolerance per trade is `max(0.002, 1.05 × modified_duration × price × half_ulp(yield decimals))`.
  - NSE prices are **clean**. Accrued interest = `100 × coupon × days_since_last_coupon / 365`.
- **CSV quirk:** one bond (`INE540P07244`) has an unquoted comma in its description (`FVRS 250,000.00`), giving 19 fields. Rejoin column 6. A strict parser silently drops **81 whole files**.
- **Dedupe:** the download windows overlap, so dedupe by **maximum multiplicity of an identical row within any single file**. Plain exact dedupe deletes genuine identical trades.
- **Cleaning counts:**
  - price ≤ 0: about 133;
  - price > 200: about 13 k;
  - yield ≤ 0: about 3.2 k;
  - yield > 30%: about 560;
  - zero-coupon (coupon = 0): about 12% of trades;
  - perpetual (to call): about 22 k trades;
  - settlement status: Settled 3.65 M, Not Settled 18.8 k, Pending 12 k.
- **Rating coverage (2025+ trades):**
  - NSDL bond-level snapshot: 58% of bonds / 88% of trades; adding the issuer level gives **98.2% of trades**.
  - CF-CRD point-in-time (bond or issuer): 22% of 2024 trades, 17.5% of 2025, 16.4% of 2026; below 8% before 2024.
  - Where both exist, snapshot ≠ point-in-time on **8.3% of trades**. This is an upper bound on leakage, since part of it is just agencies disagreeing.
- **NSDL frequency strings:** `Once a year`→1, `Twice a year`→2, `QUARTERLY`→4, `Twelve times a year`→12, `On Maturity`→0.
- **NSE month codes in descriptions:** `JN FB MR AP MY JU JL AG SP OT NV DC` (e.g. `18MR27`, `20JN28`).

## 7. ⚠️ Repo state: needs a decision before Task 0

- Git repo: `C:\Users\Admin\VIT_Projects\Yubi_Assignment`, branch `main`, remote **`https://github.com/ISHANTARE/illiquid_bond_valuation_project`**, one commit `62c0f78 "initial commit with datafiles and plan & design"`, in sync with origin.
- **That commit includes the raw data**: all 311 files in `BricsOnlineNSEIndia/`, the 6 `CF-CRD-*.csv` files (one is 80 MB), all FBIL and NSDL raw files, and the assignment PDF. That's about 280 MB of objects.
- The spec and plan say **never commit raw data**, for three reasons:
  - **Licensing:** NSE/FBIL/CCIL forbid commercial reuse, and redistributing it in a public repo is risky.
  - **Clone size and speed** for evaluators.
  - **GitHub limits:** 100 MB per file, and pushes over 1 GB are refused. The total currently fits.
- The **repo's visibility is unknown**: `gh` isn't logged in. The user never answered "public, or private with reviewer access?".
- **Options for the user to choose from:**
  - (a) keep the history, and just `git rm -r --cached` the raw data plus add `.gitignore` going forward. The data stays in history forever.
  - (b) rewrite history to drop it (`git filter-repo`) and **force-push**. This is destructive, so explicit approval is needed.
  - (c) start a fresh repo for the submission.
- Plan Task 0 says `git init -b main`. The repo already exists, so **skip `git init`** and do the `.gitignore` step after the user decides.

## 8. What changed during the session, and why

1. **Problem 5 → Problem 2:** the user pointed out that Yubi Wealth is a bond platform, so Problems 1 and 2 are its core business; Problem 2 uses more of the user's strengths (Monte Carlo, ML, statistics).
2. **Synthetic backbone → real data only:** the user's call. Real data also enables the stronger "hide-a-trade" walk-forward proof.
3. **Approach C chosen** (explainable anchor → GBM residual → conformal) over A (pure structural model, whose ranges are dishonest on fat tails) and B (pure ML, a black box in the defense).
4. **CF-CRD rating files added:** they give dated, point-in-time ratings and the 8.3% leakage measurement. The ISIN issuer key was adopted at the same time.
5. **Data window widened from 2025–26 to 2021–26:** the user's call. Mitigated by per-year and per-rating-source reporting.
6. **DuckDB dropped** (in the plan, a deviation from the spec): pandas over Parquet is enough at ~1 M prints.
7. **Docker isn't installed locally,** so a GitHub Actions workflow builds the image and times build + run against 180 s.
8. **The convention tests became concrete:** the plan's first tests are the real LIC HF and Reliance trades above.

## 9. AI-assistance audit log (seed entries for `docs/ai-log.md` / SUBMISSION §8)

1. **CSV parser silently dropped 81 files:** a strict pyarrow CSV read errored on one bond's unquoted comma, and the profiler's broad `except` swallowed it. That made it look as if there were large data gaps (450 missing weekdays rather than 112). Fix: a tolerant reader that rejoins the description field.
2. **FBIL fetcher rejected legacy `.xls`:** it treated FBIL's pre-2023 OLE2 files as errors (534 "failures", which looked like an outage). Fix: accept both the `PK` and `D0 CF 11 E0` magic numbers.
3. **Wrong yield convention assumed:** the first hand calculation used compound yield for a 3-month bond and was off by 0.065. NSE uses simple yield below 1 year. Caught by reconciling against real trades; the plan now tests both.

## 10. Environment

- Windows 11; tools run in Git Bash (POSIX) or PowerShell 5.1. Project root: `C:\Users\Admin\VIT_Projects\Yubi_Assignment`.
- System Python 3.13; **uv 0.10.9** is installed. The plan targets **Python 3.12** (`uv python install 3.12`). git 2.45, 16 cores.
- **Docker: not installed. GitHub CLI: installed but not authenticated** (`gh auth login` needed for repo/CI checks).
- `requests`, `pandas` 2.3.3, `pyarrow` 24, `openpyxl` are available in the system Python. The project will use its own uv venv.
- Earlier-session scratch files (`nse_trades_dedup.parquet`, `rating_events.parquet`, profiling scripts) were in a temp scratchpad and may be gone. Nothing depends on them; the plan rebuilds everything from raw.
- Memory files: `C:\Users\Admin\.claude\projects\C--Users-Admin-VIT-Projects-Yubi-Assignment\memory\` (`user-background.md`, `yubi-assignment.md`).

## 11. Next steps (in order)

1. **User decisions:**
   - (a) the execution method: Native (recommended) or subagent-driven;
   - (b) the raw-data-in-git option from §7;
   - (c) repo visibility (public, or private with reviewer access).
2. Run `gh auth login` (the user does this) so CI can be checked later.
3. Execute the plan from **Task 0**. Skip `git init`, add `.gitignore` per the plan's Global Constraints, `uv python install 3.12`, scaffold, then continue through the milestones:
   - **M1:** Tasks 0–14 by Saturday evening;
   - **M2:** Tasks 15–16 by Saturday night;
   - **M3:** Task 17 on Sunday morning, freeze by 15:00 IST.
4. Watch the plan's two **checkpoints**:
   - Task 7: convention reconciliation rate ≥ 70%;
   - Task 13: overall 90% coverage within [0.85, 0.95].
5. If behind, cut in this order: `/history` endpoint and fan chart → API latency benchmark → ACI. **Never cut:** the leakage test, the invariants, the backtest report, the one-command run, SUBMISSION.

## 12. Suggested first message for the new chat

> Read `docs/HANDOFF.md`, then the spec and plan it links. I choose **[Native / Subagent-driven]** execution, and for the raw data already committed to git I choose option **[a / b / c]**; the repo is **[public / private]**. Start with Task 0.
