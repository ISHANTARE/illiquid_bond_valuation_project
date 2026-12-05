> **Historical document:** the build plan as written on 2026-12-04, kept as a record of how the project was built with an AI assistant (see [docs/ai-log.md](../../ai-log.md)). It is not maintained; the current design is in [README.md](../../../README.md) and [SUBMISSION.md](../../../SUBMISSION.md).

# Illiquid Bond Valuation Engine — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build `bondval`, an engine that values illiquid Indian corporate bonds from real NSE/FBIL/NSDL/CF-CRD data, returning a ticket-size-aware fair price with conformally calibrated quantiles, an explanation, and a walk-forward proof of accuracy and coverage. It is packaged to the Yubi challenge's submission mandates.

**Architecture:** Raw files → ingest/clean/convention-inference → processed Parquet store (prints, bonds, ratings, curves). Every model reads market data through an as-of view that only exposes data before the valuation date. The valuation path is: anchor (own → issuer → peer spread), then a LightGBM residual correction, then conformalized quantiles (Mondrian by rating × staleness, plus ACI), then the exact pricing core maps spread → yield → price. A CLI, a FastAPI service with a static UI, and a backtest/report sit on top.

**Tech Stack:** Python 3.12, uv (lockfile), numpy, pandas, pyarrow, scipy, numba, lightgbm, openpyxl, xlrd, matplotlib, fastapi, uvicorn, httpx, requests; dev: pytest, hypothesis.

**Spec:** `docs/superpowers/specs/2026-12-04-illiquid-bond-valuation-design.md`

## Global Constraints

- Hard deadline: **Sunday 2026-12-06 17:00 IST**. No commits to the submitted branch after it.
- Root must contain `README.md`, `SUBMISSION.md`, `Dockerfile`, `src/`, `tests/`.
- One command (`make run`, and `docker run` via the Dockerfile) builds and runs end-to-end on `data/sample/` in **≤ 3 minutes**.
- Exact dependency pins with hashes (`uv.lock`); `requires-python = ">=3.12,<3.13"`; Docker base `python:3.12.8-slim-bookworm`.
- `SUBMISSION.md` ≤ **800 words**, using the brief's 8 sections, and must include the AI-assistance audit log.
- Real data only. No synthetic market data anywhere in model training or evaluation. (Unit tests may use small hand-built bonds.)
- Never commit raw data: `BricsOnlineNSEIndia/`, `CF-CRD-*.csv`, `data/raw/`, `data/processed/`, `*.pdf`. The committed `data/sample/` stays **< 50 MB** total, with no Git LFS.
- Valuation semantics: "as of day *d*" uses only data with trade date **< d**. Settlement for a valuation = *d* + 1 weekday (weekends skipped; holidays ignored, documented).
- Units: prices are clean, per ₹100 face value. Yields are decimals internally (NSE percent ÷ 100). Spreads are in **basis points**. Trade value is in ₹ lakh.
- Determinism: LightGBM `deterministic=True`, `num_threads=4`, `seed=7`; same inputs → identical outputs.
- Every task ends with a commit whose message ends with the line `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- Plan-level deviation from the spec: **DuckDB is dropped**, because pandas over Parquet is enough at ~1 M prints (YAGNI). Record this in SUBMISSION's trade-offs.

## Review Focus

1. **Evaluator-supplied CBRICS exports** with a UTF-8 BOM, stray header whitespace or blank lines → parsed identically. Pinned in Task 3.
2. **Valuation on a weekend or holiday**, or a day with no FBIL file → uses the latest curve dated within 7 days before *d*; beyond that, `Unpriceable("no_curve")`. Pinned in Task 2 and Task 12.
3. **A bond maturing on or before the settlement date** → `Unpriceable("matured")`, with no division by a zero tenor. Pinned in Task 12.
4. **A ticket exactly on a bucket boundary** (₹10 lakh, ₹100 lakh) → buckets are half-open `[lo, hi)`, so 10 → `mid` and 100 → `inst`. Pinned in Task 6.
5. **A bond known to NSDL with no past prints** (a new issue) → peer anchor, flagged; never its own future prints. Pinned in Task 9.

---

## File Structure

```
pyproject.toml, uv.lock, .python-version, Makefile, Dockerfile, .dockerignore, .gitignore
.github/workflows/ci.yml
README.md, SUBMISSION.md, docs/ai-log.md, docs/benchmarks.md
src/bondval/__init__.py
src/bondval/cli.py                 argparse entry: build | backtest | value | bench | serve
src/bondval/core/daycount.py       day counts, month arithmetic
src/bondval/core/schedule.py       BondTerms, cash-flow schedule
src/bondval/core/pricing.py        price/yield/accrued/YTW (scalar)
src/bondval/core/kernels.py        numba batch price/yield
src/bondval/core/curve.py          ParCurve, CurveBook
src/bondval/data/nse.py            tolerant CBRICS reader + dedupe
src/bondval/data/fbil.py           FBIL par-yield loader
src/bondval/data/nsdl.py           NSDL securities + restructuring loader
src/bondval/data/ratings.py        rating parsing, CF-CRD events, RatingBook
src/bondval/data/clean.py          trade filters, scope classification, DQ report
src/bondval/data/conventions.py    convention inference by reconciliation
src/bondval/data/prints.py         size buckets, print aggregation, spreads
src/bondval/data/store.py          MarketStore / MarketView, save/load processed
src/bondval/data/build.py          orchestrates raw → processed
src/bondval/model/peer.py          peer buckets + causal peer index
src/bondval/model/anchor.py        own/issuer/peer anchor (scalar + batch)
src/bondval/model/features.py      feature matrix
src/bondval/model/gbm.py           point + quantile LightGBM wrappers
src/bondval/model/conformal.py     Mondrian CQR + ACI
src/bondval/engine.py              Valuation / Unpriceable, Engine
src/bondval/eval/baselines.py, eval/metrics.py, eval/backtest.py, eval/report.py
src/bondval/bench.py
src/bondval/api/app.py, api/static/index.html, api/static/app.js
tools/fetch_fbil.py (exists), tools/build_sample.py
tests/… mirrors src (core/, data/, model/, eval/, api/, test_engine.py, test_leakage.py, test_properties.py)
```

---

### Task 0: Repository scaffold

**Files:**
- Create: `pyproject.toml`, `.python-version` (`3.12`), `.gitignore`, `Makefile`, `src/bondval/__init__.py` (`__version__ = "0.1.0"`), `src/bondval/cli.py`, `tests/test_smoke.py`, `docs/ai-log.md`

**Interfaces:**
- Produces: console script `bondval = "bondval.cli:main"`; `main(argv: list[str] | None = None) -> int` with subcommands registered as stubs that later tasks fill.

- [ ] **Step 1:** `git init -b main`. Write a `.gitignore` covering the raw-data paths from Global Constraints, plus `.venv/`, `__pycache__/`, `reports/full/`, `*.egg-info`.
- [ ] **Step 2:** Write `pyproject.toml` (hatchling, src layout) with the Tech Stack dependencies and a `dev` group (pytest, hypothesis). Run `uv python install 3.12 && uv lock && uv sync`. Expected: `uv.lock` created and a `.venv` on Python 3.12.
- [ ] **Step 3: Write the failing test** `tests/test_smoke.py::test_cli_help` that runs `main(["--help"])` inside `pytest.raises(SystemExit)` with exit code 0, and `test_version` asserting `bondval.__version__ == "0.1.0"`.
- [ ] **Step 4:** Implement the `cli.py` argparse skeleton with subcommands `build`, `backtest`, `value`, `bench`, `serve`, each printing "not implemented" and returning 2.
- [ ] **Step 5:** Run `uv run pytest -q`. Expected: 2 passed.
- [ ] **Step 6:** Seed `docs/ai-log.md` with two entries (date, tool, flaw, diagnosis, fix):
  - (1) The NSE profiler's strict CSV parser silently skipped 81 files over an unquoted comma in one bond's description (`FVRS 250,000.00`). Fix: rejoin column 6.
  - (2) `fetch_fbil.py` rejected FBIL's pre-2023 legacy `.xls` (OLE2) files as "not xlsx" and logged 534 failures. Fix: accept both magic numbers.
- [ ] **Step 7:** Commit: `chore: scaffold bondval package, CLI skeleton, lockfile`.

### Task 1: Pricing core

**Files:**
- Create: `src/bondval/core/daycount.py`, `src/bondval/core/schedule.py`, `src/bondval/core/pricing.py`
- Test: `tests/core/test_pricing.py`

**Interfaces:**
- Produces:
  - `add_months(d: date, n: int) -> date`: end-of-month clamped.
  - `@dataclass(frozen=True) class BondTerms`, with fields: `isin: str`, `coupon: float` (decimal), `frequency: int` (1, 2, 4, 12; 0 = pays only at maturity), `maturity: date`, `redemption: float = 100.0` (per 100 FV), `coupon_daycount: Literal["fixed", "act365"] = "fixed"`, `perpetual: bool = False`.
  - `cashflows(terms: BondTerms, settle: date, workout: date | None = None) -> list[tuple[date, float]]`: future flows strictly after `settle`, generated backward from `workout or maturity` by `12 // frequency` months. The last flow includes `redemption` (100 when `workout` is a call or put date). With `coupon_daycount="fixed"` each coupon = `100*coupon/frequency`. With `"act365"` each coupon = `100*coupon*days_in_period/365`.
  - `last_coupon_date(terms, settle) -> date`
  - `accrued(terms, settle) -> float` = `100*coupon*(settle-last_coupon)/365` (0 when frequency = 0).
  - `YieldBasis = Literal["auto", "compound", "simple"]`. `"auto"` means simple if the last flow is ≤ 365 days after settle, else compound. Compound discount = `(1+y)**(days/365)`; simple = `1+y*days/365`.
  - `clean_price(terms, settle, y, workout=None, basis="auto") -> float`
  - `dirty_price(...) -> float`
  - `yield_from_clean(terms, settle, price, workout=None, basis="auto") -> float`: Newton from `y0=coupon or 0.08`, bisection fallback on `[-0.5, 2.0]`, tolerance `1e-12` on price.
  - `yield_to_worst(terms, settle, price, call_dates: tuple[date, ...]) -> tuple[float, date]`: minimum over the maturity date and the call dates after `settle`.
  - `modified_duration(terms, settle, y, workout=None, basis="auto") -> float`

- [ ] **Step 1: Write the failing tests** with real NSE trades as fixtures:
  ```python
  LICHF = BondTerms("INE115A07RE1", 0.0773, 1, date(2027, 3, 18))
  def test_short_bond_simple_yield_matches_nse():      # NSE trade 03-12-2026
      assert abs(clean_price(LICHF, date(2026, 12, 3), 0.0794) - 99.8180) < 0.001
      assert abs(clean_price(LICHF, date(2026, 12, 4), 0.0800) - 99.8016) < 0.001
  RIL = BondTerms("INE002A07809", 0.0779, 1, date(2033, 11, 10), coupon_daycount="act365")
  def test_long_bond_compound_matches_nse():           # NSE trade settled 25-09-2026
      assert abs(clean_price(RIL, date(2026, 9, 25), 0.078) - 99.9115) < 0.005
  ```
  Plus: `test_roundtrip` (`yield_from_clean(clean_price(y)) == y` within 1e-10 for y in {0.01, 0.08, 0.135, 0.30}); `test_price_strictly_decreasing_in_yield`; `test_par_on_coupon_date` (compound basis, settle on a coupon date, y = coupon, fixed coupons → 100 within 1e-9); `test_accrued_bounds` (0 ≤ accrued ≤ 100*coupon/frequency + 1e-9); `test_zero_coupon_redemption` (frequency 0, redemption 125 → price = 125 discounted); `test_ytw_le_ytm` for a callable priced above par.
- [ ] **Step 2:** Run `uv run pytest tests/core/test_pricing.py -v`. Expected: FAIL (import error).
- [ ] **Step 3:** Implement the three modules per the interfaces.
- [ ] **Step 4:** Run the same command. Expected: all pass.
- [ ] **Step 5:** Commit: `feat(core): cash flows, accrued, price/yield with NSE conventions`.

### Task 2: Numba kernels and the government curve

**Files:**
- Create: `src/bondval/core/kernels.py`, `src/bondval/core/curve.py`, `src/bondval/data/fbil.py`
- Test: `tests/core/test_kernels.py`, `tests/core/test_curve.py`

**Interfaces:**
- Consumes: `cashflows`, `clean_price` (Task 1).
- Produces:
  - `pack_cashflows(rows: list[list[tuple[float, float]]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]`: inputs are per-bond `(t_years, amount)` lists. Outputs are `T` and `CF` arrays of shape `(n, kmax)`, NaN-padded, plus `simple: bool[n]`.
  - `dirty_price_batch(T, CF, simple, y: float64[n]) -> float64[n]` and `yield_batch(T, CF, simple, dirty: float64[n]) -> float64[n]`, both `@njit(parallel=True, cache=True)`.
  - `@dataclass class ParCurve: date: date; tenors: np.ndarray; yields: np.ndarray; def rate(self, tenor_years) -> np.ndarray`: PCHIP (`scipy.interpolate.PchipInterpolator`), flat extrapolation outside `[tenors.min(), tenors.max()]`.
  - `class CurveBook: __init__(df: DataFrame[date, tenor_years, par_yield])`; `on_or_before(d: date, max_age_days: int = 7) -> ParCurve`, raising `NoCurveError` if none exists within `max_age_days`.
  - `load_fbil_par_curves(raw_dir: Path) -> DataFrame[date, tenor_years, par_yield]`: reads sheet "Par Yield" from `.xlsx` (openpyxl) and `.xls` (xlrd), using the **annualised** column (third), as decimals.

- [ ] **Step 1: Write the failing tests:**
  - `test_batch_matches_scalar` (100 random hand-built bonds: `dirty_price_batch` vs `dirty_price` within 1e-10; `yield_batch` round-trips).
  - `test_curve_interp_monotone_between_knots`, `test_curve_flat_extrapolation`.
  - `test_on_or_before_weekend` (book with Fri only; Sat and Sun return Fri's curve).
  - `test_no_curve_after_7_days` raises `NoCurveError`.
  - `test_load_fbil_real_file`: loads `data/raw/fbil/fbil_gsec_2026-11-27.xlsx` if present (skip otherwise) and asserts > 100 tenors with yields in (0.03, 0.12).
- [ ] **Step 2:** Run `uv run pytest tests/core -v`. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run. Expected: PASS.
- [ ] **Step 5:** Commit: `feat(core): numba batch pricing, FBIL par curve book`.

### Task 3: NSE CBRICS ingest

**Files:**
- Create: `src/bondval/data/nse.py`, `tests/fixtures/cbrics_mini.csv` (6 rows: one comma-in-description row copied from the real `INE540P07244` line, one exact duplicate row, a BOM, a blank line), `tests/fixtures/cbrics_mini_overlap.csv`
- Test: `tests/data/test_nse.py`

**Interfaces:**
- Produces:
  - `NSE_COLUMNS: dict[str, str]`: stripped raw header → snake_case. Output column names: `seller_deal_type, buyer_deal_type, isin, listed, issuer_name, coupon_pct, description, price, yield_pct, yield_type, outside_range, put_call_date, value_lakh, trade_ts, settle_date, venue, remarks, settlement_status`.
  - `read_cbrics_file(path: Path) -> tuple[pd.DataFrame, int]`: returns the parsed rows (typed: floats, `trade_ts` datetime, dates) and the count of rejected rows. When a row has extra fields, rejoin them into `description` (column 6). Reject other mismatches.
  - `load_cbrics_dir(dir: Path) -> pd.DataFrame`: concatenates all `*.csv` and dedupes by **max multiplicity per file**:
    ```python
    counts = per_file.groupby(KEY + ["_file"]).size()  # KEY = all 18 columns
    keep = counts.groupby(level=KEY).max()             # emit each row `keep` times
    ```

- [ ] **Step 1: Write the failing tests:**
  - `test_comma_in_description_rejoined` (the row parses, `description` ends with `FVRS 250,000.00`, `price == 100.6095`).
  - `test_duplicate_within_file_preserved` (2 identical rows in one file → 2 rows out).
  - `test_overlap_across_files_deduped` (same row once in each of two files → 1 row).
  - `test_bom_and_blank_lines` (headers map, no empty rows).
  - `test_types` (`trade_ts` dtype datetime64, `yield_pct` float).
- [ ] **Step 2:** Run `uv run pytest tests/data/test_nse.py -v`. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run. Expected: PASS. Then run once on the real folder: `uv run python -c "from bondval.data.nse import load_cbrics_dir; import pathlib; print(len(load_cbrics_dir(pathlib.Path('BricsOnlineNSEIndia'))))"`. Expected: about 3.68 M (slightly more than exact-dedupe's 3,684,357 is correct).
- [ ] **Step 5:** Commit: `feat(data): tolerant CBRICS reader with per-file multiplicity dedupe`.

### Task 4: Reference data and point-in-time ratings

**Files:**
- Create: `src/bondval/data/nsdl.py`, `src/bondval/data/ratings.py`
- Test: `tests/data/test_ratings.py`, `tests/data/test_nsdl.py`

**Interfaces:**
- Produces:
  - `issuer_key(isin: str) -> str` = `isin[3:7]`.
  - `RATING_SCALE = ("AAA","AA+","AA","AA-","A+","A","A-","BBB+","BBB","BBB-","BB+","BB","BB-","B+","B","B-","C","D")`; `notch(grade) -> int` (AAA = 1 … D = 18).
  - `parse_grade(raw: str | None) -> str | None`: handles `[ICRA]AA+ (Stable)`, `CARE AAA; Stable`, `CRISIL AA+/Stable ()`, `IND A+/Stable`, `CrisilAAA`, `BWR BBB-`. Strips a `PP-MLD` prefix. Ignores short-term grades (`A1+`, `A1`) and `Withdrawn`, returning `None`. With multiple agencies separated by `;`, returns the **worst** grade.
  - `load_nsdl_securities(nsdl_dir: Path) -> DataFrame`: union of `List_of_securitites*.xlsx`, one row per ISIN. Columns: `isin, issuer_key, issuer_name, description, instrument_type, face_value, issue_size, allotment_date, maturity_date, coupon_pct, coupon_type, frequency (int | NA), rating_raw, grade, sector, is_psu, issuer_nature, status`. Frequency map: `Once a year→1, Twice a year→2, QUARTERLY→4, Twelve times a year→12, On Maturity→0`.
  - `load_restructuring(nsdl_dir) -> dict[str, str]` (old → new ISIN).
  - `load_crd_events(paths: list[Path]) -> DataFrame[isin, issuer_key, agency, grade, notch, action, rating_date]`, deduped on `(isin, agency, rating_date, grade)`.
  - `@dataclass(frozen=True) class RatingInfo`, with fields: `grade: str | None`, `notch: int | None`, `source: Literal["pit_bond","pit_issuer","snapshot_bond","snapshot_issuer","unknown"]`, `days_since_action: int | None`, `last_action: str | None`.
  - `class RatingBook: __init__(events, securities)`. `rating_as_of(isin, d) -> RatingInfo` uses only events with `rating_date < d`; when several agencies are current, takes the worst. `ratings_as_of(queries: DataFrame[isin, date]) -> DataFrame` is the vectorised form (merge_asof by isin, then by issuer_key).

- [ ] **Step 1: Write the failing tests:** a `parse_grade` table covering each format above plus `None` cases; `test_worst_of_multiple_agencies`; `test_pit_uses_only_past_events` (event on 2025-06-10 is invisible as of 2025-06-10 and visible as of 2025-06-11); `test_issuer_fallback_then_snapshot_then_unknown`; `test_vector_equals_scalar` on 50 random queries; `test_frequency_mapping`; `test_issuer_key("INE115A07RE1") == "115A"`.
- [ ] **Step 2:** Run `uv run pytest tests/data/test_ratings.py tests/data/test_nsdl.py -v`. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run. Expected: PASS.
- [ ] **Step 5:** Commit: `feat(data): NSDL reference, CF-CRD point-in-time RatingBook`.

### Task 5: Cleaning, scope, convention inference

**Files:**
- Create: `src/bondval/data/clean.py`, `src/bondval/data/conventions.py`
- Test: `tests/data/test_clean.py`, `tests/data/test_conventions.py`

**Interfaces:**
- Consumes: Task 1 pricing, Task 3 trade columns, Task 4 securities.
- Produces:
  - `scope_reason(description: str, rating_raw: str | None, coupon_type: str | None) -> str | None`. Returns `"floating"` (FLOAT|FRB|MIBOR|REPO|T-BILL LINKED), `"mld"` (MLD|MARKET LINKED|PP-MLD), `"convertible"` (OCD|CCD|FCD|OPTIONALLY CONVERTIBLE|COMPULSORILY CONVERTIBLE, but **not** "NON CONVERTIBLE"), `"partly_paid"` (PARTLY PAID), or `None`.
  - `clean_trades(trades, securities, restructuring) -> tuple[DataFrame, dict[str, int]]`. Applies, in order: map restructured ISINs; keep `settlement_status == "Settled"`; drop `seller_deal_type in {"Inter Scheme Transfer","BuyBack"}`; drop `price <= 0`; drop `yield_pct <= 0 or > 50`; drop out-of-scope. The dict counts each drop reason.
  - `parse_maturity_from_description(desc) -> date | None`: token `DDMMMYY`, with NSE month codes `JN FB MR AP MY JU JL AG SP OT NV DC`.
  - `@dataclass class Inferred`, with fields: `terms: BondTerms | None`, `status: Literal["ok","unreconciled","no_terms"]`, `max_err: float`, `n_checked: int`.
  - `infer_conventions(isin_trades: DataFrame, ref: Series | None) -> Inferred`. Candidates: frequency = NSDL value if present, else {1, 2, 4, 12, 0}; coupon_daycount ∈ {"fixed", "act365"}. Maturity comes from NSDL, else from the description; for perpetuals (description contains PERPETUAL) the trade's `put_call_date` is the workout and `perpetual=True`. For coupon = 0, redemption `R = median(dirty_compound(price) * discount)` is solved from trades, and rejected if (max − min)/median > 0.5%. Workout per trade: YTM → maturity; YTC/YTP → `put_call_date`. Sample up to 20 trades (deterministic: latest 20). A trade passes if `|model_clean − price| ≤ max(0.002, 1.05 * modified_duration * price * half_ulp)`, where `half_ulp = 0.5 * 10**-(decimals in yield string) / 100`. A bond is `ok` if ≥ 90% of sampled trades pass. Choose the candidate with the most passes, then the lowest median error.
  - `infer_all(trades, securities) -> DataFrame[isin, status, frequency, coupon_daycount, redemption, maturity, perpetual, max_err, n_checked]`.

- [ ] **Step 1: Write the failing tests:** `scope_reason` table (including `"NON CONVERTIBLE DEBENTURE"` → `None`); a drop-count test on a 10-row frame with one of each bad case; maturity parsing `"…NCD 18MR27 FV…"` → 2027-03-18 and `"…20JN28…"` → 2028-01-20; `test_infers_annual_for_lichf` using the real LIC HF trades from Task 1 (status ok, frequency 1); `test_zero_coupon_redemption_recovered` (trades priced from a known R = 121.5 → recovered within 0.05); `test_unreconcilable_flagged` (prices scrambled → `"unreconciled"`).
- [ ] **Step 2:** Run `uv run pytest tests/data/test_clean.py tests/data/test_conventions.py -v`. Expected: FAIL.
- [ ] **Step 3:** Implement. Parallelise `infer_all` per ISIN with `concurrent.futures.ProcessPoolExecutor`, keeping results ordered by ISIN for determinism.
- [ ] **Step 4:** Run. Expected: PASS.
- [ ] **Step 5:** Commit: `feat(data): cleaning, scope rules, convention inference by reconciliation`.

### Task 6: Prints and spreads

**Files:**
- Create: `src/bondval/data/prints.py`
- Test: `tests/data/test_prints.py`

**Interfaces:**
- Consumes: clean trades, `infer_all` output, `CurveBook`.
- Produces:
  - `SIZE_BUCKETS = (("retail", 0.0, 10.0), ("mid", 10.0, 100.0), ("inst", 100.0, inf))` in lakh, half-open; `size_bucket(value_lakh: float) -> str`.
  - `build_prints(trades, conventions, curves) -> tuple[DataFrame, dict[str, int]]`. Prints are `(isin, date, bucket)` rows with columns `n_trades, value_lakh, yield (value-weighted, decimal), price (value-weighted clean), settle (most common), workout, tenor_years ((workout − settle)/365.25), curve_rate, spread_bp = (yield − curve_rate)*1e4, yield_type`. Only bonds with `status == "ok"`. Drops are counted (`unreconciled`, `no_curve`, `tenor<=0`). The curve is `curves.on_or_before(date)`, using the trade date's own curve: it is an observation, not a prediction.

- [ ] **Step 1: Write the failing tests:** `test_bucket_boundaries` (9.99 → retail, 10 → mid, 99.99 → mid, 100 → inst); `test_value_weighted_yield`; `test_spread_bp_sign_and_units` (yield 0.09 over curve 0.07 → 200.0); `test_drops_unreconciled_counted`.
- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run. Expected: PASS.
- [ ] **Step 5:** Commit: `feat(data): print aggregation by ticket bucket with spread to FBIL curve`.

### Task 7: Processed store, as-of view, build command

**Files:**
- Create: `src/bondval/data/store.py`, `src/bondval/data/build.py`; Modify: `src/bondval/cli.py` (`build`)
- Test: `tests/test_leakage.py`, `tests/data/test_store.py`

**Interfaces:**
- Produces:
  - `class MarketStore`: fields `prints` (sorted by date), `bonds` (securities + conventions, indexed by isin), `ratings: RatingBook`, `curves: CurveBook`, `dq: dict`. Methods: `as_of(d: date) -> MarketView`, `save(dir: Path)`, `@classmethod load(dir) -> MarketStore`. Files: `prints.parquet, bonds.parquet, rating_events.parquet, curves.parquet, dq_report.json`.
  - `class MarketView`: `d: date`; `prints -> DataFrame` (rows with `date < d`, sliced via `searchsorted`); `curve -> ParCurve` (`on_or_before(d − 1 day)`); `rating(isin) -> RatingInfo`; `bond(isin) -> Series | None`.
  - `build_store(nse_dir, fbil_dir, nsdl_dir, crd_paths, out_dir) -> MarketStore`: wires Tasks 2–6, writes `dq_report.json` (drop counts per stage, reconciliation rate, rating-source mix).
  - CLI: `bondval build --nse DIR --fbil DIR --nsdl DIR --crd GLOB --out DIR`.

- [ ] **Step 1: Write the failing tests:**
  - `test_view_excludes_same_day_and_future`.
  - `test_leakage_poisoning`: build a small store from fixtures, run `as_of(d)` and record every value; then set `spread_bp = 9999` for every print dated ≥ *d* and add CRD events dated ≥ *d*; assert every value from the view is identical. Later tasks extend this test to anchors, features and valuations.
  - `test_save_load_roundtrip`.
- [ ] **Step 2:** Run `uv run pytest tests/test_leakage.py tests/data/test_store.py -v`. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run. Expected: PASS. Then run the real build: `uv run bondval build --nse BricsOnlineNSEIndia --fbil data/raw/fbil --nsdl data/raw/nsdl --crd "CF-CRD-*.csv" --out data/processed`. Expected: completes; record the print count and reconciliation rate from `dq_report.json` in `docs/ai-log.md` notes. **Checkpoint:** if the reconciliation rate is < 70%, stop and investigate conventions before continuing.
- [ ] **Step 5:** Commit: `feat(data): processed store with as-of views; build command`.

### Task 8: Peer index

**Files:**
- Create: `src/bondval/model/peer.py`
- Test: `tests/model/test_peer.py`

**Interfaces:**
- Produces:
  - `rating_bucket(grade: str | None) -> str` ∈ {`AAA`, `AA`, `A`, `BBB`, `SUBIG` (BB+…C), `D`, `UNK`}.
  - `TENOR_EDGES = (0, 1, 3, 5, 10, inf)`; `tenor_bucket(years) -> str` (`"0-1"`, …, `"10+"`).
  - `class PeerIndex`. `build(prints_with_grade: DataFrame, halflife_days: float = 10.0) -> PeerIndex`: daily value-weighted median `spread_bp` per (rating_bucket, tenor_bucket), then a **causal** EWMA over each group's observed days, plus daily dispersion (value-weighted MAD) and count. `level(rb, tb, d) -> float` and `dispersion(rb, tb, d)` use the latest index date **< d**, falling back from the group to the rating bucket and then to the global level. `delta(rb, tb, d0, d1) = level(d1) − level(d0)`.

- [ ] **Step 1: Write the failing tests:** `test_bucket_maps`; `test_index_causal` (adding prints after *d* doesn't change `level(…, d)`); `test_fallback_to_parent_group`; `test_weighted_median`.
- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run. Expected: PASS.
- [ ] **Step 5:** Commit: `feat(model): causal peer spread index`.

### Task 9: Anchor

**Files:**
- Create: `src/bondval/model/anchor.py`
- Test: `tests/model/test_anchor.py`; Modify: `tests/test_leakage.py`

**Interfaces:**
- Consumes: `MarketView`, `PeerIndex`, `size_bucket`.
- Produces:
  - `@dataclass class Anchor`, with fields: `kind: Literal["own","issuer","peer"]`, `spread_bp: float`, `age_days: int | None`, `sources: list[tuple[str, date, str]]`.
  - `LOOKBACK_DAYS = 180`; `ISSUER_HALFLIFE_DAYS = 30`.
  - `compute_anchor(view, peer, isin, bucket, tenor_years, rb) -> Anchor`:
    - **own:** latest print of `isin` within the lookback, preferring the same bucket. Result = `s + peer.delta(rb, tb, t0, d)`.
    - **issuer:** prints of other ISINs with the same `issuer_key` within the lookback. Each contributes `s_j + delta(rb, tb_j, t_j, d) + (level(rb, tb, d) − level(rb, tb_j, d))`, weighted by `exp(-age*ln2/30)`.
    - **peer:** `level(rb, tb, d)`.
  - `compute_anchors(store, queries: DataFrame[isin, date, bucket, tenor_years, rb]) -> DataFrame[anchor_kind, anchor_bp, anchor_age, anchor_n_sources]`: the vectorised version used by the backtest (`merge_asof` by isin and by issuer_key).

- [ ] **Step 1: Write the failing tests:** `test_own_preferred_same_bucket`; `test_issuer_when_no_own`; `test_peer_for_new_issue` (Review Focus 5: a bond known in reference with only future prints → `kind == "peer"`); `test_lookback_expiry` (own print 181 days old is ignored); `test_vector_equals_scalar` (200 random queries on a fixture store, within 1e-9). Extend `test_leakage_poisoning` to anchors.
- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run. Expected: PASS.
- [ ] **Step 5:** Commit: `feat(model): own/issuer/peer anchor, scalar and batch`.

### Task 10: Features and LightGBM models

**Files:**
- Create: `src/bondval/model/features.py`, `src/bondval/model/gbm.py`
- Test: `tests/model/test_features.py`, `tests/model/test_gbm.py`

**Interfaces:**
- Produces:
  - `FEATURES: tuple[str, ...]`: `anchor_kind` (categorical), `anchor_age, anchor_n_sources, rating_notch, rating_source` (cat), `days_since_rating_action, last_action_down` (bool), `rating_bucket` (cat), `tenor_years, coupon_pct, frequency, is_zero_coupon, workout_type` (cat), `sector` (cat), `is_psu, issuer_nature` (cat), `log_issue_size, face_value, bucket` (cat), `log_value_lakh, bond_trades_30d, issuer_trades_30d, peer_dispersion, peer_delta_30d, days_since_issue`.
  - `build_features(store, queries, anchors) -> pd.DataFrame` (categoricals as pandas `category` with fixed category lists).
  - `QUANTILES = (0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95)`.
  - `class GbmBundle`: `fit(X, y_resid, fast: bool = False) -> None` trains one `objective="l1"` point model plus 7 `objective="quantile"` models. Params: `num_leaves=63, learning_rate=0.05, n_estimators=400 (fast: 150), min_data_in_leaf=200, feature_fraction=0.9, bagging_fraction=0.8, bagging_freq=1, deterministic=True, num_threads=4, seed=7`. Methods: `predict_point(X) -> np.ndarray`; `predict_quantiles(X) -> np.ndarray[n, 7]` (row-sorted); `contributions(X) -> np.ndarray[n, n_features+1]` (`pred_contrib=True` on the point model); `save(path)` / `load(path)`.

- [ ] **Step 1: Write the failing tests:** `test_feature_columns_and_dtypes`; `test_features_no_nan_in_required` (anchor and rating columns are filled; missing numeric values stay NaN, which LightGBM handles); `test_quantiles_sorted`; `test_deterministic_fit` (two fits on the same 5k-row slice of real prints → identical predictions); `test_contributions_sum_to_prediction`.
- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run. Expected: PASS.
- [ ] **Step 5:** Commit: `feat(model): feature builder and deterministic LightGBM bundle`.

### Task 11: Conformal layer

**Files:**
- Create: `src/bondval/model/conformal.py`
- Test: `tests/model/test_conformal.py`

**Interfaces:**
- Produces:
  - `LEVELS = {0.90: (0, 6), 0.80: (1, 5), 0.50: (2, 4)}` (indices into `QUANTILES`).
  - `STALENESS_EDGES = (0, 7, 30, 90, inf)`; `staleness_bucket(age: int | None) -> str` (`None` → `"none"`).
  - `MIN_GROUP = 200`.
  - `class MondrianCQR`. `fit(q_cal: ndarray[n, 7], r_cal: ndarray[n], groups: DataFrame[rating_bucket, staleness]) -> None` computes, for each level and group, `Qhat = quantile(scores, ceil((n+1)(1-α))/n, method="higher")`, where `scores = max(q_lo − r, r − q_hi)`. A group with fewer than 200 points falls back to rating_bucket only, then to global; record which. `apply(q: ndarray[n, 7], groups) -> tuple[ndarray[n, 7], list[str]]` widens each pair `(lo − Qhat, hi + Qhat)` and keeps the median. It then enforces nesting (90 ⊇ 80 ⊇ 50 ⊇ median) by monotone sort and returns the per-row fallback flags.
  - `class AdaptiveAlpha(target: float, gamma: float = 0.005)`: `alpha` property; `update(covered: bool) -> None` applies `alpha += gamma * (target_alpha − (0 if covered else 1))`, clipped to `[0.001, 0.5]`.

- [ ] **Step 1: Write the failing tests:**
  - `test_cqr_coverage_exchangeable`: deterministic seed; a residual vector with heteroskedastic noise and miscalibrated quantiles; after fit/apply on disjoint halves, 90% coverage ∈ [0.88, 0.92] over 20k points. This is a statistical unit test of the algorithm, not market data.
  - `test_group_fallback_flags`.
  - `test_nesting_and_median_inside`.
  - `test_aci_moves_toward_target` (all misses → alpha decreases).
- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run. Expected: PASS.
- [ ] **Step 5:** Commit: `feat(model): Mondrian CQR with fallback and ACI`.

### Task 12: Engine

**Files:**
- Create: `src/bondval/engine.py`; Modify: `src/bondval/cli.py` (`value`)
- Test: `tests/test_engine.py`, `tests/test_properties.py`; Modify: `tests/test_leakage.py`

**Interfaces:**
- Consumes: everything above.
- Produces:
  - `@dataclass(frozen=True) class Unpriceable: reason: str`. Reasons: `unknown_isin, matured, out_of_scope:<r>, unreconciled_conventions, no_curve, invalid_ticket, as_of_out_of_range`.
  - `@dataclass(frozen=True) class Valuation`, with fields: `isin, as_of, ticket_lakh, bucket, settle, workout, clean_price, dirty_price, accrued, yield_, spread_bp, curve_rate`, `quantiles: dict[str, dict[float, float]]` (keys `"spread_bp"`, `"yield"`, `"price"`; levels = QUANTILES), `anchor: Anchor`, `correction_bp: float`, `top_drivers: list[tuple[str, float]]` (5 largest |contribution|), `comparables: list[dict]` (anchor sources with spread and date), `rating: RatingInfo`, `flags: list[str]`.
  - `class Engine`: `__init__(store: MarketStore, peer: PeerIndex, gbm: GbmBundle, cqr: MondrianCQR)`; `@classmethod load(artifacts_dir: Path, data_dir: Path) -> Engine`; `save(artifacts_dir)`; `value(isin: str, as_of: date, ticket_lakh: float) -> Valuation | Unpriceable`.
  - Point spread = `anchor + gbm.predict_point` (`correction_bp`). Quantiles = `anchor + cqr.apply(gbm.predict_quantiles)`. Yield quantiles = `curve_rate + spread/1e4`. **Price quantiles come from `clean_price` at each yield quantile, assigned to the mirrored level** (the price at the 0.05 yield quantile is the 0.95 price quantile).
  - CLI: `bondval value ISIN --as-of YYYY-MM-DD --ticket 5 --data DIR --artifacts DIR` prints JSON.

- [ ] **Step 1: Write the failing tests** (fixture engine trained on a small slice of `data/processed` or `data/sample`, skipped if absent):
  - `test_valuation_fields_and_invariants`: quantiles monotone; median inside every interval; price quantiles > 0; `v.quantiles["price"][0.05] == clean_price(terms, v.settle, v.quantiles["yield"][0.95], v.workout)`.
  - `test_matured` (Review Focus 3: maturity ≤ settle → `Unpriceable("matured")`).
  - `test_unknown_isin`; `test_out_of_scope_floating`.
  - `test_invalid_ticket` (0, −1, NaN, inf).
  - `test_weekend_as_of_uses_friday_curve` (Review Focus 2).
  - `test_no_curve_far_past` (as_of 2019-01-01 → `as_of_out_of_range` or `no_curve`).
  - `test_retail_vs_inst_differ` (same bond, ticket 1 vs 500 → different `bucket`).
  - `test_deterministic` (two calls identical).
  - Extend `test_leakage_poisoning` to `Engine.value`.
  - `tests/test_properties.py` (Hypothesis, 300 examples): random ISIN strings, dates 2019–2030, tickets drawn from floats including NaN and inf → result is always a `Valuation` passing the invariants or an `Unpriceable`; never raises.
- [ ] **Step 2:** Run `uv run pytest tests/test_engine.py tests/test_properties.py tests/test_leakage.py -v`. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run. Expected: PASS.
- [ ] **Step 5:** Commit: `feat: valuation engine with explanation and typed refusals`.

### Task 13: Baselines, metrics, walk-forward backtest, report

**Files:**
- Create: `src/bondval/eval/baselines.py`, `src/bondval/eval/metrics.py`, `src/bondval/eval/backtest.py`, `src/bondval/eval/report.py`; Modify: `cli.py` (`backtest`)
- Test: `tests/eval/test_metrics.py`, `tests/eval/test_backtest.py`

**Interfaces:**
- Produces:
  - Baselines (as-of, spread in bp): `last_price(view, isin)` (price of the last print), `last_spread(view, isin)`, `peer_median(peer, rb, tb, d)`. In the backtest, all are converted to price and yield with the bond's terms.
  - Metrics: `mae, rmse` (bp and price), `coverage(lo, hi, y) -> float`, `wilson_ci(k, n, z=1.96) -> tuple[float, float]`, `pinball(q, y, tau)`, `crps_from_quantiles(Q[n, 7], y) -> float` (= 2 × mean pinball over QUANTILES), `pit_values(Q, y) -> ndarray` (piecewise-linear CDF interpolation).
  - `@dataclass class BacktestConfig`, with fields: `test_start: date = date(2022, 1, 1)`, `test_end: date = date(2026, 11, 30)`, `retrain_months: int = 3`, `calib_months: int = 1`, `illiquid_min_days: int = 7`, `fast: bool = False`, `max_train_rows: int | None = None`, `aci: bool = True`.
  - `run_backtest(store, cfg) -> pd.DataFrame`. One row per test print with columns `isin, date, year, bucket, rating_bucket, rating_source, staleness_days, anchor_kind, actual_spread_bp, actual_price, q_spread_*, q_price_*, pred_spread_bp, pred_price, base_last_price, base_last_spread_bp, base_peer_bp, covered_50/80/90, covered_90_aci`. Protocol: for each test month M, the model is the latest retrain (every `retrain_months`), trained on prints with `date < M − calib_months`; CQR is fitted on calibration prints in `[M − calib_months, M)`; test prints in M with staleness ≥ `illiquid_min_days` or no prior print. ACI runs sequentially across test days per level.
  - At the end, `run_backtest` also trains the **serving artifacts**: a GbmBundle on all prints before the last calibration month, plus a CQR fitted on that month. It saves them via `Engine.save(out_dir / "artifacts")` (consumed by `make run`'s `value` demo, `bench` and `serve`).
  - CLI: `bondval backtest --data DIR --out DIR [--fast | --full] [--test-start YYYY-MM-DD] [--test-end YYYY-MM-DD]`. `--fast` sets `fast=True, retrain_months=12, max_train_rows=300_000`.
  - `write_report(results, store, cfg, out_dir) -> Path`: writes `report.md` and PNGs (`calibration.png` nominal vs empirical coverage, `pit.png`, `coverage_by_group.png`, `error_by_staleness.png`). Tables: overall vs baselines; per year; per `rating_source`; the **rating-leakage audit** per year (share of test prints whose snapshot grade ≠ point-in-time grade, where both exist); per staleness bucket; per ticket bucket (the retail-vs-inst spread gap); environment block (CPU, Python, package versions, data window, row counts).

- [ ] **Step 1: Write the failing tests:** metric unit tests with hand values (`wilson_ci(90, 100)` ≈ (0.826, 0.945); `crps_from_quantiles` of a perfect constant forecast is 0; PIT values uniform-ish on draws from the predictive grid); `test_backtest_no_test_print_in_train` (for each fold, every training print date < calibration start < test start); `test_fast_backtest_runs` on `data/sample` (skip if absent) producing more than 1000 rows.
- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run. Expected: PASS. Then run the **full** backtest in the background: `uv run bondval backtest --data data/processed --full --out reports/full`. Expected: `reports/full/report.md`. **Checkpoint:** if 90% coverage falls outside [0.85, 0.95] overall, inspect calibration-window length and group sizes before tuning anything else, and log what changed in `docs/ai-log.md`.
- [ ] **Step 5:** Commit: `feat(eval): baselines, metrics, walk-forward backtest, report`.

### Task 14: Sample snapshot, one-command run, Docker, CI

**Files:**
- Create: `tools/build_sample.py`, `data/sample/*` (generated), `Makefile`, `Dockerfile`, `.dockerignore`, `.github/workflows/ci.yml`
- Test: `tests/test_sample.py`

**Interfaces:**
- Produces:
  - `tools/build_sample.py --processed data/processed --out data/sample --from 2025-07-01`: writes the same store files restricted to prints ≥ `--from`, the bonds and ratings they reference, and curves from `--from − 7 days`. It prints total size and fails if > 50 MB; if so, rerun with a later `--from`.
  - Makefile targets: `run` (`uv run bondval backtest --data data/sample --fast --test-start 2026-09-01 --out reports/fast` then `uv run bondval value <3 demo ISINs chosen from the sample> --data data/sample --artifacts reports/fast/artifacts`), `full`, `test`, `bench`, `serve`, `docker` (`docker build -t bondval . && docker run --rm bondval`).
  - Dockerfile: `FROM python:3.12.8-slim-bookworm`; `apt-get install -y --no-install-recommends libgomp1`; `COPY --from=ghcr.io/astral-sh/uv:0.10.9 /uv /bin/uv`; `uv sync --frozen --no-dev`; `CMD ["make", "run"]` (install `make` in the apt step).
  - CI: job `test` (`uv sync --frozen && uv run pytest -q`) and job `docker` (build, then `time docker run --rm bondval`, failing if wall time > 180 s for build + run combined, measured with `date +%s` around both).

- [ ] **Step 1: Write the failing test** `tests/test_sample.py`: `data/sample` exists; total size < 50 MB; `MarketStore.load` works; prints span ≥ 12 months.
- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Build the sample, write the Makefile, Dockerfile and CI.
- [ ] **Step 4:** `uv run pytest tests/test_sample.py -v` → PASS. Time `make run` locally; expected < 120 s natively, which leaves headroom for the Docker build. If slower, lower `max_train_rows` or `n_estimators` (fast mode only) and record the change.
- [ ] **Step 5:** Commit: `build: sample snapshot, make run, Dockerfile, CI`.

### Task 15: Benchmarks

**Files:**
- Create: `src/bondval/bench.py`; Modify: `cli.py` (`bench`); output `docs/benchmarks.md`
- Test: `tests/test_bench.py`

**Interfaces:**
- Produces: `run_bench(data_dir, artifacts_dir) -> dict`, which reports:
  - price↔yield kernel throughput (solves/s) at n = 1e6 after JIT warm-up;
  - full-universe batch valuation time (all active reconciled bonds as of the last data date);
  - single `Engine.value` latency p50/p95/p99 over 1,000 random calls;
  - API latency p50/p95/p99 over 500 `TestClient` calls (once Task 16 lands; skipped before).
  It writes a markdown table with an environment block.

- [ ] **Step 1: Write the failing test** `test_bench_smoke` (small n; dict has the expected keys, all positive).
- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run, then `uv run bondval bench --data data/sample --artifacts reports/fast/artifacts`. Expected: `docs/benchmarks.md` written.
- [ ] **Step 5:** Commit: `perf: benchmarks for kernels, batch valuation, latency`.

### Task 16: API and UI

**Files:**
- Create: `src/bondval/api/app.py`, `src/bondval/api/static/index.html`, `src/bondval/api/static/app.js`; Modify: `cli.py` (`serve`)
- Test: `tests/api/test_app.py`

**Interfaces:**
- Produces: `create_app(engine: Engine) -> FastAPI` with these endpoints:
  - `GET /health` → `{"status": "ok", "data_through": "YYYY-MM-DD"}`
  - `GET /value?isin=&as_of=&ticket=` → the Valuation as JSON (dates ISO, quantile keys as strings like `"0.05"`), or HTTP 422 `{"unpriceable": reason}`
  - `GET /bond/{isin}` → reference data and the last 50 prints
  - `GET /history/{isin}?days=90&ticket=` → a valuation for each of the last *n* weekdays plus the actual prints, for the fan chart
  - `GET /` → the static UI.
  The UI is vanilla JS that draws inline SVG, with no external CDN. It shows: ISIN, ticket and date inputs; headline price/yield/spread; a fan chart (5–95 and 25–75 bands, median line, actual prints as dots coloured by bucket); an anchor/correction/interval breakdown; comparables and top-drivers tables; and the rating with its source.

- [ ] **Step 1: Write the failing tests:** health; value happy path; unpriceable → 422 with reason; `/history` returns ≤ `days` points in date order; `/` returns HTML containing `id="fan"`.
- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run. Expected: PASS. Then `uv run bondval serve --data data/sample --artifacts reports/fast/artifacts` and check the page in the browser pane with a demo ISIN.
- [ ] **Step 5:** Commit: `feat(api): FastAPI service and static valuation UI`.

### Task 17: Documentation, submission, freeze

**Files:**
- Create/Modify: `README.md`, `SUBMISSION.md`, `docs/ai-log.md`, `data/SOURCES.md`
- Test: `tests/test_docs.py`

- [ ] **Step 1: Write the failing test** `tests/test_docs.py`:
  - `SUBMISSION.md` word count ≤ 800 (excluding the header block);
  - it contains the 8 section headings from the brief;
  - `README.md` contains `make run` and a `docker run` line;
  - every number in SUBMISSION's benchmark section appears in `reports/full/report.md` or `docs/benchmarks.md`.
- [ ] **Step 2:** Run. Expected: FAIL.
- [ ] **Step 3:** Write `README.md`: what it is, the one command, execution-flow diagram (text), data provenance pointer, input formats for evaluator data, CLI reference.
- [ ] **Step 4:** Write `SUBMISSION.md` from the full-run report, covering:
  - the problem; the approach and its trade-offs; the UI;
  - the formulation (spread, anchor, CQR);
  - invariants and edge cases;
  - benchmarks with environment;
  - trade-offs and the 10× bottlenecks (print aggregation and per-ISIN convention inference, with remediation: incremental builds, partitioned Parquet, model serving);
  - the AI audit log, drawn from `docs/ai-log.md` (at least the two seeded entries plus any found during the build).
  Leave `[Full Name]`, `[College | Roll Number]`, `[URL]`, `[SHA]` placeholders for the candidate.
- [ ] **Step 5:** Run `uv run pytest -q` (whole suite) → all pass; CI green on GitHub.
- [ ] **Step 6:** Commit: `docs: README, SUBMISSION, AI audit log`.
- [ ] **Step 7 (needs the candidate's answers on repo visibility and account):** create the GitHub repo, push, confirm CI is green (Docker job ≤ 180 s), record the final SHA in SUBMISSION, push that commit **before 2026-12-06 17:00 IST**, and stop pushing to the branch.

---

## Milestones and cut lines (deadline management)

- **M1, submittable core** (Tasks 0–14, in order): data → engine → backtest → sample run, Docker, CI. Target: Saturday 2026-12-05 evening.
- **M2** (Tasks 15–16): benchmarks and UI. Target: Saturday night.
- **M3** (Task 17): docs and submission on Sunday morning; freeze by 15:00 IST, leaving a two-hour buffer.
- **If behind, cut in this order:** the `/history` endpoint and fan chart (keep `/value` plus a minimal page) → API latency benchmark → ACI (report CQR only). **Never cut:** the leakage test, the invariants, the backtest report, the one-command run, SUBMISSION.
