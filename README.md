# bondval: illiquid Indian corporate bond valuation

bondval values Indian corporate bonds that have not traded recently, using only real market data:
NSE trade reports, the FBIL government curve, NSDL reference data and NSE rating disclosures.
For a bond, a date and a ticket size it returns:
- a fair clean price;
- a calibrated predictive range (5th to 95th percentile);
- an explanation of how the price was built.

A walk-forward backtest shows it beats simple desk baselines and that the 90% ranges it serves cover 90.4% of real trades in yield terms (89.6% in ₹; 87.5% in ₹ for retail tickets). When the data can't support a meaningful range it refuses with a reason instead of guessing.

Yubi Engineering Campus Challenge, **Problem 2: Illiquid Asset Valuation & Uncertainty Calibration**.
The design write-up is in [SUBMISSION.md](SUBMISSION.md).

## Run it (one command)

```
make run
```

or, with Docker only:

```
docker build -t bondval .
docker run --rm bondval
```

`make run` uses the committed processed store in `data/processed/`: all five years of NSE trades (Dec 2020 to Dec 2026), 336 k price points for 9,509 bonds, 18 MB. In one process it:
- runs a fast walk-forward backtest over the data's last four months (Sep–Dec 2026 here), trained on the most recent 150 k price points, and writes `reports/fast/report.md` with plots plus the serving artifacts;
- values three quiet bonds picked from the data as of the day after the last trade and prints JSON: the most traded bond idle 7–30 days, 30–180 days and 180–730 days (here Food Corporation of India 6.65% 2030, HDB Financial 8.40% 2033 and IndiGrid 7.32% 2031).

Nothing in it depends on the shipped dates: the test window, the valuation date and the demo bonds all come from whatever store `DATA` points to. Value your own bonds with `make run DEMO="--value INE002A07809 INE115A07RE1"` (add `AS_OF=YYYY-MM-DD` for another date).

It takes about 43 s natively on a 16-thread laptop. CI builds the Docker image from scratch and times build + run against the 3-minute budget on every push: 98 s for the current code (58 s build, 40 s run) on a GitHub runner. `make run DATA=data/sample` runs the same steps on the smaller committed sample (Jul 2025 to Dec 2026).

Without `make` (for example in Windows PowerShell), the same run is one command, and the UI is a second:

```
uv run bondval backtest --data data/processed --fast --test-months 4 --out reports/fast --demo 3 --ticket 5
uv run bondval serve --data data/processed --artifacts reports/fast/artifacts
```

Then open http://127.0.0.1:8000. With Docker only, the UI is one command too (it runs the pipeline, then serves on port 8000 with jobs turned off):

```
docker run --rm -p 8000:8000 bondval sh -c "make run && uv run bondval serve --data data/processed --artifacts reports/fast/artifacts --host 0.0.0.0 --read-only"
```

Setup for local runs: [uv](https://docs.astral.sh/uv/) 0.10.9, then `uv sync --frozen` (Python 3.12; every package version pinned with hashes in `uv.lock`, and `--frozen` refuses to change them).

Other targets:

| command | what it does |
|---|---|
| `make test` | 300+ tests: unit, invariants, property-based (Hypothesis), leakage poisoning, ingest edge cases, out-of-sample CLI runs (3 need the raw files and skip without them) |
| `make verify` | independent re-derivation of data and calculations on the raw files → `docs/verification.md` |
| `make serve` | FastAPI service + the six-view UI at http://127.0.0.1:8000 (run `make run` first) |
| `make bench` | kernel throughput, batch valuation, single and API latency → `docs/benchmarks.md` |
| `make build` | rebuild `data/processed` from raw files (raw data is not in git: see [data/SOURCES.md](data/SOURCES.md)) |
| `make full` | the full 2021–2026 walk-forward backtest on all data (about 10 min on 16 threads) |

## Reproduce our results

Everything `make run` prints is deterministic: the same commit gives the same numbers on any machine. We checked this on CI. The Docker run on a Linux GitHub runner (Python 3.12.8) printed the same headline and the same three valuations, to the last digit, as a native Windows run (Python 3.12.13). Only the timings and the report path's slashes differ.

1. Check out the submitted commit: `git clone https://github.com/ISHANTARE/yubi-challenge-ishan-tare && cd yubi-challenge-ishan-tare && git checkout <SHA>`.
2. Run it, either way:
   - `docker build -t bondval . && docker run --rm bondval` (needs only Docker; base images pinned by digest, Python packages by hash), or
   - install [uv](https://docs.astral.sh/uv/) 0.10.9, `uv sync --frozen`, then `make run` (or the PowerShell command above).
3. Compare with what we got:

| `make run` prints | expected |
|---|---|
| test_prints | 5012 |
| cov50 / cov80 / cov90 | 0.496 / 0.792 / 0.887 |
| cov90_aci | 0.901 |
| mae_model_bp / mae_last_spread_bp | 33.6339 / 36.5796 |
| mae_model_price / mae_last_price | 0.731674 / 0.869061 |
| demo bonds, clean price | INE861G08076 95.224736, INE756I08256 98.062365, INE219X07298 96.110842 |

- **The published five-year results:** `make full` (about 10 minutes on 16 threads) rewrites `reports/full/`, to compare with [docs/results/full](docs/results/full/report.md).
- **The tests:** `make test`; three tests that need the raw files skip without them.
- **Rebuilding the store from raw files** (`make build`) needs the same raw downloads, which are not in git ([data/SOURCES.md](data/SOURCES.md)). The committed `data/processed/` is what every number above was computed from.

## The UI

`make serve` (after `make run`) opens a local web app with six views:

| view | what it does |
|---|---|
| Value a bond | price, 90% range, yield and spread for one ISIN, ticket and date; a chart of the 60 days before that date (each day valued with the market data before it) over the real trades, coloured by ticket size; how the price was built, the trades behind it and plain-language warnings. Past dates that the served model was fitted on are flagged: there it is looking back, not forecasting, and the Backtests view has the honest out-of-sample record |
| Many bonds | paste ISINs or fill the list with every bond traded in the last 7/30/90/365 days, value them all in one vectorised pass (about 3,500 live bonds in 4 s), sort, and download a CSV |
| Backtests | read the published, local and demo backtest reports (tables and plots), or run a new fast or full backtest for any test window as a background job and read its report when it finishes |
| Speed | the published benchmarks, or a quick benchmark run on this machine |
| Data | where the numbers come from: trade counts at every cleaning step, how many bonds' coupon schedules match NSE, curve coverage; rebuild the store from raw files (when `data/raw/` is present) and reload it without restarting |
| Checks | the independent verification and the sensitivity study, or rerun the verification on the raw files |

Jobs (backtest, benchmark, rebuild, checks) run one at a time as fixed `bondval` command lines with validated parameters; they must be requested as JSON, so another web page can't start them, and `bondval serve --read-only` turns them off. Their output goes to `reports/ui/`.

Under load the API protects itself instead of slowing down for everyone: at most 2 batch and 4 history requests run at once, and the next one gets `429` with `Retry-After` straight away. Request bodies over 1 MB get `413` before they are parsed, and `serve` warms the engine up before it starts listening, so the first request is not slow. Single valuations (`/value`) are never queued.

## Results (full walk-forward run, 2021-12 → 2026-12)

The test set is 80,481 prints of 8,866 bonds that had not traded for ≥ 7 days. Each print is valued at the start of its day using only earlier data. Coverage is scored on exactly the ranges the service would have served that day: conformal ranges calibrated per rating × staleness × ticket size, with each band's miscoverage frozen for the month from the adaptive (ACI) path before it and never narrower than plain CQR. Bracketed figures are 95% intervals.

| | value |
|---|---|
| 90% range coverage | **0.904** [0.902, 0.906] (day-clustered bootstrap [0.900, 0.908]); plain CQR without the adjustment 0.893 |
| 80% / 50% coverage | 0.810 / 0.532 (the served bands are never narrower than nominal, so the 50% band over-covers) |
| 90% coverage by ticket size (yield) | institutional 0.904, mid 0.908, retail 0.900; every year 2021–26 between 0.894 and 0.913 |
| 90% coverage of the ₹ range | 0.919 where our inferred conventions reproduce NSE's price–yield pair (80% of prints); 0.896 overall; 0.875 for retail tickets |
| refused as too wide | 3.1% of test prints would get a 90% range wider than 500 bp: the service refuses those (`range_too_wide`); coverage on the rest 0.905 |
| MAE in bp of yield, on the 72,633 prints where every baseline exists | **25.65** vs last spread 27.86, peer median 69.06, last price 89.37 |
| paired gain vs last spread | −2.22 bp [−2.38, −2.05]; the model is closer on 55% of prints |
| MAE in bp, all test prints (incl. never-traded bonds) | 32.11 (median 12.61) |
| MAE in ₹ per ₹100 | **0.774** vs last price 0.823; but where our conventions don't fit NSE's prices the last traded price wins (see the report's rupee table) |

`make run`'s fast backtest (Sep–Dec 2026, yearly retraining on 150 k rows) prints the same served-coverage figures for its window: 0.496 / 0.792 / 0.887 for the 50 / 80 / 90% bands. On a store built from Jan–Sep 2023 files alone the model does not beat last spread (19.9 vs 19.4 bp): with nine months of data there is too little to train on.

Where to read more:
- [docs/results/full/report.md](docs/results/full/report.md): the full report, with per-year, per-rating-source, staleness, ticket and Mondrian-group breakdowns and the rating-leakage audit.
- [docs/verification.md](docs/verification.md): independent re-derivation of the data and calculations.
- [docs/results/sensitivity.md](docs/results/sensitivity.md): sensitivity to the anchor's tuning constant.
- [docs/benchmarks.md](docs/benchmarks.md): speed.

Known limits (also in [SUBMISSION.md](SUBMISSION.md) §4 and §7):
- Conventions are inferred from each bond's latest trades; 8% of trades with unreconcilable conventions are excluded. Where a bond's schedule doesn't reproduce NSE's latest price (20% of test prints), ₹ figures are flagged and less accurate than the last traded price, and the ₹ range covers about 0.77.
- Bonds that repay principal in instalments are priced as if repaid at maturity, and the 15-day record date before a coupon (when bonds trade ex-interest) is not modelled.
- Older ratings partly come from today's NSDL snapshot (audited per year in the report).
- 2021–26 is both the test period and where the design was developed: the peer-move constant τ, the 3-month calibration window and the fallback order were chosen on it ([sensitivity](docs/results/sensitivity.md)). On its own the peer move barely changes the anchor's accuracy.
- The served model is calibrated on trades up to the end of the data, so valuations of past dates are look-backs, not forecasts; they are flagged `in_sample_model`.

## How it works

```
raw files ─► build (once) ─────────────────────────────────────────────► processed store
  NSE CBRICS CSVs   tolerant reader, per-file max-multiplicity dedupe      prints.parquet   (isin, day, ticket bucket)
  FBIL par yields   par curve per day (PCHIP)                              curves.parquet
  NSDL securities   terms, sector, rating snapshot                         bonds.parquet
  NSE CF-CRD        dated rating events (point-in-time ratings)            rating_events.parquet
                    cleaning + scope rules + coupon-convention inference   dq_report.json (every drop counted)

value(isin, as_of=d, ticket) ── reads only data dated before d (MarketStore.as_of) ──
  1. anchor      bond's last trade spread, moved by a damped peer-group move
                 (else the issuer's other bonds, else the rating x tenor peer level)
  2. correction  LightGBM predicts realised - anchor (point + 7 quantile models)
  3. range       Mondrian conformal calibration by rating x staleness x ticket size, each band's
                 miscoverage frozen monthly from the adaptive (ACI) path, never narrower than plain CQR
  4. price       spread + FBIL curve = yield → exact clean price with the bond's own conventions
  → Valuation (price, quantiles, explanation, flags) or Unpriceable(reason): unknown/inactive ISIN, matured,
    date out of range, unreconciled conventions, no curve, no comparable data, range wider than 500 bp
```

Code map: `src/bondval/`
- `core/`: day counts, schedules, price/yield, Numba kernels, curves.
- `data/`: ingest, clean, conventions, prints, store.
- `model/`: peer index, anchor, features, GBM, conformal.
- `engine.py`, `eval/` (backtest, metrics, report), `api/` (FastAPI + UI), `demo.py` (picks quiet demo bonds from the data), `bench.py`, `cli.py`.

## Running on other data (out-of-sample)

`bondval build` accepts any folder of files in these public formats, so evaluators can supply a different date range, and `make run DATA=<that store>` then works unchanged (the test window is the store's last four months; `--test-months N` or `--test-start` change it, and an empty window is a clear error, not a crash). Checked on a store built from Jan–Sep 2023 files only, without CF-CRD files: build 34 s, run 12 s. With no flags `build` reads the layout below (`data/raw/nse`, `data/raw/fbil`, `data/raw/nsdl`, `data/raw/crd`):

- `--nse DIR`: NSE CBRICS trade-report CSVs (`bricsonline.nseindia.com`). The standard 18-column header is: Seller Deal Type, Buyer Deal Type, ISIN, Listed / Unlisted Security, Issuer Name, Coupon, Issue Description, Price, Yield, Yield Type, Outside Yield Range, Put/Call Date, Trade Value in Rs. Lacs, Trade Date & Time, Settlement Date, Reported trade/Trade executed on RFQ platform, Remarks, Settlement Status. BOM, CRLF, blank lines, overlapping files and an unquoted comma in the description are handled.
- `--fbil DIR`: FBIL daily files named `fbil_gsec_YYYY-MM-DD.xlsx` or `.xls` (`tools/fetch_fbil.py` downloads them).
- `--nsdl DIR`: NSDL `List_of_securitites*.xlsx` and `RestructuringDetails_*.xlsx`.
- `--crd GLOB`: NSE CF-CRD credit-rating CSVs (optional; without them ratings fall back to the NSDL snapshot, flagged).

```
uv run bondval build --nse data/raw/nse --fbil data/raw/fbil --nsdl data/raw/nsdl --crd "data/raw/crd/CF-CRD-*.csv" --out data/processed
uv run bondval backtest --data data/processed --fast --test-months 4 --out reports/fast --demo 3 --ticket 5
```

## CLI

| command | purpose |
|---|---|
| `bondval build --nse --fbil --nsdl --crd --out` | raw files → processed store + data-quality report |
| `bondval backtest --data --out [--fast\|--full] [--test-start \| --test-months N] [--test-end] [--value ISIN...] [--demo N] [--as-of --ticket]` | walk-forward backtest, report, serving artifacts; optionally value given bonds and/or N quiet bonds picked from the data |
| `bondval report --results --data` | regenerate a report from a saved backtest |
| `bondval value ISIN... --as-of --ticket --data --artifacts` | JSON valuation(s) or typed refusal |
| `bondval bench --data --artifacts` | benchmarks |
| `bondval serve --data --artifacts [--host] [--port] [--read-only]` | API + UI (`--host 0.0.0.0` inside Docker) |

API: `GET /value?isin=&as_of=&ticket=`, `GET /bond/{isin}`, `GET /history/{isin}?days=&ticket=&end=`, `POST /api/batch`, `GET /api/universe`, `GET /api/reports`, `GET /api/data`, `GET /api/docs/{name}`, `POST /api/jobs/{backtest|bench|build|verify}` (JSON body), `GET /api/jobs/{id}`, `POST /api/reload` (JSON body), `GET /health`, and the UI at `/`.

## Data and licensing

All data is real and public; provenance, gaps and terms are in [data/SOURCES.md](data/SOURCES.md). Raw files are not committed. NSE, FBIL and NSDL restrict commercial reuse, and this is a non-commercial academic submission. The repo ships the processed store (aggregated price points, reference terms, daily curves, rating events) and a smaller sample cut from it, plus the scripts that rebuild both from raw.
