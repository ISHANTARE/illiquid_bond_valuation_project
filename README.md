# bondval: illiquid Indian corporate bond valuation

bondval values Indian corporate bonds that have not traded recently, using only real market data:
NSE trade reports, the FBIL government curve, NSDL reference data and NSE rating disclosures.
For a bond, a date and a ticket size it returns:
- a fair clean price;
- a calibrated predictive range (5th to 95th percentile);
- an explanation of how the price was built.

A walk-forward backtest shows it beats simple desk baselines and that its 90% ranges cover about 90% of real trades.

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

`make run` uses the committed sample in `data/sample/` (NSE prints from Jul 2025 to Dec 2026, 141 k prints, 4,005 bonds). It does two things:
- Runs a fast walk-forward backtest over Sep–Nov 2026 and writes `reports/fast/report.md` with plots, plus trained serving artifacts.
- Values three demo bonds as of 4 Dec 2026 and prints JSON: LIC Housing 7.73% 2027, a Navi Finserv monthly-coupon retail NCD and Reliance 7.79% 2033.

It takes about 45 s natively on a 16-thread laptop. CI builds the Docker image and runs it against the 3-minute budget.
Without `make`, run the two commands in the `run` target of the [Makefile](Makefile) with `uv run`.

Setup for local runs: [uv](https://docs.astral.sh/uv/) 0.10.9, then `uv sync` (Python 3.12, all versions pinned with hashes in `uv.lock`).

Other targets:

| command | what it does |
|---|---|
| `make test` | 220+ tests: unit, invariants, property-based (Hypothesis), leakage poisoning, ingest edge cases |
| `make serve` | FastAPI service + valuation UI at http://127.0.0.1:8000 (run `make run` first) |
| `make bench` | kernel throughput, batch valuation, single and API latency → `docs/benchmarks.md` |
| `make build` | rebuild `data/processed` from raw files (raw data is not in git: see [data/SOURCES.md](data/SOURCES.md)) |
| `make full` | the full 2022–2026 walk-forward backtest on all data (about 40 min) |

## Results (full walk-forward run, 2022-01 → 2026-11)

The test set is 65,549 prints of bonds that had not traded for ≥ 7 days. Each print is valued at the start of its day using only earlier data.

| | value |
|---|---|
| 90% range coverage | 0.886 [0.883, 0.888]; with ACI 0.899 [0.896, 0.901] |
| 80% / 50% coverage | 0.781 / 0.483 |
| MAE in bp of yield (vs last spread / last price / peer median) | **24.17** (26.47 / 78.31 / 61.34) |
| MAE in ₹ per ₹100 (vs last price) | **0.718** (0.782) |

The full report, with per-year, per-rating-source, staleness and ticket breakdowns and the rating-leakage audit, is in [docs/results/full/report.md](docs/results/full/report.md). Benchmarks are in [docs/benchmarks.md](docs/benchmarks.md).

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
  3. range       Mondrian conformal calibration by rating x staleness (+ adaptive alpha)
  4. price       spread + FBIL curve = yield → exact clean price with the bond's own conventions
  → Valuation (price, quantiles, explanation) or Unpriceable(reason)
```

Code map: `src/bondval/`
- `core/`: day counts, schedules, price/yield, Numba kernels, curves.
- `data/`: ingest, clean, conventions, prints, store.
- `model/`: peer index, anchor, features, GBM, conformal.
- `engine.py`, `eval/` (backtest, metrics, report), `api/` (FastAPI + UI), `bench.py`, `cli.py`.

## Running on other data (out-of-sample)

`bondval build` accepts any folder of files in these public formats, so evaluators can supply a different date range. With no flags it reads the layout below (`data/raw/nse`, `data/raw/fbil`, `data/raw/nsdl`, `data/raw/crd`):

- `--nse DIR`: NSE CBRICS trade-report CSVs (`bricsonline.nseindia.com`). The standard 18-column header is: Seller Deal Type, Buyer Deal Type, ISIN, Listed / Unlisted Security, Issuer Name, Coupon, Issue Description, Price, Yield, Yield Type, Outside Yield Range, Put/Call Date, Trade Value in Rs. Lacs, Trade Date & Time, Settlement Date, Reported trade/Trade executed on RFQ platform, Remarks, Settlement Status. BOM, CRLF, blank lines, overlapping files and an unquoted comma in the description are handled.
- `--fbil DIR`: FBIL daily files named `fbil_gsec_YYYY-MM-DD.xlsx` or `.xls` (`tools/fetch_fbil.py` downloads them).
- `--nsdl DIR`: NSDL `List_of_securitites*.xlsx` and `RestructuringDetails_*.xlsx`.
- `--crd GLOB`: NSE CF-CRD credit-rating CSVs (optional; without them ratings fall back to the NSDL snapshot, flagged).

```
uv run bondval build --nse data/raw/nse --fbil data/raw/fbil --nsdl data/raw/nsdl --crd "data/raw/crd/CF-CRD-*.csv" --out data/processed
uv run bondval backtest --data data/processed --fast --out reports/fast
uv run bondval value INE115A07RE1 --as-of 2026-12-04 --ticket 5 --data data/processed --artifacts reports/fast/artifacts
```

## CLI

| command | purpose |
|---|---|
| `bondval build --nse --fbil --nsdl --crd --out` | raw files → processed store + data-quality report |
| `bondval backtest --data --out [--fast\|--full] [--test-start --test-end]` | walk-forward backtest, report, serving artifacts |
| `bondval report --results --data` | regenerate a report from a saved backtest |
| `bondval value ISIN... --as-of --ticket --data --artifacts` | JSON valuation(s) or typed refusal |
| `bondval bench --data --artifacts` | benchmarks |
| `bondval serve --data --artifacts [--port]` | API + UI |

API: `GET /value?isin=&as_of=&ticket=`, `GET /bond/{isin}`, `GET /history/{isin}?days=&ticket=`, `GET /health`, and the UI at `/`.

## Data and licensing

All data is real and public; provenance, gaps and terms are in [data/SOURCES.md](data/SOURCES.md). Raw files are not committed. NSE, FBIL and NSDL restrict commercial reuse, and this is a non-commercial academic submission. The repo ships only a modest processed sample plus the scripts that rebuild everything from raw.
