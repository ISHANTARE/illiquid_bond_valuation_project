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

`make run` uses the committed sample in `data/sample/` (NSE prints from Jul 2025 to Dec 2026, 173 k prints, 4,782 bonds). It does two things:
- Runs a fast walk-forward backtest over Sep–Nov 2026 and writes `reports/fast/report.md` with plots, plus trained serving artifacts.
- Values three demo bonds as of 4 Dec 2026 and prints JSON: LIC Housing 7.73% 2027, a Navi Finserv monthly-coupon retail NCD and Reliance 7.79% 2033.

It takes about 40 s natively on a 16-thread laptop. CI builds the Docker image and runs it against the 3-minute budget.
Without `make` (for example in Windows PowerShell), run the same two steps directly:

```
uv run bondval backtest --data data/sample --fast --test-start 2026-09-01 --out reports/fast
uv run bondval value INE115A07RE1 INE342T07635 INE002A07809 --as-of 2026-12-04 --ticket 5 --data data/sample --artifacts reports/fast/artifacts
```

Then open the UI with `uv run bondval serve --data data/sample --artifacts reports/fast/artifacts` and go to http://127.0.0.1:8000.

Setup for local runs: [uv](https://docs.astral.sh/uv/) 0.10.9, then `uv sync` (Python 3.12, all versions pinned with hashes in `uv.lock`).

Other targets:

| command | what it does |
|---|---|
| `make test` | 240+ tests: unit, invariants, property-based (Hypothesis), leakage poisoning, ingest edge cases |
| `make verify` | independent re-derivation of data and calculations on the raw files → `docs/verification.md` |
| `make serve` | FastAPI service + valuation UI at http://127.0.0.1:8000 (run `make run` first) |
| `make bench` | kernel throughput, batch valuation, single and API latency → `docs/benchmarks.md` |
| `make build` | rebuild `data/processed` from raw files (raw data is not in git: see [data/SOURCES.md](data/SOURCES.md)) |
| `make full` | the full 2021–2026 walk-forward backtest on all data (about 15 min on 16 threads) |

## Results (full walk-forward run, 2021-12 → 2026-12)

The test set is 80,733 prints of 9,037 bonds that had not traded for ≥ 7 days. Each print is valued at the start of its day using only earlier data. Bracketed figures are 95% intervals.

| | value |
|---|---|
| 90% range coverage | 0.892 [0.890, 0.894] (day-clustered bootstrap [0.888, 0.896]); with ACI 0.899 |
| 80% / 50% coverage | 0.792 / 0.495 |
| 90% coverage of the ₹ range | 0.908 where our inferred conventions reproduce NSE's price–yield pair (80% of prints); 0.883 overall |
| MAE in bp of yield, on the 72,703 prints where every baseline exists | **25.69** vs last spread 27.87, peer median 69.08, last price 90.34 |
| paired gain vs last spread | −2.18 bp [−2.35, −2.01]; the model is closer on 55% of prints |
| MAE in bp, all test prints (incl. never-traded bonds) | 33.01 (median 12.70) |
| MAE in ₹ per ₹100 | **0.794** vs last price 0.823 |

Where to read more:
- [docs/results/full/report.md](docs/results/full/report.md): the full report, with per-year, per-rating-source, staleness, ticket and Mondrian-group breakdowns and the rating-leakage audit.
- [docs/verification.md](docs/verification.md): independent re-derivation of the data and calculations.
- [docs/results/sensitivity.md](docs/results/sensitivity.md): sensitivity to the anchor's tuning constant.
- [docs/benchmarks.md](docs/benchmarks.md): speed.

Known limits are stated in [SUBMISSION.md](SUBMISSION.md) §4 and §7. Conventions are inferred from each bond's latest trades, 7% of trades with unreconcilable conventions are excluded (bonds whose schedule fits NSE only within ₹0.50 are priced with a wider, flagged ₹ range), and older ratings partly come from today's NSDL snapshot.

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
