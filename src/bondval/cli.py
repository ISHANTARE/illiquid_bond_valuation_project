"""Command-line entry point: build | backtest | value | bench | serve."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable
from datetime import date
from pathlib import Path

Handler = Callable[[argparse.Namespace], int]
FAST_MAX_TRAIN_ROWS = 150_000  # --fast: the most recent rows only, so the one-command demo fits its 3-minute budget
MIN_YEAR, MAX_YEAR = 1990, 2199  # dates outside this range are input errors, not market dates


def iso_date(text: str) -> date:
    """argparse type: a YYYY-MM-DD date in a sane range, else a usage error (exit 2) instead of a traceback."""
    try:
        d = date.fromisoformat(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"invalid date {text!r}: expected YYYY-MM-DD") from None
    if not MIN_YEAR <= d.year <= MAX_YEAR:
        raise argparse.ArgumentTypeError(f"date {text} is outside {MIN_YEAR}-{MAX_YEAR}")
    return d


def _build(args: argparse.Namespace) -> int:
    from bondval.data.build import build_store, expand_glob

    crd = expand_glob(args.crd)
    store = build_store(Path(args.nse), Path(args.fbil), Path(args.nsdl), crd, Path(args.out), workers=args.workers)
    dq = store.dq
    print(json.dumps({"prints": dq["prints"], "conventions_trade_weighted": dq["conventions"]["trade_weighted"],
                      "build_seconds": dq["build_seconds"], "out": str(args.out)}, indent=2, default=str))
    return 0


def _value(args: argparse.Namespace) -> int:
    from bondval.engine import Engine, Unpriceable, to_jsonable

    engine = Engine.load(Path(args.artifacts), Path(args.data))
    vals = [engine.value(i, args.as_of, args.ticket) for i in args.isin]
    out = [to_jsonable(v) for v in vals]
    print(json.dumps(out[0] if len(out) == 1 else out, indent=2, default=str))
    return 1 if all(isinstance(v, Unpriceable) for v in vals) else 0


def _backtest(args: argparse.Namespace) -> int:
    import time

    from bondval.data.store import MarketStore
    from bondval.eval.backtest import BacktestConfig, run_backtest, train_serving
    from bondval.eval.report import write_report
    from bondval.model.peer import PeerIndex, peer_inputs

    t0 = time.time()
    store = MarketStore.load(Path(args.data))
    cfg = BacktestConfig(illiquid_min_days=args.illiquid_min_days)
    if args.fast:
        cfg.fast, cfg.retrain_months, cfg.max_train_rows = True, 12, FAST_MAX_TRAIN_ROWS
    cfg.test_start, cfg.test_end, cfg.test_months = args.test_start, args.test_end, args.test_months
    peer = PeerIndex.build(peer_inputs(store))
    keep: dict = {}
    try:
        results = run_backtest(store, cfg, peer=peer, keep=keep)
    except ValueError as e:  # e.g. an empty test window on data from another date range
        print(f"bondval backtest: {e}", file=sys.stderr)
        return 2
    out = Path(args.out)
    report = write_report(results, store, cfg, out)
    engine = train_serving(store, cfg, out / "artifacts", peer=peer, gbm=keep.get("gbm") if cfg.fast else None,
                           served_alphas=keep.get("served_alphas") if cfg.aci else None)
    h = json.loads((out / "headline.json").read_text(encoding="utf-8"))
    keys = ("test_prints", "cov50", "cov80", "cov90", "cov90_aci", "width90_median_bp", "mae_model_bp", "mae_last_spread_bp", "mae_last_price_yield_bp", "mae_model_price", "mae_last_price")
    print(json.dumps({k: h[k] for k in keys} | {"report": str(report), "seconds": round(time.time() - t0, 1)}, indent=2, default=str))
    if args.value or args.demo:  # value bonds with the freshly trained serving engine, in this process (same as `bondval value`)
        from datetime import timedelta

        from bondval.demo import demo_isins
        from bondval.engine import to_jsonable

        as_of = args.as_of or store.last_date + timedelta(days=1)
        isins = list(args.value or []) + demo_isins(store, as_of, args.demo or 0)
        vals = [engine.value(i, as_of, args.ticket) for i in isins]
        print(json.dumps([to_jsonable(v) for v in vals], indent=2, default=str))
    return 0


def _report(args: argparse.Namespace) -> int:
    from bondval.data.store import MarketStore
    from bondval.eval.report import regenerate

    print(regenerate(Path(args.results), MarketStore.load(Path(args.data))))
    return 0


def _bench(args: argparse.Namespace) -> int:
    from bondval.bench import run_bench, write_benchmarks_md

    r = run_bench(Path(args.data), Path(args.artifacts), n_kernel=args.n_kernel, n_single=args.n_single, n_api=args.n_api)
    print(write_benchmarks_md(r, Path(args.out)).read_text(encoding="utf-8"))
    return 0


def _serve(args: argparse.Namespace) -> int:
    import uvicorn

    from bondval.api.app import create_app
    from bondval.engine import Engine

    from bondval.api.app import warm_up

    engine = Engine.load(Path(args.artifacts), Path(args.data))
    app = create_app(engine, data_dir=Path(args.data), artifacts_dir=Path(args.artifacts), read_only=args.read_only)
    print(f"warmed up in {warm_up(engine):.1f} s")
    print(f"bondval UI: http://{args.host}:{args.port}/")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
    return 0


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="bondval", description="Illiquid Indian corporate bond valuation")
    sub = p.add_subparsers(dest="command", required=True)

    b = sub.add_parser("build", help="ingest raw NSE/FBIL/NSDL/CF-CRD data into a processed store")
    b.add_argument("--nse", default="data/raw/nse", help="folder of NSE CBRICS *.csv exports (18-column format)")
    b.add_argument("--fbil", default="data/raw/fbil", help="folder of FBIL fbil_gsec_YYYY-MM-DD.xls[x] files")
    b.add_argument("--nsdl", default="data/raw/nsdl", help="folder with NSDL List_of_securitites*.xlsx and RestructuringDetails_*.xlsx")
    b.add_argument("--crd", default="data/raw/crd/CF-CRD-*.csv", help="glob of NSE CF-CRD credit-rating CSVs (may match nothing)")
    b.add_argument("--out", default="data/processed", help="output folder for the processed store")
    b.add_argument("--workers", type=int, default=None)
    b.set_defaults(func=_build)

    v = sub.add_parser("value", help="value one bond as of a date for a ticket size (JSON)")
    v.add_argument("isin", nargs="+")
    v.add_argument("--as-of", required=True, type=iso_date, help="YYYY-MM-DD; uses market data dated before this day")
    v.add_argument("--ticket", type=float, required=True, help="ticket size in rupees lakh")
    v.add_argument("--data", required=True, help="processed store folder")
    v.add_argument("--artifacts", required=True, help="trained artifacts folder (from backtest)")
    v.set_defaults(func=_value)

    bt = sub.add_parser("backtest", help="walk-forward backtest, report and serving artifacts")
    bt.add_argument("--data", required=True, help="processed store folder")
    bt.add_argument("--out", required=True, help="report / artifacts output folder")
    mode = bt.add_mutually_exclusive_group()
    mode.add_argument("--fast", action="store_true", help="150 trees, retrain yearly, at most 150k (most recent) training rows")
    mode.add_argument("--full", action="store_true", help="400 trees, retrain quarterly, all rows (default)")
    win = bt.add_mutually_exclusive_group()
    win.add_argument("--test-start", type=iso_date, default=None, help="first test day (YYYY-MM-DD)")
    win.add_argument("--test-months", type=int, default=None, help="test on the last N calendar months of the data (any date range)")
    bt.add_argument("--test-end", type=iso_date, default=None)
    bt.add_argument("--illiquid-min-days", type=int, default=7)
    bt.add_argument("--value", nargs="+", metavar="ISIN", help="after training, value these bonds with the serving artifacts (JSON)")
    bt.add_argument("--demo", type=int, default=0, metavar="N",
                    help="also value N quiet bonds picked from the data (idle 7-30, 30-180, 180-730 days)")
    bt.add_argument("--as-of", type=iso_date, default=None, help="YYYY-MM-DD for --value/--demo (default: the day after the last trade)")
    bt.add_argument("--ticket", type=float, default=5.0, help="ticket size in rupees lakh for --value")
    bt.set_defaults(func=_backtest)

    rp = sub.add_parser("report", help="regenerate report.md and plots from a saved backtest folder")
    rp.add_argument("--results", required=True, help="backtest output folder (results.parquet, folds.json)")
    rp.add_argument("--data", required=True, help="processed store the backtest ran on")
    rp.set_defaults(func=_report)

    bn = sub.add_parser("bench", help="kernel throughput, batch valuation time, single and API latency")
    bn.add_argument("--data", required=True)
    bn.add_argument("--artifacts", required=True)
    bn.add_argument("--out", default="docs/benchmarks.md")
    bn.add_argument("--n-kernel", type=int, default=1_000_000)
    bn.add_argument("--n-single", type=int, default=1000)
    bn.add_argument("--n-api", type=int, default=500)
    bn.set_defaults(func=_bench)

    sv = sub.add_parser("serve", help="run the FastAPI service and the valuation UI")
    sv.add_argument("--data", required=True)
    sv.add_argument("--artifacts", required=True)
    sv.add_argument("--host", default="127.0.0.1")
    sv.add_argument("--port", type=int, default=8000)
    sv.add_argument("--read-only", action="store_true", help="turn off the UI's background jobs (backtest, bench, rebuild, checks) and reload")
    sv.set_defaults(func=_serve)
    return p


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    handler: Handler = args.func
    return handler(args)


if __name__ == "__main__":
    raise SystemExit(main())
