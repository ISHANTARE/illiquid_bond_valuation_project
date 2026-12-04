"""Command-line entry point: build | backtest | value | bench | serve."""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from pathlib import Path

Handler = Callable[[argparse.Namespace], int]


def _not_implemented(args: argparse.Namespace) -> int:
    print(f"{args.command}: not implemented")
    return 2


def _build(args: argparse.Namespace) -> int:
    from bondval.data.build import build_store, expand_glob

    crd = expand_glob(args.crd)
    store = build_store(Path(args.nse), Path(args.fbil), Path(args.nsdl), crd, Path(args.out), workers=args.workers)
    dq = store.dq
    print(json.dumps({"prints": dq["prints"], "conventions_trade_weighted": dq["conventions"]["trade_weighted"],
                      "build_seconds": dq["build_seconds"], "out": str(args.out)}, indent=2, default=str))
    return 0


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="bondval", description="Illiquid Indian corporate bond valuation")
    sub = p.add_subparsers(dest="command", required=True)

    b = sub.add_parser("build", help="ingest raw NSE/FBIL/NSDL/CF-CRD data into a processed store")
    b.add_argument("--nse", required=True, help="folder of NSE CBRICS *.csv exports (18-column format)")
    b.add_argument("--fbil", required=True, help="folder of FBIL fbil_gsec_YYYY-MM-DD.xls[x] files")
    b.add_argument("--nsdl", required=True, help="folder with NSDL List_of_securitites*.xlsx and RestructuringDetails_*.xlsx")
    b.add_argument("--crd", default="CF-CRD-*.csv", help="glob of NSE CF-CRD credit-rating CSVs (may match nothing)")
    b.add_argument("--out", required=True, help="output folder for the processed store")
    b.add_argument("--workers", type=int, default=None)
    b.set_defaults(func=_build)

    for name, help_ in [
        ("backtest", "walk-forward backtest and report"),
        ("value", "value one bond as of a date for a ticket size"),
        ("bench", "performance benchmarks"),
        ("serve", "run the FastAPI service and UI"),
    ]:
        sp = sub.add_parser(name, help=help_)
        sp.set_defaults(func=_not_implemented)
    return p


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    handler: Handler = args.func
    return handler(args)


if __name__ == "__main__":
    raise SystemExit(main())
