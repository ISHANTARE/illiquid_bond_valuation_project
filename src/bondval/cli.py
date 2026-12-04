"""Command-line entry point: build | backtest | value | bench | serve."""

from __future__ import annotations

import argparse
from collections.abc import Callable

Handler = Callable[[argparse.Namespace], int]


def _not_implemented(args: argparse.Namespace) -> int:
    print(f"{args.command}: not implemented")
    return 2


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="bondval", description="Illiquid Indian corporate bond valuation")
    sub = p.add_subparsers(dest="command", required=True)
    for name, help_ in [
        ("build", "ingest raw NSE/FBIL/NSDL/CF-CRD data into a processed store"),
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
