"""Cut the committed sample snapshot (data/sample) from a full processed store.

Keeps prints dated on/after --from, all bond reference rows (so new issues can still be valued),
all dated rating events, and FBIL curves from 7 days before --from. Fails if the result is
larger than 50 MB (then rerun with a later --from).

    uv run python tools/build_sample.py --processed data/processed --out data/sample --from 2025-07-01
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

LIMIT_BYTES = 50 * 1024 * 1024


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--from", dest="start", required=True)
    a = ap.parse_args(argv)
    src, out = Path(a.processed), Path(a.out)
    start = date.fromisoformat(a.start)
    out.mkdir(parents=True, exist_ok=True)

    prints = pd.read_parquet(src / "prints.parquet")
    prints = prints[pd.to_datetime(prints["date"]) >= pd.Timestamp(start)]
    prints.to_parquet(out / "prints.parquet", index=False)
    pd.read_parquet(src / "bonds.parquet").to_parquet(out / "bonds.parquet", index=False)
    pd.read_parquet(src / "rating_events.parquet").to_parquet(out / "rating_events.parquet", index=False)
    curves = pd.read_parquet(src / "curves.parquet")
    curves = curves[pd.to_datetime(curves["date"]) >= pd.Timestamp(start - timedelta(days=7))]
    curves.to_parquet(out / "curves.parquet", index=False)
    dq = json.loads((src / "dq_report.json").read_text(encoding="utf-8"))
    dq["sample"] = {"from": str(start), "prints": len(prints), "isins": int(prints["isin"].nunique()),
                    "note": "subset of the full processed store; DQ counts above describe the full build"}
    (out / "dq_report.json").write_text(json.dumps(dq, indent=2, default=str), encoding="utf-8")

    size = sum(f.stat().st_size for f in out.rglob("*") if f.is_file())
    print(f"sample: {len(prints):,} prints, {prints['isin'].nunique():,} bonds, {size / 1e6:.1f} MB -> {out}")
    if size > LIMIT_BYTES:
        print("sample exceeds 50 MB: rerun with a later --from", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
