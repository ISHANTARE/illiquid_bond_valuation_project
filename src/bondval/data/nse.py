"""NSE CBRICS corporate-bond trade exports (18 columns, unquoted CSV).

Quirks handled (each pinned by tests/data/test_nse.py):
* An unquoted comma inside "Issue Description" (e.g. ``FVRS 250,000.00``) gives extra fields;
  they are rejoined into the description. Any other field-count mismatch is rejected and
  counted, never silently swallowed.
* UTF-8 BOM, stray header whitespace, CRLF and blank lines.
* Overlapping download windows: rows are deduped by the maximum multiplicity of an
  identical row within any single file, so genuine identical trades survive.
"""

from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

NSE_COLUMNS: dict[str, str] = {
    "Seller Deal Type": "seller_deal_type",
    "Buyer Deal Type": "buyer_deal_type",
    "ISIN": "isin",
    "Listed / Unlisted Security": "listed",
    "Issuer Name": "issuer_name",
    "Coupon": "coupon_pct",
    "Issue Description": "description",
    "Price": "price",
    "Yield": "yield_pct",
    "Yield Type": "yield_type",
    "Outside Yield Range": "outside_range",
    "Put/Call Date": "put_call_date",
    "Trade Value in Rs. Lacs": "value_lakh",
    "Trade Date & Time": "trade_ts",
    "Settlement Date": "settle_date",
    "Reported trade/Trade executed on RFQ platform": "venue",
    "Remarks": "remarks",
    "Settlement Status": "settlement_status",
}
KEY = list(NSE_COLUMNS.values())
_FLOATS = ["coupon_pct", "price", "yield_pct", "value_lakh"]


def _split_rows(text: str) -> tuple[list[list[str]], int]:
    lines = text.lstrip("﻿").splitlines()
    header: list[str] | None = None
    rows: list[list[str]] = []
    rejected = 0
    desc_i = n = 0
    for line in lines:
        if not line.strip():
            continue
        fields = [f.strip() for f in line.split(",")]
        if header is None:
            header = fields
            missing = set(NSE_COLUMNS) - set(header)
            if missing or len(header) != len(NSE_COLUMNS):
                raise ValueError(f"unexpected CBRICS header; missing {sorted(missing)}")
            desc_i, n = header.index("Issue Description"), len(header)
            continue
        if fields == header:
            continue
        extra = len(fields) - n
        if extra > 0:
            fields = fields[:desc_i] + [",".join(fields[desc_i : desc_i + extra + 1])] + fields[desc_i + extra + 1 :]
        elif extra < 0:
            rejected += 1
            continue
        rows.append(fields)
    if header is None:
        return [], rejected
    order = [header.index(k) for k in NSE_COLUMNS]
    return [[r[i] for i in order] for r in rows], rejected


def _decimals(s: pd.Series) -> pd.Series:
    frac = s.str.partition(".")[2]
    return frac.str.len().fillna(0).astype("int8")


def _typed(rows: list[list[str]]) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=KEY, dtype=object).replace("", np.nan)
    df["yield_decimals"] = _decimals(df["yield_pct"].astype("string")).to_numpy()
    for c in _FLOATS:
        df[c] = pd.to_numeric(df[c], errors="coerce").astype("float64")
    df["trade_ts"] = pd.to_datetime(df["trade_ts"], format="%d-%m-%Y %H:%M:%S", errors="coerce")
    for c in ("settle_date", "put_call_date"):
        df[c] = pd.to_datetime(df[c], format="%d-%m-%Y", errors="coerce")
    for c in KEY:
        if c not in _FLOATS and c not in ("trade_ts", "settle_date", "put_call_date"):
            df[c] = df[c].astype("string")
    return df


def read_cbrics_file(path: Path) -> tuple[pd.DataFrame, int]:
    text = Path(path).read_bytes().decode("utf-8", errors="replace")
    rows, rejected = _split_rows(text)
    return _typed(rows), rejected


def _read_one(path: str) -> tuple[pd.DataFrame, int, str]:
    df, rej = read_cbrics_file(Path(path))
    return df, rej, path


def load_cbrics_dir(dir_: Path, workers: int | None = None) -> pd.DataFrame:
    """All ``*.csv`` in ``dir_``, deduped by max per-file multiplicity.

    The rejected-row total is returned in ``df.attrs["rejected_rows"]``.
    """
    paths = sorted(str(p) for p in Path(dir_).glob("*.csv"))
    if not paths:
        raise FileNotFoundError(f"no CBRICS *.csv files in {dir_}")
    workers = workers or min(8, os.cpu_count() or 1)
    if workers > 1 and len(paths) > 4:
        with ProcessPoolExecutor(workers) as ex:
            parts = list(ex.map(_read_one, paths, chunksize=4))
    else:
        parts = [_read_one(p) for p in paths]
    frames = []
    rejected = 0
    for i, (df, rej, _) in enumerate(parts):
        rejected += rej
        frames.append(df.assign(_file=np.int32(i)))
    allr = pd.concat(frames, ignore_index=True)
    allr["_h"] = pd.util.hash_pandas_object(allr[KEY], index=False).to_numpy()
    counts = allr.groupby(["_h", "_file"], sort=False).size().rename("n").reset_index()
    best = counts.sort_values(["_h", "n", "_file"], ascending=[True, False, True]).drop_duplicates("_h")
    allr = allr.merge(best[["_h", "_file"]].rename(columns={"_file": "_best"}), on="_h", how="left")
    out = allr[allr["_file"] == allr["_best"]].drop(columns=["_h", "_file", "_best"])
    out = out.sort_values(["trade_ts", "isin"], kind="stable").reset_index(drop=True)
    out.attrs["rejected_rows"] = rejected
    out.attrs["raw_rows"] = int(len(allr))
    out.attrs["files"] = len(paths)
    return out
