"""Prints: value-weighted daily aggregates per (ISIN, trade date, ticket bucket), with spread to FBIL.

A print's spread is an *observation*: it uses the curve of its own trade date (latest FBIL curve
on/before it, within 7 days). Predictions as of day d use only curves before d (data.store).
Spread = NSE-reported yield - FBIL annualised par yield at the bond's remaining life to its
workout date (maturity, or the call/put date for YTC/YTP prints), in basis points.
"""

from __future__ import annotations

from math import inf

import numpy as np
import pandas as pd

from bondval.core.curve import CurveBook, NoCurveError

SIZE_BUCKETS = (("retail", 0.0, 10.0), ("mid", 10.0, 100.0), ("inst", 100.0, inf))  # ₹ lakh, [lo, hi)
USABLE_STATUS = ("ok", "approx")
SENTINEL_YEAR = 2100


def size_bucket(value_lakh: float) -> str:
    for name, lo, hi in SIZE_BUCKETS:
        if lo <= value_lakh < hi:
            return name
    raise ValueError(f"invalid ticket size {value_lakh!r}")


def _bucket_array(v: np.ndarray) -> np.ndarray:
    out = np.full(len(v), "retail", dtype=object)
    out[v >= 10.0] = "mid"
    out[v >= 100.0] = "inst"
    return out


def build_prints(trades: pd.DataFrame, conventions: pd.DataFrame, curves: CurveBook) -> tuple[pd.DataFrame, dict[str, int]]:
    """Returns (prints, counts). Counts: trade-level drops, then print-level drops (``tenor<=0``, ``no_curve``)."""
    counts: dict[str, int] = {"trades_in": len(trades)}
    conv = conventions[["isin", "status", "maturity", "perpetual"]].rename(columns={"status": "price_status"})
    t = trades[["isin", "trade_ts", "settle_date", "value_lakh", "yield_pct", "price", "yield_type", "put_call_date"]].merge(conv, on="isin", how="left")

    st = t["price_status"].fillna("no_terms")
    counts["no_terms"] = int(st.eq("no_terms").sum())
    counts["unreconciled"] = int(st.eq("unreconciled").sum())
    t = t[st.isin(USABLE_STATUS).to_numpy()].copy()

    pc = t["put_call_date"].where(t["put_call_date"].dt.year < SENTINEL_YEAR)
    to_maturity = t["yield_type"].eq("YTM") & ~t["perpetual"].astype(bool)
    t["workout"] = t["maturity"].where(to_maturity, pc)
    t.loc[t["perpetual"].astype(bool) & t["workout"].isna(), "workout"] = t["maturity"]
    counts["no_workout"] = int(t["workout"].isna().sum())
    t = t[t["workout"].notna()]

    t["date"] = t["trade_ts"].dt.normalize()
    t["bucket"] = _bucket_array(t["value_lakh"].to_numpy(dtype=float))
    key = ["isin", "date", "bucket"]

    # one workout per print: keep the workout carrying the most value that day
    wv = t.groupby(key + ["workout", "yield_type"], sort=False)["value_lakh"].sum().rename("wv").reset_index()
    wv = wv.sort_values(key + ["wv"], ascending=[True, True, True, False]).drop_duplicates(key)
    before = len(t)
    t = t.merge(wv[key + ["workout", "yield_type"]], on=key + ["workout", "yield_type"], how="inner")
    counts["minor_workout"] = before - len(t)

    v = t["value_lakh"].clip(lower=1e-9)
    t = t.assign(_w=v, _yw=v * t["yield_pct"] / 100.0, _pw=v * t["price"])
    g = t.groupby(key, sort=True)
    p = g.agg(n_trades=("isin", "size"), value_lakh=("value_lakh", "sum"), _w=("_w", "sum"), _yw=("_yw", "sum"), _pw=("_pw", "sum"),
              workout=("workout", "first"), yield_type=("yield_type", "first"), price_status=("price_status", "first")).reset_index()
    p["yield"] = p["_yw"] / p["_w"]
    p["price"] = p["_pw"] / p["_w"]
    sc = t.groupby(key + ["settle_date"], sort=False).size().rename("c").reset_index()
    sc = sc.sort_values(key + ["c", "settle_date"], ascending=[True, True, True, False, True]).drop_duplicates(key)
    p = p.merge(sc[key + ["settle_date"]], on=key, how="left").rename(columns={"settle_date": "settle"})
    p = p.drop(columns=["_w", "_yw", "_pw"])

    p["tenor_years"] = (p["workout"] - p["settle"]).dt.days / 365.25
    bad_tenor = ~(p["tenor_years"] > 0)
    counts["tenor<=0"] = int(bad_tenor.sum())
    p = p[~bad_tenor.to_numpy()].copy()

    p["curve_rate"] = np.nan
    no_curve = 0
    for d, idx in p.groupby("date").groups.items():
        try:
            curve = curves.on_or_before(pd.Timestamp(d).date())
        except NoCurveError:
            no_curve += len(idx)
            continue
        p.loc[idx, "curve_rate"] = curve.rate(p.loc[idx, "tenor_years"].to_numpy())
    counts["no_curve"] = no_curve
    p = p[p["curve_rate"].notna()].copy()
    p["spread_bp"] = (p["yield"] - p["curve_rate"]) * 1e4

    for c in ("date", "settle", "workout"):
        p[c] = p[c].dt.date
    p["bucket"] = p["bucket"].astype(str)
    cols = ["isin", "date", "bucket", "n_trades", "value_lakh", "yield", "price", "settle", "workout", "tenor_years", "curve_rate", "spread_bp", "yield_type", "price_status"]
    p = p[cols].sort_values(["date", "isin", "bucket"]).reset_index(drop=True)
    counts["prints_out"] = len(p)
    return p, counts
