"""Convention inference by reconciliation against NSE's own (price, yield) pairs.

For each ISIN we try candidate conventions (coupon frequency, coupon day count) and keep the one
that reproduces NSE's reported clean prices from NSE's reported yields. A trade passes if the
model price is within the yield's rounding: ``max(0.002, 1.05 * modified_duration * price *
half_ulp)``, where half_ulp is half a unit in the last decimal of the yield NSE printed. Bonds
paying only at maturity (zero coupon, cumulative interest) get their redemption amount solved
from the trades. The reconciliation rate doubles as a check of the pricing core on real data.

Tiers: "ok" = 90% of sampled trades within the yield-rounding tolerance; "approx" = 90% within
0.10 per 100 face value (typically monthly retail NCDs whose real coupon dates, with broken
periods, are not published anywhere we can read). The model's target is the spread of NSE's own
reported yield, so the tier only affects yield->price conversion of outputs, which is flagged.
"""

from __future__ import annotations

import math
import re
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import date
from statistics import median
from typing import Literal

import numpy as np
import pandas as pd

from bondval.core.pricing import clean_price, modified_duration
from bondval.core.schedule import BondTerms
from bondval.data.clean import parse_maturity_from_description

SAMPLE = 20
PASS_SHARE = 0.9
R_SPREAD_MAX = 0.005
ALL_FREQS = (1, 2, 4, 12, 0)
APPROX_TOL = 0.10  # per 100 face value: unpublished coupon schedules (broken periods) cost about this much
BASES = ("auto", "compound", "simple")
SENTINEL_YEAR = 2100  # NSDL/NSE encode "no maturity" as 9999-12-31
_PDI = re.compile(r"\bPDI\d*\b")


@dataclass
class Inferred:
    terms: BondTerms | None
    status: Literal["ok", "approx", "unreconciled", "no_terms"]
    max_err: float
    n_checked: int


@dataclass
class _Trade:
    settle: date
    price: float
    y: float
    half_ulp: float
    workout: date | None  # None = maturity
    ytm: bool


def _d(x) -> date | None:
    if x is None or x is pd.NaT or (isinstance(x, float) and math.isnan(x)):
        return None
    try:
        if pd.isna(x):
            return None
    except (TypeError, ValueError):
        pass
    return pd.Timestamp(x).date()


def _ref_get(ref, key):
    if ref is None or key not in ref.index:
        return None
    v = ref[key]
    try:
        return None if pd.isna(v) else v
    except (TypeError, ValueError):
        return v


def _usable(trades: pd.DataFrame, maturity: date, perpetual: bool) -> list[_Trade]:
    out: list[_Trade] = []
    for r in trades.sort_values("trade_ts", ascending=False).itertuples(index=False):
        settle = _d(r.settle_date)
        if settle is None or not (r.price > 0) or not (r.yield_pct > 0):
            continue
        pc = _d(r.put_call_date)
        if pc is not None and pc.year >= SENTINEL_YEAR:
            pc = None
        ytm = r.yield_type == "YTM" and not perpetual
        workout = None if ytm else pc
        if not ytm and workout is None:
            continue
        end = workout or maturity
        if end <= settle:
            continue
        dec = int(r.yield_decimals) if not pd.isna(r.yield_decimals) else 2
        out.append(_Trade(settle, float(r.price), float(r.yield_pct) / 100.0, 0.5 * 10.0 ** (-dec) / 100.0, workout, ytm))
        if len(out) >= SAMPLE:
            break
    return out


def _solve_redemption(base: BondTerms, trades: list[_Trade]) -> float | None:
    """Redemption R such that R discounted at each YTM trade's yield equals its price."""
    rs = []
    for t in trades:
        if not t.ytm:
            continue
        unit = clean_price(BondTerms(base.isin, 0.0, 0, base.maturity, redemption=1.0), t.settle, t.y)
        if unit > 1e-9 and math.isfinite(unit):
            rs.append(t.price / unit)
    if not rs:
        return None
    r = median(rs)
    if (max(rs) - min(rs)) / r > R_SPREAD_MAX:
        return None
    return r


def _score(terms: BondTerms, trades: list[_Trade]) -> tuple[int, int, float, float]:
    """(tight passes, approx passes, median error, max error) of ``terms`` over ``trades``."""
    passes = loose = 0
    errs: list[float] = []
    for t in trades:
        try:
            model = clean_price(terms, t.settle, t.y, t.workout)
            md = modified_duration(terms, t.settle, t.y, t.workout)
        except (ValueError, ZeroDivisionError, OverflowError):
            errs.append(math.inf)
            continue
        err = abs(model - t.price)
        errs.append(err)
        if err <= max(0.002, 1.05 * md * t.price * t.half_ulp):
            passes += 1
        if err <= APPROX_TOL:
            loose += 1
    return passes, loose, (median(errs) if errs else math.inf), (max(errs) if errs else math.inf)


def infer_conventions(isin_trades: pd.DataFrame, ref: pd.Series | None) -> Inferred:
    isin = str(isin_trades["isin"].iloc[0])
    desc = str(isin_trades["description"].dropna().iloc[-1]) if isin_trades["description"].notna().any() else ""
    ref_mat = _d(_ref_get(ref, "maturity_date"))
    sentinel = ref_mat is not None and ref_mat.year >= SENTINEL_YEAR
    perpetual = "PERPETUAL" in desc.upper() or bool(_PDI.search(desc.upper())) or sentinel
    cp = isin_trades["coupon_pct"].dropna()
    coupon_pct = float(cp.mode().iloc[0]) if len(cp) else _ref_get(ref, "coupon_pct")
    coupon = float(coupon_pct) / 100.0 if coupon_pct is not None else 0.0

    if perpetual:
        calls = [d for d in (_d(x) for x in isin_trades["put_call_date"]) if d is not None and d.year < SENTINEL_YEAR]
        maturity = max(calls) if calls else None
    else:
        maturity = ref_mat or parse_maturity_from_description(desc)
    if maturity is None:
        return Inferred(None, "no_terms", math.inf, 0)

    trades = _usable(isin_trades, maturity, perpetual)
    if not trades:
        return Inferred(None, "no_terms", math.inf, 0)

    nsdl_f = _ref_get(ref, "frequency")
    nsdl_f = int(nsdl_f) if nsdl_f is not None and int(nsdl_f) in ALL_FREQS else None
    order = ([nsdl_f] if nsdl_f is not None else []) + [f for f in ALL_FREQS if f != nsdl_f]

    best: tuple[tuple, int, int, float, BondTerms] | None = None
    for i, f in enumerate(order):
        if f > 0 and coupon <= 0:
            continue
        cands: list[BondTerms] = []
        for basis in BASES:
            if f == 0:
                base = BondTerms(isin, 0.0, 0, maturity, perpetual=perpetual, yield_basis=basis)
                r = _solve_redemption(base, trades)
                if r is not None:
                    cands.append(BondTerms(isin, 0.0, 0, maturity, redemption=r, perpetual=perpetual, yield_basis=basis))
            else:
                for dc in ("fixed", "act365"):
                    cands.append(BondTerms(isin, coupon, f, maturity, coupon_daycount=dc, perpetual=perpetual, yield_basis=basis))
        for terms in cands:
            passes, loose, med, mx = _score(terms, trades)
            key = (passes >= PASS_SHARE * len(trades), loose, passes, -med)  # tier first, then fit
            if best is None or key > best[0]:
                best = (key, passes, loose, mx, terms)
        if i == 0 and nsdl_f is not None and best is not None and best[1] == len(trades):
            break  # NSDL's frequency reconciles every trade

    if best is None:
        return Inferred(None, "unreconciled", math.inf, len(trades))
    _, passes, loose, mx, terms = best
    if passes >= PASS_SHARE * len(trades):
        status = "ok"
    elif loose >= PASS_SHARE * len(trades):
        status = "approx"
    else:
        status = "unreconciled"
    return Inferred(terms, status, mx, len(trades))


_COLS = ["isin", "description", "coupon_pct", "price", "yield_pct", "yield_decimals", "yield_type", "put_call_date", "settle_date", "trade_ts"]


def _infer_chunk(args: tuple[list[tuple[str, pd.DataFrame]], dict[str, pd.Series]]) -> list[dict]:
    groups, refs = args
    rows = []
    for isin, g in groups:
        inf = infer_conventions(g, refs.get(isin))
        t = inf.terms
        rows.append(
            dict(
                isin=isin,
                status=inf.status,
                coupon=t.coupon if t else np.nan,
                frequency=t.frequency if t else -1,
                coupon_daycount=t.coupon_daycount if t else "",
                redemption=t.redemption if t else np.nan,
                maturity=pd.Timestamp(t.maturity) if t else pd.NaT,
                perpetual=bool(t.perpetual) if t else False,
                yield_basis=t.yield_basis if t else "",
                max_err=inf.max_err,
                n_checked=inf.n_checked,
            )
        )
    return rows


def infer_all(trades: pd.DataFrame, securities: pd.DataFrame, workers: int | None = None) -> pd.DataFrame:
    """One row per ISIN, ordered by ISIN; latest trades only are sent to workers."""
    t = trades[_COLS].sort_values("trade_ts").groupby("isin", sort=True).tail(SAMPLE * 3)
    ref_cols = [c for c in ("isin", "maturity_date", "frequency", "coupon_pct") if c in securities.columns]
    refs_all = securities[ref_cols].set_index("isin")
    groups = [(str(k), g) for k, g in t.groupby("isin", sort=True)]
    refs = {k: refs_all.loc[k] for k, _ in groups if k in refs_all.index}
    workers = workers or min(16, os.cpu_count() or 1)
    n_chunks = max(1, min(len(groups), workers * 8))
    chunks = [groups[i::n_chunks] for i in range(n_chunks)]
    payload = [(c, {k: refs[k] for k, _ in c if k in refs}) for c in chunks]
    if workers > 1 and len(groups) > 200:
        with ProcessPoolExecutor(workers) as ex:
            results = list(ex.map(_infer_chunk, payload))
    else:
        results = [_infer_chunk(p) for p in payload]
    out = pd.DataFrame([r for chunk in results for r in chunk])
    return out.sort_values("isin").reset_index(drop=True)
