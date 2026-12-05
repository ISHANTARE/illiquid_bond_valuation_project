"""Convention inference by reconciliation against NSE's own (price, yield) pairs.

For each ISIN we try candidate conventions (coupon frequency, coupon day count) and keep the one
that reproduces NSE's reported clean prices from NSE's reported yields. A trade passes if the
model price is within the yield's rounding: ``max(0.002, 1.05 * modified_duration * price *
half_ulp)``, where half_ulp is half a unit in the last decimal of the yield NSE printed. Bonds
paying only at maturity (zero coupon, cumulative interest) get their redemption amount solved
from the trades, but only when NSDL does not list a periodic coupon frequency for the bond. The
reconciliation rate doubles as a check of the pricing core on real data.

Tiers: "ok" = 90% of sampled trades within the yield-rounding tolerance; "approx" = 90% within
0.10 per 100 face value (typically monthly retail NCDs whose real coupon dates, with broken
periods, are not published anywhere we can read); "rough" = 90% within 0.50 (mostly high-yield
retail NCDs with unpublished schedules); anything worse is "unreconciled" and not priced. The model's target is the spread of NSE's own
reported yield, so the tier only affects yield->price conversion of outputs, which is flagged.
"""

from __future__ import annotations

import math
import re
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import date
from statistics import NormalDist, median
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
ROUGH_TOL = 0.50  # per 100 face value: still priced, but the rupee figures are flagged as approximate
USABLE = ("ok", "approx", "rough")  # tiers whose terms are used for prints, training and valuation
CONVERSION_TOL = {"approx": APPROX_TOL, "rough": ROUGH_TOL}
BASES = ("auto", "compound", "simple")
SENTINEL_YEAR = 2100  # NSDL/NSE encode "no maturity" as 9999-12-31
_PDI = re.compile(r"\bPDI\d*\b")


@dataclass
class Inferred:
    terms: BondTerms | None
    status: Literal["ok", "approx", "rough", "unreconciled", "no_terms"]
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


def _score(terms: BondTerms, trades: list[_Trade]) -> tuple[int, int, int, float, float]:
    """(tight passes, approx passes, rough passes, median error, max error) of ``terms`` over ``trades``."""
    passes = loose = rough = 0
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
        if err <= ROUGH_TOL:
            rough += 1
    return passes, loose, rough, (median(errs) if errs else math.inf), (max(errs) if errs else math.inf)


def widen_price_quantiles(levels, prices, status) -> np.ndarray:
    """Add yield->price conversion uncertainty to rupee quantiles (``prices`` ascending, by ``levels``).

    For "approx"/"rough" bonds our coupon schedule misses NSE's prices by up to the tier tolerance,
    so the 5%/95% quantiles move out by that tolerance and inner quantiles proportionally to their
    normal z-score (the median is unchanged). Spread and yield quantiles are untouched.
    """
    p = np.asarray(prices, dtype=float)
    tol = CONVERSION_TOL.get(status, 0.0) if isinstance(status, str) else 0.0
    if tol == 0.0:
        return p
    nd = NormalDist()
    return p + tol * np.array([nd.inv_cdf(a) / nd.inv_cdf(0.95) for a in levels])


_DESC_COUPON = re.compile(r"(?<![\w.])(\d{1,2}(?:\.\d{1,4})?)\s*%?\s*(?:NCDS?|BDS?|BONDS?|DEBS?|DEBENTURES?)\b")


def _coupon_candidates(isin_trades: pd.DataFrame, ref: pd.Series | None, desc: str) -> list[float]:
    """Positive annual coupons (decimal) worth trying, most trusted first.

    NSE's coupon field is often 0.0 for coupon-paying bonds (on some or all of a bond's trades), so
    the most common *positive* NSE value, NSDL's coupon and the one written in the description are
    all tried, and reconciliation against NSE's (price, yield) pairs picks between them. Zero-coupon
    structures are covered separately by the frequency-0 candidates.
    """
    out: list[float] = []
    cp = isin_trades["coupon_pct"].dropna()
    cp = cp[cp > 0]
    m = _DESC_COUPON.search(desc.upper())
    for v in (float(cp.mode().iloc[0]) if len(cp) else None, _ref_get(ref, "coupon_pct"), float(m.group(1)) if m else None):
        try:
            c = round(float(v) / 100.0, 8)
        except (TypeError, ValueError):
            continue
        if 0 < c < 0.5 and c not in out:
            out.append(c)
    return out


def _ytm_put_call_maturity(isin_trades: pd.DataFrame) -> date | None:
    """Most common Put/Call Date on YTM trades: NSE fills it with the maturity (matches NSDL for 99.6% of bonds)."""
    pc = isin_trades.loc[isin_trades["yield_type"] == "YTM", "put_call_date"].dropna()
    if not len(pc):
        return None
    d = _d(pc.mode().iloc[0])
    return d if d is not None and d.year < SENTINEL_YEAR else None


def infer_conventions(isin_trades: pd.DataFrame, ref: pd.Series | None) -> Inferred:
    isin = str(isin_trades["isin"].iloc[0])
    desc = str(isin_trades["description"].dropna().iloc[-1]) if isin_trades["description"].notna().any() else ""
    ref_mat = _d(_ref_get(ref, "maturity_date"))
    sentinel = ref_mat is not None and ref_mat.year >= SENTINEL_YEAR
    perpetual = "PERPETUAL" in desc.upper() or bool(_PDI.search(desc.upper())) or sentinel
    coupons = _coupon_candidates(isin_trades, ref, desc)

    if perpetual:
        calls = [d for d in (_d(x) for x in isin_trades["put_call_date"]) if d is not None and d.year < SENTINEL_YEAR]
        maturity = max(calls) if calls else None
    else:
        maturity = ref_mat or _ytm_put_call_maturity(isin_trades) or parse_maturity_from_description(desc)
    if maturity is None:
        return Inferred(None, "no_terms", math.inf, 0)

    trades = _usable(isin_trades, maturity, perpetual)
    if not trades:
        return Inferred(None, "no_terms", math.inf, 0)

    nsdl_f = _ref_get(ref, "frequency")
    nsdl_f = int(nsdl_f) if nsdl_f is not None and int(nsdl_f) in ALL_FREQS else None
    order = ([nsdl_f] if nsdl_f is not None else []) + [f for f in ALL_FREQS if f != nsdl_f]

    best: tuple[tuple, int, int, int, float, BondTerms] | None = None
    for i, f in enumerate(order):
        if f == 0 and nsdl_f is not None and nsdl_f > 0:
            continue  # NSDL says coupons are paid periodically: a solved redemption (one free parameter) would fit the
            # latest trades of a coupon bond by accident and misprice it by rupees (seen on 457 bonds, 419k trades)
        cands: list[BondTerms] = []
        for basis in BASES:
            if f == 0:
                base = BondTerms(isin, 0.0, 0, maturity, perpetual=perpetual, yield_basis=basis)
                r = _solve_redemption(base, trades)
                if r is not None:
                    cands.append(BondTerms(isin, 0.0, 0, maturity, redemption=r, perpetual=perpetual, yield_basis=basis))
            else:
                for coupon in coupons:
                    for dc in ("fixed", "act365"):
                        cands.append(BondTerms(isin, coupon, f, maturity, coupon_daycount=dc, perpetual=perpetual, yield_basis=basis))
        for terms in cands:
            passes, loose, rough, med, mx = _score(terms, trades)
            need = PASS_SHARE * len(trades)
            key = (passes >= need, loose >= need, rough >= need, loose, passes, rough, -med)  # tier first, then fit
            if best is None or key > best[0]:
                best = (key, passes, loose, rough, mx, terms)
        if i == 0 and nsdl_f is not None and best is not None and best[1] == len(trades):
            break  # NSDL's frequency reconciles every trade

    if best is None:
        return Inferred(None, "unreconciled", math.inf, len(trades))
    _, passes, loose, rough, mx, terms = best
    if passes >= PASS_SHARE * len(trades):
        status = "ok"
    elif loose >= PASS_SHARE * len(trades):
        status = "approx"
    elif rough >= PASS_SHARE * len(trades):
        status = "rough"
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
