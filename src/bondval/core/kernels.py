"""Numba batch price<->yield kernels over NaN-padded cash-flow matrices.

Same maths as ``core.pricing`` (simple yield when one flow is left, else compound), vectorised across bonds for backtests and benchmarks.
"""

from __future__ import annotations

import numpy as np
from numba import njit, prange

Y_LO, Y_HI = -0.5, 2.0


def pack_cashflows(rows: list[list[tuple[float, float]]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(rows)
    kmax = max((len(r) for r in rows), default=1) or 1
    T = np.full((n, kmax), np.nan)
    CF = np.full((n, kmax), np.nan)
    simple = np.zeros(n, dtype=np.bool_)
    for i, r in enumerate(rows):
        if not r:
            continue
        a = np.asarray(r, dtype=np.float64)
        T[i, : len(r)] = a[:, 0]
        CF[i, : len(r)] = a[:, 1]
        simple[i] = len(r) == 1 and a[0, 0] <= 1.0  # final coupon period: simple yield (see core.pricing)
    return T, CF, simple


@njit(cache=True, inline="always")
def _pv(t_row, cf_row, simple, y):
    pv = 0.0
    dpv = 0.0
    for k in range(t_row.shape[0]):
        t = t_row[k]
        if np.isnan(t):
            break
        cf = cf_row[k]
        if simple:
            den = 1.0 + y * t
            pv += cf / den
            dpv -= cf * t / (den * den)
        else:
            disc = (1.0 + y) ** (-t)
            pv += cf * disc
            dpv -= cf * t * disc / (1.0 + y)
    return pv, dpv


@njit(parallel=True, cache=True)
def dirty_price_batch(T, CF, simple, y):
    n = T.shape[0]
    out = np.empty(n)
    for i in prange(n):
        if np.isnan(T[i, 0]):
            out[i] = np.nan
        else:
            out[i] = _pv(T[i], CF[i], simple[i], y[i])[0]
    return out


@njit(cache=True)
def _solve(t_row, cf_row, simple, target):
    if np.isnan(t_row[0]) or not (target > 0.0) or not np.isfinite(target):
        return np.nan
    y = 0.08
    for _ in range(50):
        pv, dpv = _pv(t_row, cf_row, simple, y)
        err = pv - target
        if abs(err) < 1e-12:
            return y
        if dpv == 0.0:
            break
        y_new = y - err / dpv
        if not (Y_LO < y_new < Y_HI):
            break
        if abs(y_new - y) < 1e-15:
            return y_new
        y = y_new
    lo = Y_LO
    hi = Y_HI
    f_lo = _pv(t_row, cf_row, simple, lo)[0] - target
    f_hi = _pv(t_row, cf_row, simple, hi)[0] - target
    if f_lo * f_hi > 0.0:
        return np.nan
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        f_mid = _pv(t_row, cf_row, simple, mid)[0] - target
        if abs(f_mid) < 1e-12 or hi - lo < 1e-15:
            return mid
        if (f_mid > 0.0) == (f_lo > 0.0):
            lo = mid
            f_lo = f_mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


@njit(parallel=True, cache=True)
def yield_batch(T, CF, simple, dirty):
    n = T.shape[0]
    out = np.empty(n)
    for i in prange(n):
        out[i] = _solve(T[i], CF[i], simple[i], dirty[i])
    return out


def simple_flag(yield_basis: str, rows: list[tuple[float, float]]) -> bool:
    """Whether a bond's yield discounts simply, given its quoting basis and remaining (t, amount) flows."""
    if yield_basis == "simple":
        return True
    if yield_basis == "compound":
        return False
    return len(rows) == 1 and rows[0][0] <= 1.0


def implied_yields(terms_list, settles, workouts, clean_prices) -> np.ndarray:
    """Yield implied by each clean price under its bond's terms (NaN where none exists), via ``yield_batch``."""
    from bondval.core.pricing import accrued
    from bondval.core.schedule import cashflows

    n = len(terms_list)
    rows, simple, dirty = [], np.zeros(n, dtype=np.bool_), np.full(n, np.nan)
    for i, (t, s, w, px) in enumerate(zip(terms_list, settles, workouts, clean_prices)):
        wk = None if w == t.maturity else w
        r = [((d - s).days / 365.0, a) for d, a in cashflows(t, s, wk)]
        rows.append(r)
        if r:
            simple[i] = simple_flag(t.yield_basis, r)
            dirty[i] = px + accrued(t, s)
    T, CF, _ = pack_cashflows(rows)
    return yield_batch(T, CF, simple, dirty)


def row_pricer(terms_list, settles, workouts):
    """(price_at(yields), solve(clean_prices)) for per-row bonds: clean prices / implied yields, NaN where unpriceable."""
    from bondval.core.pricing import accrued
    from bondval.core.schedule import cashflows

    n = len(terms_list)
    rows, simple, acc, ok = [], np.zeros(n, dtype=np.bool_), np.zeros(n), np.zeros(n, dtype=bool)
    for i, (t, s, w) in enumerate(zip(terms_list, settles, workouts)):
        r: list = []
        if t is not None:
            try:
                wk = None if w == t.maturity else w
                r = [((d - s).days / 365.0, a) for d, a in cashflows(t, s, wk)]
                acc[i] = accrued(t, s)
                simple[i] = simple_flag(t.yield_basis, r)
                ok[i] = bool(r)
            except (ValueError, ZeroDivisionError, OverflowError):
                r = []
        rows.append(r)
    T, CF, _ = pack_cashflows(rows)

    def price_at(y):
        y = np.asarray(y, dtype=float)
        good = ok & np.isfinite(y)
        out = np.full(n, np.nan)
        if good.any():
            out[good] = dirty_price_batch(T[good], CF[good], simple[good], np.ascontiguousarray(y[good])) - acc[good]
        return out

    def solve(clean):
        clean = np.asarray(clean, dtype=float)
        good = ok & np.isfinite(clean)
        out = np.full(n, np.nan)
        if good.any():
            out[good] = yield_batch(T[good], CF[good], simple[good], np.ascontiguousarray(clean[good] + acc[good]))
        return out

    return price_at, solve
