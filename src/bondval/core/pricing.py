"""Scalar price/yield maths with NSE conventions.

* Prices are clean, per 100 face value. Accrued = 100 * coupon * days_since_last_coupon / 365.
* Yield basis ``"auto"``: in the final coupon period (exactly one cash flow left, within a year) the yield is
  simple (money-market), ``1 + y*d/365``; otherwise compound, ``(1+y)**(d/365)`` for every flow.
  Verified on real NSE trades (tests/core/test_pricing.py): a 105-day single-flow bond is simple,
  an 87-day bond with three monthly flows is compound.
"""

from __future__ import annotations

import math
from datetime import date

from bondval.core.schedule import BondTerms, YieldBasis, cashflows, schedule_dates

Y_LO, Y_HI = -0.5, 2.0


def last_coupon_date(terms: BondTerms, settle: date) -> date:
    if terms.frequency == 0:
        return settle
    prev, _ = schedule_dates(terms, terms.maturity, settle)
    return prev


def accrued(terms: BondTerms, settle: date) -> float:
    if terms.frequency == 0 or terms.coupon == 0.0:
        return 0.0
    return 100.0 * terms.coupon * (settle - last_coupon_date(terms, settle)).days / 365.0


def _times(terms: BondTerms, settle: date, workout: date | None) -> list[tuple[float, float]]:
    return [((d - settle).days / 365.0, amt) for d, amt in cashflows(terms, settle, workout)]


def _is_simple(flows: list[tuple[float, float]], basis: YieldBasis) -> bool:
    """``basis=None`` callers resolve it from ``terms.yield_basis`` before calling."""
    if basis == "auto":
        return len(flows) == 1 and flows[0][0] <= 1.0
    return basis == "simple"


def _pv_and_deriv(flows: list[tuple[float, float]], y: float, simple: bool) -> tuple[float, float]:
    pv = dpv = 0.0
    for t, cf in flows:
        if simple:
            den = 1.0 + y * t
            pv += cf / den
            dpv -= cf * t / (den * den)
        else:
            disc = (1.0 + y) ** (-t)
            pv += cf * disc
            dpv -= cf * t * disc / (1.0 + y)
    return pv, dpv


def dirty_price(terms: BondTerms, settle: date, y: float, workout: date | None = None, basis: YieldBasis | None = None) -> float:
    flows = _times(terms, settle, workout)
    basis = basis or terms.yield_basis
    if not flows:
        raise ValueError("no cash flows after settlement (matured)")
    return _pv_and_deriv(flows, y, _is_simple(flows, basis))[0]


def clean_price(terms: BondTerms, settle: date, y: float, workout: date | None = None, basis: YieldBasis | None = None) -> float:
    return dirty_price(terms, settle, y, workout, basis) - accrued(terms, settle)


def modified_duration(terms: BondTerms, settle: date, y: float, workout: date | None = None, basis: YieldBasis | None = None) -> float:
    flows = _times(terms, settle, workout)
    basis = basis or terms.yield_basis
    pv, dpv = _pv_and_deriv(flows, y, _is_simple(flows, basis))
    return -dpv / pv


def yield_from_clean(terms: BondTerms, settle: date, price: float, workout: date | None = None, basis: YieldBasis | None = None) -> float:
    """Yield reproducing ``price``: Newton from the coupon, bisection fallback on [-0.5, 2.0]."""
    flows = _times(terms, settle, workout)
    basis = basis or terms.yield_basis
    if not flows:
        raise ValueError("no cash flows after settlement (matured)")
    simple = _is_simple(flows, basis)
    target = price + accrued(terms, settle)
    if not (math.isfinite(target) and target > 0):
        raise ValueError(f"invalid price {price!r}")

    y = terms.coupon if terms.coupon > 0 else 0.08
    for _ in range(50):
        pv, dpv = _pv_and_deriv(flows, y, simple)
        err = pv - target
        if abs(err) < 1e-12:
            return y
        if dpv == 0.0:
            break
        y_new = y - err / dpv
        if not (Y_LO < y_new < Y_HI) or not math.isfinite(y_new):
            break
        if abs(y_new - y) < 1e-15:
            return y_new
        y = y_new

    lo, hi = Y_LO, Y_HI
    f_lo = _pv_and_deriv(flows, lo, simple)[0] - target
    f_hi = _pv_and_deriv(flows, hi, simple)[0] - target
    if f_lo * f_hi > 0:
        raise ValueError(f"price {price!r} outside yield range [{Y_LO}, {Y_HI}]")
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        f_mid = _pv_and_deriv(flows, mid, simple)[0] - target
        if abs(f_mid) < 1e-12 or hi - lo < 1e-15:
            return mid
        if (f_mid > 0) == (f_lo > 0):
            lo, f_lo = mid, f_mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def yield_to_worst(terms: BondTerms, settle: date, price: float, call_dates: tuple[date, ...]) -> tuple[float, date]:
    """Lowest yield over maturity and every call date after settlement."""
    best = (yield_from_clean(terms, settle, price), terms.maturity)
    for c in call_dates:
        if settle < c < terms.maturity:
            y = yield_from_clean(terms, settle, price, workout=c)
            if y < best[0]:
                best = (y, c)
    return best
