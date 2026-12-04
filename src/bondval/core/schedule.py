"""Bond terms and cash-flow schedules.

Coupon dates are generated backward from the workout date (maturity, or a call/put date)
in steps of ``12 // frequency`` months. Holiday/business-day shifts are ignored; the
reconciliation rate against real NSE trades (``data/conventions.py``) measures the cost.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Literal

from bondval.core.daycount import add_months

CouponDaycount = Literal["fixed", "act365"]
YieldBasis = Literal["auto", "compound", "simple"]


@dataclass(frozen=True)
class BondTerms:
    isin: str
    coupon: float  # decimal, e.g. 0.0773
    frequency: int  # coupons per year: 1, 2, 4, 12; 0 = pays only at maturity
    maturity: date
    redemption: float = 100.0  # per 100 face value, paid at maturity
    coupon_daycount: CouponDaycount = "fixed"
    perpetual: bool = False
    yield_basis: YieldBasis = "auto"  # how NSE quotes this bond's yield; see core.pricing


def _step(terms: BondTerms) -> int:
    return 12 // terms.frequency


def schedule_dates(terms: BondTerms, end: date, settle: date) -> tuple[date, list[date]]:
    """Coupon dates strictly after ``settle`` up to ``end``, and the last date on/before ``settle``.

    Dates are computed as ``end - k*step`` from ``end`` each time, so month-end clamping
    never drifts.
    """
    step = _step(terms)
    future: list[date] = []
    k = 0
    while True:
        d = add_months(end, -k * step)
        if d <= settle:
            return d, future[::-1]
        future.append(d)
        k += 1


def cashflows(terms: BondTerms, settle: date, workout: date | None = None) -> list[tuple[date, float]]:
    end = workout or terms.maturity
    if end <= settle:
        return []
    at_maturity = workout is None or workout == terms.maturity
    redemption = terms.redemption if at_maturity else 100.0
    if terms.frequency == 0:
        return [(end, redemption)]
    prev, dates = schedule_dates(terms, end, settle)
    flows: list[tuple[date, float]] = []
    for d in dates:
        if terms.coupon_daycount == "act365":
            amt = 100.0 * terms.coupon * (d - prev).days / 365.0
        else:
            amt = 100.0 * terms.coupon / terms.frequency
        flows.append((d, amt))
        prev = d
    last_d, last_amt = flows[-1]
    flows[-1] = (last_d, last_amt + redemption)
    return flows
