"""Shared fixtures. The tiny store is hand-built (allowed for unit tests); all model evaluation
uses real NSE/FBIL/NSDL data."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from bondval.core.curve import CurveBook
from bondval.core.pricing import clean_price
from bondval.core.schedule import BondTerms
from bondval.data.ratings import RatingBook, issuer_key, notch
from bondval.data.store import MarketStore

D0, D1 = date(2025, 1, 1), date(2025, 6, 30)


def _bdays(a: date, b: date) -> list[date]:
    out, d = [], a
    while d <= b:
        if d.weekday() < 5:
            out.append(d)
        d += timedelta(days=1)
    return out


BONDS = [
    # isin, grade, maturity, coupon %, frequency, trade every n business days (0 = never)
    ("INE001A07011", "AAA", date(2028, 6, 30), 8.0, 1, 2),
    ("INE001A07029", "AAA", date(2030, 6, 30), 8.3, 1, 37),
    ("INE002B07011", "A", date(2027, 3, 31), 10.5, 12, 5),
    ("INE002B07029", None, date(2029, 3, 31), 10.8, 12, 0),  # sibling never traded
    ("INE003C07011", "BBB", date(2026, 12, 31), 11.5, 4, 41),
    ("INE004D07011", "AA", date(2031, 9, 30), 9.1, 1, 0),  # new issue: reference data only
]
BASE_SPREAD = {"AAA": 80.0, "AA": 150.0, "A": 320.0, "BBB": 520.0, None: 320.0}


def make_tiny_tables(seed: int = 11):
    days = _bdays(D0, D1)
    rng = np.random.default_rng(seed)
    curve_rows = []
    for i, d in enumerate(days):
        lvl = 0.066 + 0.00002 * i
        for t in (0.25, 1, 3, 5, 10, 30):
            curve_rows.append((d, float(t), lvl + 0.003 * np.log1p(t)))
    curves = pd.DataFrame(curve_rows, columns=["date", "tenor_years", "par_yield"])

    bonds = pd.DataFrame(
        [
            dict(
                isin=i, issuer_key=issuer_key(i), grade=g, rating_raw=f"CRISIL {g}/Stable" if g else None,
                description=f"TINY {c} NCD", coupon_pct=c, face_value=100000.0, issue_size=5e9,
                allotment_date=pd.Timestamp("2024-01-15"), maturity_date=pd.Timestamp(m), sector="Finance", is_psu=False,
                issuer_nature="NBFC", status="Active", conv_status="ok" if every else pd.NA, coupon=c / 100,
                frequency=f if every else pd.NA, nsdl_frequency=f, coupon_daycount="fixed", redemption=100.0, maturity=pd.Timestamp(m), perpetual=False, yield_basis="auto",
            )
            for i, g, m, c, f, every in BONDS
        ]
    ).set_index("isin", drop=False)

    prints = []
    for i, g, m, c, f, every in BONDS:
        if not every:
            continue
        drift = 0.0
        for k, d in enumerate(days):
            drift += rng.normal(0, 2.0)
            if k % every:
                continue
            for bucket, prem in (("retail", 25.0), ("inst", 0.0)):
                if bucket == "retail" and k % (2 * every):
                    continue
                s = BASE_SPREAD[g] + prem + drift + rng.normal(0, 8.0)
                settle = d + timedelta(days=1)
                tenor = (m - settle).days / 365.25
                curve = 0.066 + 0.00002 * days.index(d) + 0.003 * np.log1p(tenor)
                prints.append(dict(isin=i, date=d, bucket=bucket, n_trades=3, value_lakh=5.0 if bucket == "retail" else 500.0,
                                   yield_=curve + s / 1e4, price=clean_price(BondTerms(i, c / 100, f, m), settle, curve + s / 1e4),
                                   settle=settle, workout=m, tenor_years=tenor,
                                   curve_rate=curve, spread_bp=s, yield_type="YTM", price_status="ok"))
    prints = pd.DataFrame(prints).rename(columns={"yield_": "yield"})

    events = pd.DataFrame(
        [
            ("INE001A07011", "CRISIL", "AAA", "Reaffirm", date(2024, 12, 1)),
            ("INE002B07011", "ICRA", "A+", "Reaffirm", date(2024, 6, 1)),
            ("INE002B07011", "ICRA", "A", "Downgrade", date(2025, 2, 14)),
        ],
        columns=["isin", "agency", "grade", "action", "rating_date"],
    )
    events["issuer_key"] = events["isin"].map(issuer_key)
    events["notch"] = events["grade"].map(notch)
    return prints, bonds, events, curves


def make_tiny_store(seed: int = 11) -> MarketStore:
    prints, bonds, events, curves = make_tiny_tables(seed)
    return MarketStore(prints, bonds, RatingBook(events, bonds), CurveBook(curves), {"source": "tiny hand-built fixture"})


def poison_after(store: MarketStore, d: date) -> MarketStore:
    """Same store, but every market datum dated on/after ``d`` is replaced by garbage."""
    p = store.prints.copy()
    p.loc[p["date"] >= d, ["spread_bp", "yield", "price"]] = [9999.0, 0.99, 1.0]
    extra = p[p["date"] >= d].assign(isin="INE004D07011")  # future prints for the never-traded bond
    p = pd.concat([p, extra], ignore_index=True)
    ev = store.ratings.events.copy()
    future = pd.DataFrame([dict(isin=i, agency="CARE", grade="D", action="Downgrade", rating_date=d + timedelta(days=k), issuer_key=issuer_key(i), notch=18)
                           for k, i in enumerate(store.bonds.index)])
    ev = pd.concat([ev, future, future.assign(rating_date=d)], ignore_index=True)
    c = store.curves.df.copy()
    c.loc[c["date"] >= d, "par_yield"] = 0.99
    return MarketStore(p, store.bonds, RatingBook(ev, store.bonds), CurveBook(c), store.dq)


@pytest.fixture(scope="session")
def tiny_store() -> MarketStore:
    return make_tiny_store()
