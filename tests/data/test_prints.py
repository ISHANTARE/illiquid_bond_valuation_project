from datetime import date

import numpy as np
import pandas as pd
import pytest

from bondval.core.curve import CurveBook
from bondval.core.pricing import clean_price, yield_from_clean
from bondval.core.schedule import BondTerms
from bondval.data.prints import SIZE_BUCKETS, build_prints, size_bucket


TERMS_A = BondTerms("INE001A07011", 0.09, 1, date(2031, 3, 2))


def test_bucket_boundaries():
    assert [size_bucket(v) for v in (0.01, 9.99, 10.0, 99.99, 100.0, 5000.0)] == ["retail", "retail", "mid", "mid", "inst", "inst"]
    assert [b[0] for b in SIZE_BUCKETS] == ["retail", "mid", "inst"]


def _curves(rate=0.07, days=(date(2026, 3, 2), date(2026, 3, 3))):
    rows = [(d, t, rate) for d in days for t in (0.25, 1, 5, 10, 30)]
    return CurveBook(pd.DataFrame(rows, columns=["date", "tenor_years", "par_yield"]))


def _conv(rows):
    base = dict(coupon=0.09, frequency=1, coupon_daycount="fixed", redemption=100.0, perpetual=False, yield_basis="auto", max_err=0.0, n_checked=5)
    return pd.DataFrame([{**base, **r} for r in rows])


def _trade(isin, ts, value, y, price=100.0, ytype="YTM", pc=None):
    return dict(
        isin=isin,
        trade_ts=pd.Timestamp(ts),
        settle_date=pd.Timestamp(ts).normalize() + pd.Timedelta(days=1),
        value_lakh=value,
        yield_pct=y,
        yield_decimals=len(f"{y}".partition(".")[2].rstrip("0")) if float(y) != int(y) else 0,
        price=price,
        yield_type=ytype,
        put_call_date=pd.Timestamp(pc) if pc else pd.NaT,
    )


CONV = _conv(
    [
        dict(isin="INE001A07011", status="ok", maturity=pd.Timestamp("2031-03-02")),
        dict(isin="INE002B07022", status="approx", maturity=pd.Timestamp("2029-03-02")),
        dict(isin="INE003C07033", status="unreconciled", maturity=pd.Timestamp("2029-03-02")),
        dict(isin="INE006F07066", status="rough", maturity=pd.Timestamp("2029-03-02")),
        dict(isin="INE004D07044", status="no_terms", maturity=pd.NaT),
        dict(isin="INE005E07055", status="ok", maturity=pd.Timestamp("2026-03-03")),  # matures at settle
    ]
)


def test_value_weighted_yield():
    tr = pd.DataFrame(
        [
            _trade("INE001A07011", "2026-03-02 10:00", 1.0, 9.0, clean_price(TERMS_A, date(2026, 3, 3), 0.09)),
            _trade("INE001A07011", "2026-03-02 11:00", 3.0, 10.0, clean_price(TERMS_A, date(2026, 3, 3), 0.10)),
            _trade("INE001A07011", "2026-03-02 12:00", 50.0, 8.0, 101.0),  # mid bucket: separate print
        ]
    )
    p, _ = build_prints(tr, CONV, _curves())
    retail = p[p["bucket"] == "retail"].iloc[0]
    assert retail["yield_reported"] == pytest.approx((0.09 * 1 + 0.10 * 3) / 4)
    assert retail["price"] == pytest.approx((clean_price(TERMS_A, date(2026, 3, 3), 0.09) + 3 * clean_price(TERMS_A, date(2026, 3, 3), 0.10)) / 4)
    # the print's yield is the one implied by its (exact) price under the bond's own conventions
    assert retail["yield"] == pytest.approx(yield_from_clean(TERMS_A, date(2026, 3, 3), retail["price"]), abs=1e-10)
    assert retail["n_trades"] == 2 and retail["value_lakh"] == 4.0
    assert set(p["bucket"]) == {"retail", "mid"}
    assert retail["date"] == date(2026, 3, 2) and retail["settle"] == date(2026, 3, 3)


def test_spread_bp_sign_and_units():
    tr = pd.DataFrame([_trade("INE001A07011", "2026-03-02 10:00", 1.0, 9.0, clean_price(TERMS_A, date(2026, 3, 3), 0.09))])
    p, _ = build_prints(tr, CONV, _curves(0.07))
    row = p.iloc[0]
    assert row["spread_bp"] == pytest.approx(200.0)
    assert row["curve_rate"] == pytest.approx(0.07)
    assert row["tenor_years"] == pytest.approx((date(2031, 3, 2) - date(2026, 3, 3)).days / 365.25)
    assert row["workout"] == date(2031, 3, 2)


def test_drops_unreconciled_counted():
    tr = pd.DataFrame(
        [
            _trade("INE001A07011", "2026-03-02 10:00", 1.0, 9.0),
            _trade("INE002B07022", "2026-03-02 10:00", 1.0, 9.0),
            _trade("INE003C07033", "2026-03-02 10:00", 1.0, 9.0),
            _trade("INE004D07044", "2026-03-02 10:00", 1.0, 9.0),
            _trade("INE005E07055", "2026-03-02 10:00", 1.0, 9.0),
            _trade("INE001A07011", "2026-02-10 10:00", 1.0, 9.0),  # no curve within 7 days
            _trade("INE999Z07999", "2026-03-02 10:00", 1.0, 9.0),  # not in conventions
            _trade("INE006F07066", "2026-03-02 10:00", 1.0, 9.0),  # rough conventions: kept, flagged by price_status
        ]
    )
    p, counts = build_prints(tr, CONV, _curves())
    assert set(p["isin"]) == {"INE001A07011", "INE002B07022", "INE006F07066"}
    assert p.set_index("isin").loc["INE002B07022", "price_status"] == "approx"
    assert p.set_index("isin").loc["INE006F07066", "price_status"] == "rough"
    assert counts["unreconciled"] == 1 and counts["no_terms"] == 2
    assert counts["tenor<=0"] == 1 and counts["no_curve"] == 1
    assert counts["trades_in"] == 8 and counts["prints_out"] == 3


def test_call_workout_from_put_call_date():
    tr = pd.DataFrame([_trade("INE001A07011", "2026-03-02 10:00", 1.0, 9.0, ytype="YTC", pc="2028-03-02")])
    p, _ = build_prints(tr, CONV, _curves())
    assert p.iloc[0]["workout"] == date(2028, 3, 2) and p.iloc[0]["yield_type"] == "YTC"
    assert np.isfinite(p.iloc[0]["spread_bp"])


def test_rounded_reported_yield_is_replaced_by_price_implied_yield():
    """NSE sometimes prints a yield rounded to whole percent while the price is exact."""
    px = clean_price(TERMS_A, date(2026, 3, 3), 0.0937)
    p, _ = build_prints(pd.DataFrame([_trade("INE001A07011", "2026-03-02 10:00", 1.0, 9.0, px)]), CONV, _curves(0.07))
    row = p.iloc[0]
    assert row["yield_reported"] == pytest.approx(0.09)
    assert row["yield"] == pytest.approx(0.0937, abs=1e-10)
    assert row["spread_bp"] == pytest.approx(237.0, abs=1e-6)


def test_unsolvable_price_is_dropped_and_counted():
    tr = pd.DataFrame([_trade("INE001A07011", "2026-03-02 10:00", 1.0, 9.0, 1e6)])
    p, counts = build_prints(tr, CONV, _curves())
    assert len(p) == 0 and counts["no_implied_yield"] == 1


def test_inconsistent_convention_keeps_nse_yield():
    """If our inferred conventions can't reproduce NSE's printed yield (beyond its rounding),
    NSE's yield is the better truth: keep it and flag the print."""
    px = clean_price(TERMS_A, date(2026, 3, 3), 0.0937) - 2.0  # ~45 bp away from the printed 9.37%
    p, counts = build_prints(pd.DataFrame([_trade("INE001A07011", "2026-03-02 10:00", 1.0, 9.37, px)]), CONV, _curves(0.07))
    row = p.iloc[0]
    assert row["yield"] == pytest.approx(0.0937) and row["yield_source"] == "nse"
    assert counts["convention_mismatch"] == 1


def test_consistent_print_uses_price_implied_yield():
    px = clean_price(TERMS_A, date(2026, 3, 3), 0.0937)
    p, _ = build_prints(pd.DataFrame([_trade("INE001A07011", "2026-03-02 10:00", 1.0, 9.4, px)]), CONV, _curves(0.07))  # 9.4 = 9.37 rounded to 1 dp
    assert p.iloc[0]["yield"] == pytest.approx(0.0937, abs=1e-10) and p.iloc[0]["yield_source"] == "price"
