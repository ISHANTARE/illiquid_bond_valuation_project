from datetime import date

import pytest

from bondval.core.daycount import add_months
from bondval.core.pricing import (
    accrued,
    clean_price,
    dirty_price,
    last_coupon_date,
    modified_duration,
    yield_from_clean,
    yield_to_worst,
)
from bondval.core.schedule import BondTerms, cashflows

# Real NSE trades (see docs/ai-log.md, entries 3 and 5): a bond's final coupon period is quoted on a simple yield.
LICHF = BondTerms("INE115A07RE1", 0.0773, 1, date(2027, 3, 18))
RIL = BondTerms("INE002A07809", 0.0779, 1, date(2033, 11, 10), coupon_daycount="act365")


def test_short_bond_simple_yield_matches_nse():  # NSE trade 03-12-2026
    assert abs(clean_price(LICHF, date(2026, 12, 3), 0.0794) - 99.8180) < 0.001
    assert abs(clean_price(LICHF, date(2026, 12, 4), 0.0800) - 99.8016) < 0.001


def test_long_bond_compound_matches_nse():  # NSE trade settled 25-09-2026
    assert abs(clean_price(RIL, date(2026, 9, 25), 0.078) - 99.9115) < 0.005


def test_add_months_end_of_month_clamped():
    assert add_months(date(2025, 1, 31), 1) == date(2025, 2, 28)
    assert add_months(date(2024, 3, 31), -1) == date(2024, 2, 29)
    assert add_months(date(2025, 11, 15), 3) == date(2026, 2, 15)


def test_cashflows_strictly_after_settle_with_redemption_last():
    semi = BondTerms("X", 0.09, 2, date(2028, 6, 30))
    flows = cashflows(semi, date(2025, 6, 30))  # settle on a coupon date: that coupon is not future
    assert flows[0][0] == date(2025, 12, 30)
    assert flows[-1] == (date(2028, 6, 30), 104.5)
    assert all(amt == pytest.approx(4.5) for _, amt in flows[:-1])
    assert len(flows) == 6


@pytest.mark.parametrize("y", [0.01, 0.08, 0.135, 0.30])
@pytest.mark.parametrize("bond", [LICHF, RIL, BondTerms("Z", 0.0, 0, date(2030, 5, 5), redemption=125.0)])
def test_roundtrip(bond, y):
    settle = date(2026, 9, 25)
    p = clean_price(bond, settle, y)
    assert abs(yield_from_clean(bond, settle, p) - y) < 1e-10


def test_price_strictly_decreasing_in_yield():
    settle = date(2026, 9, 25)
    ys = [i / 1000 for i in range(-50, 400, 7)]
    for bond in (LICHF, RIL):
        ps = [clean_price(bond, settle, y) for y in ys]
        assert all(a > b for a, b in zip(ps, ps[1:]))


def test_par_on_coupon_date():
    # No 29 Feb inside any period, so every annual period is 365 days.
    b = BondTerms("P", 0.085, 1, date(2028, 1, 15))
    assert abs(clean_price(b, date(2025, 1, 15), 0.085, basis="compound") - 100.0) < 1e-9


@pytest.mark.parametrize("bond", [LICHF, RIL, BondTerms("S", 0.11, 2, date(2029, 8, 31)), BondTerms("M", 0.1, 12, date(2027, 1, 31))])
def test_accrued_bounds(bond):
    d = date(2025, 1, 1)
    while d < date(2026, 12, 31):
        a = accrued(bond, d)
        last = last_coupon_date(bond, d)
        nxt = cashflows(bond, d)[0][0]
        period_coupon = 100 * bond.coupon * (nxt - last).days / 365
        assert 0.0 <= a <= period_coupon + 1e-9
        d = date.fromordinal(d.toordinal() + 3)


def test_zero_coupon_redemption():
    z = BondTerms("Z", 0.0, 0, date(2030, 5, 5), redemption=125.0)
    settle = date(2026, 5, 5)
    days = (z.maturity - settle).days
    assert accrued(z, settle) == 0.0
    assert clean_price(z, settle, 0.09) == pytest.approx(125.0 / 1.09 ** (days / 365), abs=1e-10)


def test_ytw_le_ytm_for_callable_above_par():
    b = BondTerms("C", 0.10, 1, date(2035, 6, 1))
    settle = date(2026, 6, 1)
    price = 105.0
    ytm = yield_from_clean(b, settle, price)
    ytw, workout = yield_to_worst(b, settle, price, (date(2028, 6, 1), date(2030, 6, 1)))
    assert ytw <= ytm
    assert workout == date(2028, 6, 1)


def test_dirty_equals_clean_plus_accrued():
    s = date(2026, 9, 25)
    assert dirty_price(RIL, s, 0.078) == pytest.approx(clean_price(RIL, s, 0.078) + accrued(RIL, s), abs=1e-12)


def test_modified_duration_matches_finite_difference():
    s = date(2026, 9, 25)
    y, h = 0.078, 1e-6
    fd = -(dirty_price(RIL, s, y + h) - dirty_price(RIL, s, y - h)) / (2 * h) / dirty_price(RIL, s, y)
    assert modified_duration(RIL, s, y) == pytest.approx(fd, rel=1e-6)


MCRED = BondTerms("INE101Q07BK8", 0.09, 12, date(2027, 2, 28), coupon_daycount="act365")


def test_short_multi_flow_bond_compound_matches_nse():
    """Real NSE RFQ trades settled 03-12-2026: 87 days left but three monthly flows -> compound.

    NSE uses simple yield only in the final coupon period (one flow left), not "under a year".
    """
    for y, p in [(0.1125, 99.5997), (0.11, 99.6527), (0.1025, 99.8135)]:
        assert abs(clean_price(MCRED, date(2026, 12, 3), y) - p) < 0.002


def test_terms_yield_basis_is_the_default():
    single = BondTerms("X", 0.10, 12, date(2026, 11, 20), coupon_daycount="act365")
    comp = BondTerms("X", 0.10, 12, date(2026, 11, 20), coupon_daycount="act365", yield_basis="compound")
    s = date(2026, 11, 2)
    assert clean_price(comp, s, 0.1133) == clean_price(single, s, 0.1133, basis="compound")
    assert clean_price(single, s, 0.1133) == clean_price(single, s, 0.1133, basis="simple")
    assert abs(clean_price(comp, s, 0.1133) - 99.9609) < 0.002  # real NSE trade, Muthoot Capital 10% 20NV26


def test_to_ords_matches_toordinal_for_mixed_inputs():
    import numpy as np
    import pandas as pd

    from bondval.core.daycount import to_ords

    ds = [date(2021, 1, 4), date(2026, 12, 4), date(1999, 2, 28)]
    want = np.array([d.toordinal() for d in ds])
    for inp in (ds, np.array(ds, dtype=object), pd.Series(ds), pd.to_datetime(pd.Series(ds)), [pd.Timestamp(d) for d in ds]):
        np.testing.assert_array_equal(to_ords(inp), want)
    assert to_ords([]).shape == (0,)
