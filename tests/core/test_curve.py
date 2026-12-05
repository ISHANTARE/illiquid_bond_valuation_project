from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bondval.core.curve import CurveBook, NoCurveError, ParCurve
from bondval.data.fbil import load_fbil_par_curves

TENORS = np.array([0.25, 0.5, 1, 2, 5, 10, 30])
YIELDS = np.array([0.060, 0.063, 0.065, 0.066, 0.068, 0.070, 0.074])


def test_curve_hits_knots_and_monotone_between_knots():
    c = ParCurve(date(2026, 1, 2), TENORS, YIELDS)
    np.testing.assert_allclose(c.rate(TENORS), YIELDS, atol=1e-15)
    for a, b, ya, yb in zip(TENORS, TENORS[1:], YIELDS, YIELDS[1:]):
        xs = np.linspace(a, b, 50)
        r = c.rate(xs)
        assert np.all(np.diff(r) >= -1e-15)  # PCHIP preserves monotone data
        assert r.min() >= min(ya, yb) - 1e-15 and r.max() <= max(ya, yb) + 1e-15


def test_curve_flat_extrapolation():
    c = ParCurve(date(2026, 1, 2), TENORS, YIELDS)
    assert c.rate(0.01) == pytest.approx(0.060)
    assert c.rate(80.0) == pytest.approx(0.074)


def _book(dates):
    rows = [(d, t, y) for d in dates for t, y in zip(TENORS, YIELDS)]
    return CurveBook(pd.DataFrame(rows, columns=["date", "tenor_years", "par_yield"]))


def test_on_or_before_weekend():
    book = _book([date(2026, 11, 27)])  # Friday
    assert book.on_or_before(date(2026, 11, 28)).date == date(2026, 11, 27)
    assert book.on_or_before(date(2026, 11, 29)).date == date(2026, 11, 27)


def test_no_curve_after_7_days():
    book = _book([date(2026, 11, 27)])
    assert book.on_or_before(date(2026, 12, 4)).date == date(2026, 11, 27)
    with pytest.raises(NoCurveError):
        book.on_or_before(date(2026, 12, 5))
    with pytest.raises(NoCurveError):
        book.on_or_before(date(2026, 11, 26))


FBIL = Path("data/raw/fbil")


@pytest.mark.skipif(not (FBIL / "fbil_gsec_2026-11-27.xlsx").exists(), reason="raw FBIL data absent")
def test_load_fbil_real_file(tmp_path):
    for name in ["fbil_gsec_2026-11-27.xlsx", "fbil_gsec_2020-12-01.xls"]:
        (tmp_path / name).write_bytes((FBIL / name).read_bytes())
    df = load_fbil_par_curves(tmp_path)
    assert set(df["date"]) == {date(2026, 11, 27), date(2020, 12, 1)}
    for _, g in df.groupby("date"):
        assert len(g) > 100
        assert g["par_yield"].between(0.03, 0.12).all()
    nov = df[df["date"] == date(2026, 11, 27)].set_index("tenor_years")["par_yield"]
    assert nov.loc[0.25] == pytest.approx(0.0608)  # annualised column, not semi-annual (5.99)


def test_curve_for_each_date_uses_exactly_that_dates_rows():
    """Lookup by binary search over the sorted table must return the same knots as filtering by date."""
    rng = np.random.default_rng(3)
    days = [date(2026, 1, 1 + k) for k in range(0, 20, 2)]
    rows = [(d, t, 0.06 + rng.uniform(0, 0.02)) for d in days for t in rng.permutation(TENORS)]
    book = CurveBook(pd.DataFrame(rows, columns=["date", "tenor_years", "par_yield"]).sample(frac=1, random_state=1))
    for d in days:
        g = book.df[book.df["date"] == d].sort_values("tenor_years")
        c = book.curve(d)
        assert np.array_equal(c.tenors, g["tenor_years"].to_numpy()) and np.array_equal(c.yields, g["par_yield"].to_numpy())
    with pytest.raises(KeyError):
        book.curve(date(2026, 1, 2))  # no curve published that day
