from datetime import date

import pandas as pd

from bondval.data.store import MarketStore


def test_view_excludes_same_day_and_future(tiny_store):
    d = date(2025, 3, 12)
    v = tiny_store.as_of(d)
    assert len(v.prints) > 0
    assert v.prints["date"].max() < d
    assert len(v.prints) == (tiny_store.prints["date"] < d).sum()
    assert v.curve.date < d


def test_view_curve_is_previous_business_day(tiny_store):
    assert tiny_store.as_of(date(2025, 3, 10)).curve.date == date(2025, 3, 7)  # Monday -> Friday


def test_view_rating_and_bond(tiny_store):
    v = tiny_store.as_of(date(2025, 2, 14))
    assert v.rating("INE002B07011").grade == "A+"  # downgrade dated 14 Feb is not yet visible
    assert tiny_store.as_of(date(2025, 2, 15)).rating("INE002B07011").grade == "A"
    assert v.bond("INE004D07011")["coupon_pct"] == 9.1
    assert v.bond("INE999Z07999") is None


def test_save_load_roundtrip(tiny_store, tmp_path):
    tiny_store.save(tmp_path)
    for f in ("prints.parquet", "bonds.parquet", "rating_events.parquet", "curves.parquet", "dq_report.json"):
        assert (tmp_path / f).exists()
    s2 = MarketStore.load(tmp_path)
    pd.testing.assert_frame_equal(s2.prints, tiny_store.prints)
    assert list(s2.bonds.index) == list(tiny_store.bonds.index)
    d = date(2025, 4, 2)
    assert s2.as_of(d).rating("INE002B07011") == tiny_store.as_of(d).rating("INE002B07011")
    assert s2.as_of(d).curve.rate(4.2) == tiny_store.as_of(d).curve.rate(4.2)
    assert s2.dq == tiny_store.dq
