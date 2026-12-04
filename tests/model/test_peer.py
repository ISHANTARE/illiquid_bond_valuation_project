from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from bondval.model.peer import PeerIndex, rating_bucket, tenor_bucket, weighted_median


def test_bucket_maps():
    assert [rating_bucket(g) for g in ("AAA", "AA+", "AA-", "A", "BBB-", "BB+", "B", "C", "D", None)] == [
        "AAA", "AA", "AA", "A", "BBB", "SUBIG", "SUBIG", "SUBIG", "D", "UNK"]
    assert [tenor_bucket(t) for t in (0.2, 1.0, 2.9, 3.0, 7.5, 10.0, 30)] == ["0-1", "1-3", "1-3", "3-5", "5-10", "10+", "10+"]


def test_weighted_median():
    assert weighted_median(np.array([1.0, 2.0, 100.0]), np.array([1.0, 1.0, 1.0])) == 2.0
    assert weighted_median(np.array([1.0, 2.0, 100.0]), np.array([1.0, 1.0, 5.0])) == 100.0
    assert weighted_median(np.array([5.0]), np.array([0.3])) == 5.0


def _prints(days, spec):
    rows = []
    for d in days:
        for rb, tb, s, v in spec:
            rows.append(dict(date=d, rating_bucket=rb, tenor_bucket=tb, spread_bp=s(d) if callable(s) else s, value_lakh=v))
    return pd.DataFrame(rows)


DAYS = [date(2025, 1, 1) + timedelta(days=i) for i in range(60)]
SPEC = [("AA", "1-3", lambda d: 150 + (d - DAYS[0]).days, 50.0), ("AA", "1-3", 400.0, 1.0), ("AA", "3-5", 170.0, 20.0), ("A", "1-3", 300.0, 100.0)]


def test_level_uses_only_days_before_d():
    idx = PeerIndex.build(_prints(DAYS, SPEC), halflife_days=10)
    # first observed day is 1 Jan: nothing is visible on 1 Jan itself
    assert np.isnan(idx.level("AA", "1-3", date(2025, 1, 1)))
    assert idx.level("AA", "1-3", date(2025, 1, 2)) == pytest.approx(150.0)  # weighted median ignores the 400 outlier


def test_index_causal():
    base = _prints(DAYS, SPEC)
    d = date(2025, 2, 1)
    later = _prints([x for x in DAYS if x >= d], [("AA", "1-3", 9999.0, 1e6), ("SUBIG", "0-1", 9999.0, 1e6)])
    a = PeerIndex.build(base, halflife_days=10)
    b = PeerIndex.build(pd.concat([base, later]), halflife_days=10)
    for rb, tb in [("AA", "1-3"), ("AA", "3-5"), ("A", "1-3"), ("SUBIG", "0-1"), ("UNK", "10+")]:
        assert a.level(rb, tb, d) == b.level(rb, tb, d)
        assert a.dispersion(rb, tb, d) == b.dispersion(rb, tb, d)


def test_fallback_to_parent_group():
    idx = PeerIndex.build(_prints(DAYS, SPEC), halflife_days=10)
    d = date(2025, 2, 15)
    assert idx.level("AA", "10+", d) == idx.level("AA", None, d)  # rating bucket only
    assert idx.level("UNK", "1-3", d) == idx.level(None, None, d)  # global
    assert idx.level("AA", None, d) != idx.level(None, None, d)


def test_ewma_tracks_trend_with_lag():
    idx = PeerIndex.build(_prints(DAYS, SPEC[:1]), halflife_days=10)
    d = date(2025, 2, 20)  # raw median on 19 Feb = 150 + 49
    lvl = idx.level("AA", "1-3", d)
    assert 150 + 30 < lvl < 150 + 49


def test_delta_uses_one_group_consistently():
    idx = PeerIndex.build(_prints(DAYS, SPEC), halflife_days=10)
    d0, d1 = date(2025, 1, 20), date(2025, 2, 20)
    assert idx.delta("AA", "1-3", d0, d1) == pytest.approx(idx.level("AA", "1-3", d1) - idx.level("AA", "1-3", d0))
    assert idx.delta("AA", "1-3", d0, d1) > 0
    assert idx.delta("AA", "1-3", date(2024, 12, 1), d1) == 0.0  # nothing known at d0 -> no adjustment


def test_vector_equals_scalar():
    idx = PeerIndex.build(_prints(DAYS, SPEC), halflife_days=10)
    rng = np.random.default_rng(0)
    rbs = rng.choice(["AA", "A", "UNK", "BBB"], 100)
    tbs = rng.choice(["1-3", "3-5", "10+"], 100)
    ds = [DAYS[0] + timedelta(days=int(x)) for x in rng.integers(0, 70, 100)]
    vec = idx.levels(rbs, tbs, ds)
    sca = np.array([idx.level(r, t, d) for r, t, d in zip(rbs, tbs, ds)])
    np.testing.assert_array_equal(np.isnan(vec), np.isnan(sca))
    np.testing.assert_allclose(vec[~np.isnan(vec)], sca[~np.isnan(sca)], rtol=0, atol=1e-12)


def test_deltas_vector_equals_scalar():
    idx = PeerIndex.build(_prints(DAYS, SPEC), halflife_days=10)
    rng = np.random.default_rng(1)
    rbs, tbs = rng.choice(["AA", "A", "UNK"], 80), rng.choice(["1-3", "3-5", "10+"], 80)
    d0 = [DAYS[0] + timedelta(days=int(x)) for x in rng.integers(-5, 40, 80)]
    d1 = [a + timedelta(days=int(x)) for a, x in zip(d0, rng.integers(0, 30, 80))]
    np.testing.assert_allclose(idx.deltas(rbs, tbs, d0, d1), [idx.delta(r, t, a, b) for r, t, a, b in zip(rbs, tbs, d0, d1)], atol=1e-12)
