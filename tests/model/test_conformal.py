"""Statistical unit tests of the conformal algorithm on a seeded toy residual model (not market data)."""

import numpy as np
import pandas as pd
import pytest

from bondval.model.conformal import LEVELS, MIN_GROUP, AdaptiveAlpha, MondrianCQR, staleness_bucket
from bondval.model.gbm import QUANTILES


def _toy(n, seed):
    rng = np.random.default_rng(seed)
    rb = rng.choice(["AAA", "AA", "A", "BBB"], n, p=[0.4, 0.3, 0.2, 0.1])
    st = rng.choice(["0-7", "7-30", "30-90", "90+"], n)
    scale = {"AAA": 5.0, "AA": 10.0, "A": 25.0, "BBB": 60.0}
    sd = np.array([scale[x] for x in rb]) * np.where(st == "90+", 2.0, 1.0)
    r = rng.standard_t(4, n) * sd
    # miscalibrated quantile forecasts: too narrow and the same width for every group
    z = np.array([-1.0, -0.8, -0.4, 0.0, 0.4, 0.8, 1.0]) * 8.0
    q = np.tile(z, (n, 1))
    return q, r, pd.DataFrame({"rating_bucket": rb, "staleness": st})


def _covered(q, r, lvl):
    lo, hi = LEVELS[lvl]
    return (q[:, lo] <= r) & (r <= q[:, hi])


def test_staleness_bucket():
    assert [staleness_bucket(a) for a in (None, 0, 6, 7, 29, 30, 89, 90, 500)] == ["none", "0-7", "0-7", "7-30", "7-30", "30-90", "30-90", "90+", "90+"]


def test_cqr_coverage_exchangeable():
    q, r, g = _toy(40000, seed=0)
    cal, test = slice(0, 20000), slice(20000, 40000)
    m = MondrianCQR()
    m.fit(q[cal], r[cal], g.iloc[cal])
    qa, _ = m.apply(q[test], g.iloc[test])
    for lvl in (0.9, 0.8, 0.5):
        cov = _covered(qa, r[test], lvl).mean()
        assert abs(cov - lvl) < 0.02, (lvl, cov)
    # and per Mondrian group (the point of Mondrian CQR)
    gt = g.iloc[test].reset_index(drop=True)
    for (rb, st), idx in gt.groupby(["rating_bucket", "staleness"]).groups.items():
        cov = _covered(qa[idx], r[test][idx], 0.9).mean()
        assert 0.85 < cov < 0.95, (rb, st, cov)


def test_group_fallback_flags():
    q, r, g = _toy(5000, seed=1)
    g.loc[:, "staleness"] = "0-7"
    g.loc[: MIN_GROUP - 2, "rating_bucket"] = "SUBIG"  # 199 points: too few for its own group
    m = MondrianCQR()
    m.fit(q, r, g)
    probe = pd.DataFrame({"rating_bucket": ["AAA", "SUBIG", "D"], "staleness": ["0-7", "0-7", "90+"]})
    _, flags = m.apply(q[:3], probe)
    assert flags == ["cqr:group", "cqr:staleness", "cqr:global"]
    probe2 = pd.DataFrame({"rating_bucket": ["AAA"], "staleness": ["90+"]})  # no 90+ points at all: rating next
    assert m.apply(q[:1], probe2)[1] == ["cqr:rating"]


def test_thin_group_falls_back_to_staleness_before_rating():
    """Stale bonds must borrow the error scale of other stale bonds, not of liquid bonds of the same rating."""
    q, r, g = _toy(6000, seed=7)
    g["rating_bucket"] = "AA"
    g["staleness"] = "0-7"
    g.loc[: 999, "staleness"] = "90+"
    g.loc[: 99, "rating_bucket"] = "BBB"  # (BBB, 90+) has 100 points: too thin for its own group
    r = r.copy()
    r[:1000] *= 6.0  # stale errors are much larger
    m = MondrianCQR()
    m.fit(q, r, g)
    qa, flags = m.apply(q[:1], pd.DataFrame({"rating_bucket": ["BBB"], "staleness": ["90+"]}))
    assert flags == ["cqr:staleness"]
    qb, _ = m.apply(q[:1], pd.DataFrame({"rating_bucket": ["AA"], "staleness": ["0-7"]}))
    assert qa[0, 6] - qa[0, 0] > qb[0, 6] - qb[0, 0]


def test_nesting_and_median_inside():
    q, r, g = _toy(6000, seed=2)
    m = MondrianCQR()
    m.fit(q[:3000], r[:3000], g.iloc[:3000])
    qa, _ = m.apply(q[3000:], g.iloc[3000:])
    assert np.all(np.diff(qa, axis=1) >= 0)
    np.testing.assert_array_equal(qa[:, QUANTILES.index(0.5)], np.sort(q[3000:], axis=1)[:, 3])


def test_aci_moves_toward_target():
    a = AdaptiveAlpha(0.9)
    assert a.alpha == pytest.approx(0.1)
    for _ in range(10):
        a.update(False)
    assert a.alpha < 0.1
    b = AdaptiveAlpha(0.9)
    for _ in range(10):
        b.update(True)
    assert b.alpha > 0.1
    for _ in range(10000):
        b.update(True)
    assert b.alpha == 0.5


def test_aci_alpha_override_widens():
    q, r, g = _toy(4000, seed=3)
    m = MondrianCQR()
    m.fit(q, r, g)
    base, _ = m.apply(q[:50], g.iloc[:50])
    wide, _ = m.apply(q[:50], g.iloc[:50], alphas={0.9: 0.02})
    assert np.all(wide[:, 0] <= base[:, 0]) and np.all(wide[:, 6] >= base[:, 6])


def test_save_load_roundtrip(tmp_path):
    q, r, g = _toy(3000, seed=4)
    m = MondrianCQR()
    m.fit(q, r, g)
    m.save(tmp_path / "cqr.json")
    m2 = MondrianCQR.load(tmp_path / "cqr.json")
    a, fa = m.apply(q[:100], g.iloc[:100])
    b, fb = m2.apply(q[:100], g.iloc[:100])
    np.testing.assert_array_equal(a, b)
    assert fa == fb


def test_ticket_bucket_gets_its_own_coverage():
    # Retail prints are noisier than institutional ones for the same rating and staleness. Without the ticket bucket in
    # the Mondrian key the pooled interval under-covers retail (seen on real data: 0.875 retail vs 0.894 institutional).
    # Enough data that every rating x staleness x ticket group has MIN_GROUP calibration points, where the per-group
    # guarantee holds; thin groups fall back to pooled ones (covered by the flag assertions and the real backtest).
    rng = np.random.default_rng(5)
    n = 200000
    q, r, g = _toy(n, seed=7)
    tb = rng.choice(["retail", "mid", "inst"], n, p=[0.2, 0.3, 0.5])
    r = r * np.where(tb == "retail", 3.0, 1.0)
    g = g.assign(ticket_bucket=tb)
    cal, test = slice(0, n // 2), slice(n // 2, n)
    m = MondrianCQR()
    m.fit(q[cal], r[cal], g.iloc[cal])
    qa, flags = m.apply(q[test], g.iloc[test])
    cov = _covered(qa, r[test], 0.9)
    for b in ("retail", "mid", "inst"):
        assert abs(cov[tb[test] == b].mean() - 0.90) < 0.015, b
    assert {f for f in flags} <= {"cqr:group+ticket", "cqr:staleness+ticket", "cqr:group", "cqr:staleness", "cqr:rating", "cqr:global"}
    assert sum(f.endswith("+ticket") for f in flags) > 0.9 * len(flags)


def test_groups_without_ticket_bucket_still_work():
    q, r, g = _toy(20000, seed=1)  # e.g. artifacts saved before the ticket bucket existed
    m = MondrianCQR()
    m.fit(q[:10000], r[:10000], g.iloc[:10000])
    qa, flags = m.apply(q[10000:], g.iloc[10000:])
    assert not any(f.endswith("+ticket") for f in flags)


def test_served_alphas_never_narrow_below_nominal():
    from bondval.model.conformal import served_alphas

    paths = {0.90: [0.10] * 30 + [0.05] * 20, 0.80: [0.25] * 25, 0.50: []}
    s = served_alphas(paths, trail=20)
    assert s[0.90] == pytest.approx(0.05)  # recent misses: the online state wants a wider band, serve it
    assert s[0.80] == pytest.approx(0.20)  # recent over-coverage: never serve narrower than the nominal band
    assert s[0.50] == pytest.approx(0.50)  # no history yet: nominal
