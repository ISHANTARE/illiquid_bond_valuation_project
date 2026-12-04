from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from bondval.model.anchor import LOOKBACK_DAYS, MOVE_TAU_DAYS, compute_anchor, compute_anchors
from bondval.model.peer import PeerIndex, peer_inputs, tenor_bucket


@pytest.fixture(scope="module")
def peer(tiny_store):
    return PeerIndex.build(peer_inputs(tiny_store))


def _anchor(store, peer, isin, d, bucket="inst", rb="AA"):
    b = store.bonds.loc[isin]
    tenor = (b["maturity"].date() - d).days / 365.25
    return compute_anchor(store.as_of(d), peer, isin, bucket, tenor, rb)


def _own_case(tiny_store, want_retail_on_last_day: bool) -> date:
    """A date whose previous trading day of INE001A07011 did / did not include a retail print."""
    p = tiny_store.prints[tiny_store.prints["isin"] == "INE001A07011"]
    days = sorted(set(p["date"]))
    for prev, nxt in zip(days, days[1:]):
        has_retail = ((p["date"] == prev) & (p["bucket"] == "retail")).any()
        if prev > date(2025, 3, 1) and has_retail == want_retail_on_last_day:
            return nxt
    raise AssertionError


def test_own_uses_latest_day_same_bucket_when_present(tiny_store, peer):
    d = _own_case(tiny_store, True)
    p = tiny_store.prints
    last = p[(p["isin"] == "INE001A07011") & (p["date"] < d)]["date"].max()
    row = p[(p["isin"] == "INE001A07011") & (p["date"] == last) & (p["bucket"] == "retail")].iloc[0]
    a = _anchor(tiny_store, peer, "INE001A07011", d, bucket="retail")
    tb = tenor_bucket((date(2028, 6, 30) - d).days / 365.25)
    age = (d - last).days
    move = age / (age + MOVE_TAU_DAYS) * peer.delta("AA", tb, last, d)
    assert (a.kind, a.sources, a.age_days, a.same_bucket) == ("own", [("INE001A07011", last, "retail")], age, True)
    assert a.move_bp == pytest.approx(move)
    assert a.spread_bp == pytest.approx(row["spread_bp"] + move)


def test_own_never_prefers_an_older_same_bucket_print(tiny_store, peer):
    d = _own_case(tiny_store, False)  # last day had only an inst print; older retail prints exist
    a = _anchor(tiny_store, peer, "INE001A07011", d, bucket="retail")
    last = tiny_store.prints[(tiny_store.prints["isin"] == "INE001A07011") & (tiny_store.prints["date"] < d)]["date"].max()
    assert a.sources == [("INE001A07011", last, "day")] and a.same_bucket is False
    assert _anchor(tiny_store, peer, "INE001A07011", d, bucket="mid").sources[0][2] == "day"  # no mid prints: daily aggregate


def test_issuer_when_no_own(tiny_store, peer):
    a = _anchor(tiny_store, peer, "INE002B07029", date(2025, 4, 1), rb="A")
    assert a.kind == "issuer"
    assert [s[0] for s in a.sources] == ["INE002B07011"]


def test_peer_for_new_issue(tiny_store, peer):
    a = _anchor(tiny_store, peer, "INE004D07011", date(2025, 4, 1), rb="AA")
    assert a.kind == "peer" and a.age_days is None and a.sources == []
    assert a.spread_bp == pytest.approx(peer.level("AA", tenor_bucket((date(2031, 9, 30) - date(2025, 4, 1)).days / 365.25), date(2025, 4, 1)))


def test_lookback_expiry(tiny_store, peer):
    p = tiny_store.prints
    t = p[(p["isin"] == "INE003C07011")]["date"].iloc[0]
    assert _anchor(tiny_store, peer, "INE003C07011", t + timedelta(days=LOOKBACK_DAYS), rb="BBB").kind == "own"
    # the next print of this bond is 41 business days later, so choose a gap with no newer print
    later = p[(p["isin"] == "INE003C07011")]["date"].iloc[-1]
    a = _anchor(tiny_store, peer, "INE003C07011", later + timedelta(days=LOOKBACK_DAYS + 1), rb="BBB")
    assert a.kind == "peer"


def test_vector_equals_scalar(tiny_store, peer):
    rng = np.random.default_rng(5)
    isins = list(tiny_store.bonds.index)
    rows = []
    for _ in range(200):
        isin = str(rng.choice(isins))
        d = date(2025, 1, 1) + timedelta(days=int(rng.integers(0, 400)))
        tenor = (tiny_store.bonds.loc[isin, "maturity"].date() - d).days / 365.25
        rows.append(dict(isin=isin, date=d, bucket=str(rng.choice(["retail", "mid", "inst"])), tenor_years=tenor, rb=str(rng.choice(["AAA", "A", "BBB"]))))
    q = pd.DataFrame(rows)
    vec = compute_anchors(tiny_store, peer, q)
    assert len(vec) == len(q)
    for i, r in q.iterrows():
        a = compute_anchor(tiny_store.as_of(r["date"]), peer, r["isin"], r["bucket"], r["tenor_years"], r["rb"])
        v = vec.iloc[i]
        assert v["anchor_kind"] == a.kind, (i, r.to_dict())
        assert np.isclose(v["anchor_bp"], a.spread_bp, rtol=0, atol=1e-9, equal_nan=True)
        assert (pd.isna(v["anchor_age"]) and a.age_days is None) or v["anchor_age"] == a.age_days
        assert v["anchor_n_sources"] == len(a.sources)


def test_vector_carries_move_and_bucket_match(tiny_store, peer):
    d = _own_case(tiny_store, True)
    q = pd.DataFrame([dict(isin="INE001A07011", date=d, bucket="retail", tenor_years=3.0, rb="AA"),
                      dict(isin="INE004D07011", date=d, bucket="retail", tenor_years=3.0, rb="AA")])
    v = compute_anchors(tiny_store, peer, q)
    s = compute_anchor(tiny_store.as_of(d), peer, "INE001A07011", "retail", 3.0, "AA")
    assert v["anchor_move_bp"].iloc[0] == pytest.approx(s.move_bp) and v["anchor_same_bucket"].iloc[0] == 1.0
    assert v["anchor_move_bp"].iloc[1] == 0.0 and np.isnan(v["anchor_same_bucket"].iloc[1])
