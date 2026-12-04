from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from bondval.model.anchor import LOOKBACK_DAYS, compute_anchor, compute_anchors
from bondval.model.peer import PeerIndex, peer_inputs, tenor_bucket


@pytest.fixture(scope="module")
def peer(tiny_store):
    return PeerIndex.build(peer_inputs(tiny_store))


def _anchor(store, peer, isin, d, bucket="inst", rb="AA"):
    b = store.bonds.loc[isin]
    tenor = (b["maturity"].date() - d).days / 365.25
    return compute_anchor(store.as_of(d), peer, isin, bucket, tenor, rb)


def test_own_preferred_same_bucket(tiny_store, peer):
    d = date(2025, 3, 20)
    p = tiny_store.prints
    own = p[(p["isin"] == "INE001A07011") & (p["date"] < d)]
    a = _anchor(tiny_store, peer, "INE001A07011", d, bucket="retail")
    last_retail = own[own["bucket"] == "retail"].iloc[-1]
    assert a.kind == "own"
    assert a.sources == [("INE001A07011", last_retail["date"], "retail")]
    tb = tenor_bucket((date(2028, 6, 30) - d).days / 365.25)
    assert a.spread_bp == pytest.approx(last_retail["spread_bp"] + peer.delta("AA", tb, last_retail["date"], d))
    assert a.age_days == (d - last_retail["date"]).days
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
