"""The no-look-ahead invariant: poisoning every datum dated on/after d leaves anything computed
"as of d" bit-identical. Extended by later layers (anchors, features, valuations)."""

from datetime import date

import pandas as pd
from conftest import make_tiny_store, poison_after

D = date(2025, 4, 15)


def _view_snapshot(store, d):
    v = store.as_of(d)
    return (
        v.prints.reset_index(drop=True),
        [float(x) for x in v.curve.rate([0.5, 1, 2.5, 7, 12])],
        [v.rating(i) for i in store.bonds.index],
        v.curve.date,
    )


def test_leakage_poisoning_view():
    clean, dirty = make_tiny_store(), poison_after(make_tiny_store(), D)
    a, b = _view_snapshot(clean, D), _view_snapshot(dirty, D)
    pd.testing.assert_frame_equal(a[0], b[0])
    assert a[1:] == b[1:]


def test_poison_actually_changes_later_views():
    """Guard against a vacuous test: the poison must be visible to views after D."""
    clean, dirty = make_tiny_store(), poison_after(make_tiny_store(), D)
    later = date(2025, 5, 2)
    assert not _view_snapshot(clean, later)[0].equals(_view_snapshot(dirty, later)[0])


def test_leakage_poisoning_anchors():
    from bondval.model.anchor import compute_anchor, compute_anchors
    from bondval.model.peer import PeerIndex, peer_inputs

    out = []
    for store in (make_tiny_store(), poison_after(make_tiny_store(), D)):
        peer = PeerIndex.build(peer_inputs(store))
        q = pd.DataFrame([dict(isin=i, date=D, bucket=b, tenor_years=3.0, rb="A") for i in store.bonds.index for b in ("retail", "inst")])
        scalar = [compute_anchor(store.as_of(D), peer, r.isin, r.bucket, r.tenor_years, r.rb) for r in q.itertuples()]
        out.append((compute_anchors(store, peer, q), scalar))
    pd.testing.assert_frame_equal(out[0][0], out[1][0])
    assert out[0][1] == out[1][1]
    assert {a.kind for a in out[0][1]} == {"own", "issuer", "peer"}


def test_leakage_poisoning_valuations():
    from bondval.engine import Engine, train_models
    from bondval.model.peer import PeerIndex, peer_inputs

    clean = make_tiny_store()
    peer = PeerIndex.build(peer_inputs(clean))
    gbm, cqr = train_models(clean, peer, date(2025, 3, 1), date(2025, 3, 1), date(2025, 4, 1), fast=True)
    vals = []
    for store in (clean, poison_after(make_tiny_store(), D)):
        e = Engine(store, PeerIndex.build(peer_inputs(store)), gbm, cqr)
        vals.append([e.value(i, D, t) for i in store.bonds.index for t in (2.0, 300.0)])
    assert vals[0] == vals[1]
    assert sum(type(v).__name__ == "Valuation" for v in vals[0]) >= 8
