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
