from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from bondval.model.anchor import compute_anchors
from bondval.model.features import CATEGORICAL, FEATURES, add_ratings, build_features, queries_from_prints
from bondval.model.peer import PeerIndex, peer_inputs


@pytest.fixture(scope="module")
def built(tiny_store):
    peer = PeerIndex.build(peer_inputs(tiny_store))
    q = add_ratings(tiny_store, queries_from_prints(tiny_store.prints))
    a = compute_anchors(tiny_store, peer, q)
    return q, a, build_features(tiny_store, peer, q, a)


def test_queries_from_prints_uses_average_ticket(tiny_store):
    q = queries_from_prints(tiny_store.prints)
    p = tiny_store.prints
    assert list(q.columns[:6]) == ["isin", "date", "bucket", "tenor_years", "workout_type", "ticket_lakh"]
    np.testing.assert_allclose(q["ticket_lakh"], p["value_lakh"] / p["n_trades"])


def test_feature_columns_and_dtypes(built):
    _, _, X = built
    assert tuple(X.columns) == FEATURES
    for c in CATEGORICAL:
        assert isinstance(X[c].dtype, pd.CategoricalDtype), c
    for c in set(FEATURES) - set(CATEGORICAL):
        assert pd.api.types.is_float_dtype(X[c]), c


def test_features_no_nan_in_required(built):
    _, _, X = built
    for c in ("anchor_kind", "rating_source", "rating_bucket", "bucket", "workout_type", "tenor_years", "anchor_n_sources", "log_value_lakh"):
        assert X[c].notna().all(), c


def test_liquidity_counts_are_strictly_past(tiny_store, built):
    q, _, X = built
    i = int(np.flatnonzero((q["isin"] == "INE001A07011").to_numpy())[30])
    d = q["date"].iloc[i]
    p = tiny_store.prints
    win = p[(p["isin"] == "INE001A07011") & (p["date"] < d) & (p["date"] >= d - timedelta(days=30))]
    assert X["bond_trades_30d"].iloc[i] == win["n_trades"].sum()
    sib = p[(p["isin"].str.slice(3, 7) == "001A") & (p["date"] < d) & (p["date"] >= d - timedelta(days=30))]
    assert X["issuer_trades_30d"].iloc[i] == sib["n_trades"].sum()


def test_static_fields(built, tiny_store):
    q, _, X = built
    i = int(np.flatnonzero((q["isin"] == "INE002B07011").to_numpy())[0])
    assert X["coupon_pct"].iloc[i] == 10.5 and X["frequency"].iloc[i] == 12 and X["is_zero_coupon"].iloc[i] == 0.0
    assert X["days_since_issue"].iloc[i] == (q["date"].iloc[i] - date(2024, 1, 15)).days


def test_anchor_move_and_bucket_match_features(built):
    _, a, X = built
    np.testing.assert_array_equal(X["anchor_move_bp"].to_numpy(), a["anchor_move_bp"].to_numpy())
    np.testing.assert_array_equal(X["anchor_same_bucket"].to_numpy(), a["anchor_same_bucket"].to_numpy())


def test_own_spread_history_features(tiny_store, built):
    q, a, X = built
    i = int(np.flatnonzero((q["isin"] == "INE001A07011").to_numpy())[40])
    d = q["date"].iloc[i]
    p = tiny_store.prints[(tiny_store.prints["isin"] == "INE001A07011") & (tiny_store.prints["date"] < d)]
    w = p["value_lakh"]
    daily = (p.assign(ws=w * p["spread_bp"]).groupby("date")[["ws", "value_lakh"]].sum())
    s = (daily["ws"] / daily["value_lakh"]).sort_index()
    assert X["own_last_change_bp"].iloc[i] == pytest.approx(s.iloc[-1] - s.iloc[-2])
    win = s[s.index >= d - timedelta(days=90)]
    assert X["own_vol_90d_bp"].iloc[i] == pytest.approx(win.std(ddof=0), rel=1e-6)
    from bondval.model.peer import tenor_bucket

    peer = PeerIndex.build(peer_inputs(tiny_store))
    lvl = peer.level(q["rb"].iloc[i], tenor_bucket(q["tenor_years"].iloc[i]), d)
    assert X["anchor_minus_peer_bp"].iloc[i] == pytest.approx(a["anchor_bp"].iloc[i] - lvl)


def test_single_row_fast_path_equals_batch(tiny_store, built):
    q, a, X = built
    peer = PeerIndex.build(peer_inputs(tiny_store))
    for i in (0, 7, 40, len(q) - 1):
        one = build_features(tiny_store, peer, q.iloc[[i]].reset_index(drop=True), a.iloc[[i]].reset_index(drop=True))
        pd.testing.assert_frame_equal(one.reset_index(drop=True), X.iloc[[i]].reset_index(drop=True), check_categorical=True)
