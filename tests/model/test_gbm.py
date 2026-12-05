from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bondval.data.store import MarketStore
from bondval.model.anchor import compute_anchors
from bondval.model.features import FEATURES, add_ratings, build_features, queries_from_prints
from bondval.model.gbm import QUANTILES, GbmBundle
from bondval.model.peer import PeerIndex, peer_inputs

DATA = Path("data/processed")


@pytest.fixture(scope="module")
def real_slice():
    """5k real prints from the processed store (skip when the store has not been built)."""
    if not (DATA / "prints.parquet").exists():
        pytest.skip("data/processed absent")
    store = MarketStore.load(DATA)
    peer = PeerIndex.build(peer_inputs(store))
    p = store.prints[store.prints["date"] >= store.prints["date"].iloc[-1] - pd.Timedelta(days=200)]
    p = p.sample(5000, random_state=1).sort_values(["date", "isin", "bucket"])
    q = add_ratings(store, queries_from_prints(p))
    a = compute_anchors(store, peer, q)
    X = build_features(store, peer, q, a)
    y = p["spread_bp"].to_numpy() - a["anchor_bp"].to_numpy()
    ok = np.isfinite(y)
    return X[ok].reset_index(drop=True), y[ok]


@pytest.fixture(scope="module")
def fitted(real_slice):
    X, y = real_slice
    b = GbmBundle()
    b.fit(X, y, fast=True)
    return b


def test_quantiles_sorted(fitted, real_slice):
    X, _ = real_slice
    q = fitted.predict_quantiles(X)
    assert q.shape == (len(X), len(QUANTILES))
    assert np.all(np.diff(q, axis=1) >= 0)


def test_deterministic_fit(fitted, real_slice):
    X, y = real_slice
    b2 = GbmBundle()
    b2.fit(X, y, fast=True)
    np.testing.assert_array_equal(fitted.predict_point(X), b2.predict_point(X))
    np.testing.assert_array_equal(fitted.predict_quantiles(X), b2.predict_quantiles(X))


def test_contributions_sum_to_prediction(fitted, real_slice):
    X, _ = real_slice
    c = fitted.contributions(X.iloc[:200])
    assert c.shape == (200, len(FEATURES) + 1)
    np.testing.assert_allclose(c.sum(axis=1), fitted.predict_point(X.iloc[:200]), atol=1e-6)


def test_save_load_roundtrip(fitted, real_slice, tmp_path):
    X, _ = real_slice
    fitted.save(tmp_path / "gbm")
    b = GbmBundle.load(tmp_path / "gbm")
    np.testing.assert_array_equal(b.predict_point(X), fitted.predict_point(X))
    np.testing.assert_array_equal(b.predict_quantiles(X), fitted.predict_quantiles(X))


def test_parallel_training_is_bit_identical_to_sequential(monkeypatch):
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(5000, 6)), columns=[f"f{i}" for i in range(6)])
    y = X["f0"] * 3 + rng.normal(size=5000) * 5
    monkeypatch.setattr("os.cpu_count", lambda: 4)  # one worker: sequential
    seq = GbmBundle()
    seq.fit(X, y, fast=True)
    monkeypatch.setattr("os.cpu_count", lambda: 32)  # eight workers
    par = GbmBundle()
    par.fit(X, y, fast=True)
    assert np.array_equal(seq.predict_point(X), par.predict_point(X))
    assert np.array_equal(seq.predict_quantiles(X), par.predict_quantiles(X))


def test_matrix_predictions_equal_dataframe_predictions(fitted, real_slice):
    gbm, X = fitted, real_slice[0]
    M = gbm.matrix(X)
    cols = gbm.feature_names
    assert np.array_equal(gbm.predict_point(M), gbm.point.predict(X[cols]))
    assert np.array_equal(gbm.predict_quantiles(M), np.sort(np.column_stack([m.predict(X[cols]) for m in gbm.quantile]), axis=1))
    assert np.array_equal(gbm.contributions(M), np.asarray(gbm.point.predict(X[cols], pred_contrib=True)))
