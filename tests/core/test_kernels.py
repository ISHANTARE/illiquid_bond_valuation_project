from datetime import date

import numpy as np

from bondval.core.kernels import dirty_price_batch, pack_cashflows, yield_batch
from bondval.core.pricing import dirty_price
from bondval.core.schedule import BondTerms, cashflows


def _random_bonds(n: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    settle = date(2026, 6, 15)
    bonds = []
    for i in range(n):
        freq = int(rng.choice([0, 1, 2, 4, 12]))
        mat = date.fromordinal(settle.toordinal() + int(rng.integers(20, 365 * 15)))
        coupon = 0.0 if freq == 0 else float(rng.uniform(0.05, 0.14))
        red = float(rng.uniform(100, 140)) if freq == 0 else 100.0
        dc = "act365" if rng.random() < 0.5 else "fixed"
        bonds.append(BondTerms(f"B{i}", coupon, freq, mat, redemption=red, coupon_daycount=dc))
    return settle, bonds, rng.uniform(0.02, 0.2, n)


def _rows(settle, bonds):
    return [[((d - settle).days / 365.0, a) for d, a in cashflows(b, settle)] for b in bonds]


def test_pack_shapes_and_padding():
    T, CF, simple = pack_cashflows([[(0.5, 104.0)], [(0.5, 4.0), (1.5, 104.0)]])
    assert T.shape == CF.shape == (2, 2)
    assert np.isnan(T[0, 1]) and np.isnan(CF[0, 1])
    assert simple.tolist() == [True, False]


def test_batch_matches_scalar():
    settle, bonds, ys = _random_bonds(100)
    T, CF, simple = pack_cashflows(_rows(settle, bonds))
    batch = dirty_price_batch(T, CF, simple, ys)
    scalar = np.array([dirty_price(b, settle, y) for b, y in zip(bonds, ys)])
    np.testing.assert_allclose(batch, scalar, rtol=0, atol=1e-10)


def test_yield_batch_roundtrip():
    settle, bonds, ys = _random_bonds(100, seed=1)
    T, CF, simple = pack_cashflows(_rows(settle, bonds))
    dirty = dirty_price_batch(T, CF, simple, ys)
    np.testing.assert_allclose(yield_batch(T, CF, simple, dirty), ys, rtol=0, atol=1e-10)


def test_yield_batch_invalid_price_is_nan():
    T, CF, simple = pack_cashflows([[(2.0, 108.0)]])
    assert np.isnan(yield_batch(T, CF, simple, np.array([-5.0]))[0])
