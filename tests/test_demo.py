"""The one-command demo picks its bonds from the data (no hardcoded ISINs), and they are genuinely quiet."""

from datetime import timedelta

import pandas as pd

from bondval.demo import STALENESS_BANDS, demo_isins


def test_demo_bonds_are_quiet_and_from_distinct_bands(tiny_store):
    as_of = tiny_store.last_date + timedelta(days=1)
    picked = demo_isins(tiny_store, as_of, 3)
    assert picked, "the tiny store has quiet bonds"
    p = tiny_store.prints
    last = pd.to_datetime(p[p["date"] < as_of].groupby("isin")["date"].max())
    bands = []
    for isin in picked:
        idle = (pd.Timestamp(as_of) - last[isin]).days
        band = next(i for i, (lo, hi) in enumerate(STALENESS_BANDS) if lo <= idle < hi)
        bands.append(band)
    assert len(set(bands)) == len(bands)  # one bond per staleness band
    assert all(STALENESS_BANDS[b][0] >= 7 for b in bands)


def test_demo_skips_bonds_maturing_within_a_year(tiny_store):
    as_of = tiny_store.last_date + timedelta(days=1)
    mat = pd.to_datetime(tiny_store.bonds["maturity"])
    for isin in demo_isins(tiny_store, as_of, 3):
        assert mat[isin] > pd.Timestamp(as_of) + pd.Timedelta(days=365)
