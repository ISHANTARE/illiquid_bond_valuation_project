"""Pick demo bonds from the data itself, so the one-command run works on any date range.

One bond per staleness band (idle 7-30 days, 30-180 days, 180-730 days before ``as_of``): the most
traded bond in that band that NSDL lists as active, whose conventions reconcile with NSE and which has more than a
year left.
These are the bonds the engine exists for, unlike bonds that traded yesterday.
"""

from __future__ import annotations

from datetime import date

import pandas as pd

from bondval.data.conventions import USABLE
from bondval.data.store import MarketStore

STALENESS_BANDS = ((7, 30), (30, 180), (180, 730))


def demo_isins(store: MarketStore, as_of: date, n: int = 3) -> list[str]:
    p = store.prints
    past = p[p["date"] < as_of]
    if past.empty:
        return []
    g = past.groupby("isin").agg(last=("date", "max"), n=("date", "size"))
    g["idle"] = (pd.Timestamp(as_of) - pd.to_datetime(g["last"])).dt.days
    b = store.bonds
    ok = b.index[b["conv_status"].isin(["ok"]) & b["status"].eq("Active").fillna(False).astype(bool)
                 & (pd.to_datetime(b["maturity"]) > pd.Timestamp(as_of) + pd.Timedelta(days=365))
                 & ~b["perpetual"].fillna(False).astype(bool)]
    g = g[g.index.isin(ok)]
    out: list[str] = []
    for lo, hi in STALENESS_BANDS[:n]:
        band = g[(g["idle"] >= lo) & (g["idle"] < hi)]
        if len(band):
            out.append(str(band.sort_values(["n", "last"], ascending=False).index[0]))
    return out
