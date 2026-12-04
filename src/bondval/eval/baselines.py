"""Baselines a desk would use without a model (all strictly as-of):

1. last price          - the bond's last traded (value-weighted daily) clean price, unchanged;
2. last spread         - the bond's last daily spread carried forward, on today's curve;
3. peer median spread  - the causal peer index level for the bond's rating x tenor group.
"""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from bondval.core.daycount import to_ords

from bondval.data.store import MarketView
from bondval.model.peer import PeerIndex


def _last_day(view: MarketView, isin: str) -> pd.DataFrame:
    p = view.prints
    own = p[p["isin"] == isin]
    return own[own["date"] == own["date"].iloc[-1]] if len(own) else own


def last_price(view: MarketView, isin: str) -> float:
    d = _last_day(view, isin)
    return float(np.average(d["price"], weights=d["value_lakh"].clip(lower=1e-9))) if len(d) else float("nan")


def last_spread(view: MarketView, isin: str) -> float:
    d = _last_day(view, isin)
    return float(np.average(d["spread_bp"], weights=d["value_lakh"].clip(lower=1e-9))) if len(d) else float("nan")


def peer_median(peer: PeerIndex, rb: str, tb: str, d: date) -> float:
    return peer.level(rb, tb, d)


def last_daily(prints: pd.DataFrame, isins: np.ndarray, ords: np.ndarray) -> pd.DataFrame:
    """Batch form of the first two baselines: for each (isin, ord) the bond's last daily print strictly
    before it. Columns: t_last (ordinal), s_last (spread bp), p_last (clean price); row-aligned."""
    w = prints["value_lakh"].clip(lower=1e-9)
    t = pd.DataFrame({"isin": prints["isin"].to_numpy(), "ord": to_ords(prints["date"]),
                      "_w": w.to_numpy(), "_s": (w * prints["spread_bp"]).to_numpy(), "_p": (w * prints["price"]).to_numpy()})
    g = t.groupby(["isin", "ord"], sort=True).sum().reset_index()
    D = pd.DataFrame({"isin": g["isin"], "t_last": g["ord"], "s_last": g["_s"] / g["_w"], "p_last": g["_p"] / g["_w"]}).sort_values("t_last", kind="stable")
    q = pd.DataFrame({"isin": isins, "ord": ords, "row": np.arange(len(ords))}).sort_values("ord", kind="stable")
    m = pd.merge_asof(q, D, left_on="ord", right_on="t_last", by="isin", allow_exact_matches=False)
    return m.sort_values("row")[["t_last", "s_last", "p_last"]].reset_index(drop=True)
