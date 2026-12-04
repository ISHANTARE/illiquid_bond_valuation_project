"""The explainable anchor: where a trader would start before any model correction.

For bond b, as of day d, ticket bucket k, with rating bucket rb and tenor bucket tb:
1. own    - b's latest print within LOOKBACK_DAYS (same bucket preferred, else b's daily
            value-weighted spread across buckets), rolled forward by the peer group's move:
            s_b(t0) + delta_peer(t0 -> d).
2. issuer - else each sibling bond j (same ISIN issuer key) with a daily print within the
            lookback contributes s_j(t_j) + delta_peer(rb, tb_j, t_j -> d) + [level(rb, tb, d) -
            level(rb, tb_j, d)] (move to today, then shift along the peer tenor curve), weighted
            by recency exp(-age * ln2 / ISSUER_HALFLIFE_DAYS).
3. peer   - else the peer index level for (rb, tb) at d.

``compute_anchor`` (scalar, reads a MarketView) and ``compute_anchors`` (batch, for the backtest)
implement the same rules and are tested equal.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta
from math import exp, log
from typing import Literal

import numpy as np
import pandas as pd

from bondval.data.store import MarketStore, MarketView
from bondval.model.peer import PeerIndex, tenor_bucket, tenor_buckets

LOOKBACK_DAYS = 180
ISSUER_HALFLIFE_DAYS = 30.0
_K = log(2.0) / ISSUER_HALFLIFE_DAYS


@dataclass
class Anchor:
    kind: Literal["own", "issuer", "peer"]
    spread_bp: float
    age_days: int | None
    sources: list[tuple[str, date, str]] = field(default_factory=list)


def daily_spreads(prints: pd.DataFrame) -> pd.DataFrame:
    """One row per (isin, date): value-weighted spread and tenor across buckets."""
    w = prints["value_lakh"].clip(lower=1e-9)
    t = prints[["isin", "date"]].assign(_w=w, _s=w * prints["spread_bp"], _t=w * prints["tenor_years"])
    g = t.groupby(["isin", "date"], sort=True).sum(numeric_only=True).reset_index()
    return pd.DataFrame({"isin": g["isin"], "date": g["date"], "spread_bp": g["_s"] / g["_w"], "tenor_years": g["_t"] / g["_w"]})


def compute_anchor(view: MarketView, peer: PeerIndex, isin: str, bucket: str, tenor_years: float, rb: str) -> Anchor:
    d = view.d
    tb = tenor_bucket(tenor_years)
    lo = d - timedelta(days=LOOKBACK_DAYS)
    p = view.prints
    recent = p[(p["date"] >= lo)]

    own = recent[recent["isin"] == isin]
    if len(own):
        same = own[own["bucket"] == bucket]
        if len(same):
            r = same.iloc[-1]
            t0, s, src_bucket = r["date"], float(r["spread_bp"]), bucket
        else:
            day = daily_spreads(own).iloc[-1]
            t0, s, src_bucket = day["date"], float(day["spread_bp"]), "day"
        return Anchor("own", s + peer.delta(rb, tb, t0, d), (d - t0).days, [(isin, t0, src_bucket)])

    key = isin[3:7]
    sib = recent[(recent["isin"].str.slice(3, 7) == key) & (recent["isin"] != isin)]
    if len(sib):
        last = daily_spreads(sib).groupby("isin", sort=True).tail(1)
        num = den = 0.0
        ages, sources = [], []
        lvl_tb = peer.level(rb, tb, d)
        for r in last.itertuples(index=False):
            tbj = tenor_bucket(r.tenor_years)
            c = r.spread_bp + peer.delta(rb, tbj, r.date, d) + (lvl_tb - peer.level(rb, tbj, d))
            age = (d - r.date).days
            w = exp(-age * _K)
            num += w * c
            den += w
            ages.append(age)
            sources.append((r.isin, r.date, "day"))
        return Anchor("issuer", num / den, min(ages), sources)

    return Anchor("peer", peer.level(rb, tb, d), None, [])


def _ord(dates) -> np.ndarray:
    return np.fromiter((pd.Timestamp(x).toordinal() for x in dates), dtype=np.int64, count=len(dates))


def compute_anchors(store: MarketStore, peer: PeerIndex, queries: pd.DataFrame) -> pd.DataFrame:
    """Batch anchors for ``queries[isin, date, bucket, tenor_years, rb]``; row-aligned output."""
    n = len(queries)
    q = pd.DataFrame(
        {
            "isin": queries["isin"].astype(str).to_numpy(),
            "ord": _ord(queries["date"]),
            "date": [pd.Timestamp(x).date() for x in queries["date"]],
            "bucket": queries["bucket"].astype(str).to_numpy(),
            "tenor": queries["tenor_years"].to_numpy(dtype=float),
            "rb": queries["rb"].astype(str).to_numpy(),
            "row": np.arange(n),
        }
    )
    q["tb"] = tenor_buckets(q["tenor"].to_numpy())
    kind = np.full(n, "peer", dtype=object)
    bp = np.full(n, np.nan)
    age = np.full(n, np.nan)
    nsrc = np.zeros(n, dtype=np.int64)

    P = store.prints[["isin", "date", "bucket", "spread_bp", "tenor_years", "value_lakh"]].copy()
    P["ord"] = _ord(P["date"])
    D = daily_spreads(P)
    D["ord"] = _ord(D["date"])

    qs = q.sort_values("ord", kind="stable")
    same = pd.merge_asof(qs, P[["isin", "bucket", "ord", "spread_bp"]].sort_values("ord", kind="stable").rename(columns={"ord": "t_sb", "spread_bp": "s_sb"}),
                         left_on="ord", right_on="t_sb", by=["isin", "bucket"], allow_exact_matches=False)
    day = pd.merge_asof(qs, D[["isin", "ord", "spread_bp"]].sort_values("ord", kind="stable").rename(columns={"ord": "t_dy", "spread_bp": "s_dy"}),
                        left_on="ord", right_on="t_dy", by="isin", allow_exact_matches=False)
    own = same[["row", "ord", "t_sb", "s_sb"]].merge(day[["row", "t_dy", "s_dy"]], on="row").sort_values("row").reset_index(drop=True)
    sb_ok = (own["ord"] - own["t_sb"] <= LOOKBACK_DAYS).to_numpy()
    dy_ok = (own["ord"] - own["t_dy"] <= LOOKBACK_DAYS).to_numpy()
    t0 = np.where(sb_ok, own["t_sb"], np.where(dy_ok, own["t_dy"], np.nan))
    s0 = np.where(sb_ok, own["s_sb"], np.where(dy_ok, own["s_dy"], np.nan))
    m = sb_ok | dy_ok
    if m.any():
        d0 = [date.fromordinal(int(x)) for x in t0[m]]
        bp[m] = s0[m] + peer.deltas(q["rb"].to_numpy()[m], q["tb"].to_numpy()[m], d0, q["date"].to_numpy()[m])
        age[m] = q["ord"].to_numpy()[m] - t0[m]
        kind[m] = "own"
        nsrc[m] = 1

    # issuer: explode remaining queries over siblings that have any print
    rest = q[~m].copy()
    if len(rest):
        rest["key"] = rest["isin"].str.slice(3, 7)
        sibs = pd.DataFrame({"sib": D["isin"].unique()})
        sibs["key"] = sibs["sib"].str.slice(3, 7)
        pairs = rest.merge(sibs, on="key")
        pairs = pairs[pairs["sib"] != pairs["isin"]]
        if len(pairs):
            pairs = pd.merge_asof(pairs.sort_values("ord", kind="stable"),
                                  D[["isin", "ord", "spread_bp", "tenor_years"]].rename(columns={"isin": "sib", "ord": "tj", "spread_bp": "sj", "tenor_years": "tenj"}).sort_values("tj", kind="stable"),
                                  left_on="ord", right_on="tj", by="sib", allow_exact_matches=False)
            pairs = pairs[(pairs["ord"] - pairs["tj"]) <= LOOKBACK_DAYS].copy()
        if len(pairs):
            tbj = tenor_buckets(pairs["tenj"].to_numpy())
            dj = [date.fromordinal(int(x)) for x in pairs["tj"]]
            dd = pairs["date"].to_numpy()
            rbs = pairs["rb"].to_numpy()
            c = (pairs["sj"].to_numpy() + peer.deltas(rbs, tbj, dj, dd)
                 + peer.levels(rbs, pairs["tb"].to_numpy(), dd) - peer.levels(rbs, tbj, dd))
            a = (pairs["ord"] - pairs["tj"]).to_numpy(dtype=float)
            pairs = pairs.assign(_w=np.exp(-a * _K), _a=a)
            pairs["_wc"] = pairs["_w"] * c
            agg = pairs.groupby("row").agg(wc=("_wc", "sum"), w=("_w", "sum"), a=("_a", "min"), k=("sib", "size"))
            rows = agg.index.to_numpy()
            bp[rows] = (agg["wc"] / agg["w"]).to_numpy()
            age[rows] = agg["a"].to_numpy()
            kind[rows] = "issuer"
            nsrc[rows] = agg["k"].to_numpy()

    pm = kind == "peer"
    if pm.any():
        bp[pm] = peer.levels(q["rb"].to_numpy()[pm], q["tb"].to_numpy()[pm], q["date"].to_numpy()[pm])

    return pd.DataFrame({"anchor_kind": kind, "anchor_bp": bp, "anchor_age": pd.array(np.where(np.isnan(age), pd.NA, age), dtype="Int64"), "anchor_n_sources": nsrc})
