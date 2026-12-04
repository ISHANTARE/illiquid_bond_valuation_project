"""The explainable anchor: where a trader would start before any model correction.

For bond b, as of day d, ticket bucket k, with rating bucket rb and tenor bucket tb:
1. own    - b's latest trading day t0 within LOOKBACK_DAYS (730): the bucket-k print of that day if
            there is one, else that day's value-weighted spread across buckets. Rolled forward by
            a credibility-weighted peer move: s_b(t0) + beta(age) * delta_peer(t0 -> d), with
            beta(age) = age / (age + MOVE_TAU_DAYS).
2. issuer - else each sibling bond j (same ISIN issuer key) with a daily print within
            ISSUER_LOOKBACK_DAYS (180) contributes s_j(t_j) + beta(age_j) * delta_peer(rb, tb_j, t_j -> d)
            + [level(rb, tb, d) - level(rb, tb_j, d)] (shift along the peer tenor curve), weighted
            by recency exp(-age * ln2 / ISSUER_HALFLIFE_DAYS).
3. peer   - else the peer index level for (rb, tb) at d.

Why damp the peer move: a daily peer median mixes whichever bonds happened to trade, so its
short-horizon changes are mostly composition noise. On real 2023-26 illiquid prints the full move
made the anchor worse than the bond's last spread unchanged (25.6 -> 26.4 bp MAE at tau=30-like
weights), while beta with tau=120 days improved it (25.6 -> 25.4; 2026: 30.3 -> 29.4).
Why not prefer an older same-bucket print: on real data that picked a staler print 1,651 times.
The ticket-size premium is left to the residual model (features anchor_same_bucket, bucket).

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

LOOKBACK_DAYS = 730  # own prints: old prints still beat the peer level (damped by MOVE_TAU_DAYS)
ISSUER_LOOKBACK_DAYS = 180
ISSUER_HALFLIFE_DAYS = 30.0
MOVE_TAU_DAYS = 120.0
_K = log(2.0) / ISSUER_HALFLIFE_DAYS


def move_weight(age_days):
    return np.asarray(age_days, dtype=float) / (np.asarray(age_days, dtype=float) + MOVE_TAU_DAYS)


@dataclass
class Anchor:
    kind: Literal["own", "issuer", "peer"]
    spread_bp: float
    age_days: int | None
    sources: list[tuple[str, date, str]] = field(default_factory=list)
    move_bp: float = 0.0  # market move / curve shift added to the source spread(s)
    same_bucket: bool | None = None  # own anchor taken from a print in the valued ticket bucket


def daily_spreads(prints: pd.DataFrame) -> pd.DataFrame:
    """One row per (isin, date): value-weighted spread and tenor across buckets."""
    w = prints["value_lakh"].clip(lower=1e-9)
    t = prints[["isin", "date"]].assign(_w=w, _s=w * prints["spread_bp"], _t=w * prints["tenor_years"])
    g = t.groupby(["isin", "date"], sort=True).sum(numeric_only=True).reset_index()
    return pd.DataFrame({"isin": g["isin"], "date": g["date"], "spread_bp": g["_s"] / g["_w"], "tenor_years": g["_t"] / g["_w"]})


def compute_anchor(view: MarketView, peer: PeerIndex, isin: str, bucket: str, tenor_years: float, rb: str) -> Anchor:
    d = view.d
    tb = tenor_bucket(tenor_years)
    p = view.prints
    own_all = p[p["isin"] == isin]
    own = own_all[own_all["date"] >= d - timedelta(days=LOOKBACK_DAYS)]
    if len(own):
        t0 = own["date"].iloc[-1]
        day = own[own["date"] == t0]
        same = day[day["bucket"] == bucket]
        if len(same):
            s, src = float(same["spread_bp"].iloc[-1]), bucket
        else:
            s, src = float(daily_spreads(day)["spread_bp"].iloc[-1]), "day"
        age = (d - t0).days
        move = float(move_weight(age)) * peer.delta(rb, tb, t0, d)
        return Anchor("own", s + move, age, [(isin, t0, src)], move, src == bucket)

    key = isin[3:7]
    recent = p[p["date"] >= d - timedelta(days=ISSUER_LOOKBACK_DAYS)]
    sib = recent[(recent["isin"].str.slice(3, 7) == key) & (recent["isin"] != isin)]
    if len(sib):
        last = daily_spreads(sib).groupby("isin", sort=True).tail(1)
        num = den = raw = 0.0
        ages, sources = [], []
        lvl_tb = peer.level(rb, tb, d)
        for r in last.itertuples(index=False):
            tbj = tenor_bucket(r.tenor_years)
            age = (d - r.date).days
            c = r.spread_bp + float(move_weight(age)) * peer.delta(rb, tbj, r.date, d) + (lvl_tb - peer.level(rb, tbj, d))
            w = exp(-age * _K)
            num += w * c
            raw += w * r.spread_bp
            den += w
            ages.append(age)
            sources.append((r.isin, r.date, "day"))
        return Anchor("issuer", num / den, min(ages), sources, (num - raw) / den, None)

    return Anchor("peer", peer.level(rb, tb, d), None, [], 0.0, None)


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
    move = np.zeros(n)
    same_b = np.full(n, np.nan)
    nsrc = np.zeros(n, dtype=np.int64)

    P = store.prints[["isin", "date", "bucket", "spread_bp", "tenor_years", "value_lakh"]].copy()
    P["ord"] = _ord(P["date"])
    D = daily_spreads(P)
    D["ord"] = _ord(D["date"])

    # own: the bond's latest trading day strictly before d, then that day's same-bucket print if any
    qs = q.sort_values("ord", kind="stable")
    day = pd.merge_asof(qs, D[["isin", "ord", "spread_bp"]].sort_values("ord", kind="stable").rename(columns={"ord": "t_dy", "spread_bp": "s_dy"}),
                        left_on="ord", right_on="t_dy", by="isin", allow_exact_matches=False)
    day = day.merge(P[["isin", "bucket", "ord", "spread_bp"]].rename(columns={"ord": "t_dy", "spread_bp": "s_sb"}), on=["isin", "bucket", "t_dy"], how="left")
    day = day.sort_values("row").reset_index(drop=True)
    m = ((day["ord"] - day["t_dy"]) <= LOOKBACK_DAYS).to_numpy()
    if m.any():
        t0 = day["t_dy"].to_numpy(dtype=float)[m]
        has_sb = day["s_sb"].notna().to_numpy()[m]
        s0 = np.where(has_sb, day["s_sb"].to_numpy(dtype=float)[m], day["s_dy"].to_numpy(dtype=float)[m])
        a = q["ord"].to_numpy()[m] - t0
        d0 = [date.fromordinal(int(x)) for x in t0]
        mv = move_weight(a) * peer.deltas(q["rb"].to_numpy()[m], q["tb"].to_numpy()[m], d0, q["date"].to_numpy()[m])
        bp[m], age[m], move[m], same_b[m] = s0 + mv, a, mv, has_sb.astype(float)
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
            pairs = pairs[(pairs["ord"] - pairs["tj"]) <= ISSUER_LOOKBACK_DAYS].copy()
        if len(pairs):
            tbj = tenor_buckets(pairs["tenj"].to_numpy())
            dj = [date.fromordinal(int(x)) for x in pairs["tj"]]
            dd = pairs["date"].to_numpy()
            rbs = pairs["rb"].to_numpy()
            a = (pairs["ord"] - pairs["tj"]).to_numpy(dtype=float)
            c = (pairs["sj"].to_numpy() + move_weight(a) * peer.deltas(rbs, tbj, dj, dd)
                 + peer.levels(rbs, pairs["tb"].to_numpy(), dd) - peer.levels(rbs, tbj, dd))
            w = np.exp(-a * _K)
            pairs = pairs.assign(_w=w, _a=a, _wc=w * c, _ws=w * pairs["sj"].to_numpy())
            agg = pairs.groupby("row").agg(wc=("_wc", "sum"), ws=("_ws", "sum"), w=("_w", "sum"), a=("_a", "min"), k=("sib", "size"))
            rows = agg.index.to_numpy()
            bp[rows] = (agg["wc"] / agg["w"]).to_numpy()
            move[rows] = ((agg["wc"] - agg["ws"]) / agg["w"]).to_numpy()
            age[rows] = agg["a"].to_numpy()
            kind[rows] = "issuer"
            nsrc[rows] = agg["k"].to_numpy()

    pm = kind == "peer"
    if pm.any():
        bp[pm] = peer.levels(q["rb"].to_numpy()[pm], q["tb"].to_numpy()[pm], q["date"].to_numpy()[pm])

    return pd.DataFrame({"anchor_kind": kind, "anchor_bp": bp, "anchor_age": pd.array(np.where(np.isnan(age), pd.NA, age), dtype="Int64"),
                         "anchor_n_sources": nsrc, "anchor_move_bp": move, "anchor_same_bucket": same_b})
