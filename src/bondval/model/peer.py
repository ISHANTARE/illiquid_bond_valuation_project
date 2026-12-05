"""Causal peer spread index: "how the market moved for bonds like this one".

Peer group = rating bucket x tenor bucket. For every day with prints, the group's level is the
trade-value-weighted median spread (robust to a single odd print) and its dispersion is the
weighted median absolute deviation. Each series is then smoothed by a time-aware causal EWMA
(half-life in calendar days) over the group's observed days. A lookup "as of d" returns the latest
smoothed value dated strictly before d, falling back from (rating, tenor) to rating-only and then
to the whole market. Adding prints dated on/after d can never change a lookup as of d.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from math import log

import numpy as np
import pandas as pd

from bondval.core.daycount import to_ords

RATING_BUCKETS = ("AAA", "AA", "A", "BBB", "SUBIG", "D", "UNK")
TENOR_EDGES = (0.0, 1.0, 3.0, 5.0, 10.0, float("inf"))
TENOR_LABELS = ("0-1", "1-3", "3-5", "5-10", "10+")
_SUBIG = {"BB+", "BB", "BB-", "B+", "B", "B-", "C"}

Key = tuple[str | None, str | None]


def rating_bucket(grade: str | None) -> str:
    if grade is None or (isinstance(grade, float) and np.isnan(grade)) or grade is pd.NA:
        return "UNK"
    g = str(grade)
    if g == "AAA":
        return "AAA"
    if g == "D":
        return "D"
    if g in _SUBIG:
        return "SUBIG"
    for b in ("BBB", "AA", "A"):
        if g.rstrip("+-") == b:
            return b
    return "UNK"


def tenor_bucket(years: float) -> str:
    i = int(np.searchsorted(TENOR_EDGES, years, side="right")) - 1
    return TENOR_LABELS[min(max(i, 0), len(TENOR_LABELS) - 1)]


def tenor_buckets(years: np.ndarray) -> np.ndarray:
    i = np.clip(np.searchsorted(TENOR_EDGES, years, side="right") - 1, 0, len(TENOR_LABELS) - 1)
    return np.asarray(TENOR_LABELS, dtype=object)[i]


def weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    o = np.argsort(values, kind="stable")
    cw = np.cumsum(weights[o])
    return float(values[o][np.searchsorted(cw, 0.5 * cw[-1], side="left")])


def _daily_weighted_median(df: pd.DataFrame, gid: str, x: str, w: str) -> pd.Series:
    d = df.sort_values([gid, x], kind="stable")
    cw = d.groupby(gid, sort=False)[w].cumsum()
    tot = d.groupby(gid, sort=False)[w].transform("sum")
    return d[cw.to_numpy() >= 0.5 * tot.to_numpy()].groupby(gid, sort=True)[x].first()


def _ewma(ords: np.ndarray, x: np.ndarray, halflife: float) -> np.ndarray:
    out = np.empty_like(x)
    out[0] = x[0]
    k = log(2.0) / halflife
    for i in range(1, len(x)):
        a = 1.0 - np.exp(-k * (ords[i] - ords[i - 1]))
        out[i] = out[i - 1] + a * (x[i] - out[i - 1])
    return out


@dataclass
class _Series:
    ords: np.ndarray
    level: np.ndarray
    disp: np.ndarray
    n: np.ndarray


@dataclass
class PeerIndex:
    halflife_days: float
    series: dict[Key, _Series] = field(default_factory=dict)

    @classmethod
    def build(cls, prints_with_grade: pd.DataFrame, halflife_days: float = 10.0) -> PeerIndex:
        p = prints_with_grade
        base = pd.DataFrame(
            {
                "ord": to_ords(p["date"]),
                "rb": p["rating_bucket"].astype(str).to_numpy(),
                "tb": p["tenor_bucket"].astype(str).to_numpy(),
                "s": p["spread_bp"].to_numpy(dtype=float),
                "w": np.clip(p["value_lakh"].to_numpy(dtype=float), 1e-9, None),
            }
        )
        idx = cls(halflife_days)
        for level_cols in (["rb", "tb"], ["rb"], []):
            df = base.copy()
            if "tb" not in level_cols:
                df["tb"] = None
            if "rb" not in level_cols:
                df["rb"] = None
            keys = level_cols + ["ord"]
            df["gid"] = df.groupby(keys, sort=True, dropna=False).ngroup() if level_cols else df.groupby("ord", sort=True).ngroup()
            med = _daily_weighted_median(df, "gid", "s", "w")
            df["dev"] = np.abs(df["s"].to_numpy() - med.reindex(df["gid"]).to_numpy())
            mad = _daily_weighted_median(df, "gid", "dev", "w")
            meta = df.groupby("gid", sort=True).agg(rb=("rb", "first"), tb=("tb", "first"), ord=("ord", "first"), n=("s", "size"))
            meta["med"], meta["mad"] = med, mad
            for (rb, tb), g in meta.groupby(["rb", "tb"], dropna=False, sort=True):
                g = g.sort_values("ord")
                ords = g["ord"].to_numpy()
                key = (None if pd.isna(rb) else rb, None if pd.isna(tb) else tb)
                idx.series[key] = _Series(ords, _ewma(ords, g["med"].to_numpy(float), halflife_days), _ewma(ords, g["mad"].to_numpy(float), halflife_days), g["n"].to_numpy())
        return idx

    @staticmethod
    def _chain(rb: str | None, tb: str | None) -> list[Key]:
        chain: list[Key] = []
        if rb is not None and tb is not None:
            chain.append((rb, tb))
        if rb is not None:
            chain.append((rb, None))
        chain.append((None, None))
        return chain

    def _at(self, key: Key, ord_: int, what: str = "level") -> float:
        s = self.series.get(key)
        if s is None:
            return float("nan")
        i = int(np.searchsorted(s.ords, ord_, side="left")) - 1
        return float(getattr(s, what)[i]) if i >= 0 else float("nan")

    def _lookup(self, rb, tb, d: date, what: str) -> float:
        for key in self._chain(rb, tb):
            v = self._at(key, d.toordinal(), what)
            if not np.isnan(v):
                return v
        return float("nan")

    def level(self, rb: str | None, tb: str | None, d: date) -> float:
        return self._lookup(rb, tb, d, "level")

    def dispersion(self, rb: str | None, tb: str | None, d: date) -> float:
        return self._lookup(rb, tb, d, "disp")

    def delta(self, rb: str | None, tb: str | None, d0: date, d1: date) -> float:
        """Level change from d0 to d1, both read from the most specific group known at d0."""
        for key in self._chain(rb, tb):
            v0 = self._at(key, d0.toordinal())
            if not np.isnan(v0):
                return self._at(key, d1.toordinal()) - v0
        return 0.0

    # ---- vectorised forms (backtest) ----
    def _vec(self, rbs, tbs, ords: np.ndarray, what: str) -> tuple[np.ndarray, np.ndarray]:
        """Values and the chain depth used (0 = (rb,tb), 1 = rb only, 2 = global, -1 = none)."""
        n = len(ords)
        out = np.full(n, np.nan)
        depth = np.full(n, -1, dtype=np.int8)
        rbs = np.asarray(rbs, dtype=object)
        tbs = np.asarray(tbs, dtype=object)
        for lvl, (use_rb, use_tb) in enumerate(((True, True), (True, False), (False, False))):
            todo = np.isnan(out)
            if not todo.any():
                break
            q = pd.DataFrame({"rb": rbs[todo] if use_rb else None, "tb": tbs[todo] if use_tb else None, "ord": ords[todo], "pos": np.flatnonzero(todo)})
            for (rb, tb), g in q.groupby(["rb", "tb"], dropna=False, sort=False):
                key = (None if pd.isna(rb) else rb, None if pd.isna(tb) else tb)
                s = self.series.get(key)
                if s is None:
                    continue
                i = np.searchsorted(s.ords, g["ord"].to_numpy(), side="left") - 1
                ok = i >= 0
                pos = g["pos"].to_numpy()[ok]
                out[pos] = getattr(s, what)[i[ok]]
                depth[pos] = lvl
        return out, depth

    def levels(self, rbs, tbs, dates) -> np.ndarray:
        return self._vec(rbs, tbs, _ords(dates), "level")[0]

    def dispersions(self, rbs, tbs, dates) -> np.ndarray:
        return self._vec(rbs, tbs, _ords(dates), "disp")[0]

    def deltas(self, rbs, tbs, d0s, d1s) -> np.ndarray:
        return self.deltas_ords(rbs, tbs, _ords(d0s), _ords(d1s))

    def deltas_ords(self, rbs, tbs, o0: np.ndarray, o1: np.ndarray) -> np.ndarray:
        """``deltas`` with dates given as proleptic ordinals."""
        v0, depth = self._vec(rbs, tbs, o0, "level")
        out = np.zeros(len(o0))
        rbs = np.asarray(rbs, dtype=object)
        tbs = np.asarray(tbs, dtype=object)
        for lvl, (use_rb, use_tb) in enumerate(((True, True), (True, False), (False, False))):
            m = depth == lvl
            if not m.any():
                continue
            q = pd.DataFrame({"rb": rbs[m] if use_rb else None, "tb": tbs[m] if use_tb else None, "ord": o1[m], "pos": np.flatnonzero(m)})
            for (rb, tb), g in q.groupby(["rb", "tb"], dropna=False, sort=False):
                s = self.series[(None if pd.isna(rb) else rb, None if pd.isna(tb) else tb)]
                i = np.searchsorted(s.ords, g["ord"].to_numpy(), side="left") - 1
                pos = g["pos"].to_numpy()
                out[pos] = s.level[i] - v0[pos]
        return out


def _ords(dates) -> np.ndarray:
    return to_ords(dates)


def peer_inputs(store) -> pd.DataFrame:
    """Store prints with point-in-time rating bucket (as of the print date) and tenor bucket."""
    p = store.prints
    r = store.ratings.ratings_as_of(p[["isin", "date"]])
    return pd.DataFrame(
        {
            "date": p["date"].to_numpy(),
            "rating_bucket": [rating_bucket(g) for g in r["grade"].to_numpy(dtype=object)],
            "tenor_bucket": tenor_buckets(p["tenor_years"].to_numpy(dtype=float)),
            "spread_bp": p["spread_bp"].to_numpy(dtype=float),
            "value_lakh": p["value_lakh"].to_numpy(dtype=float),
        }
    )
