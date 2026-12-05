"""Processed market store and the as-of view through which every model reads market data.

``MarketStore.as_of(d)`` returns a ``MarketView`` that exposes only prints dated before ``d``,
the latest FBIL curve dated before ``d``, and ratings from events dated before ``d``. Feature
builders, the peer index, calibration and explanations all go through it, which makes
look-ahead impossible by construction (tests/test_leakage.py poisons the future to prove it).

Static reference data (NSDL terms, inferred coupon conventions) is not market information and is
shared across dates; the NSDL rating *snapshot* is the one exception and is flagged as such.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from bondval.core.daycount import to_ords

from bondval.core.curve import CurveBook, ParCurve
from bondval.data.ratings import RatingBook, RatingInfo


def _ords(dates) -> np.ndarray:
    return to_ords(dates)


_NO_ROWS = np.zeros(0, dtype=np.intp)


def _as_dates(col) -> list:
    """Column -> datetime.date objects (vectorised; already-converted columns pass through)."""
    if len(col) and isinstance(col.iloc[0], date) and not isinstance(col.iloc[0], datetime):
        return col
    return pd.to_datetime(col).dt.date


class MarketStore:
    def __init__(self, prints: pd.DataFrame, bonds: pd.DataFrame, ratings: RatingBook, curves: CurveBook, dq: dict) -> None:
        p = prints.copy()
        p["date"] = _as_dates(p["date"])
        self.prints = p.sort_values(["date", "isin", "bucket"], kind="stable").reset_index(drop=True)
        self._ords = _ords(self.prints["date"])
        self.bonds = bonds if bonds.index.name == "isin" else bonds.set_index("isin", drop=False)
        self.bonds.index.name = "isin"
        self.ratings = ratings
        self.curves = curves
        self.dq = dq
        self.cache: dict = {}  # derived, date-independent lookup tables (lookups stay strictly before d)

    @property
    def first_date(self) -> date:
        return self.prints["date"].iloc[0]

    @property
    def last_date(self) -> date:
        return self.prints["date"].iloc[-1]

    def n_before(self, d: date) -> int:
        return int(np.searchsorted(self._ords, d.toordinal(), side="left"))

    def as_of(self, d: date) -> MarketView:
        return MarketView(self, d)

    def _index(self, name: str, keys) -> dict:
        """``keys`` is a function of the ISIN array, called only when the index is first built."""
        idx = self.cache.get(name)
        if idx is None:
            k = keys(self.prints["isin"].to_numpy(dtype=object))
            idx = pd.Series(np.arange(len(self.prints))).groupby(np.asarray(k, dtype=object), sort=False).indices
            self.cache[name] = idx
        return idx

    def rows_of(self, isin: str) -> np.ndarray:
        """Positions of this bond's prints in ``prints`` (ascending, so in date order). Built once per store."""
        return self._index("rows_by_isin", lambda isins: isins).get(isin, _NO_ROWS)

    def issuer_rows(self, key: str) -> np.ndarray:
        """Positions of prints of every bond whose ISIN carries issuer code ``key`` (characters 3-6)."""
        return self._index("rows_by_issuer", lambda isins: [i[3:7] for i in isins]).get(key, _NO_ROWS)

    def save(self, out_dir: Path) -> None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        self.prints.to_parquet(out / "prints.parquet", index=False)
        self.bonds.reset_index(drop=True).to_parquet(out / "bonds.parquet", index=False)
        self.ratings.events.to_parquet(out / "rating_events.parquet", index=False)
        self.curves.df.to_parquet(out / "curves.parquet", index=False)
        (out / "dq_report.json").write_text(json.dumps(self.dq, indent=2, default=str), encoding="utf-8")

    @classmethod
    def load(cls, data_dir: Path) -> MarketStore:
        d = Path(data_dir)
        prints = pd.read_parquet(d / "prints.parquet")
        for c in ("date", "settle", "workout"):
            if c in prints.columns:
                prints[c] = _as_dates(prints[c])
        bonds = pd.read_parquet(d / "bonds.parquet").set_index("isin", drop=False)
        events = pd.read_parquet(d / "rating_events.parquet")
        events["rating_date"] = _as_dates(events["rating_date"])
        curves = pd.read_parquet(d / "curves.parquet")
        dq = json.loads((d / "dq_report.json").read_text(encoding="utf-8"))
        return cls(prints, bonds, RatingBook(events, bonds), CurveBook(curves), dq)


@dataclass
class MarketView:
    store: MarketStore
    d: date
    _n: int = field(init=False)

    def __post_init__(self) -> None:
        self._n = self.store.n_before(self.d)

    @property
    def prints(self) -> pd.DataFrame:
        return self.store.prints.iloc[: self._n]

    def prints_of(self, isin: str) -> pd.DataFrame:
        """This bond's prints dated before ``d`` (same rows as filtering ``prints`` by ISIN)."""
        pos = self.store.rows_of(isin)
        return self.store.prints.iloc[pos[pos < self._n]]

    def last_print_of(self, isin: str) -> pd.Series | None:
        """This bond's latest print dated before ``d`` (one row: no DataFrame of its history is built)."""
        pos = self.store.rows_of(isin)
        k = int(np.searchsorted(pos, self._n, side="left")) - 1
        return self.store.prints.iloc[int(pos[k])] if k >= 0 else None

    def issuer_prints(self, key: str) -> pd.DataFrame:
        """Prints before ``d`` of every bond with issuer code ``key``."""
        pos = self.store.issuer_rows(key)
        return self.store.prints.iloc[pos[pos < self._n]]

    @property
    def curve(self) -> ParCurve:
        return self.store.curves.on_or_before(self.d - timedelta(days=1))

    def rating(self, isin: str) -> RatingInfo:
        return self.store.ratings.rating_as_of(isin, self.d)

    def bond(self, isin: str) -> pd.Series | None:
        if isin in self.store.bonds.index:
            return self.store.bonds.loc[isin]
        return None
