"""Government (FBIL) par-yield curves.

Interpolation: PCHIP (shape-preserving, so no overshoot between knots); flat extrapolation
outside the quoted tenor range. Curves are annualised par yields as decimals.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator


class NoCurveError(LookupError):
    pass


@dataclass
class ParCurve:
    date: date
    tenors: np.ndarray
    yields: np.ndarray
    _interp: PchipInterpolator = field(init=False, repr=False)

    def __post_init__(self) -> None:
        order = np.argsort(self.tenors)
        self.tenors = np.asarray(self.tenors, dtype=float)[order]
        self.yields = np.asarray(self.yields, dtype=float)[order]
        self._interp = PchipInterpolator(self.tenors, self.yields, extrapolate=False)

    def rate(self, tenor_years):
        t = np.clip(np.asarray(tenor_years, dtype=float), self.tenors[0], self.tenors[-1])
        out = self._interp(t)
        return float(out) if out.ndim == 0 else out


class CurveBook:
    """All daily curves; lookups never use a curve dated after the requested day."""

    def __init__(self, df: pd.DataFrame) -> None:
        df = df.copy()
        df["date"] = pd.to_datetime(df["date"]).dt.date
        self.df = df.sort_values(["date", "tenor_years"]).reset_index(drop=True)
        self.dates: list[date] = sorted(set(self.df["date"]))
        self._ords = np.array([d.toordinal() for d in self.dates], dtype=np.int64)
        self._row_ords = np.array([d.toordinal() for d in self.df["date"]], dtype=np.int64)  # sorted: slice by binary search
        self._tenors = self.df["tenor_years"].to_numpy(dtype=float)
        self._yields = self.df["par_yield"].to_numpy(dtype=float)
        self._cache: dict[date, ParCurve] = {}

    def curve(self, d: date) -> ParCurve:
        c = self._cache.get(d)
        if c is None:
            o = d.toordinal()
            lo, hi = np.searchsorted(self._row_ords, o, side="left"), np.searchsorted(self._row_ords, o, side="right")
            if lo == hi:
                raise KeyError(f"no FBIL curve published on {d}")
            c = ParCurve(d, self._tenors[lo:hi], self._yields[lo:hi])
            self._cache[d] = c
        return c

    def latest_date(self, d: date, max_age_days: int = 7) -> date:
        i = int(np.searchsorted(self._ords, d.toordinal(), side="right")) - 1
        if i < 0 or d.toordinal() - self._ords[i] > max_age_days:
            raise NoCurveError(f"no FBIL curve within {max_age_days} days on/before {d}")
        return self.dates[i]

    def on_or_before(self, d: date, max_age_days: int = 7) -> ParCurve:
        return self.curve(self.latest_date(d, max_age_days))
