"""Calendar helpers. All day counts in this project are actual days; years are days / 365."""

from __future__ import annotations

import calendar
from datetime import date, timedelta


def add_months(d: date, n: int) -> date:
    """Shift ``d`` by ``n`` calendar months, clamping the day to the target month's end."""
    m = d.month - 1 + n
    y, m = d.year + m // 12, m % 12 + 1
    return date(y, m, min(d.day, calendar.monthrange(y, m)[1]))


def days_between(d0: date, d1: date) -> int:
    return (d1 - d0).days


def next_weekday(d: date) -> date:
    """Settlement convention for a valuation: the next weekday after ``d`` (holidays ignored)."""
    d = d + timedelta(days=1)
    while d.weekday() >= 5:
        d += timedelta(days=1)
    return d


_EPOCH_ORDINAL = date(1970, 1, 1).toordinal()


def to_ords(dates) -> "np.ndarray":
    """Proleptic Gregorian ordinals (as ``date.toordinal()``) for any sequence of dates, vectorised."""
    import numpy as np
    import pandas as pd

    if len(dates) == 0:
        return np.zeros(0, dtype=np.int64)
    days = pd.to_datetime(pd.Series(dates).to_numpy() if not isinstance(dates, pd.Series) else dates).to_numpy().astype("datetime64[D]")
    return days.astype(np.int64) + _EPOCH_ORDINAL
