"""Point, interval and distribution metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd

from bondval.model.gbm import QUANTILES


def mae(err: np.ndarray) -> float:
    e = np.asarray(err, dtype=float)
    e = e[np.isfinite(e)]
    return float(np.mean(np.abs(e))) if len(e) else float("nan")


def rmse(err: np.ndarray) -> float:
    e = np.asarray(err, dtype=float)
    e = e[np.isfinite(e)]
    return float(np.sqrt(np.mean(e**2))) if len(e) else float("nan")


def coverage(lo: np.ndarray, hi: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean((lo <= y) & (y <= hi)))


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion k/n."""
    if n == 0:
        return 0.0, 1.0
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return float(centre - half), float(centre + half)


def pinball(q: np.ndarray, y: np.ndarray, tau: float) -> float:
    d = np.asarray(y, dtype=float) - np.asarray(q, dtype=float)
    return float(np.mean(np.maximum(tau * d, (tau - 1) * d)))


def crps_from_quantiles(Q: np.ndarray, y: np.ndarray) -> float:
    """CRPS approximated as 2 x the mean pinball loss over the forecast quantile levels."""
    return float(2.0 * np.mean([pinball(Q[:, j], y, tau) for j, tau in enumerate(QUANTILES)]))


def pit_values(Q: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Probability integral transform from the piecewise-linear CDF through the quantiles
    (0 below the lowest forecast quantile, 1 above the highest)."""
    levels = np.asarray(QUANTILES)
    return np.array([np.interp(yi, qi, levels, left=0.0, right=1.0) for qi, yi in zip(Q, y)])


def day_bootstrap(days: np.ndarray, values: np.ndarray, B: int = 1000, seed: int = 0) -> tuple[float, float]:
    """95% CI of the mean of ``values`` resampling whole days (prints on one day share market moves,
    so treating them as independent understates uncertainty)."""
    d = pd.Series(np.asarray(values, dtype=float)).groupby(np.asarray(days)).agg(["sum", "count"])
    s, n = d["sum"].to_numpy(), d["count"].to_numpy()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(s), size=(B, len(s)))
    means = s[idx].sum(axis=1) / n[idx].sum(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))
