"""Conformalized quantile regression (CQR), Mondrian by rating bucket x staleness x ticket bucket, plus ACI.

Calibration (Romano et al., 2019): for a central interval [q_lo, q_hi] with miscoverage alpha the
conformity score of a calibration point is ``max(q_lo - r, r - q_hi)``; the interval is widened by
``Qhat = the ceil((n+1)(1-alpha))-th smallest score``. Under exchangeability between calibration
and test points this gives coverage >= 1 - alpha. Mondrian CQR does this separately inside each
group so each group gets its own guarantee. Groups are rating x staleness x ticket bucket (retail
prints are much noisier than institutional ones, so pooling them under-covers retail); groups with
fewer than MIN_GROUP calibration points fall back to staleness x ticket bucket, then rating x
staleness, then staleness (stale bonds share an error scale whatever their rating), then rating,
then the whole calibration set (flagged on the output).

Adaptive Conformal Inference (Gibbs & Candes, 2021) adjusts alpha online from realised misses,
which keeps long-run coverage near target when the market drifts (exchangeability breaks).
For finite n with very small alpha the order statistic is clipped at the largest score rather
than returning an infinite interval.
"""

from __future__ import annotations

import json
from math import ceil
from pathlib import Path

import numpy as np
import pandas as pd

LEVELS = {0.90: (0, 6), 0.80: (1, 5), 0.50: (2, 4)}  # indices into gbm.QUANTILES
MEDIAN = 3
STALENESS_EDGES = (0, 7, 30, 90, float("inf"))
STALENESS_LABELS = ("0-7", "7-30", "30-90", "90+")
MIN_GROUP = 200


def staleness_bucket(age: int | None) -> str:
    if age is None or (isinstance(age, float) and np.isnan(age)) or age is pd.NA:
        return "none"
    i = int(np.searchsorted(STALENESS_EDGES, age, side="right")) - 1
    return STALENESS_LABELS[min(max(i, 0), len(STALENESS_LABELS) - 1)]


def staleness_buckets(ages) -> np.ndarray:
    """Vectorised ``staleness_bucket`` (NaN/NA -> "none")."""
    a = pd.array(ages, dtype="Float64").to_numpy(dtype=float, na_value=np.nan)
    i = np.clip(np.searchsorted(STALENESS_EDGES, np.nan_to_num(a, nan=0.0), side="right") - 1, 0, len(STALENESS_LABELS) - 1)
    return np.where(np.isnan(a), "none", np.asarray(STALENESS_LABELS, dtype=object)[i]).astype(object)


def _qhat(sorted_scores: np.ndarray, alpha: float) -> float:
    n = len(sorted_scores)
    k = min(n, max(1, ceil((n + 1) * (1.0 - alpha))))
    return float(sorted_scores[k - 1])


class MondrianCQR:
    def __init__(self) -> None:
        self.scores: dict[tuple[float, tuple], np.ndarray] = {}

    @staticmethod
    def _keys(groups: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        tb = groups["ticket_bucket"].astype(str).to_numpy() if "ticket_bucket" in groups else np.full(len(groups), "", dtype=object)
        return groups["rating_bucket"].astype(str).to_numpy(), groups["staleness"].astype(str).to_numpy(), tb

    def fit(self, q_cal: np.ndarray, r_cal: np.ndarray, groups: pd.DataFrame) -> None:
        rb, st, tb = self._keys(groups)
        self.scores = {}
        r_cal = np.asarray(r_cal, dtype=float)
        for lvl, (lo, hi) in LEVELS.items():
            s = np.maximum(q_cal[:, lo] - r_cal, r_cal - q_cal[:, hi])
            self.scores[(lvl, ("all",))] = np.sort(s)
            df = pd.DataFrame({"rb": rb, "st": st, "tb": tb, "s": s})
            for (k1, k2), g in df[df["tb"] != ""].groupby(["st", "tb"]):
                if len(g) >= MIN_GROUP:
                    self.scores[(lvl, ("st", k1, k2))] = np.sort(g["s"].to_numpy())
            for (k1, k2, k3), g in df[df["tb"] != ""].groupby(["rb", "st", "tb"]):
                if len(g) >= MIN_GROUP:
                    self.scores[(lvl, ("gt", k1, k2, k3))] = np.sort(g["s"].to_numpy())
            for k, g in df.groupby("rb"):
                if len(g) >= MIN_GROUP:
                    self.scores[(lvl, ("r", k))] = np.sort(g["s"].to_numpy())
            for k, g in df.groupby("st"):
                if len(g) >= MIN_GROUP:
                    self.scores[(lvl, ("s", k))] = np.sort(g["s"].to_numpy())
            for (k1, k2), g in df.groupby(["rb", "st"]):
                if len(g) >= MIN_GROUP:
                    self.scores[(lvl, ("g", k1, k2))] = np.sort(g["s"].to_numpy())

    def _resolve(self, lvl: float, rb: str, st: str, tb: str = "") -> tuple[tuple, str]:
        for key, flag in ((("gt", rb, st, tb), "cqr:group+ticket"), (("st", st, tb), "cqr:staleness+ticket"), (("g", rb, st), "cqr:group"),
                          (("s", st), "cqr:staleness"), (("r", rb), "cqr:rating"), (("all",), "cqr:global")):
            if (lvl, key) in self.scores:
                return key, flag
        raise RuntimeError("MondrianCQR is not fitted")

    def apply(self, q: np.ndarray, groups: pd.DataFrame, alphas: dict[float, float] | None = None) -> tuple[np.ndarray, list[str]]:
        """Widened, nested quantiles and the per-row fallback flag (of the 90% level)."""
        rb, st, tb = self._keys(groups)
        out = np.array(q, dtype=float, copy=True)
        med = out[:, MEDIAN].copy()
        flags: list[str] = []
        cache: dict[tuple, float] = {}
        for i in range(len(out)):
            for lvl, (lo, hi) in LEVELS.items():
                key, flag = self._resolve(lvl, rb[i], st[i], tb[i])
                a = (alphas or {}).get(lvl, 1.0 - lvl)
                ck = (lvl, key, a)
                if ck not in cache:
                    cache[ck] = _qhat(self.scores[(lvl, key)], a)
                qh = cache[ck]
                out[i, lo] = min(q[i, lo] - qh, med[i])
                out[i, hi] = max(q[i, hi] + qh, med[i])
                if lvl == 0.90:
                    flags.append(flag)
        out = np.sort(out, axis=1)  # nesting 90 ⊇ 80 ⊇ 50 ⊇ median; median stays at index 3
        return out, flags

    def save(self, path: Path) -> None:
        data = {json.dumps([lvl, list(key)]): s.tolist() for (lvl, key), s in self.scores.items()}
        Path(path).write_text(json.dumps(data), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> MondrianCQR:
        m = cls()
        for k, s in json.loads(Path(path).read_text(encoding="utf-8")).items():
            lvl, key = json.loads(k)
            m.scores[(float(lvl), tuple(key))] = np.asarray(s, dtype=float)
        return m


class AdaptiveAlpha:
    """alpha_{t+1} = alpha_t + gamma * (alpha_target - miss_t), clipped to [0.001, 0.5]."""

    def __init__(self, target: float, gamma: float = 0.005) -> None:
        self.target_alpha = 1.0 - target
        self.gamma = gamma
        self._alpha = self.target_alpha

    @property
    def alpha(self) -> float:
        return self._alpha

    def update(self, covered: bool) -> None:
        self._alpha = float(np.clip(self._alpha + self.gamma * (self.target_alpha - (0.0 if covered else 1.0)), 0.001, 0.5))


SERVE_TRAIL_DAYS = 20  # about a month of trading days


def served_alphas(paths: dict[float, list[float]], trail: int = SERVE_TRAIL_DAYS) -> dict[float, float]:
    """Miscoverage to serve per band, from each band's end-of-day online ACI alphas: the mean of the last
    ``trail`` days, never above nominal (a recent run of over-coverage must not narrow the served band below
    plain CQR). The last raw ACI state is not served: it swings with the last few days' outcomes and only
    the online feedback loop, which serving doesn't run, keeps it calibrated."""
    out = {}
    for lvl in LEVELS:
        hist = list(paths.get(lvl, []))[-trail:]
        nominal = 1.0 - lvl
        out[lvl] = min(nominal, float(np.mean(hist))) if hist else nominal
    return out
