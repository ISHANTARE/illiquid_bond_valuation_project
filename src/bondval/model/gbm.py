"""LightGBM residual models: one L1 point model plus seven quantile models.

All models predict ``realised spread - anchor spread`` in basis points. Training is deterministic
(``deterministic=True``, fixed seed and thread count): same data -> bit-identical predictions.
Quantile crossing is removed by sorting each row (monotone rearrangement).
"""

from __future__ import annotations

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

QUANTILES = (0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95)
BASE_PARAMS = dict(
    num_leaves=63, learning_rate=0.05, min_data_in_leaf=200, feature_fraction=0.9, bagging_fraction=0.8, bagging_freq=1,
    deterministic=True, force_row_wise=True, num_threads=4, seed=7, verbose=-1,
)
N_ESTIMATORS, N_ESTIMATORS_FAST = 400, 150


class GbmBundle:
    def __init__(self) -> None:
        self.point: lgb.Booster | None = None
        self.quantile: list[lgb.Booster] = []
        self.feature_names: list[str] = []

    def fit(self, X: pd.DataFrame, y_resid: np.ndarray, fast: bool = False) -> None:
        rounds = N_ESTIMATORS_FAST if fast else N_ESTIMATORS
        self.feature_names = list(X.columns)
        ds = lgb.Dataset(X, label=np.asarray(y_resid, dtype=float), free_raw_data=False)
        self.point = lgb.train({**BASE_PARAMS, "objective": "l1"}, ds, num_boost_round=rounds)
        self.quantile = [lgb.train({**BASE_PARAMS, "objective": "quantile", "alpha": a}, ds, num_boost_round=rounds) for a in QUANTILES]

    def predict_point(self, X: pd.DataFrame) -> np.ndarray:
        return self.point.predict(X[self.feature_names])

    def predict_quantiles(self, X: pd.DataFrame) -> np.ndarray:
        Q = np.column_stack([m.predict(X[self.feature_names]) for m in self.quantile])
        return np.sort(Q, axis=1)

    def contributions(self, X: pd.DataFrame) -> np.ndarray:
        """Per-feature SHAP-style contributions of the point model (last column = bias)."""
        return np.asarray(self.point.predict(X[self.feature_names], pred_contrib=True))

    def save(self, path: Path) -> None:
        p = Path(path)
        p.mkdir(parents=True, exist_ok=True)
        self.point.save_model(str(p / "point.txt"))
        for a, m in zip(QUANTILES, self.quantile):
            m.save_model(str(p / f"q{a:.2f}.txt"))
        (p / "meta.json").write_text(json.dumps({"features": self.feature_names, "quantiles": QUANTILES}), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> GbmBundle:
        p = Path(path)
        b = cls()
        b.feature_names = json.loads((p / "meta.json").read_text(encoding="utf-8"))["features"]
        b.point = lgb.Booster(model_file=str(p / "point.txt"))
        b.quantile = [lgb.Booster(model_file=str(p / f"q{a:.2f}.txt")) for a in QUANTILES]
        return b
