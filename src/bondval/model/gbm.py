"""LightGBM residual models: one L1 point model plus seven quantile models.

All models predict ``realised spread - anchor spread`` in basis points. Training is deterministic
(``deterministic=True``, fixed seed and thread count): same data -> bit-identical predictions.
Quantile crossing is removed by sorting each row (monotone rearrangement).
"""

from __future__ import annotations

import json
import os
from concurrent.futures import ThreadPoolExecutor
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
        """Train the point and quantile models. They are independent, so on machines with spare cores
        several train at once; each keeps ``num_threads`` and its own Dataset, so the models are
        bit-identical to training them one after another."""
        rounds = N_ESTIMATORS_FAST if fast else N_ESTIMATORS
        self.feature_names = list(X.columns)
        label = np.asarray(y_resid, dtype=float)
        objectives = [{"objective": "l1"}] + [{"objective": "quantile", "alpha": a} for a in QUANTILES]

        def one(obj: dict) -> lgb.Booster:
            return lgb.train({**BASE_PARAMS, **obj}, lgb.Dataset(X, label=label, free_raw_data=False), num_boost_round=rounds)

        workers = max(1, min(len(objectives), (os.cpu_count() or 1) // BASE_PARAMS["num_threads"]))
        if workers == 1:
            models = [one(o) for o in objectives]
        else:
            with ThreadPoolExecutor(max_workers=workers) as ex:  # LightGBM releases the GIL while training
                models = list(ex.map(one, objectives))
        self.point, self.quantile = models[0], models[1:]

    def matrix(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Features as the numeric matrix LightGBM predicts from (categoricals -> training codes).

        Converting once and passing the matrix to every model is what LightGBM does internally for
        each DataFrame call; doing it once per request instead of nine times is the saving."""
        if isinstance(X, np.ndarray):
            return X
        from lightgbm.basic import _data_from_pandas  # the conversion LightGBM itself applies (pinned 4.7)

        return _data_from_pandas(X[self.feature_names], "auto", "auto", self.point.pandas_categorical)[0]

    def predict_point(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        return self.point.predict(self.matrix(X))

    def predict_quantiles(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        M = self.matrix(X)
        Q = np.column_stack([m.predict(M) for m in self.quantile])
        return np.sort(Q, axis=1)

    def contributions(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Per-feature SHAP-style contributions of the point model (last column = bias)."""
        return np.asarray(self.point.predict(self.matrix(X), pred_contrib=True))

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
