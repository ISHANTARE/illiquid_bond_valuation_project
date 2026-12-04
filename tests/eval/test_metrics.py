import numpy as np
import pytest

from bondval.eval.metrics import coverage, crps_from_quantiles, mae, pinball, pit_values, rmse, wilson_ci
from bondval.model.gbm import QUANTILES


def test_mae_rmse():
    assert mae(np.array([1.0, -3.0])) == 2.0
    assert rmse(np.array([3.0, -4.0])) == pytest.approx(np.sqrt(12.5))
    assert np.isnan(mae(np.array([])))


def test_coverage():
    assert coverage(np.array([0, 0, 0.0]), np.array([1, 1, 1.0]), np.array([0.5, 2.0, 1.0])) == pytest.approx(2 / 3)


def test_wilson_ci():
    lo, hi = wilson_ci(90, 100)
    assert lo == pytest.approx(0.826, abs=1e-3) and hi == pytest.approx(0.945, abs=1e-3)
    assert wilson_ci(0, 0) == (0.0, 1.0)


def test_pinball():
    assert pinball(np.array([1.0]), np.array([3.0]), 0.9) == pytest.approx(0.9 * 2)
    assert pinball(np.array([3.0]), np.array([1.0]), 0.9) == pytest.approx(0.1 * 2)


def test_crps_of_perfect_constant_forecast_is_zero():
    y = np.array([5.0, 7.0])
    Q = np.tile(y[:, None], (1, len(QUANTILES)))
    assert crps_from_quantiles(Q, y) == 0.0


def test_pit_uniformish_on_draws_from_the_predictive():
    rng = np.random.default_rng(0)
    from scipy.stats import norm

    Q = np.tile(norm.ppf(QUANTILES), (20000, 1))
    pit = pit_values(Q, rng.standard_normal(20000))
    hist, _ = np.histogram(pit, bins=10, range=(0, 1))
    assert hist.min() / hist.max() > 0.7
    assert pit.min() >= 0 and pit.max() <= 1
