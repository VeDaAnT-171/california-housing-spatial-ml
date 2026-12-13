"""Unit tests for distribution-free Split Conformal Prediction coverage and bounds."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.linear_model import Ridge

from housing_ml.models.conformal import SplitConformalRegressor


@pytest.mark.parametrize("alpha", [0.10, 0.20])
def test_conformal_empirical_coverage_and_ordering(alpha: float) -> None:
    """Calibrated bounds satisfy lower <= y_pred <= upper and empirical coverage within +-0.05."""
    rng = np.random.default_rng(42)
    n_train, n_cal, n_test = 600, 800, 1200
    n_total = n_train + n_cal + n_test

    X = rng.normal(size=(n_total, 5))
    true_beta = np.array([3.0, -2.0, 1.5, 0.5, -1.0])
    y = X @ true_beta + rng.normal(scale=2.5, size=n_total)

    X_train, y_train = X[:n_train], y[:n_train]
    X_cal, y_cal = X[n_train : n_train + n_cal], y[n_train : n_train + n_cal]
    X_test, y_test = X[n_train + n_cal :], y[n_train + n_cal :]

    base = Ridge(alpha=1.0).fit(X_train, y_train)
    conformal = SplitConformalRegressor(estimator=base, alpha=alpha).calibrate(X_cal, y_cal)

    y_pred, lower, upper = conformal.predict_interval(X_test)
    assert np.all(lower <= y_pred)
    assert np.all(y_pred <= upper)
    assert np.allclose(upper - lower, 2.0 * conformal.q_hat_)

    summary = conformal.evaluate(X_test, y_test)
    assert abs(summary["empirical_coverage"] - (1.0 - alpha)) <= 0.05


def test_conformal_alpha_validation() -> None:
    """Invalid alpha values outside (0, 1) must raise ValueError."""
    base = Ridge()
    with pytest.raises(ValueError, match="alpha"):
        SplitConformalRegressor(estimator=base, alpha=0.0)
    with pytest.raises(ValueError, match="alpha"):
        SplitConformalRegressor(estimator=base, alpha=1.0)
