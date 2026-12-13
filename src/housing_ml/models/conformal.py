"""Distribution-free Split Conformal Prediction for calibrated regression intervals."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.utils.validation import check_is_fitted

from housing_ml.config import CONFORMAL_ALPHA


class SplitConformalRegressor(BaseEstimator, RegressorMixin):
    """Split Conformal wrapper providing finite-sample coverage-guaranteed intervals.

    Given a pre-fitted point regression estimator :math:`\\hat{f}` and a held-out calibration
    split :math:`\\{(x_i, y_i)\\}_{i=1}^{n_{\\text{cal}}}`, calibrates nonconformity scores
    :math:`s_i = |y_i - \\hat{f}(x_i)|` and computes the finite-sample conformal quantile:

    .. math::
        \\hat{q}_{1-\\alpha} = s_{(\\lceil (1-\\alpha)(n_{\\text{cal}} + 1) \\rceil)}

    ensuring :math:`\\mathbb{P}(y_{\\text{new}} \\in [\\hat{f}(x_{\\text{new}}) \\pm \\hat{q}_{1-\\alpha}]) \\ge 1 - \\alpha`
    under exchangeability.

    Parameters
    ----------
    estimator : BaseEstimator
        Already fitted regression estimator implementing ``predict``.
    alpha : float, default=CONFORMAL_ALPHA
        Miscoverage rate in ``(0, 1)``. ``alpha=0.10`` targets 90% coverage.
    """

    def __init__(self, estimator: BaseEstimator, alpha: float = CONFORMAL_ALPHA) -> None:
        if not (0.0 < alpha < 1.0):
            raise ValueError(f"alpha must lie strictly in (0, 1), got {alpha}.")
        self.estimator = estimator
        self.alpha = alpha

    def calibrate(
        self, X_cal: pd.DataFrame | np.ndarray, y_cal: ArrayLike
    ) -> SplitConformalRegressor:
        """Calibrate residual nonconformity quantiles on a held-out calibration set."""
        check_is_fitted(self.estimator)
        y_arr = np.asarray(y_cal, dtype=np.float64)
        if y_arr.ndim != 1 or len(y_arr) == 0:
            raise ValueError("y_cal must be a non-empty 1D array.")

        y_hat = np.asarray(self.estimator.predict(X_cal), dtype=np.float64)
        scores = np.abs(y_arr - y_hat)
        n_cal = len(scores)

        order_idx = min(n_cal, int(np.ceil((1.0 - self.alpha) * (n_cal + 1))))
        sorted_scores = np.sort(scores)

        self.calibration_scores_ = scores
        self.n_cal_ = n_cal
        self.q_hat_ = float(sorted_scores[order_idx - 1])
        return self

    def fit(
        self, X: pd.DataFrame | np.ndarray, y: ArrayLike
    ) -> SplitConformalRegressor:
        """Calibrate conformal quantile using a held-out calibration split ``(X, y)``."""
        return self.calibrate(X, y)

    def predict(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Return bare point predictions from the underlying estimator."""
        check_is_fitted(self, ["q_hat_"])
        return np.asarray(self.estimator.predict(X), dtype=np.float64)

    def predict_interval(
        self, X: pd.DataFrame | np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Predict point estimates together with ``(lower, upper)`` conformal bounds.

        Returns
        -------
        tuple[np.ndarray, np.ndarray, np.ndarray]
            ``(y_pred, lower, upper)`` arrays guaranteeing ``lower <= y_pred <= upper``.
        """
        check_is_fitted(self, ["q_hat_"])
        y_pred = np.asarray(self.estimator.predict(X), dtype=np.float64)
        lower = y_pred - self.q_hat_
        upper = y_pred + self.q_hat_
        return y_pred, lower, upper

    def evaluate(
        self, X: pd.DataFrame | np.ndarray, y: ArrayLike
    ) -> dict[str, float]:
        """Evaluate empirical coverage and interval width on a test split."""
        y_true = np.asarray(y, dtype=np.float64)
        _, lower, upper = self.predict_interval(X)
        covered = (y_true >= lower) & (y_true <= upper)
        return {
            "nominal_coverage": 1.0 - self.alpha,
            "empirical_coverage": float(np.mean(covered)),
            "empirical_coverage_pct": float(100.0 * np.mean(covered)),
            "q_hat": float(self.q_hat_),
            "mean_width": float(np.mean(upper - lower)),
            "n_cal": int(self.n_cal_),
        }


def evaluate_conformal_by_tier(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    lower: ArrayLike,
    upper: ArrayLike,
    n_bins: int = 10,
) -> list[dict[str, Any]]:
    """Compute empirical coverage and error sliced by target decile bins."""
    y_arr = np.asarray(y_true, dtype=np.float64)
    pred_arr = np.asarray(y_pred, dtype=np.float64)
    low_arr = np.asarray(lower, dtype=np.float64)
    high_arr = np.asarray(upper, dtype=np.float64)

    bins = pd.qcut(y_arr, q=n_bins, labels=False, duplicates="drop")
    rows: list[dict[str, Any]] = []
    for decile in sorted(np.unique(bins)):
        mask = bins == decile
        covered = (y_arr[mask] >= low_arr[mask]) & (y_arr[mask] <= high_arr[mask])
        rows.append(
            {
                "tier_id": int(decile) + 1,
                "tier_label": f"D{int(decile) + 1} (${np.min(y_arr[mask]):.0f}k-${np.max(y_arr[mask]):.0f}k)",
                "count": int(np.sum(mask)),
                "mean_true_k": float(np.mean(y_arr[mask])),
                "mean_pred_k": float(np.mean(pred_arr[mask])),
                "coverage_pct": float(100.0 * np.mean(covered)),
                "mean_width_k": float(np.mean(high_arr[mask] - low_arr[mask])),
            }
        )
    return rows
