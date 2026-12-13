"""Regression accuracy, right-censoring slice, and prediction interval evaluation metrics."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

from housing_ml.config import CENSORING_CAP_K


def compute_mape(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-6) -> float:
    """Compute Mean Absolute Percentage Error (%) safely bounded away from zero."""
    denom = np.maximum(np.abs(y_true), eps)
    return float(100.0 * np.mean(np.abs(y_true - y_pred) / denom))


def compute_regression_metrics(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    is_capped: ArrayLike | None = None,
) -> dict[str, float | int]:
    """Compute overall and uncensored ($< \\$500\\text{k}$) regression metrics.

    Parameters
    ----------
    y_true : ArrayLike
        Ground-truth median house values in $ thousands.
    y_pred : ArrayLike
        Predicted median house values in $ thousands.
    is_capped : ArrayLike | None, default=None
        Boolean mask of right-censored districts at or above $500k. If omitted,
        inferred via ``y_true >= CENSORING_CAP_K``.

    Returns
    -------
    dict[str, float | int]
        Dictionary with ``rmse``, ``mae``, ``r2``, ``mape``, plus uncensored and
        censored slice diagnostics.
    """
    y_arr = np.asarray(y_true, dtype=np.float64)
    pred_arr = np.asarray(y_pred, dtype=np.float64)

    if is_capped is None:
        capped_mask = y_arr >= CENSORING_CAP_K
    else:
        capped_mask = np.asarray(is_capped, dtype=bool)
    uncensored_mask = ~capped_mask

    metrics: dict[str, float | int] = {
        "rmse": float(root_mean_squared_error(y_arr, pred_arr)),
        "mae": float(mean_absolute_error(y_arr, pred_arr)),
        "r2": float(r2_score(y_arr, pred_arr)),
        "mape": compute_mape(y_arr, pred_arr),
        "n_total": len(y_arr),
        "n_uncensored": int(np.sum(uncensored_mask)),
        "n_censored": int(np.sum(capped_mask)),
    }

    if np.sum(uncensored_mask) >= 2:
        y_unc = y_arr[uncensored_mask]
        p_unc = pred_arr[uncensored_mask]
        metrics["uncensored_rmse"] = float(root_mean_squared_error(y_unc, p_unc))
        metrics["uncensored_mae"] = float(mean_absolute_error(y_unc, p_unc))
        metrics["uncensored_r2"] = float(r2_score(y_unc, p_unc))
        metrics["uncensored_mape"] = compute_mape(y_unc, p_unc)
    else:
        metrics["uncensored_rmse"] = float("nan")
        metrics["uncensored_mae"] = float("nan")
        metrics["uncensored_r2"] = float("nan")
        metrics["uncensored_mape"] = float("nan")

    if np.sum(capped_mask) >= 1:
        y_cap = y_arr[capped_mask]
        p_cap = pred_arr[capped_mask]
        metrics["censored_rmse"] = float(root_mean_squared_error(y_cap, p_cap))
        metrics["censored_mae"] = float(mean_absolute_error(y_cap, p_cap))
    else:
        metrics["censored_rmse"] = float("nan")
        metrics["censored_mae"] = float("nan")

    return metrics


def compute_interval_metrics(
    y_true: ArrayLike,
    lower: ArrayLike,
    upper: ArrayLike,
) -> dict[str, float]:
    """Compute empirical interval coverage and width statistics."""
    y_arr = np.asarray(y_true, dtype=np.float64)
    low_arr = np.asarray(lower, dtype=np.float64)
    high_arr = np.asarray(upper, dtype=np.float64)

    covered = (y_arr >= low_arr) & (y_arr <= high_arr)
    widths = high_arr - low_arr
    return {
        "coverage": float(np.mean(covered)),
        "coverage_pct": float(100.0 * np.mean(covered)),
        "mean_width": float(np.mean(widths)),
        "median_width": float(np.median(widths)),
    }
