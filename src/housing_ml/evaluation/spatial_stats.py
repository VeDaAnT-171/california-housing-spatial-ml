"""Spatial autocorrelation diagnostics (sparse KNN-based Global Moran's I)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from scipy import stats
from sklearn.neighbors import kneighbors_graph

from housing_ml.config import COORDINATE_COLUMNS, MORAN_K_NEIGHBORS


def _extract_coords(coords: pd.DataFrame | np.ndarray) -> np.ndarray:
    """Validate and convert spatial coordinates to float64 array of shape ``(N, 2)``."""
    if isinstance(coords, pd.DataFrame):
        arr = coords[list(COORDINATE_COLUMNS)].to_numpy(dtype=np.float64)
    else:
        arr = np.asarray(coords, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(f"Expected coordinate array of shape (N, 2), got {arr.shape}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Coordinates contain NaN or infinite values.")
    return arr


def compute_morans_i(
    coords: pd.DataFrame | np.ndarray,
    residuals: ArrayLike,
    k_neighbors: int = MORAN_K_NEIGHBORS,
) -> dict[str, float]:
    """Compute Global Moran's I spatial autocorrelation on model residuals.

    Uses a sparse :math:`k`-nearest-neighbors spatial weight matrix :math:`W`:

    .. math::
        I = \\frac{N}{\\sum_{i,j} w_{ij}} \\frac{\\sum_{i,j} w_{ij} e_i e_j}{\\sum_i e_i^2}

    where :math:`e_i` are mean-centered residuals. Values near 0 indicate white-noise
    residuals (spatial signal captured); values near +1 indicate strong positive clustering.

    Parameters
    ----------
    coords : pd.DataFrame | np.ndarray
        District coordinates ``(Latitude, Longitude)`` or generic 2D spatial positions.
    residuals : ArrayLike
        Signed residuals ``y_true - y_pred`` of length ``N``.
    k_neighbors : int, default=MORAN_K_NEIGHBORS
        Number of nearest spatial neighbors defining connectivity weights.

    Returns
    -------
    dict[str, float]
        Dictionary containing ``morans_i``, ``expected_i``, ``z_score``, ``p_value``,
        ``n_samples``, and ``k_neighbors``.
    """
    coords_arr = _extract_coords(coords)
    res_arr = np.asarray(residuals, dtype=np.float64)
    if res_arr.ndim != 1 or len(res_arr) != len(coords_arr):
        raise ValueError("residuals must be 1D with the same length as coords.")

    n = len(res_arr)
    if n <= k_neighbors + 1:
        raise ValueError(
            f"Number of observations ({n}) must exceed k_neighbors + 1 ({k_neighbors + 1})."
        )

    z = res_arr - np.mean(res_arr)
    denom = float(np.dot(z, z))
    expected_i = -1.0 / (n - 1)

    if denom <= 1e-12:
        return {
            "morans_i": 0.0,
            "expected_i": float(expected_i),
            "z_score": 0.0,
            "p_value": 1.0,
            "n_samples": float(n),
            "k_neighbors": float(k_neighbors),
        }

    W = kneighbors_graph(
        coords_arr,
        n_neighbors=k_neighbors,
        mode="connectivity",
        include_self=False,
    )
    s0 = float(W.sum())
    numerator = float(z @ (W @ z))
    morans_i = (n / s0) * (numerator / denom)

    # Cliff-Ord analytical variance under normality for inference diagnostics.
    w_sym = W + W.T
    s1 = 0.5 * float(w_sym.power(2).sum())
    marg_sums = np.asarray(w_sym.sum(axis=1)).ravel()
    s2 = float(np.sum(marg_sums**2))

    n_f = float(n)
    e_i2 = (n_f**2 * s1 - n_f * s2 + 3.0 * (s0**2)) / ((s0**2) * (n_f**2 - 1.0))
    var_i = max(e_i2 - expected_i**2, 1e-12)
    z_score = (morans_i - expected_i) / float(np.sqrt(var_i))
    p_value = float(2.0 * stats.norm.sf(abs(z_score)))

    return {
        "morans_i": float(morans_i),
        "expected_i": float(expected_i),
        "z_score": float(z_score),
        "p_value": p_value,
        "n_samples": float(n),
        "k_neighbors": float(k_neighbors),
    }
