"""Unit tests for KNN-based Global Moran's I spatial autocorrelation diagnostics."""

from __future__ import annotations

import numpy as np

from housing_ml.evaluation.spatial_stats import compute_morans_i


def test_morans_i_detects_spatially_clustered_residuals() -> None:
    """Spatially smooth residuals must exhibit strong positive Moran's I > 0.5."""
    rng = np.random.default_rng(42)
    coords = rng.uniform(0.0, 10.0, size=(500, 2))
    residuals = np.sin(coords[:, 0] * 0.6) + np.cos(coords[:, 1] * 0.6) + rng.normal(0.0, 0.05, 500)

    res = compute_morans_i(coords=coords, residuals=residuals, k_neighbors=8)
    assert res["morans_i"] > 0.5
    assert res["p_value"] < 1e-6


def test_morans_i_white_noise_near_zero() -> None:
    """Independent Gaussian residuals must exhibit Moran's I close to zero (|I| < 0.15)."""
    rng = np.random.default_rng(99)
    coords = rng.uniform(0.0, 10.0, size=(600, 2))
    residuals = rng.normal(0.0, 1.0, size=600)

    res = compute_morans_i(coords=coords, residuals=residuals, k_neighbors=8)
    assert abs(res["morans_i"]) < 0.15


def test_morans_i_constant_zero_residuals() -> None:
    """Zero-variance residuals must safely evaluate to 0.0 without division errors."""
    rng = np.random.default_rng(7)
    coords = rng.uniform(0.0, 1.0, size=(100, 2))
    residuals = np.zeros(100, dtype=np.float64)

    res = compute_morans_i(coords=coords, residuals=residuals, k_neighbors=8)
    assert res["morans_i"] == 0.0
    assert res["p_value"] == 1.0
