"""Unit tests for scikit-learn pipeline contracts, Spatial-Ridge lift, and uncertainty output."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import r2_score

from housing_ml.config import RAW_FEATURE_NAMES
from housing_ml.models.pipelines import (
    SpatialValuationModel,
    build_ablation_pipelines,
    build_benchmark_pipelines,
    build_quantile_pipelines,
)


def _make_spatial_housing_synthetic(
    n: int = 800, seed: int = 42
) -> tuple[pd.DataFrame, np.ndarray]:
    """Generate synthetic housing data with strong non-linear radial hub pricing gradients."""
    rng = np.random.default_rng(seed)
    lat = rng.uniform(32.5, 40.5, size=n)
    lon = rng.uniform(-123.5, -116.5, size=n)
    med_inc = rng.uniform(1.8, 11.0, size=n)
    house_age = rng.integers(2, 50, size=n).astype(float)
    ave_rooms = rng.uniform(3.5, 8.5, size=n)
    ave_bedrms = ave_rooms * rng.uniform(0.18, 0.25, size=n)
    population = rng.uniform(300.0, 3500.0, size=n)
    ave_occup = rng.uniform(1.8, 4.5, size=n)

    X = pd.DataFrame(
        {
            "MedInc": med_inc,
            "HouseAge": house_age,
            "AveRooms": ave_rooms,
            "AveBedrms": ave_bedrms,
            "Population": population,
            "AveOccup": ave_occup,
            "Latitude": lat,
            "Longitude": lon,
        },
        columns=list(RAW_FEATURE_NAMES),
    )

    # Strong non-linear coastal hubs around SF (37.77, -122.42) & LA (34.05, -118.24)
    d_sf_sq = (lat - 37.7749) ** 2 + (lon + 122.4194) ** 2
    d_la_sq = (lat - 34.0522) ** 2 + (lon + 118.2437) ** 2
    location_premium = 190.0 * np.exp(-0.4 * d_sf_sq) + 160.0 * np.exp(-0.35 * d_la_sq)
    y = (
        45.0
        + 26.0 * med_inc
        + location_premium
        + 0.4 * house_age
        - 8.0 * np.log1p(ave_occup)
        + rng.normal(0.0, 15.0, size=n)
    )
    return X, y


def test_benchmark_pipelines_clone_fit_predict_and_spatial_ridge_lift() -> None:
    """All 5 benchmark pipelines support clone/fit/predict and Ridge_Spatial beats OLS_Raw."""
    X, y = _make_spatial_housing_synthetic(n=900, seed=42)
    X_train, X_test = X.iloc[:700].reset_index(drop=True), X.iloc[700:].reset_index(drop=True)
    y_train, y_test = y[:700], y[700:]

    pipelines = build_benchmark_pipelines(random_state=42)
    r2_scores: dict[str, float] = {}

    for name, pipe in pipelines.items():
        cloned = clone(pipe)
        cloned.fit(X_train, y_train)
        preds = cloned.predict(X_test)
        assert preds.shape == (len(X_test),)
        assert np.all(np.isfinite(preds))
        r2_scores[name] = float(r2_score(y_test, preds))

    assert r2_scores["Ridge_Spatial"] > r2_scores["OLS_Raw"] + 0.05
    assert r2_scores["HistGBDT_Spatial"] > 0.85


def test_ablation_quantile_and_spatial_valuation_model() -> None:
    """Ablation, quantile, and unified SpatialValuationModel return ordered valid intervals."""
    X, y = _make_spatial_housing_synthetic(n=750, seed=123)
    X_train, X_cal, X_test = (
        X.iloc[:500].reset_index(drop=True),
        X.iloc[500:625].reset_index(drop=True),
        X.iloc[625:].reset_index(drop=True),
    )
    y_train, y_cal, y_test = y[:500], y[500:625], y[625:]

    ablation = build_ablation_pipelines(random_state=42)
    ridge_no_loc = clone(ablation["Ridge"]["No Location"]).fit(X_train, y_train)
    ridge_eng = clone(ablation["Ridge"]["Engineered Spatial"]).fit(X_train, y_train)
    assert r2_score(y_test, ridge_eng.predict(X_test)) > r2_score(
        y_test, ridge_no_loc.predict(X_test)
    )

    q_pipes = build_quantile_pipelines(random_state=42)
    assert set(q_pipes.keys()) == {"p10", "p50", "p90"}

    model = SpatialValuationModel(alpha=0.10, random_state=42).fit(
        X_train=X_train,
        y_train=y_train,
        X_cal=X_cal,
        y_cal=y_cal,
    )
    out = model.predict_with_uncertainty(X_test)
    assert len(out) == len(X_test)
    assert np.all(out["conformal_lower_k"] <= out["pred_hgb_k"])
    assert np.all(out["pred_hgb_k"] <= out["conformal_upper_k"])
    assert np.all(out["p10_k"] <= out["p50_k"])
    assert np.all(out["p50_k"] <= out["p90_k"])
