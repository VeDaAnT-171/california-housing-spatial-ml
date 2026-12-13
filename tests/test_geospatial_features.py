"""Deterministic unit tests for Haversine distances, RBF kernels, ratios, and leakage control."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import clone

from housing_ml.config import CALIFORNIA_HUBS, RAW_FEATURE_NAMES
from housing_ml.features.geospatial import GeospatialFeatureEngineer, haversine_km
from housing_ml.features.ratios import HousingRatioTransformer


def _make_synthetic_df(n: int = 200, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "MedInc": rng.uniform(1.5, 12.0, size=n),
            "HouseAge": rng.integers(1, 52, size=n).astype(float),
            "AveRooms": rng.uniform(3.0, 9.0, size=n),
            "AveBedrms": rng.uniform(0.8, 1.5, size=n),
            "Population": rng.uniform(200.0, 4000.0, size=n),
            "AveOccup": rng.uniform(1.5, 5.0, size=n),
            "Latitude": rng.uniform(32.5, 41.5, size=n),
            "Longitude": rng.uniform(-124.0, -114.5, size=n),
        },
        columns=list(RAW_FEATURE_NAMES),
    )


def test_haversine_sf_to_la_and_self_distance() -> None:
    """SF (37.7749, -122.4194) to LA (34.0522, -118.2437) must equal ~559 km within +-3 km."""
    sf_lat, sf_lon = 37.7749, -122.4194
    la_lat, la_lon = 34.0522, -118.2437

    dist = float(haversine_km(sf_lat, sf_lon, la_lat, la_lon))
    assert abs(dist - 559.0) <= 3.0

    self_dist = float(haversine_km(sf_lat, sf_lon, sf_lat, sf_lon))
    assert abs(self_dist) < 1e-9

    reverse_dist = float(haversine_km(la_lat, la_lon, sf_lat, sf_lon))
    assert np.isclose(dist, reverse_dist, atol=1e-9)


def test_geospatial_engineer_clone_and_bounds() -> None:
    """GeospatialFeatureEngineer passes sklearn clone(), outputs finite values, and RBF in (0, 1]."""
    train_df = _make_synthetic_df(n=250, seed=7)
    test_df = _make_synthetic_df(n=80, seed=99)

    eng = GeospatialFeatureEngineer(n_rbf_clusters=8, random_state=42)
    cloned = clone(eng)
    assert cloned.n_rbf_clusters == 8
    assert cloned.gamma is None

    cloned.fit(train_df)
    transformed = cloned.transform(test_df)
    feat_names = list(cloned.get_feature_names_out())

    expected_cols = len(CALIFORNIA_HUBS) + 2 + 8
    assert transformed.shape == (len(test_df), expected_cols)
    assert len(feat_names) == expected_cols
    assert np.all(np.isfinite(transformed))

    hub_dists = transformed[:, : len(CALIFORNIA_HUBS)]
    min_dists = transformed[:, len(CALIFORNIA_HUBS)]
    log_min_dists = transformed[:, len(CALIFORNIA_HUBS) + 1]
    rbf_vals = transformed[:, len(CALIFORNIA_HUBS) + 2 :]

    assert np.all(hub_dists >= 0.0)
    assert np.allclose(min_dists, np.min(hub_dists, axis=1))
    assert np.allclose(log_min_dists, np.log1p(min_dists))
    assert np.all((rbf_vals > 0.0) & (rbf_vals <= 1.0))


def test_zero_leakage_across_train_and_test() -> None:
    """Fitted state depends strictly on train split; test outliers do not leak into fit."""
    train_df = _make_synthetic_df(n=180, seed=11)
    test_df = _make_synthetic_df(n=40, seed=22)

    test_with_extreme = test_df.copy()
    test_with_extreme.loc[0, "AveRooms"] = 999.0
    test_with_extreme.loc[0, "Latitude"] = 48.0

    geo_a = GeospatialFeatureEngineer(n_rbf_clusters=6, random_state=42).fit(train_df)
    geo_b = GeospatialFeatureEngineer(n_rbf_clusters=6, random_state=42).fit(train_df)
    assert np.allclose(geo_a.kmeans_.cluster_centers_, geo_b.kmeans_.cluster_centers_)
    assert np.isclose(geo_a.gamma_, geo_b.gamma_)

    # Transform on normal test rows is identical regardless of another batch's extreme row
    out_normal = geo_a.transform(test_df)
    out_perturbed = geo_b.transform(test_with_extreme)
    assert np.allclose(out_normal[1:], out_perturbed[1:])

    ratio_tf = HousingRatioTransformer(clip_quantile=0.95).fit(train_df)
    expected_cap = float(np.quantile(train_df["AveRooms"], 0.95))
    assert np.isclose(ratio_tf.rooms_upper_bound_, expected_cap)

    ratio_out = ratio_tf.transform(test_with_extreme)
    assert np.all(np.isfinite(ratio_out))
    assert ratio_out[0, 0] <= expected_cap + 1e-12
    assert np.isclose(ratio_out[0, 0], expected_cap)
