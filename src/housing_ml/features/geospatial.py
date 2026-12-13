"""Geospatial feature engineering: exact Haversine hub distances and K-Means RBF spatial kernels."""

from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from scipy.spatial.distance import cdist
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cluster import KMeans
from sklearn.utils.validation import check_is_fitted

from housing_ml.config import (
    CALIFORNIA_HUBS,
    COORDINATE_COLUMNS,
    EARTH_RADIUS_KM,
    RANDOM_STATE,
    RBF_N_CLUSTERS,
    GeographicHub,
)


def haversine_km(
    lat1: ArrayLike | float,
    lon1: ArrayLike | float,
    lat2: ArrayLike | float,
    lon2: ArrayLike | float,
    radius_km: float = EARTH_RADIUS_KM,
) -> np.ndarray:
    """Compute exact great-circle Haversine distance in kilometers.

    Parameters
    ----------
    lat1, lon1 : ArrayLike or float
        Latitude and longitude of first point(s) in decimal degrees.
    lat2, lon2 : ArrayLike or float
        Latitude and longitude of second point(s) in decimal degrees.
    radius_km : float, default=EARTH_RADIUS_KM
        Mean Earth radius in kilometers.

    Returns
    -------
    np.ndarray
        Great-circle distances in kilometers matching broadcasted input shape.
    """
    phi1 = np.radians(np.asarray(lat1, dtype=np.float64))
    lam1 = np.radians(np.asarray(lon1, dtype=np.float64))
    phi2 = np.radians(np.asarray(lat2, dtype=np.float64))
    lam2 = np.radians(np.asarray(lon2, dtype=np.float64))

    dphi = phi2 - phi1
    dlam = lam2 - lam1

    a = np.sin(dphi * 0.5) ** 2 + np.cos(phi1) * np.cos(phi2) * (np.sin(dlam * 0.5) ** 2)
    a = np.clip(a, 0.0, 1.0)
    return 2.0 * radius_km * np.arcsin(np.sqrt(a))


class GeospatialFeatureEngineer(BaseEstimator, TransformerMixin):
    """Leakage-proof transformer extracting Haversine hub distances and K-Means RBF kernels.

    All spatial cluster centroids and kernel bandwidths (``gamma_``) are learned strictly
    inside :meth:`fit` on training coordinates to prevent spatial data leakage.

    Parameters
    ----------
    n_rbf_clusters : int, default=RBF_N_CLUSTERS
        Number of K-Means spatial centroids for Gaussian RBF basis expansion.
    gamma : float | None, default=None
        Gaussian RBF bandwidth parameter. If None, estimated inside ``fit`` from the
        median nearest-centroid squared distance across training K-Means centers.
    hubs : tuple[GeographicHub, ...], default=CALIFORNIA_HUBS
        Major economic/coastal anchor coordinates for Haversine distance computation.
    random_state : int, default=RANDOM_STATE
        Deterministic random state for K-Means clustering.
    """

    def __init__(
        self,
        n_rbf_clusters: int = RBF_N_CLUSTERS,
        gamma: float | None = None,
        hubs: tuple[GeographicHub, ...] = CALIFORNIA_HUBS,
        random_state: int = RANDOM_STATE,
    ) -> None:
        self.n_rbf_clusters = n_rbf_clusters
        self.gamma = gamma
        self.hubs = hubs
        self.random_state = random_state

    @staticmethod
    def _extract_coords(X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Extract ``(n_samples, 2)`` array of ``[Latitude, Longitude]``."""
        if isinstance(X, pd.DataFrame):
            missing = [col for col in COORDINATE_COLUMNS if col not in X.columns]
            if missing:
                raise ValueError(f"Missing coordinate columns in DataFrame: {missing}")
            coords = X[list(COORDINATE_COLUMNS)].to_numpy(dtype=np.float64)
        else:
            arr = np.asarray(X, dtype=np.float64)
            if arr.ndim != 2:
                raise ValueError(f"Expected 2D input array, got shape {arr.shape}.")
            if arr.shape[1] == 2:
                coords = arr
            elif arr.shape[1] >= 8:
                coords = arr[:, [6, 7]]
            else:
                raise ValueError(
                    "Array input must have 2 columns [Latitude, Longitude] or >= 8 raw features."
                )

        if not np.all(np.isfinite(coords)):
            raise ValueError("Input coordinates contain NaN or infinite values.")
        return coords

    def fit(self, X: pd.DataFrame | np.ndarray, y: ArrayLike | None = None) -> GeospatialFeatureEngineer:
        """Fit K-Means spatial centroids and RBF bandwidth on training coordinates."""
        coords = self._extract_coords(X)
        if len(coords) < self.n_rbf_clusters:
            raise ValueError(
                f"Need at least {self.n_rbf_clusters} samples to fit {self.n_rbf_clusters} "
                f"spatial RBF clusters, got {len(coords)}."
            )

        self.n_features_in_ = int(X.shape[1])
        if isinstance(X, pd.DataFrame):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)

        kmeans = KMeans(
            n_clusters=self.n_rbf_clusters,
            random_state=self.random_state,
            n_init=10,
        )
        kmeans.fit(coords)
        self.kmeans_ = kmeans

        if self.gamma is not None:
            if self.gamma <= 0.0:
                raise ValueError("gamma must be strictly positive.")
            self.gamma_ = float(self.gamma)
        else:
            centers = kmeans.cluster_centers_
            if len(centers) > 1:
                pairwise_sq = cdist(centers, centers, metric="sqeuclidean")
                np.fill_diagonal(pairwise_sq, np.inf)
                nearest_sq = np.min(pairwise_sq, axis=1)
                median_sq = float(np.median(nearest_sq))
                self.gamma_ = 1.0 / max(2.0 * median_sq, 1e-6)
            else:
                self.gamma_ = 1.0

        return self

    def transform(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Compute Haversine hub distances, nearest-hub summary, and Gaussian RBF features."""
        check_is_fitted(self, ["kmeans_", "gamma_"])
        coords = self._extract_coords(X)
        lat = coords[:, 0]
        lon = coords[:, 1]

        hub_dists = np.column_stack(
            [haversine_km(lat, lon, hub.latitude, hub.longitude) for hub in self.hubs]
        )
        min_dist = np.min(hub_dists, axis=1, keepdims=True)
        log_min_dist = np.log1p(min_dist)

        sq_dists = cdist(coords, self.kmeans_.cluster_centers_, metric="sqeuclidean")
        rbf_features = np.exp(-self.gamma_ * sq_dists)

        return np.hstack([hub_dists, min_dist, log_min_dist, rbf_features])

    def get_feature_names_out(
        self, input_features: ArrayLike | None = None
    ) -> np.ndarray:
        """Return output feature names for scikit-learn pipeline compatibility."""
        hub_names = [f"dist_{hub.key}_km" for hub in self.hubs]
        summary_names = ["MinMajorCityDistKm", "LogMinCityDist"]
        rbf_names = [f"rbf_cluster_{idx}" for idx in range(self.n_rbf_clusters)]
        return np.asarray([*hub_names, *summary_names, *rbf_names], dtype=object)
