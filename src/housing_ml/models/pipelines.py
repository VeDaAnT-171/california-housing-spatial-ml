"""Leakage-proof scikit-learn regression pipelines, ablation builders, and SpatialValuationModel."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from housing_ml.config import (
    CONFORMAL_ALPHA,
    COORDINATE_COLUMNS,
    NON_SPATIAL_FEATURE_NAMES,
    QUANTILES,
    RANDOM_STATE,
    RAW_FEATURE_NAMES,
    RBF_N_CLUSTERS,
)
from housing_ml.features.geospatial import GeospatialFeatureEngineer
from housing_ml.features.ratios import HousingRatioTransformer
from housing_ml.models.conformal import SplitConformalRegressor

RIDGE_ALPHAS: np.ndarray = np.logspace(-1, 5, 25)


def build_raw_selector(columns: tuple[str, ...] = RAW_FEATURE_NAMES) -> ColumnTransformer:
    """Create a ColumnTransformer selecting raw columns with DataFrame output."""
    selector = ColumnTransformer(
        transformers=[("raw", "passthrough", list(columns))],
        verbose_feature_names_out=False,
    )
    selector.set_output(transform="pandas")
    return selector


def build_spatial_preprocessor(
    n_rbf_clusters: int = RBF_N_CLUSTERS,
    clip_quantile: float = 0.995,
    random_state: int = RANDOM_STATE,
) -> ColumnTransformer:
    """Create the leakage-proof spatial + census ratio + raw feature ColumnTransformer.

    All centroids, RBF bandwidths, and upper clipping bounds are fit exclusively inside
    training folds during cross-validation or pipeline fitting.
    """
    preprocessor = ColumnTransformer(
        transformers=[
            ("raw", "passthrough", list(RAW_FEATURE_NAMES)),
            (
                "ratios",
                HousingRatioTransformer(clip_quantile=clip_quantile),
                list(NON_SPATIAL_FEATURE_NAMES),
            ),
            (
                "geospatial",
                GeospatialFeatureEngineer(
                    n_rbf_clusters=n_rbf_clusters,
                    random_state=random_state,
                ),
                list(COORDINATE_COLUMNS),
            ),
        ],
        verbose_feature_names_out=False,
    )
    preprocessor.set_output(transform="pandas")
    return preprocessor


def build_ols_raw_pipeline() -> Pipeline:
    """Plain OLS LinearRegression on the 8 raw California Housing features."""
    return Pipeline(
        steps=[
            ("features", build_raw_selector(RAW_FEATURE_NAMES)),
            ("regressor", LinearRegression()),
        ]
    )


def build_ridge_spatial_pipeline(random_state: int = RANDOM_STATE) -> Pipeline:
    """Regularized RidgeCV over engineered Haversine, RBF, and ratio features."""
    scaler = StandardScaler()
    scaler.set_output(transform="pandas")
    return Pipeline(
        steps=[
            ("features", build_spatial_preprocessor(random_state=random_state)),
            ("scaler", scaler),
            ("regressor", RidgeCV(alphas=RIDGE_ALPHAS)),
        ]
    )


def build_rf_spatial_pipeline(random_state: int = RANDOM_STATE) -> Pipeline:
    """Compact depth-regularized Random Forest on engineered spatial features."""
    return Pipeline(
        steps=[
            ("features", build_spatial_preprocessor(random_state=random_state)),
            (
                "regressor",
                RandomForestRegressor(
                    n_estimators=120,
                    max_depth=16,
                    min_samples_leaf=4,
                    max_features=0.7,
                    random_state=random_state,
                    n_jobs=-1,
                ),
            ),
        ]
    )


def build_hgb_raw_pipeline(random_state: int = RANDOM_STATE) -> Pipeline:
    """HistGradientBoostingRegressor trained strictly on the 8 raw features."""
    return Pipeline(
        steps=[
            ("features", build_raw_selector(RAW_FEATURE_NAMES)),
            (
                "regressor",
                HistGradientBoostingRegressor(
                    loss="squared_error",
                    max_iter=400,
                    learning_rate=0.05,
                    max_leaf_nodes=63,
                    min_samples_leaf=20,
                    l2_regularization=1.0,
                    random_state=random_state,
                ),
            ),
        ]
    )


def build_hgb_spatial_pipeline(random_state: int = RANDOM_STATE) -> Pipeline:
    """Primary HistGradientBoostingRegressor on engineered geospatial + ratio features."""
    return Pipeline(
        steps=[
            ("features", build_spatial_preprocessor(random_state=random_state)),
            (
                "regressor",
                HistGradientBoostingRegressor(
                    loss="squared_error",
                    max_iter=500,
                    learning_rate=0.05,
                    max_leaf_nodes=63,
                    min_samples_leaf=20,
                    l2_regularization=1.0,
                    random_state=random_state,
                ),
            ),
        ]
    )


def build_quantile_hgb_pipeline(
    quantile: float,
    random_state: int = RANDOM_STATE,
) -> Pipeline:
    """HistGradientBoostingRegressor minimizing pinball loss for a target quantile."""
    return Pipeline(
        steps=[
            ("features", build_spatial_preprocessor(random_state=random_state)),
            (
                "regressor",
                HistGradientBoostingRegressor(
                    loss="quantile",
                    quantile=float(quantile),
                    max_iter=450,
                    learning_rate=0.05,
                    max_leaf_nodes=47,
                    min_samples_leaf=25,
                    l2_regularization=1.0,
                    random_state=random_state,
                ),
            ),
        ]
    )


def build_benchmark_pipelines(random_state: int = RANDOM_STATE) -> dict[str, Pipeline]:
    """Build the 5-model benchmark suite comparing raw vs. spatial models."""
    return {
        "OLS_Raw": build_ols_raw_pipeline(),
        "Ridge_Spatial": build_ridge_spatial_pipeline(random_state=random_state),
        "RandomForest_Spatial": build_rf_spatial_pipeline(random_state=random_state),
        "HistGBDT_Raw": build_hgb_raw_pipeline(random_state=random_state),
        "HistGBDT_Spatial": build_hgb_spatial_pipeline(random_state=random_state),
    }


def build_quantile_pipelines(
    quantiles: tuple[float, ...] = QUANTILES,
    random_state: int = RANDOM_STATE,
) -> dict[str, Pipeline]:
    """Build quantile GBDT pipelines keyed as ``p10``, ``p50``, ``p90``."""
    return {
        f"p{round(q * 100):02d}": build_quantile_hgb_pipeline(q, random_state=random_state)
        for q in quantiles
    }


def build_ablation_pipelines(
    random_state: int = RANDOM_STATE,
) -> dict[str, dict[str, Pipeline]]:
    """Build controlled 3-tier location ablation pipelines for Ridge and HistGBDT.

    Tiers:
    1. ``No Location``: 6 non-spatial census features only.
    2. ``Raw Lat/Lon``: all 8 raw census + geographic features.
    3. ``Engineered Spatial``: 8 raw + Haversine hub distances + K-Means RBF + ratios.
    """
    def _ridge_on_raw(cols: tuple[str, ...]) -> Pipeline:
        scaler = StandardScaler()
        scaler.set_output(transform="pandas")
        return Pipeline(
            steps=[
                ("features", build_raw_selector(cols)),
                ("scaler", scaler),
                ("regressor", RidgeCV(alphas=RIDGE_ALPHAS)),
            ]
        )

    def _hgb_on_raw(cols: tuple[str, ...]) -> Pipeline:
        return Pipeline(
            steps=[
                ("features", build_raw_selector(cols)),
                (
                    "regressor",
                    HistGradientBoostingRegressor(
                        loss="squared_error",
                        max_iter=450,
                        learning_rate=0.05,
                        max_leaf_nodes=63,
                        min_samples_leaf=20,
                        l2_regularization=1.0,
                        random_state=random_state,
                    ),
                ),
            ]
        )

    return {
        "Ridge": {
            "No Location": _ridge_on_raw(NON_SPATIAL_FEATURE_NAMES),
            "Raw Lat/Lon": _ridge_on_raw(RAW_FEATURE_NAMES),
            "Engineered Spatial": build_ridge_spatial_pipeline(random_state=random_state),
        },
        "HistGBDT": {
            "No Location": _hgb_on_raw(NON_SPATIAL_FEATURE_NAMES),
            "Raw Lat/Lon": _hgb_on_raw(RAW_FEATURE_NAMES),
            "Engineered Spatial": build_hgb_spatial_pipeline(random_state=random_state),
        },
    }


@dataclass
class SpatialValuationModel:
    """Unified geospatial valuation ensemble combining point, linear, conformal, and quantiles.

    Parameters
    ----------
    alpha : float, default=CONFORMAL_ALPHA
        Target conformal miscoverage rate (0.10 -> 90% coverage).
    random_state : int, default=RANDOM_STATE
        Deterministic random state across estimators.
    """

    alpha: float = CONFORMAL_ALPHA
    random_state: int = RANDOM_STATE
    point_model: Pipeline = field(init=False)
    linear_model: Pipeline = field(init=False)
    quantile_models: dict[str, Pipeline] = field(init=False)
    conformal_predictor: SplitConformalRegressor = field(init=False)

    def __post_init__(self) -> None:
        self.point_model = build_hgb_spatial_pipeline(random_state=self.random_state)
        self.linear_model = build_ridge_spatial_pipeline(random_state=self.random_state)
        self.quantile_models = build_quantile_pipelines(random_state=self.random_state)

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: ArrayLike,
        X_cal: pd.DataFrame,
        y_cal: ArrayLike,
    ) -> SpatialValuationModel:
        """Fit point, linear, and quantile models on ``X_train`` and calibrate on ``X_cal``."""
        y_train_arr = np.asarray(y_train, dtype=np.float64)
        y_cal_arr = np.asarray(y_cal, dtype=np.float64)

        self.point_model.fit(X_train, y_train_arr)
        self.linear_model.fit(X_train, y_train_arr)
        for q_model in self.quantile_models.values():
            q_model.fit(X_train, y_train_arr)

        self.conformal_predictor = SplitConformalRegressor(
            estimator=self.point_model,
            alpha=self.alpha,
        ).calibrate(X_cal, y_cal_arr)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Return primary point valuation in $ thousands."""
        return np.asarray(self.point_model.predict(X), dtype=np.float64)

    def predict_with_uncertainty(self, X: pd.DataFrame) -> pd.DataFrame:
        """Return comprehensive valuation, conformal intervals, quantile bands, and hub distances."""
        y_pred, conf_low, conf_high = self.conformal_predictor.predict_interval(X)
        y_ridge = np.asarray(self.linear_model.predict(X), dtype=np.float64)

        p10 = np.asarray(self.quantile_models["p10"].predict(X), dtype=np.float64)
        p50 = np.asarray(self.quantile_models["p50"].predict(X), dtype=np.float64)
        p90 = np.asarray(self.quantile_models["p90"].predict(X), dtype=np.float64)
        q_sorted = np.sort(np.column_stack([p10, p50, p90]), axis=1)

        geo_step: GeospatialFeatureEngineer = self.point_model.named_steps["features"].named_transformers_["geospatial"]
        geo_arr = geo_step.transform(X[list(COORDINATE_COLUMNS)])
        geo_cols = list(geo_step.get_feature_names_out())
        geo_df = pd.DataFrame(geo_arr, columns=geo_cols, index=X.index)

        return pd.DataFrame(
            {
                "pred_hgb_k": y_pred,
                "pred_ridge_k": y_ridge,
                "conformal_lower_k": conf_low,
                "conformal_upper_k": conf_high,
                "conformal_halfwidth_k": np.full_like(y_pred, self.conformal_predictor.q_hat_),
                "p10_k": q_sorted[:, 0],
                "p50_k": q_sorted[:, 1],
                "p90_k": q_sorted[:, 2],
                "quantile_width_k": q_sorted[:, 2] - q_sorted[:, 0],
                "dist_sf_km": geo_df["dist_sf_km"].to_numpy(),
                "dist_sj_km": geo_df["dist_sj_km"].to_numpy(),
                "dist_la_km": geo_df["dist_la_km"].to_numpy(),
                "dist_sd_km": geo_df["dist_sd_km"].to_numpy(),
                "dist_sac_km": geo_df["dist_sac_km"].to_numpy(),
                "MinMajorCityDistKm": geo_df["MinMajorCityDistKm"].to_numpy(),
            },
            index=X.index,
        )


def train_spatial_valuation_model(
    X_train: pd.DataFrame,
    y_train: ArrayLike,
    X_cal: pd.DataFrame,
    y_cal: ArrayLike,
    alpha: float = CONFORMAL_ALPHA,
    random_state: int = RANDOM_STATE,
) -> SpatialValuationModel:
    """Fit and calibrate a complete :class:`SpatialValuationModel` instance."""
    model = SpatialValuationModel(alpha=alpha, random_state=random_state)
    return model.fit(X_train=X_train, y_train=y_train, X_cal=X_cal, y_cal=y_cal)
