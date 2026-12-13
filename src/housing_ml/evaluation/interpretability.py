"""Model interpretability: Permutation Importance and 1D Partial Dependence Profiles."""

from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from sklearn.inspection import partial_dependence, permutation_importance
from sklearn.pipeline import Pipeline

from housing_ml.config import RANDOM_STATE, RAW_FEATURE_NAMES

DEFAULT_PDP_FEATURES: tuple[str, ...] = (
    "MedInc",
    "MinMajorCityDistKm",
    "Latitude",
    "HouseAge",
)


def compute_permutation_importance_df(
    estimator: Pipeline,
    X_test: pd.DataFrame,
    y_test: ArrayLike,
    n_repeats: int = 10,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Compute test-set permutation importance (RMSE increase & R2 drop) on raw inputs.

    Permuting raw features prior to pipeline transformation measures each feature's end-to-end
    marginal contribution (including downstream spatial and ratio features).
    """
    y_arr = np.asarray(y_test, dtype=np.float64)
    rmse_perm = permutation_importance(
        estimator,
        X_test,
        y_arr,
        scoring="neg_root_mean_squared_error",
        n_repeats=n_repeats,
        random_state=random_state,
        n_jobs=-1,
    )
    r2_perm = permutation_importance(
        estimator,
        X_test,
        y_arr,
        scoring="r2",
        n_repeats=n_repeats,
        random_state=random_state,
        n_jobs=-1,
    )

    df = pd.DataFrame(
        {
            "record_type": "permutation",
            "scope": "raw_pipeline",
            "feature": list(X_test.columns),
            "importance_mean": rmse_perm.importances_mean,
            "importance_std": rmse_perm.importances_std,
            "r2_drop_mean": r2_perm.importances_mean,
            "r2_drop_std": r2_perm.importances_std,
            "grid_value": np.nan,
            "pdp_mean_k": np.nan,
        }
    )
    df = df.sort_values("importance_mean", ascending=False).reset_index(drop=True)
    df["rank"] = np.arange(1, len(df) + 1, dtype=np.int64)
    return df


def _compute_distance_pdp(
    estimator: Pipeline,
    X_test: pd.DataFrame,
    grid_resolution: int = 50,
) -> pd.DataFrame:
    """Compute coherent 1D PDP for ``MinMajorCityDistKm`` updating ``LogMinCityDist`` jointly."""
    preprocessor = estimator.named_steps["features"]
    regressor = estimator.named_steps["regressor"]
    X_trans = preprocessor.transform(X_test).copy()

    dist_vals = X_trans["MinMajorCityDistKm"].to_numpy(dtype=np.float64)
    low, high = np.quantile(dist_vals, [0.01, 0.99])
    grid = np.linspace(float(low), float(high), grid_resolution)

    pdp_means = np.empty(grid_resolution, dtype=np.float64)
    for idx, dist_val in enumerate(grid):
        X_trans["MinMajorCityDistKm"] = dist_val
        if "LogMinCityDist" in X_trans.columns:
            X_trans["LogMinCityDist"] = np.log1p(dist_val)
        pdp_means[idx] = float(np.mean(regressor.predict(X_trans)))

    return pd.DataFrame(
        {
            "record_type": "pdp",
            "scope": "engineered_regressor",
            "feature": "MinMajorCityDistKm",
            "importance_mean": np.nan,
            "importance_std": np.nan,
            "r2_drop_mean": np.nan,
            "r2_drop_std": np.nan,
            "rank": np.nan,
            "grid_value": grid,
            "pdp_mean_k": pdp_means,
        }
    )


def compute_pdp_profiles_df(
    estimator: Pipeline,
    X_test: pd.DataFrame,
    features: tuple[str, ...] = DEFAULT_PDP_FEATURES,
    grid_resolution: int = 50,
) -> pd.DataFrame:
    """Compute 1D Partial Dependence Profiles (PDP) for raw and engineered key features."""
    frames: list[pd.DataFrame] = []

    for feat in features:
        if feat == "MinMajorCityDistKm":
            frames.append(_compute_distance_pdp(estimator, X_test, grid_resolution=grid_resolution))
            continue

        if feat not in X_test.columns and feat not in RAW_FEATURE_NAMES:
            raise ValueError(f"Unsupported PDP feature requested: {feat}")

        result = partial_dependence(
            estimator,
            X_test,
            features=[feat],
            percentiles=(0.01, 0.99),
            grid_resolution=grid_resolution,
            kind="average",
        )
        grid = np.asarray(result["grid_values"][0], dtype=np.float64)
        avg = np.asarray(result["average"][0], dtype=np.float64)
        frames.append(
            pd.DataFrame(
                {
                    "record_type": "pdp",
                    "scope": "raw_pipeline",
                    "feature": feat,
                    "importance_mean": np.nan,
                    "importance_std": np.nan,
                    "r2_drop_mean": np.nan,
                    "r2_drop_std": np.nan,
                    "rank": np.nan,
                    "grid_value": grid,
                    "pdp_mean_k": avg,
                }
            )
        )

    return pd.concat(frames, ignore_index=True)


def build_interpretability_table(
    estimator: Pipeline,
    X_test: pd.DataFrame,
    y_test: ArrayLike,
    n_repeats: int = 10,
    pdp_features: tuple[str, ...] = DEFAULT_PDP_FEATURES,
    grid_resolution: int = 50,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Combine Permutation Importance and 1D PDP profiles into a single Parquet-ready DataFrame."""
    perm_df = compute_permutation_importance_df(
        estimator=estimator,
        X_test=X_test,
        y_test=y_test,
        n_repeats=n_repeats,
        random_state=random_state,
    )
    pdp_df = compute_pdp_profiles_df(
        estimator=estimator,
        X_test=X_test,
        features=pdp_features,
        grid_resolution=grid_resolution,
    )
    return pd.concat([perm_df, pdp_df], ignore_index=True)
