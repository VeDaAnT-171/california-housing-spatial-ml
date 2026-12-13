"""Model pipelines, conformal prediction, and ensemble training APIs."""

from housing_ml.models.conformal import SplitConformalRegressor, evaluate_conformal_by_tier
from housing_ml.models.pipelines import (
    SpatialValuationModel,
    build_ablation_pipelines,
    build_benchmark_pipelines,
    build_hgb_raw_pipeline,
    build_hgb_spatial_pipeline,
    build_ols_raw_pipeline,
    build_quantile_hgb_pipeline,
    build_quantile_pipelines,
    build_rf_spatial_pipeline,
    build_ridge_spatial_pipeline,
    build_spatial_preprocessor,
    train_spatial_valuation_model,
)

__all__ = [
    "SpatialValuationModel",
    "SplitConformalRegressor",
    "build_ablation_pipelines",
    "build_benchmark_pipelines",
    "build_hgb_raw_pipeline",
    "build_hgb_spatial_pipeline",
    "build_ols_raw_pipeline",
    "build_quantile_hgb_pipeline",
    "build_quantile_pipelines",
    "build_rf_spatial_pipeline",
    "build_ridge_spatial_pipeline",
    "build_spatial_preprocessor",
    "evaluate_conformal_by_tier",
    "train_spatial_valuation_model",
]
