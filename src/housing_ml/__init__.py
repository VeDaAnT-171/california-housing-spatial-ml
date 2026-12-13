"""California Housing Geospatial Valuation & Uncertainty Lab (scikit-learn)."""

from housing_ml.config import CALIFORNIA_HUBS, CENSORING_CAP_K, CITY_PRESETS, RANDOM_STATE
from housing_ml.data import (
    DatasetSplits,
    assign_spatial_blocks,
    compute_censoring_audit,
    load_california_housing,
    make_stratified_train_cal_test_split,
)
from housing_ml.evaluation import (
    compute_interval_metrics,
    compute_morans_i,
    compute_regression_metrics,
)
from housing_ml.features import GeospatialFeatureEngineer, HousingRatioTransformer, haversine_km
from housing_ml.models import (
    SpatialValuationModel,
    SplitConformalRegressor,
    build_ablation_pipelines,
    build_benchmark_pipelines,
    build_quantile_pipelines,
    train_spatial_valuation_model,
)

__all__ = [
    "CALIFORNIA_HUBS",
    "CENSORING_CAP_K",
    "CITY_PRESETS",
    "RANDOM_STATE",
    "DatasetSplits",
    "GeospatialFeatureEngineer",
    "HousingRatioTransformer",
    "SpatialValuationModel",
    "SplitConformalRegressor",
    "assign_spatial_blocks",
    "build_ablation_pipelines",
    "build_benchmark_pipelines",
    "build_quantile_pipelines",
    "compute_censoring_audit",
    "compute_interval_metrics",
    "compute_morans_i",
    "compute_regression_metrics",
    "haversine_km",
    "load_california_housing",
    "make_stratified_train_cal_test_split",
    "train_spatial_valuation_model",
]
