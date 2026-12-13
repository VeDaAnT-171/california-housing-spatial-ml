"""Model evaluation, spatial autocorrelation, and interpretability utilities."""

from housing_ml.evaluation.interpretability import (
    DEFAULT_PDP_FEATURES,
    build_interpretability_table,
    compute_pdp_profiles_df,
    compute_permutation_importance_df,
)
from housing_ml.evaluation.metrics import (
    compute_interval_metrics,
    compute_mape,
    compute_regression_metrics,
)
from housing_ml.evaluation.spatial_stats import compute_morans_i

__all__ = [
    "DEFAULT_PDP_FEATURES",
    "build_interpretability_table",
    "compute_interval_metrics",
    "compute_mape",
    "compute_morans_i",
    "compute_pdp_profiles_df",
    "compute_permutation_importance_df",
    "compute_regression_metrics",
]
