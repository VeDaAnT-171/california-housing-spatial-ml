"""Data loading, censoring diagnostics, and leakage-proof split utilities."""

from housing_ml.data.loader import compute_censoring_audit, load_california_housing
from housing_ml.data.splits import (
    DatasetSplits,
    assign_spatial_blocks,
    get_random_cv_splits,
    get_spatial_block_cv_splits,
    make_stratified_train_cal_test_split,
)

__all__ = [
    "DatasetSplits",
    "assign_spatial_blocks",
    "compute_censoring_audit",
    "get_random_cv_splits",
    "get_spatial_block_cv_splits",
    "load_california_housing",
    "make_stratified_train_cal_test_split",
]
