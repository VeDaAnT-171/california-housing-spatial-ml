"""Stratified Train/Calibration/Test splitting and Spatial Block GroupKFold utilities."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.model_selection import GroupKFold, KFold, train_test_split

from housing_ml.config import (
    COORDINATE_COLUMNS,
    CV_N_SPLITS,
    RANDOM_STATE,
    RAW_FEATURE_NAMES,
    SPATIAL_BLOCK_CLUSTERS,
    TARGET_NAME,
)


@dataclass(frozen=True, slots=True)
class DatasetSplits:
    """Container holding stratified train, conformal calibration, and test splits."""

    X_train: pd.DataFrame
    y_train: np.ndarray
    is_capped_train: np.ndarray
    X_cal: pd.DataFrame
    y_cal: np.ndarray
    is_capped_cal: np.ndarray
    X_test: pd.DataFrame
    y_test: np.ndarray
    is_capped_test: np.ndarray
    train_idx: np.ndarray
    cal_idx: np.ndarray
    test_idx: np.ndarray


def _stratify_bins(y: np.ndarray, n_bins: int) -> np.ndarray:
    """Compute quantile bins for target-stratified splitting."""
    bins = pd.qcut(y, q=n_bins, labels=False, duplicates="drop")
    return np.asarray(bins, dtype=np.int64)


def make_stratified_train_cal_test_split(
    df: pd.DataFrame,
    train_size: float = 0.70,
    cal_size: float = 0.10,
    test_size: float = 0.20,
    n_bins: int = 10,
    random_state: int = RANDOM_STATE,
) -> DatasetSplits:
    """Create disjoint 70/10/20 Train/Calibration/Test splits stratified by target deciles.

    Parameters
    ----------
    df : pd.DataFrame
        Full housing dataset containing raw features, target, and ``is_capped``.
    train_size : float, default=0.70
        Fraction allocated to model training.
    cal_size : float, default=0.10
        Fraction allocated to split conformal calibration.
    test_size : float, default=0.20
        Fraction held out strictly for final evaluation.
    n_bins : int, default=10
        Number of quantile bins used for stratification.
    random_state : int, default=RANDOM_STATE
        Deterministic random seed.

    Returns
    -------
    DatasetSplits
        Stratified disjoint splits preserving target distribution across train, cal, and test.
    """
    if not np.isclose(train_size + cal_size + test_size, 1.0, atol=1e-6):
        raise ValueError("train_size + cal_size + test_size must equal 1.0.")

    indices = np.arange(len(df))
    y_all = df[TARGET_NAME].to_numpy(dtype=np.float64)
    strata_all = _stratify_bins(y_all, n_bins=n_bins)

    dev_idx, test_idx = train_test_split(
        indices,
        test_size=test_size,
        random_state=random_state,
        stratify=strata_all,
    )

    cal_fraction_within_dev = cal_size / (train_size + cal_size)
    strata_dev = _stratify_bins(y_all[dev_idx], n_bins=n_bins)
    train_idx, cal_idx = train_test_split(
        dev_idx,
        test_size=cal_fraction_within_dev,
        random_state=random_state,
        stratify=strata_dev,
    )

    train_idx = np.sort(train_idx)
    cal_idx = np.sort(cal_idx)
    test_idx = np.sort(test_idx)

    feature_cols = list(RAW_FEATURE_NAMES)
    is_capped_all = (
        df["is_capped"].to_numpy(dtype=bool)
        if "is_capped" in df.columns
        else (y_all >= 500.0)
    )

    return DatasetSplits(
        X_train=df.iloc[train_idx][feature_cols].reset_index(drop=True),
        y_train=y_all[train_idx],
        is_capped_train=is_capped_all[train_idx],
        X_cal=df.iloc[cal_idx][feature_cols].reset_index(drop=True),
        y_cal=y_all[cal_idx],
        is_capped_cal=is_capped_all[cal_idx],
        X_test=df.iloc[test_idx][feature_cols].reset_index(drop=True),
        y_test=y_all[test_idx],
        is_capped_test=is_capped_all[test_idx],
        train_idx=train_idx,
        cal_idx=cal_idx,
        test_idx=test_idx,
    )


def assign_spatial_blocks(
    X: pd.DataFrame,
    n_blocks: int = SPATIAL_BLOCK_CLUSTERS,
    random_state: int = RANDOM_STATE,
) -> np.ndarray:
    """Cluster districts into contiguous geographic regions via K-Means on (Latitude, Longitude).

    Parameters
    ----------
    X : pd.DataFrame
        Feature frame containing ``Latitude`` and ``Longitude``.
    n_blocks : int, default=SPATIAL_BLOCK_CLUSTERS
        Number of geographic clusters.
    random_state : int, default=RANDOM_STATE
        Deterministic seed for K-Means initialization.

    Returns
    -------
    np.ndarray
        Integer spatial block identifiers of shape ``(n_samples,)``.
    """
    coords = X[list(COORDINATE_COLUMNS)].to_numpy(dtype=np.float64)
    kmeans = KMeans(n_clusters=n_blocks, random_state=random_state, n_init=10)
    return kmeans.fit_predict(coords)


def get_random_cv_splits(
    X: pd.DataFrame,
    n_splits: int = CV_N_SPLITS,
    random_state: int = RANDOM_STATE,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Generate standard shuffled K-Fold indices (which suffer from spatial leakage)."""
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    return [(train_i, val_i) for train_i, val_i in kf.split(X)]


def get_spatial_block_cv_splits(
    X: pd.DataFrame,
    n_splits: int = CV_N_SPLITS,
    n_blocks: int = SPATIAL_BLOCK_CLUSTERS,
    random_state: int = RANDOM_STATE,
) -> tuple[list[tuple[np.ndarray, np.ndarray]], np.ndarray]:
    """Generate Spatial Block GroupKFold splits holding out contiguous California regions.

    Returns
    -------
    tuple[list[tuple[np.ndarray, np.ndarray]], np.ndarray]
        List of ``(train_idx, val_idx)`` fold pairs and the per-sample spatial block IDs.
    """
    blocks = assign_spatial_blocks(X, n_blocks=n_blocks, random_state=random_state)
    gkf = GroupKFold(n_splits=n_splits)
    splits = [(train_i, val_i) for train_i, val_i in gkf.split(X, groups=blocks)]
    return splits, blocks
