"""Dataset loading, target scaling, right-censoring audit, and local Parquet caching."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing

from housing_ml.config import (
    CENSORING_CAP_K,
    RAW_FEATURE_NAMES,
    RAW_PARQUET_CACHE,
    TARGET_NAME,
    TARGET_SCALE_TO_THOUSANDS,
)


def load_california_housing(
    cache_path: Path | None = RAW_PARQUET_CACHE,
    use_cache: bool = True,
    refresh: bool = False,
) -> pd.DataFrame:
    """Load the California Housing dataset with target scaled to $ thousands and censoring flag.

    Parameters
    ----------
    cache_path : Path | None, default=RAW_PARQUET_CACHE
        Local Parquet path used to cache the processed dataset for offline reuse.
    use_cache : bool, default=True
        Whether to read from ``cache_path`` when present.
    refresh : bool, default=False
        If True, ignore existing cache and refetch via ``fetch_california_housing``.

    Returns
    -------
    pd.DataFrame
        DataFrame with 20,640 rows, 8 raw census/geographic features, ``MedHouseVal`` in $k,
        and boolean ``is_capped`` indicating right-censored districts at or above $500.0k.
    """
    if use_cache and not refresh and cache_path is not None and cache_path.exists():
        df = pd.read_parquet(cache_path)
        _validate_schema(df)
        return df

    bunch = fetch_california_housing(as_frame=True)
    df = bunch.frame.copy()
    df[TARGET_NAME] = df[TARGET_NAME].astype(np.float64) * TARGET_SCALE_TO_THOUSANDS
    df["is_capped"] = (df[TARGET_NAME] >= CENSORING_CAP_K).astype(bool)
    _validate_schema(df)

    if use_cache and cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(cache_path, index=False)

    return df


def _validate_schema(df: pd.DataFrame) -> None:
    """Validate required columns and absence of missing values."""
    expected_cols = [*RAW_FEATURE_NAMES, TARGET_NAME, "is_capped"]
    missing_cols = [col for col in expected_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing expected California Housing columns: {missing_cols}")
    if df[expected_cols].isna().any().any():
        raise ValueError("Dataset contains unexpected NaN values.")


def compute_censoring_audit(df: pd.DataFrame) -> dict[str, float | int]:
    """Summarize the $500,001 right-censoring regime in the California Housing target.

    Parameters
    ----------
    df : pd.DataFrame
        Dataset containing ``MedHouseVal`` ($k) and ``is_capped``.

    Returns
    -------
    dict[str, float | int]
        Summary counts, shares, and distributional statistics for all, uncapped, and capped rows.
    """
    if "is_capped" in df.columns:
        capped_mask = df["is_capped"].to_numpy(dtype=bool)
    else:
        capped_mask = df[TARGET_NAME].to_numpy(dtype=np.float64) >= CENSORING_CAP_K

    y = df[TARGET_NAME].to_numpy(dtype=np.float64)
    n_total = len(y)
    n_capped = int(np.sum(capped_mask))
    n_uncapped = n_total - n_capped

    uncapped_vals = y[~capped_mask]
    capped_vals = y[capped_mask]

    return {
        "n_total": n_total,
        "n_capped": n_capped,
        "n_uncapped": n_uncapped,
        "capped_share_pct": float(100.0 * n_capped / max(n_total, 1)),
        "censoring_threshold_k": float(CENSORING_CAP_K),
        "overall_mean_k": float(np.mean(y)),
        "overall_median_k": float(np.median(y)),
        "uncapped_mean_k": float(np.mean(uncapped_vals)) if len(uncapped_vals) else 0.0,
        "uncapped_median_k": float(np.median(uncapped_vals)) if len(uncapped_vals) else 0.0,
        "capped_mean_k": float(np.mean(capped_vals)) if len(capped_vals) else 0.0,
        "capped_max_k": float(np.max(capped_vals)) if len(capped_vals) else 0.0,
    }
