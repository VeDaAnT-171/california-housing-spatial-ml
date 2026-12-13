"""Leakage-proof housing density ratio and logarithmic census feature transformer."""

from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

REQUIRED_RATIO_COLUMNS: tuple[str, ...] = (
    "MedInc",
    "AveRooms",
    "AveBedrms",
    "Population",
    "AveOccup",
)


class HousingRatioTransformer(BaseEstimator, TransformerMixin):
    """Engineer domain housing ratios and log transforms with training-quantile clipping.

    Computes:
    - ``RoomsPerHousehold``: ``AveRooms`` clipped at the training ``clip_quantile`` percentile.
    - ``BedroomsPerRoom``: ``AveBedrms / (AveRooms + eps)``.
    - ``LogPopulation``: ``log1p(Population)``.
    - ``LogAveOccup``: ``log1p(AveOccup)``.
    - ``IncomePerRoom``: ``MedInc / (AveRooms + eps)``.

    Parameters
    ----------
    clip_quantile : float, default=0.995
        Upper quantile estimated on training ``AveRooms`` to tame census outliers.
    eps : float, default=1e-6
        Small positive stabilizer preventing division by zero.
    """

    def __init__(self, clip_quantile: float = 0.995, eps: float = 1e-6) -> None:
        self.clip_quantile = clip_quantile
        self.eps = eps

    @staticmethod
    def _extract_columns(X: pd.DataFrame | np.ndarray) -> tuple[np.ndarray, ...]:
        """Extract ``(MedInc, AveRooms, AveBedrms, Population, AveOccup)`` arrays."""
        if isinstance(X, pd.DataFrame):
            missing = [col for col in REQUIRED_RATIO_COLUMNS if col not in X.columns]
            if missing:
                raise ValueError(f"Missing required ratio input columns: {missing}")
            med_inc = X["MedInc"].to_numpy(dtype=np.float64)
            ave_rooms = X["AveRooms"].to_numpy(dtype=np.float64)
            ave_bedrms = X["AveBedrms"].to_numpy(dtype=np.float64)
            population = X["Population"].to_numpy(dtype=np.float64)
            ave_occup = X["AveOccup"].to_numpy(dtype=np.float64)
        else:
            arr = np.asarray(X, dtype=np.float64)
            if arr.ndim != 2 or arr.shape[1] < 6:
                raise ValueError(
                    "Array input must be 2D with at least 6 raw non-spatial census columns."
                )
            # Raw census order: MedInc (0), HouseAge (1), AveRooms (2), AveBedrms (3),
            # Population (4), AveOccup (5), [Latitude (6), Longitude (7)]
            med_inc = arr[:, 0]
            ave_rooms = arr[:, 2]
            ave_bedrms = arr[:, 3]
            population = arr[:, 4]
            ave_occup = arr[:, 5]

        for col_arr in (med_inc, ave_rooms, ave_bedrms, population, ave_occup):
            if not np.all(np.isfinite(col_arr)):
                raise ValueError("Ratio input features contain NaN or infinite values.")

        return med_inc, ave_rooms, ave_bedrms, population, ave_occup

    def fit(self, X: pd.DataFrame | np.ndarray, y: ArrayLike | None = None) -> HousingRatioTransformer:
        """Estimate the training upper clipping bound for ``AveRooms``."""
        if not (0.0 < self.clip_quantile <= 1.0):
            raise ValueError("clip_quantile must be in (0.0, 1.0].")

        _, ave_rooms, _, _, _ = self._extract_columns(X)
        self.n_features_in_ = int(X.shape[1])
        if isinstance(X, pd.DataFrame):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)

        self.rooms_upper_bound_ = float(
            np.quantile(np.clip(ave_rooms, 0.0, None), self.clip_quantile)
        )
        return self

    def transform(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Compute clipped room counts, housing ratios, and log-scaled census density features."""
        check_is_fitted(self, ["rooms_upper_bound_"])
        med_inc, ave_rooms, ave_bedrms, population, ave_occup = self._extract_columns(X)

        rooms_nonneg = np.clip(ave_rooms, 0.0, None)
        rooms_per_household = np.clip(rooms_nonneg, 0.0, self.rooms_upper_bound_)
        bedrooms_per_room = np.clip(ave_bedrms, 0.0, None) / (rooms_nonneg + self.eps)
        log_population = np.log1p(np.clip(population, 0.0, None))
        log_ave_occup = np.log1p(np.clip(ave_occup, 0.0, None))
        income_per_room = med_inc / (rooms_nonneg + self.eps)

        return np.column_stack(
            [
                rooms_per_household,
                bedrooms_per_room,
                log_population,
                log_ave_occup,
                income_per_room,
            ]
        )

    def get_feature_names_out(
        self, input_features: ArrayLike | None = None
    ) -> np.ndarray:
        """Return output feature names for scikit-learn pipeline compatibility."""
        return np.asarray(
            [
                "RoomsPerHousehold",
                "BedroomsPerRoom",
                "LogPopulation",
                "LogAveOccup",
                "IncomePerRoom",
            ],
            dtype=object,
        )
