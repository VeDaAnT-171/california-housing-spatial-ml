"""Reusable dark-theme Plotly charts for California Housing spatial diagnostics."""

from housing_ml.visualization.plots import (
    PALETTE,
    plot_california_map,
    plot_censoring_histogram,
    plot_coastal_gradient,
    plot_cv_leakage_comparison,
    plot_location_ablation,
    plot_morans_i_comparison,
    plot_pdp_curve,
    plot_permutation_importance,
    plot_predicted_vs_actual,
    plot_regional_uncertainty_widths,
    plot_residuals_vs_predicted,
    plot_uncertainty_calibration,
)

__all__ = [
    "PALETTE",
    "plot_california_map",
    "plot_censoring_histogram",
    "plot_coastal_gradient",
    "plot_cv_leakage_comparison",
    "plot_location_ablation",
    "plot_morans_i_comparison",
    "plot_pdp_curve",
    "plot_permutation_importance",
    "plot_predicted_vs_actual",
    "plot_regional_uncertainty_widths",
    "plot_residuals_vs_predicted",
    "plot_uncertainty_calibration",
]
