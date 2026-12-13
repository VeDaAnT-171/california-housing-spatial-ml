"""Reusable dark-theme Plotly charts for geospatial maps, leakage audits, and uncertainty."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from housing_ml.config import CALIFORNIA_HUBS, CENSORING_CAP_K

PALETTE: dict[str, str] = {
    "bg": "#0E1117",
    "panel": "#131722",
    "grid": "#242B3D",
    "text": "#E6EDF3",
    "muted": "#8B949E",
    "cyan": "#00D4FF",
    "emerald": "#2EE59D",
    "coral": "#FF6B6B",
    "amber": "#FFB020",
    "violet": "#A371F7",
    "slate": "#7D8590",
}

MAP_METRIC_META: dict[str, dict[str, Any]] = {
    "MedHouseVal": {
        "label": "True Median Value ($k)",
        "color_scale": "Viridis",
        "midpoint": None,
    },
    "pred_hgb_spatial": {
        "label": "Predicted Value ($k)",
        "color_scale": "Viridis",
        "midpoint": None,
    },
    "residual_hgb_spatial": {
        "label": "Signed Residual Error ($k)",
        "color_scale": "RdBu_r",
        "midpoint": 0.0,
    },
    "quantile_width": {
        "label": "Quantile Uncertainty Width P90-P10 ($k)",
        "color_scale": "Plasma",
        "midpoint": None,
    },
}


def _apply_dark_layout(
    fig: go.Figure,
    title: str,
    height: int = 430,
    hovermode: str = "x unified",
) -> go.Figure:
    """Apply consistent high-density dark terminal layout styling."""
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color=PALETTE["text"]), x=0.01),
        template="plotly_dark",
        paper_bgcolor=PALETTE["bg"],
        plot_bgcolor=PALETTE["panel"],
        font=dict(color=PALETTE["text"], size=12),
        height=height,
        margin=dict(l=48, r=24, t=48, b=42),
        hovermode=hovermode,
        legend=dict(
            bgcolor="rgba(19, 23, 34, 0.78)",
            bordercolor=PALETTE["grid"],
            borderwidth=1,
        ),
    )
    fig.update_xaxes(gridcolor=PALETTE["grid"], zerolinecolor=PALETTE["grid"])
    fig.update_yaxes(gridcolor=PALETTE["grid"], zerolinecolor=PALETTE["grid"])
    return fig


def plot_california_map(
    df: pd.DataFrame,
    color_col: str = "MedHouseVal",
    title: str | None = None,
    height: int = 580,
    custom_point: dict[str, Any] | None = None,
    neighbor_points: pd.DataFrame | None = None,
    zoom: float = 4.9,
    center: dict[str, float] | None = None,
) -> go.Figure:
    """Plot interactive dark-theme California district scatter map with economic hub anchors."""
    meta = MAP_METRIC_META.get(
        color_col,
        {"label": color_col, "color_scale": "Viridis", "midpoint": None},
    )
    plot_df = df.copy()

    hover_cols = [
        c
        for c in (
            "MedHouseVal",
            "pred_hgb_spatial",
            "residual_hgb_spatial",
            "quantile_width",
            "MedInc",
            "MinMajorCityDistKm",
            "is_capped",
        )
        if c in plot_df.columns
    ]

    map_center = center or {"lat": 37.1, "lon": -119.5}
    use_scatter_map = hasattr(px, "scatter_map")

    if color_col == "residual_hgb_spatial":
        q_abs = float(np.quantile(np.abs(plot_df[color_col].to_numpy()), 0.98))
        range_color = [-max(q_abs, 25.0), max(q_abs, 25.0)]
    else:
        range_color = None

    if use_scatter_map:
        fig = px.scatter_map(
            plot_df,
            lat="Latitude",
            lon="Longitude",
            color=color_col,
            color_continuous_scale=meta["color_scale"],
            color_continuous_midpoint=meta["midpoint"],
            range_color=range_color,
            hover_data=hover_cols,
            map_style="carto-darkmatter",
            zoom=zoom,
            center=map_center,
            opacity=0.78,
            height=height,
            labels={color_col: meta["label"]},
        )
        fig.update_traces(marker=dict(size=5))
        hub_trace_cls = go.Scattermap
    else:
        fig = px.scatter_mapbox(
            plot_df,
            lat="Latitude",
            lon="Longitude",
            color=color_col,
            color_continuous_scale=meta["color_scale"],
            color_continuous_midpoint=meta["midpoint"],
            range_color=range_color,
            hover_data=hover_cols,
            mapbox_style="carto-darkmatter",
            zoom=zoom,
            center=map_center,
            opacity=0.78,
            height=height,
            labels={color_col: meta["label"]},
        )
        fig.update_traces(marker=dict(size=5))
        hub_trace_cls = go.Scattermapbox

    if neighbor_points is not None and len(neighbor_points) > 0:
        fig.add_trace(
            hub_trace_cls(
                lat=neighbor_points["Latitude"],
                lon=neighbor_points["Longitude"],
                mode="markers",
                marker=dict(size=12, color=PALETTE["emerald"]),
                name="5 Nearest Real Districts",
                text=[
                    f"Nearest #{i + 1} | True: ${v:.1f}k | Inc: {inc:.2f}"
                    for i, (v, inc) in enumerate(
                        zip(
                            neighbor_points["MedHouseVal"],
                            neighbor_points["MedInc"],
                            strict=False,
                        )
                    )
                ],
                hoverinfo="text",
            )
        )

    if custom_point is not None:
        fig.add_trace(
            hub_trace_cls(
                lat=[custom_point["Latitude"]],
                lon=[custom_point["Longitude"]],
                mode="markers+text",
                marker=dict(size=16, color=PALETTE["coral"]),
                text=["Query District"],
                textposition="top center",
                textfont=dict(color=PALETTE["coral"], size=12),
                name="Simulated District",
            )
        )

    fig.add_trace(
        hub_trace_cls(
            lat=[h.latitude for h in CALIFORNIA_HUBS],
            lon=[h.longitude for h in CALIFORNIA_HUBS],
            mode="markers+text",
            marker=dict(size=11, color=PALETTE["amber"]),
            text=[h.name for h in CALIFORNIA_HUBS],
            textposition="top right",
            textfont=dict(color=PALETTE["amber"], size=11),
            name="Economic Hubs",
            hoverinfo="text",
        )
    )

    fig.update_layout(
        title=dict(
            text=title or f"California Spatial Atlas — {meta['label']}",
            font=dict(size=15, color=PALETTE["text"]),
            x=0.01,
        ),
        template="plotly_dark",
        paper_bgcolor=PALETTE["bg"],
        font=dict(color=PALETTE["text"], size=12),
        margin=dict(l=12, r=12, t=46, b=12),
        hovermode="closest",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=0.01,
            xanchor="left",
            x=0.01,
            bgcolor="rgba(14, 17, 23, 0.82)",
        ),
        coloraxis_colorbar=dict(title=meta["label"], thickness=14, len=0.72),
    )
    return fig


def plot_coastal_gradient(df: pd.DataFrame, height: int = 285) -> go.Figure:
    """Plot Coastal vs. Inland Price Gradient against distance to nearest major hub."""
    sample = df.sample(n=min(3500, len(df)), random_state=42).sort_values("MinMajorCityDistKm")
    uncapped = sample[~sample["is_capped"]]
    capped = sample[sample["is_capped"]]

    fig = go.Figure()
    fig.add_trace(
        go.Scattergl(
            x=uncapped["MinMajorCityDistKm"],
            y=uncapped["MedHouseVal"],
            mode="markers",
            marker=dict(size=4, color=PALETTE["cyan"], opacity=0.32),
            name="Uncapped Districts",
        )
    )
    if len(capped) > 0:
        fig.add_trace(
            go.Scattergl(
                x=capped["MinMajorCityDistKm"],
                y=capped["MedHouseVal"],
                mode="markers",
                marker=dict(size=5, color=PALETTE["coral"], opacity=0.65),
                name="Capped >= $500k",
            )
        )

    binned = (
        df.assign(dist_bin=pd.cut(df["MinMajorCityDistKm"], bins=np.linspace(0, 300, 31)))
        .groupby("dist_bin", observed=True)["MedHouseVal"]
        .median()
        .reset_index()
    )
    binned["mid_km"] = binned["dist_bin"].apply(lambda iv: float(iv.mid))
    fig.add_trace(
        go.Scatter(
            x=binned["mid_km"],
            y=binned["MedHouseVal"],
            mode="lines+markers",
            line=dict(color=PALETTE["amber"], width=2.5),
            marker=dict(size=5),
            name="Median Gradient",
        )
    )
    fig.update_xaxes(title_text="Distance to Nearest Major Hub (km)", range=[0, 260])
    fig.update_yaxes(title_text="Median Value ($k)")
    return _apply_dark_layout(
        fig,
        title="Coastal vs. Inland Price Cliff",
        height=height,
        hovermode="x unified",
    )


def plot_censoring_histogram(df: pd.DataFrame, height: int = 275) -> go.Figure:
    """Plot target distribution highlighting the 992-district $500k right-censoring spike."""
    uncapped = df.loc[~df["is_capped"], "MedHouseVal"]
    capped = df.loc[df["is_capped"], "MedHouseVal"]

    fig = go.Figure()
    fig.add_trace(
        go.Histogram(
            x=uncapped,
            nbinsx=45,
            marker_color=PALETTE["cyan"],
            opacity=0.78,
            name="Uncapped (< $500k)",
        )
    )
    fig.add_trace(
        go.Histogram(
            x=capped,
            xbins=dict(start=495, end=510, size=5),
            marker_color=PALETTE["coral"],
            opacity=0.92,
            name=f"Capped >= $500k (n={len(capped):,})",
        )
    )
    fig.add_vline(
        x=CENSORING_CAP_K,
        line_dash="dash",
        line_color=PALETTE["amber"],
        annotation_text="$500k Cap",
        annotation_position="top left",
    )
    fig.update_layout(barmode="overlay")
    fig.update_xaxes(title_text="Median House Value ($k)")
    fig.update_yaxes(title_text="District Count")
    return _apply_dark_layout(
        fig,
        title="$500,001 Right-Censoring Spike Audit",
        height=height,
        hovermode="x unified",
    )


def plot_location_ablation(ablation_rows: list[dict[str, Any]], height: int = 410) -> go.Figure:
    """Plot grouped bar chart proving No Location -> Raw Lat/Lon -> Engineered Spatial lift."""
    ab_df = pd.DataFrame(ablation_rows)
    tier_order = ["No Location", "Raw Lat/Lon", "Engineered Spatial"]
    colors = {"Ridge": PALETTE["cyan"], "HistGBDT": PALETTE["emerald"]}

    fig = go.Figure()
    for family in ("Ridge", "HistGBDT"):
        sub = (
            ab_df[ab_df["model_family"] == family]
            .set_index("tier")
            .reindex(tier_order)
            .reset_index()
        )
        fig.add_trace(
            go.Bar(
                x=sub["tier"],
                y=sub["test_r2"],
                name=f"{family} (Test R²)",
                marker_color=colors[family],
                text=[f"R²={r2:.3f}<br>RMSE=${rmse:.1f}k" for r2, rmse in zip(sub["test_r2"], sub["test_rmse"], strict=False)],
                textposition="outside",
            )
        )

    fig.update_layout(barmode="group")
    fig.update_xaxes(title_text="Geographic Feature Tier")
    fig.update_yaxes(title_text="Held-Out Test R²", range=[0.0, 1.02])
    return _apply_dark_layout(
        fig,
        title="Controlled Location Ablation: Why Location Beats Everything",
        height=height,
        hovermode="x unified",
    )


def plot_cv_leakage_comparison(cv_rows: list[dict[str, Any]], height: int = 410) -> go.Figure:
    """Compare Random 5-Fold CV vs. Spatial Block 5-Fold CV RMSE across all 5 models."""
    models = [r["model"] for r in cv_rows]
    rand_rmse = [r["random_cv"]["fold_rmse_mean"] for r in cv_rows]
    rand_std = [r["random_cv"]["fold_rmse_std"] for r in cv_rows]
    spat_rmse = [r["spatial_block_cv"]["fold_rmse_mean"] for r in cv_rows]
    spat_std = [r["spatial_block_cv"]["fold_rmse_std"] for r in cv_rows]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=models,
            y=rand_rmse,
            error_y=dict(type="data", array=rand_std, visible=True),
            name="Random 5-Fold CV (Leaky)",
            marker_color=PALETTE["cyan"],
            text=[f"${v:.1f}k" for v in rand_rmse],
            textposition="outside",
        )
    )
    fig.add_trace(
        go.Bar(
            x=models,
            y=spat_rmse,
            error_y=dict(type="data", array=spat_std, visible=True),
            name="Spatial Block 5-Fold CV (Unseen Regions)",
            marker_color=PALETTE["coral"],
            text=[f"${v:.1f}k" for v in spat_rmse],
            textposition="outside",
        )
    )
    fig.update_layout(barmode="group")
    fig.update_xaxes(title_text="Model Pipeline")
    fig.update_yaxes(title_text="Cross-Validated RMSE ($k)")
    return _apply_dark_layout(
        fig,
        title="Spatial Data Leakage Audit: Random CV vs. Spatial Block CV",
        height=height,
        hovermode="x unified",
    )


def plot_morans_i_comparison(morans_rows: list[dict[str, Any]], height: int = 380) -> go.Figure:
    """Plot residual spatial autocorrelation (Moran's I) collapse across models."""
    ordered_names = [
        "OLS_Raw",
        "HistGBDT_Raw",
        "Ridge_Spatial",
        "RandomForest_Spatial",
        "HistGBDT_Spatial",
    ]
    by_name = {r["model"]: r for r in morans_rows}
    rows = [by_name[m] for m in ordered_names if m in by_name]

    models = [r["model"] for r in rows]
    vals = [r["morans_i"] for r in rows]
    bar_colors = [
        PALETTE["coral"] if v > 0.30 else (PALETTE["amber"] if v > 0.15 else PALETTE["emerald"])
        for v in vals
    ]

    fig = go.Figure(
        data=[
            go.Bar(
                x=models,
                y=vals,
                marker_color=bar_colors,
                text=[f"I = {v:.3f}" for v in vals],
                textposition="outside",
                name="Residual Moran's I",
            )
        ]
    )
    fig.add_hline(
        y=0.0,
        line_dash="dash",
        line_color=PALETTE["muted"],
        annotation_text="White Noise Ideal (I = 0)",
    )
    fig.update_xaxes(title_text="Model")
    fig.update_yaxes(title_text="Global Moran's I (k=8 NN)", range=[0.0, max(vals) * 1.18])
    return _apply_dark_layout(
        fig,
        title="Residual Spatial Autocorrelation (Moran's I) — Spatial Signal Extraction",
        height=height,
        hovermode="x unified",
    )


def plot_predicted_vs_actual(pred_df: pd.DataFrame, height: int = 410) -> go.Figure:
    """Scatter Predicted vs. Actual highlighting the $500k horizontal censoring ceiling."""
    uncapped = pred_df[~pred_df["is_capped"]]
    capped = pred_df[pred_df["is_capped"]]

    fig = go.Figure()
    fig.add_trace(
        go.Scattergl(
            x=uncapped["pred_hgb_spatial"],
            y=uncapped["MedHouseVal"],
            mode="markers",
            marker=dict(size=4.5, color=PALETTE["cyan"], opacity=0.42),
            name="Uncapped (< $500k)",
        )
    )
    fig.add_trace(
        go.Scattergl(
            x=capped["pred_hgb_spatial"],
            y=capped["MedHouseVal"],
            mode="markers",
            marker=dict(size=5.5, color=PALETTE["coral"], opacity=0.72),
            name="Capped >= $500k",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[0, 550],
            y=[0, 550],
            mode="lines",
            line=dict(color=PALETTE["amber"], dash="dash", width=2),
            name="Perfect Fit (y = x)",
        )
    )
    fig.update_xaxes(title_text="Predicted Median Value ($k)", range=[0, 560])
    fig.update_yaxes(title_text="Actual Median Value ($k)", range=[0, 540])
    return _apply_dark_layout(
        fig,
        title="Predicted vs. Actual (HistGBDT_Spatial) — $500k Ceiling Visible",
        height=height,
        hovermode="closest",
    )


def plot_residuals_vs_predicted(pred_df: pd.DataFrame, height: int = 410) -> go.Figure:
    """Plot signed residuals vs. predicted values exposing heteroscedasticity & censoring."""
    uncapped = pred_df[~pred_df["is_capped"]]
    capped = pred_df[pred_df["is_capped"]]

    fig = go.Figure()
    fig.add_trace(
        go.Scattergl(
            x=uncapped["pred_hgb_spatial"],
            y=uncapped["residual_hgb_spatial"],
            mode="markers",
            marker=dict(size=4.5, color=PALETTE["emerald"], opacity=0.38),
            name="Uncapped Residuals",
        )
    )
    fig.add_trace(
        go.Scattergl(
            x=capped["pred_hgb_spatial"],
            y=capped["residual_hgb_spatial"],
            mode="markers",
            marker=dict(size=5.5, color=PALETTE["coral"], opacity=0.72),
            name="Capped >= $500k Residuals",
        )
    )
    fig.add_hline(y=0.0, line_dash="dash", line_color=PALETTE["amber"])
    fig.update_xaxes(title_text="Predicted Median Value ($k)", range=[0, 560])
    fig.update_yaxes(title_text="Signed Residual (Actual - Predicted, $k)")
    return _apply_dark_layout(
        fig,
        title="Residual Heteroscedasticity & Censoring Diagnostic",
        height=height,
        hovermode="closest",
    )


def plot_uncertainty_calibration(
    conformal_deciles: list[dict[str, Any]],
    quantile_deciles: list[dict[str, Any]],
    nominal_pct: float = 90.0,
    height: int = 390,
) -> go.Figure:
    """Compare empirical coverage across target value deciles for Conformal vs. Quantile GBDT."""
    c_df = pd.DataFrame(conformal_deciles)
    q_df = pd.DataFrame(quantile_deciles)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=c_df["tier_label"],
            y=c_df["coverage_pct"],
            mode="lines+markers",
            line=dict(color=PALETTE["cyan"], width=2.5),
            marker=dict(size=7),
            name="Split Conformal 90%",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=q_df["tier_label"],
            y=q_df["coverage_pct"],
            mode="lines+markers",
            line=dict(color=PALETTE["violet"], width=2.5),
            marker=dict(size=7),
            name="Quantile GBDT (P10-P90)",
        )
    )
    fig.add_hline(
        y=nominal_pct,
        line_dash="dash",
        line_color=PALETTE["amber"],
        annotation_text=f"Nominal {nominal_pct:.0f}%",
    )
    fig.update_xaxes(title_text="Test Price Decile", tickangle=-25)
    fig.update_yaxes(title_text="Empirical Coverage (%)", range=[40, 102])
    return _apply_dark_layout(
        fig,
        title="Interval Coverage Calibration Across Price Deciles",
        height=height,
        hovermode="x unified",
    )


def plot_regional_uncertainty_widths(
    conformal_deciles: list[dict[str, Any]],
    quantile_deciles: list[dict[str, Any]],
    height: int = 390,
) -> go.Figure:
    """Show constant conformal width vs. heteroscedastic quantile P10-P90 interval width."""
    c_df = pd.DataFrame(conformal_deciles)
    q_df = pd.DataFrame(quantile_deciles)

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=q_df["tier_label"],
            y=q_df["mean_width_k"],
            name="Quantile GBDT Width (Heteroscedastic)",
            marker_color=PALETTE["violet"],
        )
    )
    fig.add_trace(
        go.Scatter(
            x=c_df["tier_label"],
            y=c_df["mean_width_k"],
            mode="lines+markers",
            line=dict(color=PALETTE["cyan"], width=2.5, dash="dot"),
            name="Split Conformal Width (Constant)",
        )
    )
    fig.update_xaxes(title_text="Test Price Decile", tickangle=-25)
    fig.update_yaxes(title_text="Mean Prediction Interval Width ($k)")
    return _apply_dark_layout(
        fig,
        title="Heteroscedastic Quantile Width vs. Split Conformal Width",
        height=height,
        hovermode="x unified",
    )


def plot_permutation_importance(interp_df: pd.DataFrame, height: int = 380) -> go.Figure:
    """Plot horizontal bar chart of test-set permutation importance (RMSE increase $k)."""
    perm = (
        interp_df[interp_df["record_type"] == "permutation"]
        .sort_values("importance_mean", ascending=True)
        .copy()
    )
    colors = [
        PALETTE["amber"] if f in ("Latitude", "Longitude") else PALETTE["cyan"]
        for f in perm["feature"]
    ]

    fig = go.Figure(
        data=[
            go.Bar(
                x=perm["importance_mean"],
                y=perm["feature"],
                orientation="h",
                marker_color=colors,
                error_x=dict(type="data", array=perm["importance_std"], visible=True),
                text=[f"+${v:.1f}k" for v in perm["importance_mean"]],
                textposition="outside",
                name="RMSE Increase ($k)",
            )
        ]
    )
    fig.update_xaxes(title_text="RMSE Increase When Permuted ($k, 10 repeats)")
    fig.update_yaxes(title_text="Raw Feature")
    return _apply_dark_layout(
        fig,
        title="Permutation Feature Importance (Amber = Geospatial Coords)",
        height=height,
        hovermode="y unified",
    )


def plot_pdp_curve(interp_df: pd.DataFrame, feature: str, height: int = 380) -> go.Figure:
    """Plot 1D Partial Dependence Profile for a selected feature."""
    pdp = (
        interp_df[(interp_df["record_type"] == "pdp") & (interp_df["feature"] == feature)]
        .sort_values("grid_value")
        .copy()
    )
    fig = go.Figure(
        data=[
            go.Scatter(
                x=pdp["grid_value"],
                y=pdp["pdp_mean_k"],
                mode="lines+markers",
                line=dict(color=PALETTE["emerald"], width=3),
                marker=dict(size=5),
                fill="tozeroy",
                fillcolor="rgba(46, 229, 157, 0.12)",
                name=f"PDP({feature})",
            )
        ]
    )
    unit_hint = "km" if "Dist" in feature else ("deg" if feature == "Latitude" else "raw units")
    fig.update_xaxes(title_text=f"{feature} ({unit_hint})")
    fig.update_yaxes(title_text="Expected Median House Value ($k)")
    return _apply_dark_layout(
        fig,
        title=f"1D Partial Dependence Profile — {feature}",
        height=height,
        hovermode="x unified",
    )
