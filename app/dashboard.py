"""Thin, high-density Streamlit Geospatial Valuation & Uncertainty Terminal."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from housing_ml.config import (  # noqa: E402
    ARTIFACTS_DIR,
    CALIFORNIA_HUBS,
    CITY_PRESETS,
    MODELS_DIR,
    RAW_FEATURE_NAMES,
)
from housing_ml.features.geospatial import haversine_km  # noqa: E402
from housing_ml.visualization.plots import (  # noqa: E402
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

st.set_page_config(
    page_title="California Housing Geospatial Valuation Lab",
    page_icon="🗺️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
        .block-container {
            padding-top: 1.2rem;
            padding-bottom: 1.5rem;
            max-width: 1480px;
        }
        div[data-testid="stMetric"] {
            background: linear-gradient(135deg, #131722 0%, #192030 100%);
            border: 1px solid #263044;
            border-radius: 10px;
            padding: 10px 14px;
        }
        div[data-testid="stMetricLabel"] {
            color: #9BA7B4;
            font-size: 0.78rem;
        }
        div[data-testid="stMetricValue"] {
            color: #E6EDF3;
            font-size: 1.35rem;
        }
        .terminal-banner {
            background: linear-gradient(90deg, rgba(0,212,255,0.12) 0%, rgba(46,229,157,0.08) 100%);
            border-left: 4px solid #00D4FF;
            padding: 10px 16px;
            border-radius: 6px;
            margin-bottom: 0.85rem;
            font-size: 0.92rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


def _render_plotly(fig: Any, key: str | None = None) -> None:
    """Render Plotly figure cleanly without Streamlit deprecation warnings."""
    st.plotly_chart(fig, width="stretch", key=key)


@st.cache_data(show_spinner=False)
def load_dashboard_data() -> dict[str, Any]:
    """Load pre-computed JSON summaries and Parquet tables from artifacts/."""
    benchmark = json.loads((ARTIFACTS_DIR / "benchmark_summary.json").read_text(encoding="utf-8"))
    ablation = json.loads((ARTIFACTS_DIR / "spatial_ablation.json").read_text(encoding="utf-8"))
    districts_map = pd.read_parquet(ARTIFACTS_DIR / "districts_map.parquet")
    predictions_eval = pd.read_parquet(ARTIFACTS_DIR / "predictions_eval.parquet")
    feature_importance = pd.read_parquet(ARTIFACTS_DIR / "feature_importance.parquet")
    return {
        "benchmark": benchmark,
        "ablation": ablation,
        "districts_map": districts_map,
        "predictions_eval": predictions_eval,
        "feature_importance": feature_importance,
    }


@st.cache_resource(show_spinner=False)
def load_models() -> dict[str, Any]:
    """Load compressed pre-trained joblib pipelines and conformal calibrator."""
    return {
        "ridge_spatial": joblib.load(MODELS_DIR / "ridge_spatial.joblib"),
        "hgb_main": joblib.load(MODELS_DIR / "hgb_main.joblib"),
        "hgb_p10": joblib.load(MODELS_DIR / "hgb_p10.joblib"),
        "hgb_p50": joblib.load(MODELS_DIR / "hgb_p50.joblib"),
        "hgb_p90": joblib.load(MODELS_DIR / "hgb_p90.joblib"),
        "conformal": joblib.load(MODELS_DIR / "conformal_predictor.joblib"),
    }


def _find_nearest_districts(
    districts_df: pd.DataFrame,
    lat: float,
    lon: float,
    k: int = 5,
) -> pd.DataFrame:
    """Compute exact Haversine nearest neighbors among real California districts."""
    dists = haversine_km(
        lat,
        lon,
        districts_df["Latitude"].to_numpy(),
        districts_df["Longitude"].to_numpy(),
    )
    nearest_idx = np.argsort(dists)[:k]
    out = districts_df.iloc[nearest_idx].copy()
    out["DistanceKm"] = dists[nearest_idx]
    return out


def _render_header(benchmark: dict[str, Any], districts: pd.DataFrame) -> None:
    """Render terminal title and 6-KPI executive strip."""
    st.markdown(
        "### California Housing Geospatial Valuation & Uncertainty Lab `(scikit-learn)`"
    )
    st.caption(
        "Applied Spatial Econometrics & Production ML Diagnostics — "
        "Haversine + K-Means RBF Feature Engineering · Spatial Block Leakage Audit · "
        "$500k Right-Censoring · Moran's I · Split Conformal & Quantile GBDT"
    )

    test_by_model = {r["model"]: r for r in benchmark["test_evaluation"]}
    best = test_by_model["HistGBDT_Spatial"]
    censor = benchmark["censoring_audit"]
    conf = benchmark["uncertainty_summary"]["conformal"]

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("Districts Audited", f"{censor['n_total']:,}")
    c2.metric("Median Value", f"${districts['MedHouseVal'].median():.1f}k")
    c3.metric(
        "Capped @ $500k",
        f"{censor['capped_share_pct']:.2f}%",
        f"{censor['n_capped']:,} districts",
    )
    c4.metric(
        "Best Test RMSE",
        f"${best['rmse']:.1f}k",
        f"Uncensored: ${best['uncensored_rmse']:.1f}k",
    )
    c5.metric(
        "Best Test R²",
        f"{best['r2']:.3f}",
        f"Uncensored: {best['uncensored_r2']:.3f}",
    )
    c6.metric(
        "Conformal 90% Cov",
        f"{conf['empirical_coverage_pct']:.1f}%",
        f"±${conf['q_hat_k']:.1f}k half-width",
    )


def _render_tab_atlas(districts: pd.DataFrame) -> None:
    """Tab 1: California Geospatial Atlas + Coastal Cliff + Censoring Audit."""
    ctrl_col1, ctrl_col2 = st.columns([1.2, 1.0])
    metric_options = {
        "True Median Value ($k)": "MedHouseVal",
        "Predicted Value ($k)": "pred_hgb_spatial",
        "Signed Residual Error ($k)": "residual_hgb_spatial",
        "Quantile Uncertainty Width (P90 − P10)": "quantile_width",
    }
    subset_options = [
        "All 20,640 Districts",
        "Held-Out Test Split Only (4,128)",
        "Capped >= $500k Districts Only (992)",
    ]
    with ctrl_col1:
        selected_label = st.radio(
            "Map Surface Layer",
            options=list(metric_options.keys()),
            horizontal=True,
            key="atlas_metric_radio",
        )
    with ctrl_col2:
        selected_subset = st.selectbox(
            "District Scope",
            options=subset_options,
            index=0,
            key="atlas_subset_select",
        )

    if selected_subset.startswith("Held-Out"):
        map_df = districts[districts["split"] == "test"]
    elif selected_subset.startswith("Capped"):
        map_df = districts[districts["is_capped"]]
    else:
        map_df = districts

    left_col, right_col = st.columns([1.45, 1.0])
    with left_col:
        fig_map = plot_california_map(
            map_df,
            color_col=metric_options[selected_label],
            height=580,
        )
        _render_plotly(fig_map, key="atlas_map_fig")

    with right_col:
        _render_plotly(plot_coastal_gradient(districts, height=285), key="atlas_coastal_fig")
        _render_plotly(plot_censoring_histogram(districts, height=280), key="atlas_censor_fig")


def _render_tab_benchmark(benchmark: dict[str, Any], ablation: dict[str, Any]) -> None:
    """Tab 2: Location Ablation, Spatial Block Leakage Audit & Moran's I."""
    lift = ablation["lift_summary"]
    cv_rows = benchmark["cv_comparison"]
    hgb_cv = next(r for r in cv_rows if r["model"] == "HistGBDT_Spatial")
    moran_by_model = {r["model"]: r["morans_i"] for r in benchmark["morans_i"]}

    st.markdown(
        f"""
        <div class="terminal-banner">
            <strong>Key Spatial Econometrics Proof:</strong>
            Adding engineered geospatial features (Haversine hub distances + K-Means RBF kernels) lifts
            <strong>Ridge</strong> test R² by <strong>+{lift['Ridge']['r2_gain_eng_spatial_over_no_loc']:.3f}</strong>
            and <strong>HistGBDT</strong> test R² by <strong>+{lift['HistGBDT']['r2_gain_eng_spatial_over_no_loc']:.3f}</strong>.
            Switching from leaky Random 5-Fold CV to Spatial Block CV exposes a
            <strong>+${hgb_cv['leakage_gap_rmse_k']:.1f}k RMSE</strong> unseen-region generalization gap, while
            residual Moran's I drops from <strong>{moran_by_model['OLS_Raw']:.3f}</strong> (OLS_Raw) to
            <strong>{moran_by_model['HistGBDT_Spatial']:.3f}</strong> (HistGBDT_Spatial).
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_a, col_b = st.columns(2)
    with col_a:
        _render_plotly(
            plot_location_ablation(ablation["ablation_results"], height=410),
            key="ablation_chart",
        )
    with col_b:
        _render_plotly(
            plot_cv_leakage_comparison(cv_rows, height=410),
            key="cv_leakage_chart",
        )

    col_c, col_d = st.columns([1.25, 1.0])
    with col_c:
        st.markdown("**Full Benchmark: Random CV vs. Spatial Block CV & Held-Out Test Audit**")
        cv_map = {r["model"]: r for r in cv_rows}
        table_rows = []
        for t in benchmark["test_evaluation"]:
            m_name = t["model"]
            c_info = cv_map[m_name]
            table_rows.append(
                {
                    "Model": m_name,
                    "Random CV RMSE ($k)": round(c_info["random_cv"]["fold_rmse_mean"], 2),
                    "Spatial CV RMSE ($k)": round(c_info["spatial_block_cv"]["fold_rmse_mean"], 2),
                    "Leakage Gap (+$k)": round(c_info["leakage_gap_rmse_k"], 2),
                    "Test RMSE ($k)": round(t["rmse"], 2),
                    "Uncensored RMSE ($k)": round(t["uncensored_rmse"], 2),
                    "Test R²": round(t["r2"], 4),
                    "Moran's I": round(t["morans_i"], 4),
                }
            )
        st.dataframe(pd.DataFrame(table_rows), hide_index=True, width="stretch")

    with col_d:
        _render_plotly(
            plot_morans_i_comparison(benchmark["morans_i"], height=350),
            key="morans_i_chart",
        )


def _render_tab_diagnostics(
    pred_eval: pd.DataFrame,
    benchmark: dict[str, Any],
    feat_imp: pd.DataFrame,
) -> None:
    """Tab 3: Residuals, Uncertainty Calibration & Permutation/PDP Interpretability."""
    r1_c1, r1_c2 = st.columns(2)
    with r1_c1:
        _render_plotly(plot_predicted_vs_actual(pred_eval, height=390), key="pred_actual_chart")
    with r1_c2:
        _render_plotly(plot_residuals_vs_predicted(pred_eval, height=390), key="resid_pred_chart")

    unc = benchmark["uncertainty_summary"]
    conf_dec = unc["conformal"]["by_decile"]
    quant_dec = unc["quantile_gbdt"]["by_decile"]
    reg_w = unc["quantile_gbdt"]["regional_width_summary"]

    st.caption(
        f"Heteroscedastic Quantile GBDT Band Width — Coastal Hubs (< 25 km): "
        f"mean **${reg_w['coastal_lt_25km']['mean_quantile_width_k']:.1f}k** | "
        f"Inland Districts (>= 50 km): mean **${reg_w['inland_ge_50km']['mean_quantile_width_k']:.1f}k** | "
        f"Split Conformal constant width: **${unc['conformal']['mean_width_k']:.1f}k** "
        f"(empirical test coverage **{unc['conformal']['empirical_coverage_pct']:.1f}%**)"
    )

    r2_c1, r2_c2 = st.columns(2)
    with r2_c1:
        _render_plotly(
            plot_uncertainty_calibration(
                conf_dec,
                quant_dec,
                nominal_pct=unc["conformal"]["nominal_coverage_pct"],
                height=380,
            ),
            key="unc_cal_chart",
        )
    with r2_c2:
        _render_plotly(
            plot_regional_uncertainty_widths(conf_dec, quant_dec, height=380),
            key="unc_width_chart",
        )

    r3_c1, r3_c2 = st.columns(2)
    with r3_c1:
        _render_plotly(plot_permutation_importance(feat_imp, height=380), key="perm_imp_chart")
    with r3_c2:
        pdp_features = sorted(feat_imp.loc[feat_imp["record_type"] == "pdp", "feature"].unique())
        selected_pdp = st.selectbox(
            "Inspect 1D Partial Dependence Profile",
            options=pdp_features,
            index=pdp_features.index("MedInc") if "MedInc" in pdp_features else 0,
            key="pdp_feature_select",
        )
        _render_plotly(plot_pdp_curve(feat_imp, selected_pdp, height=330), key="pdp_curve_chart")


def _apply_preset_to_state(preset_name: str) -> None:
    """Synchronize quick-fill preset values into Streamlit widget state."""
    preset = CITY_PRESETS[preset_name]
    for col in RAW_FEATURE_NAMES:
        st.session_state[f"sim_{col}"] = float(preset[col])


def _render_tab_simulator(districts: pd.DataFrame, models: dict[str, Any]) -> None:
    """Tab 4: Live District Valuation Simulator with preset quick-fills & nearest real peers."""
    if "sim_MedInc" not in st.session_state:
        _apply_preset_to_state("San Francisco Bay")

    preset_cols = st.columns([1.2, 2.8])
    with preset_cols[0]:
        chosen_preset = st.selectbox(
            "City Quick-Fill Preset",
            options=list(CITY_PRESETS.keys()),
            index=0,
            key="sim_preset_select",
        )
    with preset_cols[1]:
        st.write("")
        if st.button("Apply City Preset to Form", key="apply_preset_btn"):
            _apply_preset_to_state(chosen_preset)

    left_form, right_out = st.columns([1.0, 1.45])
    with left_form:
        with st.form("district_valuation_form"):
            st.markdown("**District Geospatial & Census Inputs**")
            f_c1, f_c2 = st.columns(2)
            with f_c1:
                lat = st.number_input(
                    "Latitude", min_value=32.0, max_value=42.5, step=0.01, key="sim_Latitude"
                )
                med_inc = st.number_input(
                    "Median Income ($10k)",
                    min_value=0.4,
                    max_value=20.0,
                    step=0.1,
                    key="sim_MedInc",
                )
                ave_rooms = st.number_input(
                    "Ave Rooms / Household",
                    min_value=1.0,
                    max_value=25.0,
                    step=0.1,
                    key="sim_AveRooms",
                )
                population = st.number_input(
                    "District Population",
                    min_value=10.0,
                    max_value=25000.0,
                    step=50.0,
                    key="sim_Population",
                )
            with f_c2:
                lon = st.number_input(
                    "Longitude", min_value=-125.0, max_value=-114.0, step=0.01, key="sim_Longitude"
                )
                house_age = st.number_input(
                    "Median House Age (yrs)",
                    min_value=1.0,
                    max_value=60.0,
                    step=1.0,
                    key="sim_HouseAge",
                )
                ave_bedrms = st.number_input(
                    "Ave Bedrooms / Household",
                    min_value=0.3,
                    max_value=10.0,
                    step=0.05,
                    key="sim_AveBedrms",
                )
                ave_occup = st.number_input(
                    "Ave Occupancy",
                    min_value=0.8,
                    max_value=15.0,
                    step=0.1,
                    key="sim_AveOccup",
                )

            submitted = st.form_submit_button("Predict District Value", type="primary")
            if submitted or "last_sim_input" not in st.session_state:
                st.session_state["last_sim_input"] = {
                    "MedInc": float(med_inc),
                    "HouseAge": float(house_age),
                    "AveRooms": float(ave_rooms),
                    "AveBedrms": float(ave_bedrms),
                    "Population": float(population),
                    "AveOccup": float(ave_occup),
                    "Latitude": float(lat),
                    "Longitude": float(lon),
                }

    query_row = pd.DataFrame([st.session_state["last_sim_input"]], columns=list(RAW_FEATURE_NAMES))
    pred_hgb, conf_low, conf_high = models["conformal"].predict_interval(query_row)
    pred_ridge = float(models["ridge_spatial"].predict(query_row)[0])
    q10 = float(models["hgb_p10"].predict(query_row)[0])
    q50 = float(models["hgb_p50"].predict(query_row)[0])
    q90 = float(models["hgb_p90"].predict(query_row)[0])
    q_low, q_med, q_high = sorted((q10, q50, q90))

    q_lat = float(query_row["Latitude"].iloc[0])
    q_lon = float(query_row["Longitude"].iloc[0])
    hub_dists = {
        hub.name: float(haversine_km(q_lat, q_lon, hub.latitude, hub.longitude))
        for hub in CALIFORNIA_HUBS
    }
    nearest_hub_name = min(hub_dists, key=hub_dists.get)  # type: ignore[arg-type]
    nearest_hub_km = hub_dists[nearest_hub_name]

    nearest_df = _find_nearest_districts(districts, lat=q_lat, lon=q_lon, k=5)

    with right_out:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("HistGBDT Valuation", f"${float(pred_hgb[0]):.1f}k")
        m2.metric("Ridge Spatial Baseline", f"${pred_ridge:.1f}k")
        m3.metric(
            "90% Conformal Band",
            f"${float(conf_low[0]):.0f}k – ${float(conf_high[0]):.0f}k",
            f"±${float(models['conformal'].q_hat_):.1f}k",
        )
        m4.metric(
            "Quantile P10–P90",
            f"${q_low:.0f}k – ${q_high:.0f}k",
            f"P50: ${q_med:.1f}k | Width ${q_high - q_low:.0f}k",
        )

        d1, d2, d3 = st.columns(3)
        d1.metric("Distance to SF", f"{hub_dists['San Francisco']:.1f} km")
        d2.metric("Distance to LA", f"{hub_dists['Los Angeles']:.1f} km")
        d3.metric("Nearest Hub", f"{nearest_hub_km:.1f} km", nearest_hub_name)

        bg_sample = districts.sample(n=min(3000, len(districts)), random_state=42)
        sim_map = plot_california_map(
            bg_sample,
            color_col="MedHouseVal",
            title="Simulated District Location & 5 Nearest Real Districts",
            height=360,
            custom_point={"Latitude": q_lat, "Longitude": q_lon},
            neighbor_points=nearest_df,
            zoom=5.7,
            center={"lat": q_lat, "lon": q_lon},
        )
        _render_plotly(sim_map, key="sim_location_map")

        st.markdown("**5 Nearest Real California Census Districts**")
        peer_view = nearest_df[
            [
                "DistanceKm",
                "Latitude",
                "Longitude",
                "MedInc",
                "HouseAge",
                "MedHouseVal",
                "pred_hgb_spatial",
                "p10",
                "p90",
            ]
        ].rename(
            columns={
                "DistanceKm": "Dist (km)",
                "MedInc": "MedInc ($10k)",
                "MedHouseVal": "True Value ($k)",
                "pred_hgb_spatial": "Predicted ($k)",
                "p10": "P10 ($k)",
                "p90": "P90 ($k)",
            }
        )
        st.dataframe(peer_view.round(2), hide_index=True, width="stretch")


def main() -> None:
    """Render the 4-tab Geospatial Valuation & ML Diagnostics Terminal."""
    data = load_dashboard_data()
    models = load_models()
    benchmark = data["benchmark"]
    ablation = data["ablation"]
    districts = data["districts_map"]
    pred_eval = data["predictions_eval"]
    feat_imp = data["feature_importance"]

    _render_header(benchmark, districts)

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "1. California Geospatial Atlas",
            "2. Benchmark, Ablation & Leakage",
            "3. Residuals, Uncertainty & PDP",
            "4. Live Valuation Simulator",
        ]
    )

    with tab1:
        _render_tab_atlas(districts)
    with tab2:
        _render_tab_benchmark(benchmark, ablation)
    with tab3:
        _render_tab_diagnostics(pred_eval, benchmark, feat_imp)
    with tab4:
        _render_tab_simulator(districts, models)


if __name__ == "__main__":
    main()
