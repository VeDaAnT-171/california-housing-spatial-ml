"""Verification tests for pre-built artifacts, schema integrity, and benchmark thresholds."""

from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd

from housing_ml.config import ARTIFACTS_DIR, MODELS_DIR, RAW_FEATURE_NAMES


def test_committed_artifacts_exist_and_compact() -> None:
    """All expected artifact files must exist and stay well under the 15 MB budget."""
    expected_files = [
        ARTIFACTS_DIR / "benchmark_summary.json",
        ARTIFACTS_DIR / "spatial_ablation.json",
        ARTIFACTS_DIR / "predictions_eval.parquet",
        ARTIFACTS_DIR / "districts_map.parquet",
        ARTIFACTS_DIR / "feature_importance.parquet",
        MODELS_DIR / "ridge_spatial.joblib",
        MODELS_DIR / "hgb_main.joblib",
        MODELS_DIR / "hgb_p10.joblib",
        MODELS_DIR / "hgb_p50.joblib",
        MODELS_DIR / "hgb_p90.joblib",
        MODELS_DIR / "conformal_predictor.joblib",
    ]
    for path in expected_files:
        assert path.exists(), f"Missing expected artifact: {path}"

    total_bytes = sum(p.stat().st_size for p in ARTIFACTS_DIR.rglob("*") if p.is_file())
    assert total_bytes < 15 * 1024 * 1024


def test_benchmark_and_ablation_metrics_meet_thresholds() -> None:
    """Verify scientific findings: HistGBDT_Spatial R2 >= 0.80, Ridge lift, Moran's I drop, leakage gap."""
    benchmark = json.loads((ARTIFACTS_DIR / "benchmark_summary.json").read_text(encoding="utf-8"))
    ablation = json.loads((ARTIFACTS_DIR / "spatial_ablation.json").read_text(encoding="utf-8"))

    assert benchmark["metadata"]["n_total"] == 20640
    assert benchmark["censoring_audit"]["n_capped"] == 992

    test_by_model = {row["model"]: row for row in benchmark["test_evaluation"]}
    assert test_by_model["HistGBDT_Spatial"]["r2"] >= 0.80
    assert test_by_model["Ridge_Spatial"]["r2"] > test_by_model["OLS_Raw"]["r2"]
    assert test_by_model["HistGBDT_Spatial"]["rmse"] < test_by_model["OLS_Raw"]["rmse"]

    moran_by_model = {row["model"]: row["morans_i"] for row in benchmark["morans_i"]}
    assert moran_by_model["HistGBDT_Spatial"] < moran_by_model["OLS_Raw"]
    assert moran_by_model["Ridge_Spatial"] < moran_by_model["OLS_Raw"]

    conf_cov = benchmark["uncertainty_summary"]["conformal"]["empirical_coverage_pct"]
    assert 85.0 <= conf_cov <= 95.0

    # Spatial Block CV must expose higher error than Random CV (spatial leakage audit)
    for row in benchmark["cv_comparison"]:
        assert row["spatial_block_cv"]["fold_rmse_mean"] > row["random_cv"]["fold_rmse_mean"]

    # Engineered Spatial must beat No Location across both Ridge and HistGBDT
    ab_rows = {(r["model_family"], r["tier"]): r for r in ablation["ablation_results"]}
    for family in ("Ridge", "HistGBDT"):
        assert ab_rows[(family, "Engineered Spatial")]["test_r2"] > ab_rows[(family, "No Location")]["test_r2"]
        assert ab_rows[(family, "Engineered Spatial")]["test_rmse"] < ab_rows[(family, "No Location")]["test_rmse"]


def test_parquet_tables_and_serialized_models_load_cleanly() -> None:
    """Parquet tables have valid bounds and serialized joblib models predict cleanly."""
    pred_eval = pd.read_parquet(ARTIFACTS_DIR / "predictions_eval.parquet")
    districts = pd.read_parquet(ARTIFACTS_DIR / "districts_map.parquet")
    feat_imp = pd.read_parquet(ARTIFACTS_DIR / "feature_importance.parquet")

    assert len(pred_eval) == 4128
    assert len(districts) == 20640
    assert not pred_eval.isna().any().any()
    assert not districts.isna().any().any()

    assert np.all(pred_eval["conformal_lower"] <= pred_eval["pred_hgb_spatial"])
    assert np.all(pred_eval["pred_hgb_spatial"] <= pred_eval["conformal_upper"])
    assert np.all(pred_eval["p10"] <= pred_eval["p50"])
    assert np.all(pred_eval["p50"] <= pred_eval["p90"])

    perm_rows = feat_imp[feat_imp["record_type"] == "permutation"]
    assert set(perm_rows["feature"]) == set(RAW_FEATURE_NAMES)
    pdp_rows = feat_imp[feat_imp["record_type"] == "pdp"]
    assert {"MedInc", "MinMajorCityDistKm", "Latitude", "HouseAge"}.issubset(
        set(pdp_rows["feature"])
    )

    sample = pred_eval[list(RAW_FEATURE_NAMES)].iloc[:5]
    ridge_model = joblib.load(MODELS_DIR / "ridge_spatial.joblib")
    hgb_model = joblib.load(MODELS_DIR / "hgb_main.joblib")
    conformal_model = joblib.load(MODELS_DIR / "conformal_predictor.joblib")

    assert ridge_model.predict(sample).shape == (5,)
    assert hgb_model.predict(sample).shape == (5,)
    y_pred, low, high = conformal_model.predict_interval(sample)
    assert np.all(low <= y_pred) and np.all(y_pred <= high)
