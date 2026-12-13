"""Offline training, CV benchmarking, spatial diagnostics, and artifact export CLI."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import mean_pinball_loss

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from housing_ml.config import (  # noqa: E402
    ARTIFACTS_DIR,
    CONFORMAL_ALPHA,
    COORDINATE_COLUMNS,
    CV_N_SPLITS,
    MORAN_K_NEIGHBORS,
    RANDOM_STATE,
    RAW_FEATURE_NAMES,
    SPATIAL_BLOCK_CLUSTERS,
    TARGET_NAME,
)
from housing_ml.data import (  # noqa: E402
    compute_censoring_audit,
    get_random_cv_splits,
    get_spatial_block_cv_splits,
    load_california_housing,
    make_stratified_train_cal_test_split,
)
from housing_ml.evaluation import (  # noqa: E402
    build_interpretability_table,
    compute_interval_metrics,
    compute_morans_i,
    compute_regression_metrics,
)
from housing_ml.features.geospatial import GeospatialFeatureEngineer  # noqa: E402
from housing_ml.models import (  # noqa: E402
    SpatialValuationModel,
    SplitConformalRegressor,
    build_ablation_pipelines,
    build_benchmark_pipelines,
    build_quantile_pipelines,
)
from housing_ml.models.conformal import evaluate_conformal_by_tier  # noqa: E402


def _log(msg: str) -> None:
    """Print progress line immediately with stdout flush."""
    print(msg, flush=True)


def _evaluate_cv_folds(
    estimator: Any,
    X: pd.DataFrame,
    y: np.ndarray,
    is_capped: np.ndarray,
    splits: list[tuple[np.ndarray, np.ndarray]],
) -> dict[str, Any]:
    """Run deterministic cross-validation returning fold-level and OOF metrics."""
    oof_preds = np.empty(len(y), dtype=np.float64)
    fold_metrics: list[dict[str, float | int]] = []

    for train_idx, val_idx in splits:
        model = clone(estimator)
        model.fit(X.iloc[train_idx], y[train_idx])
        val_pred = np.asarray(model.predict(X.iloc[val_idx]), dtype=np.float64)
        oof_preds[val_idx] = val_pred
        fold_metrics.append(
            compute_regression_metrics(
                y[val_idx],
                val_pred,
                is_capped=is_capped[val_idx],
            )
        )

    oof_summary = compute_regression_metrics(y, oof_preds, is_capped=is_capped)
    rmses = [float(m["rmse"]) for m in fold_metrics]
    r2s = [float(m["r2"]) for m in fold_metrics]
    maes = [float(m["mae"]) for m in fold_metrics]

    return {
        "oof_preds": oof_preds,
        "oof_rmse": float(oof_summary["rmse"]),
        "oof_mae": float(oof_summary["mae"]),
        "oof_r2": float(oof_summary["r2"]),
        "oof_mape": float(oof_summary["mape"]),
        "oof_uncensored_rmse": float(oof_summary["uncensored_rmse"]),
        "oof_uncensored_r2": float(oof_summary["uncensored_r2"]),
        "fold_rmse_mean": float(np.mean(rmses)),
        "fold_rmse_std": float(np.std(rmses, ddof=1)),
        "fold_mae_mean": float(np.mean(maes)),
        "fold_mae_std": float(np.std(maes, ddof=1)),
        "fold_r2_mean": float(np.mean(r2s)),
        "fold_r2_std": float(np.std(r2s, ddof=1)),
    }


def _evaluate_oof_subset(
    estimator: Any,
    X: pd.DataFrame,
    y: np.ndarray,
    splits: list[tuple[np.ndarray, np.ndarray]],
) -> np.ndarray:
    """Compute honest out-of-fold predictions for non-test rows for map visualization."""
    oof_preds = np.empty(len(y), dtype=np.float64)
    for train_idx, val_idx in splits:
        model = clone(estimator)
        model.fit(X.iloc[train_idx], y[train_idx])
        oof_preds[val_idx] = np.asarray(model.predict(X.iloc[val_idx]), dtype=np.float64)
    return oof_preds


def run_pipeline(artifacts_dir: Path = ARTIFACTS_DIR, refresh_data: bool = False) -> None:
    """Execute end-to-end training, spatial leakage audit, ablation, calibration, and export."""
    t_start = time.perf_counter()
    models_dir = artifacts_dir / "models"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    _log("[1/6] Loading California Housing dataset and auditing right-censoring...")
    df = load_california_housing(refresh=refresh_data)
    censoring_info = compute_censoring_audit(df)
    _log(
        f"      Loaded {censoring_info['n_total']:,} districts | "
        f"Capped >= $500k: {censoring_info['n_capped']:,} ({censoring_info['capped_share_pct']:.2f}%)"
    )

    splits = make_stratified_train_cal_test_split(df, random_state=RANDOM_STATE)
    X_all = df[list(RAW_FEATURE_NAMES)].reset_index(drop=True)
    y_all = df[TARGET_NAME].to_numpy(dtype=np.float64)
    is_capped_all = df["is_capped"].to_numpy(dtype=bool)

    _log("[2/6] Running 5-Fold Random CV vs. 5-Fold Spatial Block CV across 5 models...")
    random_cv_splits = get_random_cv_splits(X_all, n_splits=CV_N_SPLITS, random_state=RANDOM_STATE)
    spatial_cv_splits, spatial_blocks_all = get_spatial_block_cv_splits(
        X_all,
        n_splits=CV_N_SPLITS,
        n_blocks=SPATIAL_BLOCK_CLUSTERS,
        random_state=RANDOM_STATE,
    )

    benchmark_pipelines = build_benchmark_pipelines(random_state=RANDOM_STATE)
    cv_rows: list[dict[str, Any]] = []
    cv_cache: dict[str, dict[str, Any]] = {}
    oof_hgb_spatial_full: np.ndarray | None = None
    oof_ridge_spatial_full: np.ndarray | None = None

    for model_name, pipe in benchmark_pipelines.items():
        rand_res = _evaluate_cv_folds(pipe, X_all, y_all, is_capped_all, random_cv_splits)
        spat_res = _evaluate_cv_folds(pipe, X_all, y_all, is_capped_all, spatial_cv_splits)
        cv_cache[model_name] = {"random": rand_res, "spatial": spat_res}
        if model_name == "HistGBDT_Spatial":
            oof_hgb_spatial_full = rand_res["oof_preds"]
        elif model_name == "Ridge_Spatial":
            oof_ridge_spatial_full = rand_res["oof_preds"]

        rmse_leakage_gap = float(spat_res["fold_rmse_mean"] - rand_res["fold_rmse_mean"])
        r2_leakage_gap = float(rand_res["fold_r2_mean"] - spat_res["fold_r2_mean"])

        cv_rows.append(
            {
                "model": model_name,
                "random_cv": {k: v for k, v in rand_res.items() if k != "oof_preds"},
                "spatial_block_cv": {k: v for k, v in spat_res.items() if k != "oof_preds"},
                "leakage_gap_rmse_k": rmse_leakage_gap,
                "leakage_gap_r2": r2_leakage_gap,
            }
        )
        _log(
            f"      {model_name:<21} | Rand RMSE={rand_res['fold_rmse_mean']:.2f}k "
            f"(R2={rand_res['fold_r2_mean']:.3f}) | Spatial RMSE={spat_res['fold_rmse_mean']:.2f}k "
            f"(R2={spat_res['fold_r2_mean']:.3f}) | Gap=+{rmse_leakage_gap:.2f}k"
        )

    _log("[3/6] Fitting production models on 70% train, calibrating conformal on 10% cal...")
    fitted_benchmarks: dict[str, Any] = {}
    test_eval_rows: list[dict[str, Any]] = []
    test_preds_map: dict[str, np.ndarray] = {}
    morans_rows: list[dict[str, Any]] = []

    coords_test = splits.X_test[list(COORDINATE_COLUMNS)]

    for model_name, pipe in benchmark_pipelines.items():
        fitted = clone(pipe).fit(splits.X_train, splits.y_train)
        fitted_benchmarks[model_name] = fitted

        y_pred_test = np.asarray(fitted.predict(splits.X_test), dtype=np.float64)
        test_preds_map[model_name] = y_pred_test
        metrics = compute_regression_metrics(
            splits.y_test,
            y_pred_test,
            is_capped=splits.is_capped_test,
        )
        residuals_test = splits.y_test - y_pred_test
        moran = compute_morans_i(
            coords=coords_test,
            residuals=residuals_test,
            k_neighbors=MORAN_K_NEIGHBORS,
        )
        test_eval_rows.append({"model": model_name, **metrics, "morans_i": moran["morans_i"]})
        morans_rows.append({"model": model_name, **moran})
        _log(
            f"      Test {model_name:<20} | RMSE={metrics['rmse']:.2f}k | "
            f"Uncensored RMSE={metrics['uncensored_rmse']:.2f}k | R2={metrics['r2']:.4f} | "
            f"Moran's I={moran['morans_i']:.4f}"
        )

    valuation_model = SpatialValuationModel(alpha=CONFORMAL_ALPHA, random_state=RANDOM_STATE)
    valuation_model.point_model = fitted_benchmarks["HistGBDT_Spatial"]
    valuation_model.linear_model = fitted_benchmarks["Ridge_Spatial"]
    for q_pipe in valuation_model.quantile_models.values():
        q_pipe.fit(splits.X_train, splits.y_train)

    conformal = SplitConformalRegressor(
        estimator=valuation_model.point_model,
        alpha=CONFORMAL_ALPHA,
    ).calibrate(splits.X_cal, splits.y_cal)
    valuation_model.conformal_predictor = conformal

    test_unc_df = valuation_model.predict_with_uncertainty(splits.X_test)
    conformal_metrics = compute_interval_metrics(
        splits.y_test,
        test_unc_df["conformal_lower_k"],
        test_unc_df["conformal_upper_k"],
    )
    quantile_metrics = compute_interval_metrics(
        splits.y_test,
        test_unc_df["p10_k"],
        test_unc_df["p90_k"],
    )

    conformal_deciles = evaluate_conformal_by_tier(
        splits.y_test,
        test_unc_df["pred_hgb_k"],
        test_unc_df["conformal_lower_k"],
        test_unc_df["conformal_upper_k"],
    )
    quantile_deciles = evaluate_conformal_by_tier(
        splits.y_test,
        test_unc_df["p50_k"],
        test_unc_df["p10_k"],
        test_unc_df["p90_k"],
    )

    coastal_mask = test_unc_df["MinMajorCityDistKm"].to_numpy() < 25.0
    inland_mask = test_unc_df["MinMajorCityDistKm"].to_numpy() >= 50.0
    regional_widths = {
        "coastal_lt_25km": {
            "count": int(np.sum(coastal_mask)),
            "mean_quantile_width_k": float(np.mean(test_unc_df.loc[coastal_mask, "quantile_width_k"])),
            "median_quantile_width_k": float(
                np.median(test_unc_df.loc[coastal_mask, "quantile_width_k"])
            ),
            "conformal_width_k": float(2.0 * conformal.q_hat_),
        },
        "inland_ge_50km": {
            "count": int(np.sum(inland_mask)),
            "mean_quantile_width_k": float(np.mean(test_unc_df.loc[inland_mask, "quantile_width_k"])),
            "median_quantile_width_k": float(
                np.median(test_unc_df.loc[inland_mask, "quantile_width_k"])
            ),
            "conformal_width_k": float(2.0 * conformal.q_hat_),
        },
    }

    pinball_losses = {
        "p10": float(mean_pinball_loss(splits.y_test, test_unc_df["p10_k"], alpha=0.10)),
        "p50": float(mean_pinball_loss(splits.y_test, test_unc_df["p50_k"], alpha=0.50)),
        "p90": float(mean_pinball_loss(splits.y_test, test_unc_df["p90_k"], alpha=0.90)),
    }
    _log(
        f"      Conformal 90% Test Coverage={conformal_metrics['coverage_pct']:.2f}% "
        f"(q_hat=+-{conformal.q_hat_:.2f}k, width={conformal_metrics['mean_width']:.2f}k)"
    )
    _log(
        f"      Quantile P10-P90 Coverage={quantile_metrics['coverage_pct']:.2f}% | "
        f"Coastal Width={regional_widths['coastal_lt_25km']['mean_quantile_width_k']:.2f}k vs "
        f"Inland Width={regional_widths['inland_ge_50km']['mean_quantile_width_k']:.2f}k"
    )

    _log("[4/6] Running Controlled Location Ablation Study (No Location -> Raw Lat/Lon -> Engineered)...")
    ablation_suites = build_ablation_pipelines(random_state=RANDOM_STATE)
    ablation_rows: list[dict[str, Any]] = []
    tier3_map = {"Ridge": "Ridge_Spatial", "HistGBDT": "HistGBDT_Spatial"}

    for family_name, tiers in ablation_suites.items():
        for tier_name, pipe in tiers.items():
            if tier_name == "Engineered Spatial":
                bench_key = tier3_map[family_name]
                y_pred_test = test_preds_map[bench_key]
                test_m = next(r for r in test_eval_rows if r["model"] == bench_key)
                moran_m = next(r for r in morans_rows if r["model"] == bench_key)
                rand_cv = cv_cache[bench_key]["random"]
                spat_cv = cv_cache[bench_key]["spatial"]
            else:
                fitted = clone(pipe).fit(splits.X_train, splits.y_train)
                y_pred_test = np.asarray(fitted.predict(splits.X_test), dtype=np.float64)
                test_m = compute_regression_metrics(
                    splits.y_test,
                    y_pred_test,
                    is_capped=splits.is_capped_test,
                )
                moran_m = compute_morans_i(
                    coords=coords_test,
                    residuals=splits.y_test - y_pred_test,
                    k_neighbors=MORAN_K_NEIGHBORS,
                )
                rand_cv = _evaluate_cv_folds(pipe, X_all, y_all, is_capped_all, random_cv_splits)
                spat_cv = _evaluate_cv_folds(pipe, X_all, y_all, is_capped_all, spatial_cv_splits)

            ablation_rows.append(
                {
                    "model_family": family_name,
                    "tier": tier_name,
                    "test_rmse": float(test_m["rmse"]),
                    "test_mae": float(test_m["mae"]),
                    "test_r2": float(test_m["r2"]),
                    "uncensored_rmse": float(test_m["uncensored_rmse"]),
                    "uncensored_r2": float(test_m["uncensored_r2"]),
                    "morans_i": float(moran_m["morans_i"]),
                    "random_cv_rmse": float(rand_cv["fold_rmse_mean"]),
                    "random_cv_r2": float(rand_cv["fold_r2_mean"]),
                    "spatial_cv_rmse": float(spat_cv["fold_rmse_mean"]),
                    "spatial_cv_r2": float(spat_cv["fold_r2_mean"]),
                }
            )
            _log(
                f"      {family_name:<8} | {tier_name:<18} | Test RMSE={test_m['rmse']:.2f}k | "
                f"Test R2={test_m['r2']:.4f} | Moran's I={moran_m['morans_i']:.4f}"
            )

    _log("[5/6] Computing Permutation Importance (10 repeats), 1D PDPs, and OOF map summary...")
    interp_df = build_interpretability_table(
        estimator=valuation_model.point_model,
        X_test=splits.X_test,
        y_test=splits.y_test,
        n_repeats=10,
        grid_resolution=50,
        random_state=RANDOM_STATE,
    )

    predictions_eval = splits.X_test.copy()
    predictions_eval[TARGET_NAME] = splits.y_test
    predictions_eval["is_capped"] = splits.is_capped_test
    predictions_eval["spatial_block"] = spatial_blocks_all[splits.test_idx]
    predictions_eval["pred_ols_raw"] = test_preds_map["OLS_Raw"]
    predictions_eval["pred_ridge_spatial"] = test_preds_map["Ridge_Spatial"]
    predictions_eval["pred_rf_spatial"] = test_preds_map["RandomForest_Spatial"]
    predictions_eval["pred_hgb_raw"] = test_preds_map["HistGBDT_Raw"]
    predictions_eval["pred_hgb_spatial"] = test_unc_df["pred_hgb_k"].to_numpy()
    predictions_eval["residual_ols_raw"] = splits.y_test - test_preds_map["OLS_Raw"]
    predictions_eval["residual_ridge_spatial"] = splits.y_test - test_preds_map["Ridge_Spatial"]
    predictions_eval["residual_hgb_spatial"] = splits.y_test - test_unc_df["pred_hgb_k"].to_numpy()
    predictions_eval["conformal_lower"] = test_unc_df["conformal_lower_k"].to_numpy()
    predictions_eval["conformal_upper"] = test_unc_df["conformal_upper_k"].to_numpy()
    predictions_eval["conformal_width"] = (
        predictions_eval["conformal_upper"] - predictions_eval["conformal_lower"]
    )
    predictions_eval["conformal_covered"] = (
        (splits.y_test >= predictions_eval["conformal_lower"].to_numpy())
        & (splits.y_test <= predictions_eval["conformal_upper"].to_numpy())
    )
    predictions_eval["p10"] = test_unc_df["p10_k"].to_numpy()
    predictions_eval["p50"] = test_unc_df["p50_k"].to_numpy()
    predictions_eval["p90"] = test_unc_df["p90_k"].to_numpy()
    predictions_eval["quantile_width"] = test_unc_df["quantile_width_k"].to_numpy()
    predictions_eval["quantile_covered"] = (
        (splits.y_test >= predictions_eval["p10"].to_numpy())
        & (splits.y_test <= predictions_eval["p90"].to_numpy())
    )
    for dist_col in (
        "dist_sf_km",
        "dist_sj_km",
        "dist_la_km",
        "dist_sd_km",
        "dist_sac_km",
        "MinMajorCityDistKm",
    ):
        predictions_eval[dist_col] = test_unc_df[dist_col].to_numpy()

    q_pipes = build_quantile_pipelines(random_state=RANDOM_STATE)
    oof_p10_full = _evaluate_oof_subset(q_pipes["p10"], X_all, y_all, random_cv_splits)
    oof_p50_full = _evaluate_oof_subset(q_pipes["p50"], X_all, y_all, random_cv_splits)
    oof_p90_full = _evaluate_oof_subset(q_pipes["p90"], X_all, y_all, random_cv_splits)

    assert oof_hgb_spatial_full is not None and oof_ridge_spatial_full is not None
    full_pred_hgb = oof_hgb_spatial_full.copy()
    full_pred_ridge = oof_ridge_spatial_full.copy()
    full_p10 = oof_p10_full.copy()
    full_p50 = oof_p50_full.copy()
    full_p90 = oof_p90_full.copy()

    full_pred_hgb[splits.test_idx] = predictions_eval["pred_hgb_spatial"].to_numpy()
    full_pred_ridge[splits.test_idx] = predictions_eval["pred_ridge_spatial"].to_numpy()
    full_p10[splits.test_idx] = predictions_eval["p10"].to_numpy()
    full_p50[splits.test_idx] = predictions_eval["p50"].to_numpy()
    full_p90[splits.test_idx] = predictions_eval["p90"].to_numpy()

    q_full_sorted = np.sort(np.column_stack([full_p10, full_p50, full_p90]), axis=1)
    geo_calc = GeospatialFeatureEngineer().fit(splits.X_train)
    geo_all_arr = geo_calc.transform(X_all[list(COORDINATE_COLUMNS)])
    geo_all_cols = list(geo_calc.get_feature_names_out())
    geo_all_df = pd.DataFrame(geo_all_arr, columns=geo_all_cols)

    split_labels = np.full(len(df), "train", dtype=object)
    split_labels[splits.cal_idx] = "cal"
    split_labels[splits.test_idx] = "test"

    districts_map = X_all.copy()
    districts_map[TARGET_NAME] = y_all
    districts_map["is_capped"] = is_capped_all
    districts_map["split"] = split_labels
    districts_map["spatial_block"] = spatial_blocks_all
    districts_map["dist_sf_km"] = geo_all_df["dist_sf_km"].to_numpy()
    districts_map["dist_la_km"] = geo_all_df["dist_la_km"].to_numpy()
    districts_map["MinMajorCityDistKm"] = geo_all_df["MinMajorCityDistKm"].to_numpy()
    districts_map["pred_hgb_spatial"] = full_pred_hgb
    districts_map["pred_ridge_spatial"] = full_pred_ridge
    districts_map["residual_hgb_spatial"] = y_all - full_pred_hgb
    districts_map["p10"] = q_full_sorted[:, 0]
    districts_map["p50"] = q_full_sorted[:, 1]
    districts_map["p90"] = q_full_sorted[:, 2]
    districts_map["quantile_width"] = q_full_sorted[:, 2] - q_full_sorted[:, 0]
    districts_map["conformal_lower"] = full_pred_hgb - conformal.q_hat_
    districts_map["conformal_upper"] = full_pred_hgb + conformal.q_hat_

    _log("[6/6] Exporting compact Parquet, JSON, and compressed joblib artifacts...")
    predictions_eval.to_parquet(artifacts_dir / "predictions_eval.parquet", index=False)
    districts_map.to_parquet(artifacts_dir / "districts_map.parquet", index=False)
    interp_df.to_parquet(artifacts_dir / "feature_importance.parquet", index=False)

    joblib.dump(fitted_benchmarks["Ridge_Spatial"], models_dir / "ridge_spatial.joblib", compress=3)
    joblib.dump(fitted_benchmarks["HistGBDT_Spatial"], models_dir / "hgb_main.joblib", compress=3)
    joblib.dump(valuation_model.quantile_models["p10"], models_dir / "hgb_p10.joblib", compress=3)
    joblib.dump(valuation_model.quantile_models["p50"], models_dir / "hgb_p50.joblib", compress=3)
    joblib.dump(valuation_model.quantile_models["p90"], models_dir / "hgb_p90.joblib", compress=3)
    joblib.dump(conformal, models_dir / "conformal_predictor.joblib", compress=3)

    benchmark_summary = {
        "metadata": {
            "dataset_name": "California Housing (sklearn.datasets.fetch_california_housing)",
            "n_total": len(df),
            "split_sizes": {
                "train": len(splits.train_idx),
                "cal": len(splits.cal_idx),
                "test": len(splits.test_idx),
            },
            "cv_n_splits": CV_N_SPLITS,
            "spatial_block_clusters": SPATIAL_BLOCK_CLUSTERS,
            "moran_k_neighbors": MORAN_K_NEIGHBORS,
            "conformal_alpha": CONFORMAL_ALPHA,
            "random_state": RANDOM_STATE,
        },
        "censoring_audit": {
            **censoring_info,
            "test_n_capped": int(np.sum(splits.is_capped_test)),
            "test_capped_share_pct": float(100.0 * np.mean(splits.is_capped_test)),
        },
        "cv_comparison": cv_rows,
        "test_evaluation": test_eval_rows,
        "morans_i": morans_rows,
        "uncertainty_summary": {
            "conformal": {
                "alpha": CONFORMAL_ALPHA,
                "nominal_coverage_pct": float(100.0 * (1.0 - CONFORMAL_ALPHA)),
                "empirical_coverage_pct": float(conformal_metrics["coverage_pct"]),
                "q_hat_k": float(conformal.q_hat_),
                "mean_width_k": float(conformal_metrics["mean_width"]),
                "n_cal": conformal.n_cal_,
                "by_decile": conformal_deciles,
            },
            "quantile_gbdt": {
                "empirical_coverage_pct": float(quantile_metrics["coverage_pct"]),
                "mean_width_k": float(quantile_metrics["mean_width"]),
                "median_width_k": float(quantile_metrics["median_width"]),
                "pinball_losses": pinball_losses,
                "by_decile": quantile_deciles,
                "regional_width_summary": regional_widths,
            },
        },
    }

    ablation_summary = {
        "ablation_results": ablation_rows,
        "lift_summary": _compute_ablation_lift(ablation_rows),
    }

    (artifacts_dir / "benchmark_summary.json").write_text(
        json.dumps(benchmark_summary, indent=2),
        encoding="utf-8",
    )
    (artifacts_dir / "spatial_ablation.json").write_text(
        json.dumps(ablation_summary, indent=2),
        encoding="utf-8",
    )

    total_bytes = sum(p.stat().st_size for p in artifacts_dir.rglob("*") if p.is_file())
    elapsed = time.perf_counter() - t_start
    _log(
        f"[DONE] Exported all artifacts to {artifacts_dir} "
        f"({total_bytes / (1024 * 1024):.2f} MB total) in {elapsed:.1f}s."
    )


def _compute_ablation_lift(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute relative R2 and RMSE gains across the 3 ablation tiers per model family."""
    lift: dict[str, Any] = {}
    for family in ("Ridge", "HistGBDT"):
        by_tier = {r["tier"]: r for r in rows if r["model_family"] == family}
        t1 = by_tier["No Location"]
        t2 = by_tier["Raw Lat/Lon"]
        t3 = by_tier["Engineered Spatial"]
        lift[family] = {
            "r2_gain_raw_loc_over_no_loc": float(t2["test_r2"] - t1["test_r2"]),
            "r2_gain_eng_spatial_over_no_loc": float(t3["test_r2"] - t1["test_r2"]),
            "r2_gain_eng_spatial_over_raw_loc": float(t3["test_r2"] - t2["test_r2"]),
            "rmse_reduction_eng_over_no_loc_k": float(t1["test_rmse"] - t3["test_rmse"]),
            "rmse_reduction_eng_over_raw_k": float(t2["test_rmse"] - t3["test_rmse"]),
        }
    return lift


def main() -> None:
    """CLI entrypoint for offline geospatial training and artifact generation."""
    parser = argparse.ArgumentParser(
        description="Run California Housing geospatial training, CV leakage audit, and artifact export."
    )
    parser.add_argument(
        "--artifacts-dir",
        type=Path,
        default=ARTIFACTS_DIR,
        help="Destination directory for exported artifacts.",
    )
    parser.add_argument(
        "--refresh-data",
        action="store_true",
        help="Force refetching California Housing data instead of reading cached Parquet.",
    )
    args = parser.parse_args()
    run_pipeline(artifacts_dir=args.artifacts_dir, refresh_data=args.refresh_data)


if __name__ == "__main__":
    main()
