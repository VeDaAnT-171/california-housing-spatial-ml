# California Housing Geospatial Valuation & Uncertainty Lab (`scikit-learn`)

[![CI](https://github.com/VeDaAnT-171/california-housing-spatial-ml/actions/workflows/ci.yml/badge.svg)](https://github.com/VeDaAnT-171/california-housing-spatial-ml/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.5%2B-orange)
![Streamlit](https://img.shields.io/badge/Streamlit-1.45%2B-FF4B4B)
![Tests](https://img.shields.io/badge/pytest-14%20passed-brightgreen)
![Lint](https://img.shields.io/badge/ruff-clean-brightgreen)

An applied machine learning and spatial econometrics engineering codebase modelling median house values across **20,640 California census districts** using leakage-proof `scikit-learn` pipelines, **Haversine + K-Means RBF geospatial feature engineering**, **Spatial Block Cross-Validation**, **\$500,001 right-censoring audits**, **Residual Moran's $I$ diagnostics**, and **Split Conformal + Quantile GBDT uncertainty quantification**.

---

## Why This Goes Beyond Standard California Housing Tutorials

| Engineering Layer | Typical Tutorial Script | This Spatial Econometrics Repository |
| :--- | :--- | :--- |
| **Feature Engineering** | Feeds raw 8 census columns straight into OLS/GBM | Custom `BaseEstimator` transformers: **Haversine distances** to 5 CA economic anchors, **12 K-Means RBF kernels**, training-clipped **housing ratios**, and log density transforms |
| **Validation Discipline** | Single random `train_test_split` | Stratified **70/10/20 Train/Cal/Test** split + **Random 5-Fold CV vs. Spatial Block 5-Fold `GroupKFold`** (15 geographic blocks) exposing spatial leakage |
| **Data Censoring Audit** | Ignores target ceiling at \$500,001 | Explicitly tags **992 right-censored districts (4.81%)** (`MedHouseVal >= $500.0k`) and reports **All Districts vs. Uncensored (`< $500k`)** metrics |
| **Uncertainty & Spatial Stats** | Bare point RMSE / $R^2$ printout | **90% Split Conformal Prediction** (`89.49%` test coverage), heteroscedastic **Quantile GBDT (`P10/P50/P90`)**, **Residual Moran's $I$**, **Location Ablation**, and **Permutation / 1D PDP** |
| **Deployment Architecture** | Re-downloads & retrains inside Streamlit | Decoupled offline CLI (`scripts/run_pipeline.py`) exports **7.62 MB** of `.joblib`/`.parquet`/`.json` artifacts for instant zero-network dashboard startup |

---

## Mathematical Foundations

### 1. Haversine Hub Distances & Gaussian Spatial RBF Kernels
Raw `(Latitude, Longitude)` coordinates cannot represent radial coastal price cliffs in linear hedonic models. We compute great-circle distance $d_{\text{hav}}$ to 5 California hubs (San Francisco, San Jose / Silicon Valley, Los Angeles, San Diego, Sacramento) and fit $K=12$ K-Means spatial centroids $\mu_k$ strictly inside training folds:

$$d_{\text{hav}}(\phi_1, \lambda_1; \phi_2, \lambda_2) = 2R \arcsin\!\sqrt{\sin^2\!\left(\frac{\Delta\phi}{2}\right) + \cos\phi_1\cos\phi_2\sin^2\!\left(\frac{\Delta\lambda}{2}\right)}, \qquad \psi_k(x) = \exp\!\left(-\gamma \Vert x_{\text{geo}} - \mu_k \Vert_2^2\right)$$

### 2. Regularized Hedonic Regression vs. Quantile Gradient Boosting
We compare OLS and Ridge Regression ($\min_\beta \Vert y - X\beta \Vert_2^2 + \lambda \Vert \beta \Vert_2^2$) with and without spatial engineering against `HistGradientBoostingRegressor` trained under squared error and pinball quantile losses for $\tau \in \{0.10, 0.50, 0.90\}$:

$$\rho_\tau(u) = u\left(\tau - \mathbb{I}_{u < 0}\right)$$

### 3. Residual Spatial Autocorrelation (Global Moran's $I$)
Using a sparse $k=8$ nearest-neighbor spatial weight matrix $W$, we test whether model residuals $e_i = y_i - \hat{y}_i$ still exhibit geographic clustering:

$$I = \frac{N}{\sum_{i,j} w_{ij}} \frac{\sum_{i,j} w_{ij} e_i e_j}{\sum_i e_i^2}$$

### 4. Distribution-Free Split Conformal Prediction
Calibrating nonconformity scores $s_i = |y_i - \hat{f}(x_i)|$ on the held-out 10% calibration split ($n_{\text{cal}} = 2{,}065$) yields finite-sample quantile $\hat{q}_{1-\alpha}$ guaranteeing marginal coverage $\ge 1 - \alpha$:

$$\hat{q}_{1-\alpha} = s_{(\lceil (1-\alpha)(n_{\text{cal}} + 1) \rceil)}, \qquad \mathbb{P}\!\left(y_{\text{new}} \in \left[\hat{f}(x_{\text{new}}) - \hat{q}_{1-\alpha},\; \hat{f}(x_{\text{new}}) + \hat{q}_{1-\alpha}\right]\right) \ge 1 - \alpha$$

---

## System Architecture

```mermaid
flowchart LR
    A["California Housing (20,640 Districts)"] --> B["Stratified 70/10/20 Split + Censoring Audit"]
    B --> C["Leakage-Proof Sklearn ColumnTransformer (Ratios + Haversine + 12 K-Means RBF)"]
    C --> D["5-Model Benchmark (Random 5-Fold vs Spatial Block GroupKFold)"]
    C --> E["3-Tier Location Ablation (No Location -> Raw Lat/Lon -> Engineered)"]
    C --> F["HistGBDT_Spatial + Quantile P10/P50/P90 + Split Conformal (cal=10%)"]
    D & E & F --> G["artifacts/ (7.62 MB: Parquet, JSON, compressed joblib)"]
    G --> H["Streamlit 4-Tab Geospatial Valuation Terminal (app/dashboard.py)"]
```

---

## Empirical Results & Spatial Econometrics Findings

### Model Benchmark: Random CV vs. Spatial Block CV & Held-Out Test Audit

| Model | Random 5-Fold RMSE (\$k) | Spatial Block 5-Fold RMSE (\$k) | Leakage Gap (+\$k) | Test RMSE (\$k) | Uncensored Test RMSE (`< $500k`) | Test $R^2$ | Residual Moran's $I$ ($k=8$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `OLS_Raw` | \$72.83k ($R^2=0.601$) | \$73.79k ($R^2=0.550$) | +\$0.96k | \$74.66k | \$66.65k | 0.5776 | 0.4052 |
| `Ridge_Spatial` | \$64.17k ($R^2=0.690$) | \$84.56k ($R^2=0.333$) | +\$20.39k | \$65.49k | \$58.68k | 0.6750 | 0.2993 |
| `RandomForest_Spatial` | \$46.72k ($R^2=0.836$) | \$72.04k ($R^2=0.553$) | +\$25.33k | \$48.19k | \$44.75k | 0.8240 | 0.1281 |
| `HistGBDT_Raw` | \$45.10k ($R^2=0.847$) | \$66.04k ($R^2=0.643$) | +\$20.94k | \$46.11k | \$43.00k | 0.8389 | 0.0746 |
| **`HistGBDT_Spatial`** | **\$43.21k ($R^2=0.860$)** | **\$71.58k ($R^2=0.555$)** | **+\$28.37k** | **\$45.53k** | **\$42.60k** | **0.8429** | **0.0675** |

### Controlled Location Ablation (Proving Why Location Beats Everything)

| Model Family | Tier 1: No Location (6 features) | Tier 2: Raw Lat/Lon (8 features) | Tier 3: Engineered Spatial (32 features) | Total Spatial Lift |
| :--- | :---: | :---: | :---: | :---: |
| **Ridge** | $R^2 = 0.5105$ (\$80.37k RMSE) | $R^2 = 0.5777$ (\$74.65k RMSE) | $R^2 = 0.6750$ (\$65.49k RMSE) | **+$0.1644 $R^2$ / -\$14.88k RMSE** |
| **HistGBDT** | $R^2 = 0.6846$ (\$64.52k RMSE) | $R^2 = 0.8389$ (\$46.11k RMSE) | $R^2 = 0.8429$ (\$45.53k RMSE) | **+$0.1583 $R^2$ / -\$18.98k RMSE** |

### Key Takeaways
1. **Location Dominates Pricing Power**: Permutation importance (10 repeats) on `HistGBDT_Spatial` ranks **`Latitude` (+\$45.50k RMSE)** and **`Longitude` (+\$43.93k RMSE)** ahead of **`MedInc` (+\$40.98k RMSE)**, **`AveOccup` (+\$18.02k)**, and **`AveRooms` (+\$8.63k)**.
2. **Spatial Feature Engineering Linearizes Geography**: Adding Haversine hub distances and K-Means RBF kernels lifts linear `Ridge` by **+16.4 percentage points of $R^2$** over non-spatial census features and **+9.7 points** over raw `(Latitude, Longitude)`.
3. **Random CV Hides Spatial Extrapolation Error**: Random 5-Fold CV leaks adjacent census tracts across folds. Holding out entire California regions via Spatial Block `GroupKFold` reveals a **+\$28.37k RMSE** generalization gap for `HistGBDT_Spatial`.
4. **Right-Censoring Bias at \$500,001**: Removing the **992 capped districts (4.81%)** reduces `HistGBDT_Spatial` test RMSE from **\$45.53k** to **\$42.60k**, isolating true valuation accuracy from artificial census truncation.
5. **Residual Moran's $I$ Collapses by 6x**: `OLS_Raw` leaves heavy spatial clustering in residuals ($I = 0.4052$, $z = 55.65$), while `HistGBDT_Spatial` drives residual spatial autocorrelation down to **$I = 0.0675$**.
6. **Calibrated Conformal Coverage vs. Heteroscedastic Quantiles**: Split Conformal calibration achieves **89.49% empirical test coverage** ($\hat{q}_{0.90} = \pm\$67.39\text{k}$, targeting 90%), whereas uncalibrated Quantile GBDT (`P10–P90`) captures regional heteroscedasticity—**\$86.58k** mean width near coastal hubs (`< 25 km`) vs. **\$71.41k** inland (`>= 50 km`)—with `67.64%` uncalibrated empirical coverage.

---

## Repository Structure

```text
├── .github/workflows/ci.yml              # GitHub Actions CI: ruff check . & pytest -v
├── artifacts/                            # Pre-built offline artifacts (7.62 MB total)
│   ├── benchmark_summary.json            # Random vs Spatial Block CV, uncensored metrics, Moran's I
│   ├── spatial_ablation.json             # 3-tier location ablation results & lift summary
│   ├── predictions_eval.parquet          # 4,128 held-out test districts + intervals & residuals
│   ├── districts_map.parquet             # 20,640 districts with OOF predictions for mapping
│   ├── feature_importance.parquet        # Permutation importance (10 repeats) & 1D PDP profiles
│   └── models/                           # ridge_spatial, hgb_main, hgb_p10/p50/p90, conformal_predictor
├── src/housing_ml/                       # Installable Python package
│   ├── config.py                         # California hubs, censoring cap ($500k), presets, seeds
│   ├── data/                             # loader.py (Parquet cache + censoring) & splits.py
│   ├── features/                         # geospatial.py (Haversine + RBF) & ratios.py
│   ├── models/                           # pipelines.py & conformal.py (SplitConformalRegressor)
│   ├── evaluation/                       # metrics.py, spatial_stats.py (Moran's I), interpretability.py
│   └── visualization/                    # plots.py (dark-theme Plotly maps & diagnostic charts)
├── scripts/run_pipeline.py               # Offline CLI training, CV audit, calibration & export
├── app/dashboard.py                      # 4-tab Streamlit Geospatial Valuation Terminal
├── notebooks/california_spatial_study.ipynb
├── tests/                                # Deterministic synthetic + artifact integrity tests
├── pyproject.toml
└── requirements.txt                      # Clean runtime dependencies for Streamlit Cloud
```

---

## Quickstart

### 1. Install Package & Run Tests
```bash
pip install -e .
ruff check .
pytest -v
```

### 2. Re-run the Offline Training & Audit Pipeline
```bash
python scripts/run_pipeline.py
```

### 3. Launch the Interactive Dashboard Locally
```bash
streamlit run app/dashboard.py
```

---

## Deploying to Streamlit Community Cloud

Because `artifacts/` is pre-computed and committed (< 8 MB), Streamlit Community Cloud boots instantaneously with **zero internet downloads and zero model training at startup**:

1. Push this repository to GitHub (ensuring `artifacts/` and `requirements.txt` are included).
2. Open [share.streamlit.io](https://share.streamlit.io) and click **New app**.
3. Select your repository, branch (`main`), and set **Main file path** to:
   ```text
   app/dashboard.py
   ```
4. Ensure Python version is **3.11** or **3.12** in Advanced Settings and click **Deploy**.
