# Technical Project Report: Machine Learning-Based MOSFET Threshold Voltage Prediction Using Electrical Characterization Data

## 1. Executive Summary

This project develops and validates a reproducible Machine Learning (ML) pipeline that predicts the constant-current threshold voltage (`Extracted_Vth`) of an NMOS transistor from electrical characterization features extracted from **ngspice 47** transfer-characteristic (`ID–VGS`) simulations.

> **Important Scope Clarification:** All simulation data is generated using an **educational SPICE Level-1 (Shichman–Hodges) NMOS model** (`LEVEL=1`). It is **not** a TSMC 180 nm BSIM3v3 PDK model, and the results reflect simulated long-channel Level-1 device physics rather than measured silicon wafers or industrial foundry data.

Starting from a single preliminary baseline simulation (`N = 1`, `Extracted_Vth = 0.744009 V` at `0.01 V` step), we first verified parameter and temperature sensitivity in ngspice 47, then generated **300 unique, validated transfer curves** using stratified Latin Hypercube Sampling (`seed=42`). Across 29 leak-free electrical and operating features (excluding `VTO`, `KP`, and `LAMBDA`), **Random Forest Regression** achieved the best generalization performance on the 80:20 held-out test set (`MAE = 12.99 mV`, `RMSE = 15.67 mV`, `R² = 0.9911`) and unseen-channel-length `GroupKFold` (`RMSE = 20.15 ± 3.93 mV`, `R² = 0.9868`).

---

## 2. Phase 1 & 2: Baseline Audit and ngspice 47 Sensitivity Verification

### 2.1 Initial Project Status
Only one raw curve existed on disk (`simulation/mosfet_output.csv`, 201 sweep points, `VGS = 0–2 V`, step `0.01 V`, `VDS = 1 V`, `W = 10 µm`, `L = 1 µm`, `VTO = 0.7 V`, `KP = 100 µA/V²`, `LAMBDA = 0.02 V⁻¹`). Its constant-current threshold (`I_ref = 100 nA × W/L = 1.0 µA`) was `0.744009 V`, matching the analytical Level-1 saturation value (`0.744281 V`) within `0.27 mV`. Because all 201 rows belong to a single device (`N = 1`), the initial data was unsuitable for supervised learning.

### 2.2 Temperature & One-at-a-Time (OAT) Probe Results (ngspice 47)
Before running the 300-case sweep, a 15-case OAT probe verified MOS1 behavior (`simulation/simulation_outputs/probe/probe_sensitivity_results.csv`):

| Parameter Sweep | Condition | Extracted `Vth` (V) | `ID` @ `VGS = 1.5 V` (µA) | Physical Behavior Observed |
|---|---|---:|---:|---|
| Baseline | `VTO=0.7, KP=100u, W/L=10, VDS=1.0, T=27°C` | 0.74424 | 326.39 | Matches analytical Level-1 |
| Temperature | `TEMP = -20 °C` → `85 °C` → `125 °C` | 0.78486 → 0.69255 → 0.65604 | 374.41 → 288.00 → 269.56 | `ΔVth = -128.83 mV` (`≈ -0.89 mV/°C`); ZTC crossover near `VGS ≈ 1.05 V` |
| `VTO` | `0.40 V` → `1.00 V` | 0.44424 → 1.04424 | 612.00 → 127.49 | Exact `+0.600 V` shift |
| `KP` | `60 µA/V²` → `180 µA/V²` | 0.75711 → 0.73291 | 195.83 → 587.50 | Higher `KP` reduces CC `Vth` by `24.2 mV` |
| `W/L` | `2` (`2/1` and `10/5`) → `50` (`50/1`) | 0.74424 → 0.74425 | 65.28 → 1631.94 | Exact 25× current scaling; `Vth` invariant to `W/L` under normalized `I_ref` |
| `VDS` | `0.5 V` → `2.5 V` | 0.74447 → 0.74359 | 277.75 → 335.99 | Weak CLM shift (`-0.89 mV`); strong triode-to-saturation effect |

---

## 3. Dataset Design, Feature Engineering & Validation

### 3.1 Controlled LHS Sweep
- **Total simulations:** 300 unique runs (**300 valid, 0 failed**, executed in 3.3 s via ngspice 47).
- **Sweep:** `VGS = 0.000 V` to `2.500 V`, step `0.005 V` (501 points per curve), `TNOM = 27 °C`.
- **Sampled ranges:** `VTO ∈ [0.40, 1.00] V`, `KP ∈ [60, 180] µA/V²`, `LAMBDA ∈ [0.005, 0.06] V⁻¹`, `W ∈ [2, 50] µm` (log-uniform), `L ∈ {0.5, 1.0, 1.8, 3.0, 5.0} µm` (60/family), `VDS ∈ [0.50, 2.50] V`, `TEMP ∈ [-20, 125] °C`.
- **Target extraction:** Constant-current criterion `I_ref = 100e-9 * (W / L)` evaluated by linear interpolation on the first crossing interval.
- **Target range:** `Extracted_Vth ∈ [0.3685, 1.0508] V`, mean `0.7181 V`, std `0.1787 V`, 300 unique values.

### 3.2 Physical Meaning of Engineered Features (29 ML Inputs)
1. **Device geometry & bias (`W_um`, `L_um`, `W_over_L`, `VDS_V`, `TEMP_C`):** Operating context controlling channel current magnitude, triode/saturation transition, and temperature scaling.
2. **Drain current at fixed bias points (`ID_VGS_0p5` … `ID_VGS_2p5`):** Direct transfer-curve samples characterizing turn-on and strong-inversion drive current.
3. **Geometry-normalized currents (`ID_norm_VGS_1p0` … `2p5` = `ID / (W/L)`):** Removes the confounding linear scaling with transistor aspect ratio `W/L`. Pearson correlation with `Extracted_Vth` jumped from **`-0.416`** (`ID_VGS_1p0`) to **`-0.882`** (`ID_norm_VGS_1p0`).
4. **Log-compressed currents (`log10_ID_VGS_0p7`, `0p9`, `1p2`, `1p5`):** Resolves weak/moderate-inversion turn-on across 9 decades of current (`10⁻¹² A` to `10⁻² A`). `log10_ID_VGS_0p7` has the strongest linear correlation (`r = -0.904`).
5. **Transconductance & peak current (`gm_at_1p2_S`, `1p5_S`, `2p0_S`, `gm_max_S`, `ID_max_A`):** Derived strictly from numerical gradient `dID/dVGS`; captures slope evolution and saturation-to-triode transitions.

### 3.3 Validation & Anti-Leakage Verification
All checks in `python/02_data_preprocessing.py` passed (`all_validation_checks_passed = True`):
- Missing / infinite / negative values: **0 / 0 / 0**
- Exact / feature / `sim_id` duplicates: **0 / 0 / 0**
- Non-monotonic `ID–VGS` rows: **0**
- `VTO`, `KP`, `LAMBDA`, and analytical check columns present in `MOSFET_Master_Dataset.csv`: **NONE** (isolated inside `dataset/simulation_metadata.csv`).

---

## 4. Machine Learning Methodology & Results

All three regressors were trained inside Scikit-learn `Pipeline` objects with `GridSearchCV` (5-fold CV, `neg_root_mean_squared_error`) on an **80:20 Vth-quantile-stratified split** (240 train / 60 test).

### 4.1 Model Comparison Table (Actual Held-Out Test Metrics, N = 60)

| Model | Tuned Hyperparameters | MAE (V) | MSE (V²) | RMSE (V) | R² |
|---|---|---:|---:|---:|---:|
| **KNN** | `n_neighbors=7, p=1, weights='distance'` | 0.04035 | 0.002576 | 0.05075 | 0.9070 |
| **Decision Tree** | `max_depth=8, min_samples_split=10, min_samples_leaf=1` | 0.02038 | 0.000640 | 0.02531 | 0.9769 |
| **Random Forest** *(Best)* | `n_estimators=100, max_depth=10, min_samples_leaf=1` | **0.01299** | **0.000246** | **0.01567** | **0.9911** |

### 4.2 Generalization & Overfitting Analysis

| Model | Train RMSE (mV) | 5-Fold CV RMSE (mV) | Test RMSE (mV) | GroupKFold (Unseen `L`) RMSE (mV) | High-`VGS` Only (`≥1.2 V`) Test RMSE (mV) | High-`VGS` Only R² |
|---|---:|---:|---:|---:|---:|---:|
| KNN | 0.00 | 53.09 ± 6.26 | 50.75 | 58.98 ± 11.08 | 106.49 | 0.5906 |
| Decision Tree | 12.38 | 33.21 ± 2.36 | 25.31 | 31.26 ± 3.51 | 94.13 | 0.6801 |
| Random Forest | 7.25 | 20.04 ± 2.98 | 15.67 | 20.15 ± 3.93 | 71.94 | 0.8132 |

**Key analytical findings:**
1. **Random Forest** delivers the lowest CV RMSE (`20.04 mV`), lowest test RMSE (`15.67 mV`), and tightest unseen-`L` generalization (`20.15 mV`). It was selected strictly by 5-fold CV RMSE (not by peeking at the test set) and saved to `models/best_model.pkl`.
2. **KNN with `weights='distance'`** achieves `0.00 mV` training error (expected exact memorization of training points under zero-distance inverse weighting) and suffers from the curse of dimensionality across 29 features, explaining its higher test error (`50.75 mV`) despite `StandardScaler`.
3. **GroupKFold (`L` families) matches random 5-fold CV** because the educational Level-1 model does not capture short-channel `Vth` roll-off; when `I_ref` scales with `W/L`, `Extracted_Vth` is physically invariant to `L`.
4. **High-`VGS` proximity sensitivity:** Excluding turn-on features (`VGS ≤ 1.0 V`) increases test RMSE substantially (`15.7 → 71.9 mV` for RF, `25.3 → 94.1 mV` for DT, `50.8 → 106.5 mV` for KNN). This demonstrates honestly that the strongest accuracy comes from observing weak/moderate-inversion currents near `Vth` (`log10_ID_VGS_0p7`, `ID_VGS_0p6`, `ID_norm_VGS_1p0`), whereas extrapolating solely from strong inversion (`VGS ≥ 1.2 V`) is a harder inverse problem because `KP(T)` and `Vth` trade off against each other.
5. **Cautious feature-importance interpretation:** Because `ID` features at adjacent `VGS` biases are collinear, MDI and permutation importances share credit across correlated turn-on currents. Both MDI and held-out test permutation importance agree on the top three signals (`log10_ID_VGS_0p7`, `ID_VGS_0p6`, `ID_norm_VGS_1p0`).

---

## 5. Limitations

1. **Educational Level-1 physics:** Lacks subthreshold exponential conduction (`ID` hits the `gmin` floor below `VTO`), velocity saturation, DIBL, short-channel `Vth` roll-off, quantum/poly-depletion effects, and real gate leakage.
2. **No noise or process mismatch:** Simulated curves are noiseless and deterministic; real lab SMU measurements include quantization noise, contact resistance, and self-heating.
3. **Zero body bias (`VSB = 0`):** Bulk is tied to source; body-effect shifts (`ΔVth(VSB)`) are not yet modeled.
4. **Interpolation granularity:** Linear interpolation on a `0.005 V` `VGS` step introduces sub-millivolt discretization error relative to the continuous analytical curve.

---

## 6. Future Scope

1. **PDK / BSIM3v3–BSIM4 upgrade:** Integrate an authentic, verified BSIM3v3/BSIM4 model card (e.g., open-source SKY130 or verified 180 nm PDK) to capture subthreshold swing, DIBL, and true `L`-dependent `Vth` roll-off (where `GroupKFold` over `L` becomes a much tougher test).
2. **Body-bias & corner sweeps:** Add `VSB` sweeps and SS/TT/FF process corners, plus realistic measurement noise injection to evaluate robustness.
3. **Alternative extraction benchmarks:** Compare constant-current `Vth` against linear-extrapolation (`gm_max` intercept) and second-derivative (`d²ID/dVGS²`) extraction methods.
4. **Compact inverse modeling:** Investigate predicting `Vth` strictly from 2–3 sparse high-`VGS` measurements plus `TEMP` and `VDS` using physics-informed features (e.g., `√ID` linearity).

---

## 7. Generated Artifacts

- **Plots (`results/plots/`):** `eda_transfer_curves_sample.png`, `eda_temp_sensitivity_probe.png`, `eda_vth_distribution.png`, `eda_feature_distributions.png`, `eda_correlation_heatmap.png`, `eda_scatter_vs_vth.png`, `eda_pairplot.png`, `eda_data_quality_summary.png`, `model_actual_vs_predicted.png`, `model_residuals.png`, `model_performance_comparison.png`, `model_error_distribution.png`, `model_feature_importance.png`, `model_knn_hyperparameter.png`, `model_vgs_proximity_sensitivity.png`.
- **Tables & Metrics:** `results/model_comparison.csv`, `results/metrics/data_validation_report.json`, `results/metrics/cv_search_results.json`, `results/metrics/detailed_evaluation.json`, `results/metrics/feature_importance.csv`, `results/metrics/knn_cv_results.csv`, `results/metrics/eda_descriptive_stats.csv`, `results/metrics/eda_correlation_with_vth.csv`.
- **Saved Models:** `models/best_model.pkl`, `models/knn_model.pkl`, `models/dt_model.pkl`, `models/rf_model.pkl`.
- **Notebook:** `python/MOSFET_ML_Project.ipynb` (local & Google Colab compatible).
