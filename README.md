# Machine Learning-Based MOSFET Threshold Voltage Prediction Using Electrical Characterization Data

> **Model Disclaimer:** All simulations in this repository use an **educational SPICE Level-1 (Shichman–Hodges) NMOS model** executed in **ngspice 47**. This project does **not** use a TSMC 180 nm BSIM3v3 PDK model, does **not** claim industrial foundry accuracy, and does **not** represent measured silicon devices.

---

## Project Overview

This reproducible Machine Learning project predicts the constant-current extracted threshold voltage (`Extracted_Vth`) of an NMOS transistor from electrical characterization features derived directly from ngspice `ID–VGS` transfer curves.

- **Data source:** 300 independently configured educational Level-1 NMOS simulations generated via stratified Latin Hypercube Sampling (`seed=42`) across 5 discrete channel-length (`L`) families (`0.5, 1.0, 1.8, 3.0, 5.0 µm`).
- **Threshold extraction:** Constant-current method applied identically to every curve:
  $$I_{\text{ref}} = 100\text{ nA} \times \frac{W}{L}$$
  with linear interpolation (`np.interp`) on the first crossing interval.
- **Anti-leakage guarantee:** Internal spice model parameters (`VTO`, `KP`, `LAMBDA`) and analytical checks are stored exclusively in `dataset/simulation_metadata.csv` for audit/reproducibility and are **excluded** from `dataset/MOSFET_Master_Dataset.csv` and all ML inputs.
- **Models compared (Scikit-learn):**
  1. K-Nearest Neighbors (`KNN`) Regressor (`StandardScaler` + `KNeighborsRegressor`)
  2. Decision Tree Regressor
  3. Random Forest Regressor (additional benchmark)

---

## Key Results (80:20 Held-Out Test Set, N = 60)

| Model | MAE (V) | MSE (V²) | RMSE (V) | R² | 5-Fold CV RMSE (V) | GroupKFold (unseen `L`) RMSE (V) | High-`VGS` Only (`≥1.2 V`) Test RMSE (V) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **KNN** | 0.04035 | 0.002576 | 0.05075 | 0.9070 | 0.05309 ± 0.00626 | 0.05898 ± 0.01108 | 0.10649 (`R² = 0.5906`) |
| **Decision Tree** | 0.02038 | 0.000640 | 0.02531 | 0.9769 | 0.03321 ± 0.00236 | 0.03126 ± 0.00351 | 0.09413 (`R² = 0.6801`) |
| **Random Forest** *(Best)* | **0.01299** | **0.000246** | **0.01567** | **0.9911** | **0.02004 ± 0.00298** | **0.02015 ± 0.00393** | **0.07194** (`R² = 0.8132`) |

> All metrics are actual measured outputs from `python/05_model_training.py` and `python/06_model_evaluation.py`.

---

## Repository Structure

```text
MOSFET-ML-Project/
├── simulation/
│   ├── mosfet.cir                     # Original baseline Level-1 netlist (preserved)
│   ├── mosfet_output.csv              # Original baseline CSV (preserved)
│   └── simulation_outputs/
│       ├── probe/                     # Phase 2 TEMP & OAT sensitivity probe runs
│       └── run_001.cir/.csv ... run_300.cir/.csv
│
├── dataset/
│   ├── raw/
│   │   └── baseline_mosfet_output.csv # Archive copy of original baseline curve
│   ├── simulation_metadata.csv        # Full spice provenance (VTO/KP/LAMBDA; audit only)
│   └── MOSFET_Master_Dataset.csv      # Clean ML dataset (300 rows x 32 cols, 29 features)
│
├── python/
│   ├── analyze_data.py                # Original exploratory script (preserved)
│   ├── 00_probe_sensitivity.py        # ngspice 47 TEMP & OAT sensitivity probe
│   ├── 00_generate_simulations.py     # 300-case stratified LHS ngspice sweep runner
│   ├── 01_data_loading.py             # Raw curve & metadata audit
│   ├── 02_data_preprocessing.py       # Validation, monotonicity & anti-leakage checks
│   ├── 03_eda.py                      # EDA figures & descriptive statistics
│   ├── 04_feature_extraction.py       # Curve-to-feature builder for master CSV
│   ├── 05_model_training.py           # GridSearchCV training, GroupKFold & sensitivity
│   ├── 06_model_evaluation.py         # Metrics table, permutation importance & plots
│   ├── build_notebook.py              # Script that generates MOSFET_ML_Project.ipynb
│   └── MOSFET_ML_Project.ipynb        # Local & Google Colab-compatible notebook
│
├── models/
│   ├── knn_model.pkl
│   ├── dt_model.pkl
│   ├── rf_model.pkl
│   ├── best_model.pkl                 # Selected Random Forest pipeline
│   └── training_artifacts.joblib
│
├── results/
│   ├── plots/                         # 8 EDA figures + 7 model evaluation figures
│   ├── metrics/                       # JSON validation, CV, correlation & importance CSVs
│   ├── model_comparison.csv
│   └── PROJECT_REPORT.md              # Concise technical project report
│
├── requirements.txt
└── README.md
```

---

## Reproducing the Full Pipeline

### 1. Install Python dependencies
```powershell
pip install -r requirements.txt
```

### 2. Run simulation sweep (requires ngspice 47 on PATH)
```powershell
python python/00_probe_sensitivity.py
python python/00_generate_simulations.py
```

### 3. Run data preparation, EDA, training, and evaluation
```powershell
python python/01_data_loading.py
python python/04_feature_extraction.py
python python/02_data_preprocessing.py
python python/03_eda.py
python python/05_model_training.py
python python/06_model_evaluation.py
```

### 4. Google Colab Usage
Upload `python/MOSFET_ML_Project.ipynb` to Google Colab. When executed in Colab, it will prompt you to upload `dataset/MOSFET_Master_Dataset.csv` and reproduce the EDA, model training, evaluation, and feature-importance plots directly in the cloud.

---

## Detailed Report

See [PROJECT_REPORT.md](results/PROJECT_REPORT.md) for the full methodology, semiconductor physics interpretation, validation analysis, limitations, and future scope.

---

## Web App

```bash
pip install -r requirements.txt
streamlit run app.py
```

Pick a held-out sample device or upload a `VGS,ID` CSV to see the predicted `Vth`, the constant-current value and the transfer curve.

**What the model does:** the target is extracted from the same `ID–VGS` curve that supplies the features, so the model learns to approximate constant-current extraction from a few sampled bias points. It is a learning exercise, not a replacement for direct extraction.
