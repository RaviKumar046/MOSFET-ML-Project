# Machine Learning-Based MOSFET Threshold Voltage Prediction Using Electrical Characterization Data

<p align="center">
  <a href="https://mosfet-vth-prediction.netlify.app/">
    <strong>🚀 Visit Live MOSFET Vth Predictor</strong>
  </a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-ML-blue" />
  <img src="https://img.shields.io/badge/ngspice-47-orange" />
  <img src="https://img.shields.io/badge/Scikit--learn-Models-F7931E" />
  <img src="https://img.shields.io/badge/Status-Deployed-success" />
</p>

---

## 🌐 Live Web Application

The project includes a web-based frontend that provides an interactive interface for MOSFET threshold voltage prediction.

**Live Application:** https://mosfet-vth-prediction.netlify.app/

### Frontend Preview

<p align="center">
  <a href="https://mosfet-vth-prediction.netlify.app/">
    <img src="docs/images/frontend-preview.png" alt="MOSFET Vth Predictor Web Application Preview" width="100%" />
  </a>
</p>

*Click the preview to open the live application.*

### Application Capabilities

- Interactive interface for MOSFET threshold voltage prediction.
- Electrical characterization data input.
- CSV-based transfer-curve upload (VGS and ID).
- Predicted threshold voltage visualization.
- Comparison with constant-current extracted threshold voltage.
- Transfer curve visualization.

---

## ⚠️ Model Disclaimer

All simulations in this repository use an **educational SPICE Level-1 (Shichman–Hodges) NMOS model** executed in **ngspice 47**.

This project:
- Does NOT use a TSMC 180 nm BSIM3v3 PDK model.
- Does NOT claim industrial foundry accuracy.
- Does NOT represent measured silicon devices.

---

## 📌 Project Overview

This reproducible Machine Learning project predicts the constant-current extracted threshold voltage (`Extracted_Vth`) of an NMOS transistor from electrical characterization features derived directly from ngspice `ID–VGS` transfer curves.

**Dataset and methodology:**

- **Data source:** 300 independently configured educational Level-1 NMOS simulations generated using stratified Latin Hypercube Sampling (`seed=42`).
- **Channel lengths:** Five discrete channel-length families (0.5, 1.0, 1.8, 3.0, and 5.0 µm).
- **Threshold extraction:** Constant-current method applied consistently to every curve:

\[
I_{\text{ref}} = 100\text{ nA}\times\frac{W}{L}
\]

Linear interpolation (`np.interp`) is used at the first crossing interval.

- **Anti-leakage guarantee:** Internal SPICE parameters (`VTO`, `KP`, `LAMBDA`) and analytical checks are stored exclusively in `dataset/simulation_metadata.csv` for audit and reproducibility. They are excluded from the ML dataset and model inputs.

### Machine Learning Models

Three regression models are trained and compared using Scikit-learn:

1. K-Nearest Neighbors (KNN) Regressor with StandardScaler.
2. Decision Tree Regressor.
3. Random Forest Regressor.

---

## 📊 Key Results

**80:20 Held-Out Test Set (N = 60)**

| Model | MAE (V) | MSE (V²) | RMSE (V) | R² |
|---|---:|---:|---:|---:|
| KNN | 0.04035 | 0.002576 | 0.05075 | 0.9070 |
| Decision Tree | 0.02038 | 0.000640 | 0.02531 | 0.9769 |
| **Random Forest** | **0.01299** | **0.000246** | **0.01567** | **0.9911** |

### Additional Validation

| Model | 5-Fold CV RMSE (V) | GroupKFold RMSE (V) |
|---|---:|---:|
| KNN | 0.05309 ± 0.00626 | 0.05898 ± 0.01108 |
| Decision Tree | 0.03321 ± 0.00236 | 0.03126 ± 0.00351 |
| **Random Forest** | **0.02004 ± 0.00298** | **0.02015 ± 0.00393** |

### High-VGS Sensitivity Analysis

Test-set evaluation using only samples with VGS ≥ 1.2 V:

| Model | RMSE (V) | R² |
|---|---:|---:|
| KNN | 0.10649 | 0.5906 |
| Decision Tree | 0.09413 | 0.6801 |
| **Random Forest** | **0.07194** | **0.8132** |

Random Forest achieved the best performance across the reported evaluation metrics.

*All metrics are reported from `python/05_model_training.py` and `python/06_model_evaluation.py`.*

---

## 📁 Repository Structure

```text
MOSFET-ML-Project/
│
├── simulation/
│   ├── mosfet.cir
│   ├── mosfet_output.csv
│   └── simulation_outputs/
│       ├── probe/
│       └── run_001.cir/.csv ... run_300.cir/.csv
│
├── dataset/
│   ├── raw/
│   │   └── baseline_mosfet_output.csv
│   ├── simulation_metadata.csv
│   └── MOSFET_Master_Dataset.csv
│
├── python/
│   ├── analyze_data.py
│   ├── 00_probe_sensitivity.py
│   ├── 00_generate_simulations.py
│   ├── 01_data_loading.py
│   ├── 02_data_preprocessing.py
│   ├── 03_eda.py
│   ├── 04_feature_extraction.py
│   ├── 05_model_training.py
│   ├── 06_model_evaluation.py
│   ├── build_notebook.py
│   └── MOSFET_ML_Project.ipynb
│
├── models/
│   ├── knn_model.pkl
│   ├── dt_model.pkl
│   ├── rf_model.pkl
│   ├── best_model.pkl
│   └── training_artifacts.joblib
│
├── results/
│   ├── plots/
│   ├── metrics/
│   ├── model_comparison.csv
│   └── PROJECT_REPORT.md
│
├── docs/
│   └── images/
│       └── frontend-preview.png
│
├── requirements.txt
└── README.md
```

---

## ⚙️ Reproducing the Full Pipeline

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd MOSFET-ML-Project
```

### 2. Install dependencies

```powershell
pip install -r requirements.txt
```

### 3. Run ngspice simulations

Requires ngspice 47 installed and available on PATH.

```powershell
python python/00_probe_sensitivity.py
python python/00_generate_simulations.py
```

### 4. Run data preparation and analysis

```powershell
python python/01_data_loading.py
python python/04_feature_extraction.py
python python/02_data_preprocessing.py
python python/03_eda.py
```

### 5. Train and evaluate models

```powershell
python python/05_model_training.py
python python/06_model_evaluation.py
```

---

## ☁️ Google Colab Usage

The project also includes a Google Colab-compatible Jupyter Notebook.

1. Open Google Colab.
2. Upload `python/MOSFET_ML_Project.ipynb`.
3. Execute the notebook cells.
4. Upload `dataset/MOSFET_Master_Dataset.csv` when prompted.
5. Run the EDA, model training, evaluation, and visualization cells.

This allows the ML pipeline to be reproduced without setting up the complete local Python environment.

---

## 📈 Results and Visualizations

The `results/` directory contains:

- Exploratory Data Analysis (EDA) plots.
- Model performance comparison.
- Prediction and evaluation visualizations.
- Feature importance analysis.
- Validation and sensitivity analysis metrics.

For detailed methodology, semiconductor physics interpretation, validation analysis, limitations, and future scope, see:

`results/PROJECT_REPORT.md`

---

## 🔬 Limitations and Future Scope

The current model is trained using 300 educational Level-1 NMOS simulations.

Its predictions should be interpreted within the parameter and electrical-characteristic range represented in the training dataset.

Potential future extensions include:

- Expanding the dataset using BSIM3v3 and BSIM4 compact models.
- Incorporating additional technology-node and device geometries.
- Evaluating performance using measured transistor characterization data.
- Improving generalization across unseen device configurations.
- Extending the framework to PMOS devices.

---

## 🛠️ Technologies Used

| Category | Technologies |
|---|---|
| Simulation | ngspice 47 |
| Programming | Python |
| Data Processing | NumPy, Pandas |
| Machine Learning | Scikit-learn |
| Visualization | Matplotlib, Seaborn |
| Development | Jupyter Notebook, Google Colab |
| Frontend Hosting | Netlify |

---

## 👨‍💻 Author

**Ravi Kumar**

B.Tech Electronics and Communication Engineering  
National Institute of Technology Delhi

---

<p align="center">
  <strong>Machine Learning × Semiconductor Device Characterization</strong>
</p>
is extracted from the same `ID–VGS` curve that supplies the features, so the model learns to approximate constant-current extraction from a few sampled bias points. It is a learning exercise, not a replacement for direct extraction.
