r"""
Builds a clean, Google Colab-compatible Jupyter Notebook:
  python/MOSFET_ML_Project.ipynb

The notebook can run BOTH:
  - Locally inside D:\MOSFET-ML-Project\python\ (reads ../dataset/MOSFET_Master_Dataset.csv)
  - On Google Colab (prompts user to upload MOSFET_Master_Dataset.csv if not found)
"""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf

PROJECT_ROOT = Path(__file__).resolve().parent.parent
NB_PATH = PROJECT_ROOT / "python" / "MOSFET_ML_Project.ipynb"


def md(text: str):
    return nbf.v4.new_markdown_cell(text.strip() + "\n")


def code(text: str):
    return nbf.v4.new_code_cell(text.strip() + "\n")


def build() -> None:
    nb = nbf.v4.new_notebook()
    nb.metadata = {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "name": "python",
            "version": "3.11",
        },
        "colab": {"provenance": []},
    }

    nb.cells = [
        md(
            """
# Machine Learning-Based MOSFET Threshold Voltage Prediction Using Electrical Characterization Data

**Model Scope & Disclaimer:**
All simulation data in this notebook comes from an **educational SPICE Level-1 (Shichman–Hodges) NMOS model** simulated in **ngspice 47**. It is **not** a TSMC 180 nm BSIM3v3 PDK model and does **not** represent measured silicon devices.

**Objectives:**
1. Load and validate the 300-case Latin Hypercube Sampling (LHS) master dataset (`MOSFET_Master_Dataset.csv`).
2. Verify **zero target leakage** (no `VTO`, `KP`, `LAMBDA`, or `Extracted_Vth` in input features `X`).
3. Perform Exploratory Data Analysis (EDA) on physically extracted transfer-curve features.
4. Train, tune, and compare **KNN**, **Decision Tree**, and **Random Forest** regressors using Scikit-learn `Pipeline` + `GridSearchCV`.
5. Evaluate generalization with **80:20 stratified train/test split**, **5-fold CV**, **GroupKFold (unseen channel length `L`)**, and a **high-`VGS`-only sensitivity test** (excluding `VGS ≤ 1.0 V` turn-on points).
6. Save the best trained pipeline and comparison metrics.
            """
        ),
        code(
            """
# 1. Imports & Environment Setup (Colab + Local Compatible)
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import (
    GridSearchCV,
    GroupKFold,
    KFold,
    cross_val_score,
    train_test_split,
)
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

sns.set_theme(style="whitegrid", context="notebook", palette="deep")
SEED = 42
print("Libraries loaded successfully.")
            """
        ),
        code(
            """
# 2. Load MOSFET_Master_Dataset.csv (works locally or on Google Colab)
candidate_paths = [
    Path("../dataset/MOSFET_Master_Dataset.csv"),
    Path("dataset/MOSFET_Master_Dataset.csv"),
    Path("MOSFET_Master_Dataset.csv"),
]

dataset_path = next((p for p in candidate_paths if p.exists()), None)

if dataset_path is None:
    try:
        from google.colab import files  # type: ignore
        print("Upload MOSFET_Master_Dataset.csv from your computer:")
        uploaded = files.upload()
        dataset_path = Path(next(iter(uploaded.keys())))
    except ImportError as exc:
        raise FileNotFoundError(
            "MOSFET_Master_Dataset.csv not found. Place it in ../dataset/ or upload it in Colab."
        ) from exc

df = pd.read_csv(dataset_path)
print(f"Loaded: {dataset_path} | Shape: {df.shape}")
df.head()
            """
        ),
        md(
            """
## 3. Data Quality & Anti-Leakage Audit

We explicitly confirm:
- No missing or infinite values.
- No duplicate rows.
- Target variable `Extracted_Vth` uses the constant-current criterion $I_{\\text{ref}} = 100\\text{ nA} \\times (W / L)$.
- Spice model parameters (`VTO`, `KP`, `LAMBDA`) are **not** present among input features.
            """
        ),
        code(
            """
NON_FEATURE_COLS = {"sim_id", "group_id", "Extracted_Vth"}
FORBIDDEN_TERMS = ("vto", "kp_", "lambda", "analytical")

feature_cols = [c for c in df.columns if c not in NON_FEATURE_COLS]
leaked = [c for c in feature_cols if any(t in c.lower() for t in FORBIDDEN_TERMS)]

print("Missing values      :", int(df.isna().sum().sum()))
print("Exact duplicates    :", int(df.duplicated().sum()))
print("Feature duplicates  :", int(df.duplicated(subset=feature_cols).sum()))
print("ML feature count    :", len(feature_cols))
print("Leakage cols found  :", leaked)
assert len(leaked) == 0, f"Leakage detected: {leaked}"

print("\\nTarget Extracted_Vth summary (V):")
print(df["Extracted_Vth"].describe())
print("\\nDevice family counts (group_id):")
print(df["group_id"].value_counts().sort_index())
            """
        ),
        md(
            """
## 4. Exploratory Data Analysis (EDA)

Notice how **geometry-normalized currents** (`ID/(W/L)`) and **log-compressed currents** (`log10(ID)`) correlate much more strongly with `Extracted_Vth` than raw `ID(VGS)` because raw drain current is heavily confounded by the wide `W/L` range.
            """
        ),
        code(
            """
fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.5))
sns.histplot(df["Extracted_Vth"], bins=24, kde=True, color="#2b6cb0", ax=axes[0], edgecolor="white")
axes[0].axvline(df["Extracted_Vth"].mean(), color="crimson", linestyle="--", label=f"Mean = {df['Extracted_Vth'].mean():.3f} V")
axes[0].set_title("Distribution of Extracted_Vth")
axes[0].set_xlabel("Extracted_Vth (V)")
axes[0].legend()

order = sorted(df["group_id"].unique(), key=lambda s: float(s.split("_")[1].replace("um", "")))
sns.boxplot(data=df, x="group_id", y="Extracted_Vth", order=order, hue="group_id", palette="Set2", legend=False, ax=axes[1])
axes[1].set_title("Extracted_Vth by Channel-Length Family (Level-1 Invariance)")
axes[1].set_xlabel("group_id")
axes[1].set_ylabel("Extracted_Vth (V)")
plt.tight_layout()
plt.show()

corr_target = (
    df[feature_cols + ["Extracted_Vth"]]
    .corr()["Extracted_Vth"]
    .drop("Extracted_Vth")
    .sort_values(key=np.abs, ascending=False)
)
print("Top 10 Pearson Correlations with Extracted_Vth:")
print(corr_target.head(10).to_string())
            """
        ),
        code(
            """
corr_subset = [
    "W_over_L", "VDS_V", "TEMP_C",
    "ID_VGS_0p9", "ID_VGS_1p5",
    "ID_norm_VGS_1p0", "ID_norm_VGS_1p5", "ID_norm_VGS_2p5",
    "log10_ID_VGS_0p7", "log10_ID_VGS_0p9", "log10_ID_VGS_1p2",
    "gm_max_S", "Extracted_Vth",
]
plt.figure(figsize=(10.5, 8.5))
corr_mat = df[corr_subset].corr()
mask = np.triu(np.ones_like(corr_mat, dtype=bool), k=1)
sns.heatmap(corr_mat, mask=mask, annot=True, fmt=".2f", cmap="coolwarm", center=0, vmin=-1, vmax=1)
plt.title("Correlation Heatmap (Core Electrical Features & Extracted_Vth)")
plt.tight_layout()
plt.show()
            """
        ),
        md(
            """
## 5. Model Training & Hyperparameter Tuning

We train and compare three Scikit-learn regressors inside `Pipeline` objects:
1. **KNN Regressor** (`StandardScaler` + `KNeighborsRegressor`)
2. **Decision Tree Regressor**
3. **Random Forest Regressor** (benchmark)

Validation:
- Primary **80:20 train-test split** stratified across 5 quantile bins of `Extracted_Vth`.
- **5-fold `GridSearchCV`** strictly inside the training set.
- **5-fold `GroupKFold`** across the 5 `L` device families to test unseen-geometry generalization.
- **High-`VGS`-only sensitivity test** excluding `VGS ≤ 1.0 V` turn-on features.
            """
        ),
        code(
            """
def eval_metrics(y_true, y_pred):
    mse = mean_squared_error(y_true, y_pred)
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "MSE": float(mse),
        "RMSE": float(np.sqrt(mse)),
        "R²": float(r2_score(y_true, y_pred)),
    }

NEAR_VTH_COLS = {
    "ID_VGS_0p5", "ID_VGS_0p6", "ID_VGS_0p7", "ID_VGS_0p8", "ID_VGS_0p9", "ID_VGS_1p0",
    "ID_norm_VGS_1p0", "log10_ID_VGS_0p7", "log10_ID_VGS_0p9",
}
high_vgs_cols = [c for c in feature_cols if c not in NEAR_VTH_COLS]

X = df[feature_cols].copy()
y = df["Extracted_Vth"].to_numpy(dtype=float)
groups = df["group_id"].to_numpy()

y_bins = pd.qcut(y, q=5, labels=False, duplicates="drop")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=SEED, stratify=y_bins
)

cv5 = KFold(n_splits=5, shuffle=True, random_state=SEED)
gkf = GroupKFold(n_splits=len(np.unique(groups)))

model_specs = {
    "KNN": (
        Pipeline([("scaler", StandardScaler()), ("model", KNeighborsRegressor())]),
        {"model__n_neighbors": [2, 3, 4, 5, 7, 9, 11, 13, 15, 19],
         "model__weights": ["uniform", "distance"],
         "model__p": [1, 2]},
    ),
    "Decision Tree": (
        Pipeline([("model", DecisionTreeRegressor(random_state=SEED))]),
        {"model__max_depth": [3, 4, 5, 6, 8, 10, 12, None],
         "model__min_samples_split": [2, 4, 6, 10],
         "model__min_samples_leaf": [1, 2, 4, 6]},
    ),
    "Random Forest": (
        Pipeline([("model", RandomForestRegressor(random_state=SEED, n_jobs=-1))]),
        {"model__n_estimators": [100, 200, 300],
         "model__max_depth": [6, 10, 15, None],
         "model__min_samples_leaf": [1, 2, 4]},
    ),
}

fitted = {}
rows = []
for name, (pipe, grid) in model_specs.items():
    gs = GridSearchCV(pipe, grid, cv=cv5, scoring="neg_root_mean_squared_error", n_jobs=-1, refit=True)
    gs.fit(X_train, y_train)
    best = gs.best_estimator_
    y_pred = best.predict(X_test)
    tm = eval_metrics(y_test, y_pred)

    cv_scores = -cross_val_score(best, X_train, y_train, cv=cv5, scoring="neg_root_mean_squared_error", n_jobs=-1)
    gkf_scores = -cross_val_score(best, X, y, cv=gkf, groups=groups, scoring="neg_root_mean_squared_error", n_jobs=-1)

    # High-VGS-only check
    gs_hi = GridSearchCV(pipe, grid, cv=cv5, scoring="neg_root_mean_squared_error", n_jobs=-1, refit=True)
    gs_hi.fit(X_train[high_vgs_cols], y_train)
    tm_hi = eval_metrics(y_test, gs_hi.predict(X_test[high_vgs_cols]))

    fitted[name] = (best, y_pred, gs)
    rows.append({
        "Model": name,
        **tm,
        "CV_RMSE": float(cv_scores.mean()),
        "GroupKFold_RMSE": float(gkf_scores.mean()),
        "HighVGS_RMSE": tm_hi["RMSE"],
        "HighVGS_R²": tm_hi["R²"],
        "Best_Params": {k.replace("model__", ""): v for k, v in gs.best_params_.items()},
    })

comp_df = pd.DataFrame(rows)
comp_df
            """
        ),
        md(
            """
## 6. Model Diagnostic Visualizations

We inspect Actual vs Predicted parity plots, residuals, Random Forest permutation importance, and the high-`VGS` sensitivity check.
            """
        ),
        code(
            """
fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), sharex=True, sharey=True)
lims = [y_test.min() - 0.04, y_test.max() + 0.04]
colors = {"KNN": "#1f77b4", "Decision Tree": "#ff7f0e", "Random Forest": "#2ca02c"}

for ax, name in zip(axes, ["KNN", "Decision Tree", "Random Forest"]):
    _, y_pred, _ = fitted[name]
    row = comp_df.loc[comp_df["Model"] == name].iloc[0]
    ax.scatter(y_test, y_pred, color=colors[name], alpha=0.8, edgecolor="white")
    ax.plot(lims, lims, "k--", linewidth=1.3)
    ax.set_title(name)
    ax.set_xlabel("Actual Extracted_Vth (V)")
    if name == "KNN":
        ax.set_ylabel("Predicted Extracted_Vth (V)")
    ax.text(0.05, 0.93, f"RMSE = {row['RMSE']*1e3:.2f} mV\\nR² = {row['R²']:.4f}",
            transform=ax.transAxes, va="top", bbox=dict(boxstyle="round", facecolor="white", alpha=0.85))
plt.suptitle("Actual vs Predicted Extracted_Vth (Test Set, N = 60)", y=1.02)
plt.tight_layout()
plt.show()
            """
        ),
        code(
            """
# Permutation importance for Random Forest (cautious check vs MDI)
rf_best = fitted["Random Forest"][0]
perm = permutation_importance(rf_best, X_test, y_test, n_repeats=25, random_state=SEED,
                              scoring="neg_root_mean_squared_error", n_jobs=-1)
perm_df = pd.DataFrame({
    "feature": feature_cols,
    "rmse_increase_mV": perm.importances_mean * 1e3,
    "std_mV": perm.importances_std * 1e3,
}).sort_values("rmse_increase_mV", ascending=False).head(12).iloc[::-1]

plt.figure(figsize=(8.5, 4.8))
plt.barh(perm_df["feature"], perm_df["rmse_increase_mV"], xerr=perm_df["std_mV"], color="#4c78a8", capsize=3)
plt.xlabel("Test RMSE Increase When Shuffled (mV)")
plt.title("Random Forest Permutation Feature Importance (Top 12)")
plt.tight_layout()
plt.show()

best_name = comp_df.sort_values("CV_RMSE").iloc[0]["Model"]
print(f"Selected Best Model (lowest 5-fold CV RMSE): {best_name}")
joblib.dump(fitted[best_name][0], "best_model.pkl")
print("Saved best_model.pkl")
            """
        ),
        md(
            """
## 7. Key Limitations & Future Scope

1. **Educational Level-1 model vs real silicon:** `LEVEL=1` lacks exponential subthreshold swing, velocity saturation, DIBL, short-channel `Vth` roll-off, and fabrication noise/mismatch. It is **not** a TSMC 180 nm BSIM3v3 model.
2. **Transfer-curve proximity:** Observing `ID(VGS)` near the `VTO` band (`0.5–1.0 V`) makes `Vth` prediction substantially easier than extrapolating from high-`VGS` (`≥ 1.2 V`) data alone — both regimes are reported explicitly above.
3. **Future work:** Replace the educational model card with an authentic verified BSIM3v3/BSIM4 PDK model or measured silicon curves, add body-bias (`VSB`) sweeps, and quantify performance under realistic measurement noise.
            """
        ),
    ]

    NB_PATH.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, NB_PATH)
    print(f"Created notebook: {NB_PATH} ({len(nb.cells)} cells)")


if __name__ == "__main__":
    build()
