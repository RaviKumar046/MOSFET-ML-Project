"""
Phase 5: Machine Learning Model Training & Hyperparameter Tuning.

Models trained (Scikit-learn Pipelines to eliminate preprocessing leakage):
  1. K-Nearest Neighbors (KNN) Regression   [StandardScaler + KNeighborsRegressor]
  2. Decision Tree Regression               [DecisionTreeRegressor]
  3. Random Forest Regression (benchmark)   [RandomForestRegressor]

Validation strategies:
  - Primary: 80:20 train-test split stratified on Extracted_Vth quantile bins (seed=42),
    with 5-fold GridSearchCV executed strictly on the training set.
  - Group-aware robustness check: 5-fold GroupKFold over device channel-length (L) families
    using the tuned hyperparameters.
  - Honest proximity/leakage sensitivity check: re-evaluates all 3 models using ONLY
    high-VGS features (excluding all ID / log10_ID features at VGS <= 1.0 V) so we report
    how accurately models predict Vth WITHOUT seeing the direct turn-on knee.

Saves:
  - models/knn_model.pkl
  - models/dt_model.pkl
  - models/rf_model.pkl
  - models/best_model.pkl
  - models/training_artifacts.joblib
  - results/metrics/cv_search_results.json
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import (
    GridSearchCV,
    GroupKFold,
    KFold,
    cross_val_predict,
    cross_val_score,
    train_test_split,
)
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MASTER_PATH = PROJECT_ROOT / "dataset" / "MOSFET_Master_Dataset.csv"
MODELS_DIR = PROJECT_ROOT / "models"
METRICS_DIR = PROJECT_ROOT / "results" / "metrics"

SEED = 42
NON_FEATURE_COLS = {"sim_id", "group_id", "Extracted_Vth"}
FORBIDDEN_TERMS = ("vto", "kp_", "lambda", "analytical")

# Features at VGS <= 1.0 V that fall directly inside the target VTO band [0.4, 1.0 V]
NEAR_VTH_COLS = {
    "ID_VGS_0p5",
    "ID_VGS_0p6",
    "ID_VGS_0p7",
    "ID_VGS_0p8",
    "ID_VGS_0p9",
    "ID_VGS_1p0",
    "ID_norm_VGS_1p0",
    "log10_ID_VGS_0p7",
    "log10_ID_VGS_0p9",
}


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    mae = float(mean_absolute_error(y_true, y_pred))
    mse = float(mean_squared_error(y_true, y_pred))
    rmse = float(np.sqrt(mse))
    r2 = float(r2_score(y_true, y_pred))
    return {"MAE": mae, "MSE": mse, "RMSE": rmse, "R2": r2}


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(MASTER_PATH)
    feature_cols = [c for c in df.columns if c not in NON_FEATURE_COLS]
    high_vgs_cols = [c for c in feature_cols if c not in NEAR_VTH_COLS]

    # Explicit anti-leakage assertion
    for col in feature_cols:
        if any(term in col.lower() for term in FORBIDDEN_TERMS):
            raise RuntimeError(f"LEAKAGE DETECTED in feature list: {col}")

    X = df[feature_cols].copy()
    y = df["Extracted_Vth"].to_numpy(dtype=float)
    groups = df["group_id"].to_numpy()

    # Stratified 80:20 split across 5 quantile bins of Extracted_Vth
    y_bins = pd.qcut(y, q=5, labels=False, duplicates="drop")
    X_train, X_test, y_train, y_test, g_train, g_test, idx_train, idx_test = train_test_split(
        X, y, groups, df.index.to_numpy(), test_size=0.20, random_state=SEED, stratify=y_bins
    )

    cv5 = KFold(n_splits=5, shuffle=True, random_state=SEED)
    gkf = GroupKFold(n_splits=len(np.unique(groups)))

    print("=== MODEL TRAINING & HYPERPARAMETER TUNING ===")
    print(f"Dataset shape         : {df.shape} ({len(feature_cols)} features)")
    print(f"Train / Test split    : {len(X_train)} / {len(X_test)} (80:20, Vth-quantile stratified)")
    print(f"High-VGS-only features: {len(high_vgs_cols)} (excluding VGS <= 1.0 V turn-on points)")

    # 1. KNN Regressor
    knn_pipe = Pipeline([("scaler", StandardScaler()), ("model", KNeighborsRegressor())])
    knn_grid = {
        "model__n_neighbors": [2, 3, 4, 5, 7, 9, 11, 13, 15, 19],
        "model__weights": ["uniform", "distance"],
        "model__p": [1, 2],
    }
    knn_search = GridSearchCV(
        knn_pipe, knn_grid, cv=cv5, scoring="neg_root_mean_squared_error", n_jobs=-1, refit=True
    )
    knn_search.fit(X_train, y_train)

    # 2. Decision Tree Regressor
    dt_pipe = Pipeline([("model", DecisionTreeRegressor(random_state=SEED))])
    dt_grid = {
        "model__max_depth": [3, 4, 5, 6, 8, 10, 12, None],
        "model__min_samples_split": [2, 4, 6, 10],
        "model__min_samples_leaf": [1, 2, 4, 6],
    }
    dt_search = GridSearchCV(
        dt_pipe, dt_grid, cv=cv5, scoring="neg_root_mean_squared_error", n_jobs=-1, refit=True
    )
    dt_search.fit(X_train, y_train)

    # 3. Random Forest Regressor
    rf_pipe = Pipeline([("model", RandomForestRegressor(random_state=SEED, n_jobs=-1))])
    rf_grid = {
        "model__n_estimators": [100, 200, 300],
        "model__max_depth": [6, 10, 15, None],
        "model__min_samples_leaf": [1, 2, 4],
    }
    rf_search = GridSearchCV(
        rf_pipe, rf_grid, cv=cv5, scoring="neg_root_mean_squared_error", n_jobs=-1, refit=True
    )
    rf_search.fit(X_train, y_train)

    searches = {
        "KNN": knn_search,
        "Decision Tree": dt_search,
        "Random Forest": rf_search,
    }

    # Evaluate primary 80:20 test, 5-fold CV, and 5-fold GroupKFold (over unseen L families)
    results = {}
    predictions = {}
    for name, search in searches.items():
        best_est = search.best_estimator_
        y_pred_test = best_est.predict(X_test)
        y_pred_train = best_est.predict(X_train)

        test_m = compute_metrics(y_test, y_pred_test)
        train_m = compute_metrics(y_train, y_pred_train)

        cv_rmse_scores = -cross_val_score(
            best_est, X_train, y_train, cv=cv5, scoring="neg_root_mean_squared_error", n_jobs=-1
        )
        gkf_rmse_scores = -cross_val_score(
            best_est, X, y, cv=gkf, groups=groups, scoring="neg_root_mean_squared_error", n_jobs=-1
        )
        gkf_r2_scores = cross_val_score(
            best_est, X, y, cv=gkf, groups=groups, scoring="r2", n_jobs=-1
        )

        # High-VGS-only sensitivity check (excluding VGS <= 1.0 V)
        sens_est = GridSearchCV(
            search.estimator,
            search.param_grid,
            cv=cv5,
            scoring="neg_root_mean_squared_error",
            n_jobs=-1,
            refit=True,
        )
        sens_est.fit(X_train[high_vgs_cols], y_train)
        sens_pred_test = sens_est.predict(X_test[high_vgs_cols])
        sens_m = compute_metrics(y_test, sens_pred_test)
        sens_cv_rmse = float(-sens_est.best_score_)

        results[name] = {
            "best_params": {k.replace("model__", ""): v for k, v in search.best_params_.items()},
            "cv_rmse_mean": float(cv_rmse_scores.mean()),
            "cv_rmse_std": float(cv_rmse_scores.std()),
            "train_metrics": train_m,
            "test_metrics": test_m,
            "group_kfold_rmse_mean": float(gkf_rmse_scores.mean()),
            "group_kfold_rmse_std": float(gkf_rmse_scores.std()),
            "group_kfold_r2_mean": float(gkf_r2_scores.mean()),
            "high_vgs_only_best_params": {
                k.replace("model__", ""): v for k, v in sens_est.best_params_.items()
            },
            "high_vgs_only_cv_rmse": sens_cv_rmse,
            "high_vgs_only_test_metrics": sens_m,
        }
        predictions[name] = {
            "y_pred_test": y_pred_test,
            "y_pred_train": y_pred_train,
            "y_pred_high_vgs_test": sens_pred_test,
        }

        print(f"\n--- {name} ---")
        print(f"  Best params       : {results[name]['best_params']}")
        print(f"  Train RMSE        : {train_m['RMSE']:.5f} V | R2 = {train_m['R2']:.5f}")
        print(f"  5-Fold CV RMSE    : {cv_rmse_scores.mean():.5f} ± {cv_rmse_scores.std():.5f} V")
        print(f"  Test MAE / RMSE   : {test_m['MAE']:.5f} V / {test_m['RMSE']:.5f} V | R2 = {test_m['R2']:.5f}")
        print(f"  GroupKFold(L) RMSE: {gkf_rmse_scores.mean():.5f} ± {gkf_rmse_scores.std():.5f} V | R2 = {gkf_r2_scores.mean():.5f}")
        print(f"  High-VGS-only Test: RMSE = {sens_m['RMSE']:.5f} V | R2 = {sens_m['R2']:.5f} (no VGS<=1.0V)")

    # Select best model based on 5-fold CV RMSE (avoids selecting by test-set peeking)
    best_name = min(results, key=lambda n: results[n]["cv_rmse_mean"])
    best_model = searches[best_name].best_estimator_
    print(f"\n=== SELECTED BEST MODEL (by 5-fold CV RMSE): {best_name} ===")

    # Save individual models and best model
    joblib.dump(searches["KNN"].best_estimator_, MODELS_DIR / "knn_model.pkl")
    joblib.dump(searches["Decision Tree"].best_estimator_, MODELS_DIR / "dt_model.pkl")
    joblib.dump(searches["Random Forest"].best_estimator_, MODELS_DIR / "rf_model.pkl")
    joblib.dump(best_model, MODELS_DIR / "best_model.pkl")

    # Save KNN CV curve table for hyperparameter plot
    knn_cv_df = pd.DataFrame(knn_search.cv_results_)
    knn_cv_df.to_csv(METRICS_DIR / "knn_cv_results.csv", index=False)

    # Save full artifacts bundle for 06_model_evaluation.py
    artifacts = {
        "best_model_name": best_name,
        "feature_cols": feature_cols,
        "high_vgs_cols": high_vgs_cols,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "g_train": g_train,
        "g_test": g_test,
        "idx_train": idx_train,
        "idx_test": idx_test,
        "predictions": predictions,
        "results": results,
        "models": {name: s.best_estimator_ for name, s in searches.items()},
    }
    joblib.dump(artifacts, MODELS_DIR / "training_artifacts.joblib")

    (METRICS_DIR / "cv_search_results.json").write_text(
        json.dumps({"best_model_name": best_name, "models": results}, indent=2), encoding="utf-8"
    )
    print(f"Saved models to    : {MODELS_DIR}")
    print(f"Saved metrics to   : {METRICS_DIR}")


if __name__ == "__main__":
    main()
