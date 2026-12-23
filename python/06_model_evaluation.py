"""
Phase 6: Model Evaluation, Comparison Table & Diagnostic Plots.

Generates:
  - results/model_comparison.csv
  - results/metrics/detailed_evaluation.json
  - results/metrics/feature_importance.csv
  - results/plots/model_actual_vs_predicted.png
  - results/plots/model_residuals.png
  - results/plots/model_performance_comparison.png
  - results/plots/model_error_distribution.png
  - results/plots/model_feature_importance.png
  - results/plots/model_knn_hyperparameter.png
  - results/plots/model_vgs_proximity_sensitivity.png
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.inspection import permutation_importance

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
METRICS_DIR = PROJECT_ROOT / "results" / "metrics"
PLOT_DIR = PROJECT_ROOT / "results" / "plots"

sns.set_theme(style="whitegrid", context="notebook", palette="deep")
plt.rcParams.update({"figure.dpi": 140, "savefig.bbox": "tight"})

MODEL_COLORS = {
    "KNN": "#1f77b4",
    "Decision Tree": "#ff7f0e",
    "Random Forest": "#2ca02c",
}


def plot_actual_vs_predicted(y_test: np.ndarray, predictions: dict, results: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.9), sharex=True, sharey=True)
    lims = [y_test.min() - 0.04, y_test.max() + 0.04]
    for ax, name in zip(axes, ["KNN", "Decision Tree", "Random Forest"]):
        y_pred = predictions[name]["y_pred_test"]
        m = results[name]["test_metrics"]
        ax.scatter(y_test, y_pred, alpha=0.80, s=42, color=MODEL_COLORS[name], edgecolor="white", linewidth=0.5)
        ax.plot(lims, lims, "k--", linewidth=1.4, label="Ideal (y = x)")
        ax.set_xlim(lims)
        ax.set_ylim(lims)
        ax.set_title(name, fontsize=11.5, fontweight="bold")
        ax.set_xlabel("Actual Extracted_Vth (V)")
        if name == "KNN":
            ax.set_ylabel("Predicted Extracted_Vth (V)")
        ax.text(
            0.05, 0.94,
            f"MAE  = {m['MAE']*1e3:.2f} mV\nRMSE = {m['RMSE']*1e3:.2f} mV\nR²   = {m['R2']:.4f}",
            transform=ax.transAxes, va="top", fontsize=9,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="white", alpha=0.88, edgecolor="gray"),
        )
        ax.legend(loc="lower right", fontsize=8.5)
    fig.suptitle("Actual vs Predicted Threshold Voltage (80:20 Held-Out Test Set, N = 60)", fontsize=13, y=1.02)
    fig.savefig(PLOT_DIR / "model_actual_vs_predicted.png")
    plt.close(fig)


def plot_residuals(y_test: np.ndarray, predictions: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), sharey=True)
    for ax, name in zip(axes, ["KNN", "Decision Tree", "Random Forest"]):
        y_pred = predictions[name]["y_pred_test"]
        resid_mv = (y_test - y_pred) * 1e3
        ax.scatter(y_pred, resid_mv, alpha=0.80, s=40, color=MODEL_COLORS[name], edgecolor="white", linewidth=0.5)
        ax.axhline(0, color="k", linestyle="--", linewidth=1.3)
        ax.set_title(f"{name} (bias = {resid_mv.mean():+.2f} mV)", fontsize=11)
        ax.set_xlabel("Predicted Extracted_Vth (V)")
        if name == "KNN":
            ax.set_ylabel("Residual: Actual − Predicted (mV)")
    fig.suptitle("Residual Plots on Test Set (Ideal: Centered Randomly Around 0 mV)", fontsize=13, y=1.02)
    fig.savefig(PLOT_DIR / "model_residuals.png")
    plt.close(fig)


def plot_performance_comparison(comp_df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14.8, 4.6))
    models = comp_df["Model"].tolist()
    colors = [MODEL_COLORS[m] for m in models]

    # Panel 1: Test MAE & RMSE (mV)
    x = np.arange(len(models))
    w = 0.34
    b1 = axes[0].bar(x - w / 2, comp_df["MAE"] * 1e3, w, label="MAE (mV)", color="#4c78a8")
    b2 = axes[0].bar(x + w / 2, comp_df["RMSE"] * 1e3, w, label="RMSE (mV)", color="#f58518")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(models)
    axes[0].set_ylabel("Error (mV)")
    axes[0].set_title("Test Set Error (Lower is Better)")
    axes[0].legend(fontsize=9)
    for bars in (b1, b2):
        for b in bars:
            axes[0].text(b.get_x() + b.get_width() / 2, b.get_height() + 0.3,
                         f"{b.get_height():.2f}", ha="center", va="bottom", fontsize=8)

    # Panel 2: Validation Consistency (CV vs Test vs GroupKFold RMSE)
    w3 = 0.25
    c1 = axes[1].bar(x - w3, comp_df["CV_RMSE"] * 1e3, w3, label="5-Fold CV", color="#72b7b2")
    c2 = axes[1].bar(x, comp_df["RMSE"] * 1e3, w3, label="Test (20%)", color="#f58518")
    c3 = axes[1].bar(x + w3, comp_df["GroupKFold_RMSE"] * 1e3, w3, label="GroupKFold (L)", color="#e45756")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(models)
    axes[1].set_ylabel("RMSE (mV)")
    axes[1].set_title("CV vs Test vs Unseen-L Generalization")
    axes[1].legend(fontsize=8.2)
    for bars in (c1, c2, c3):
        for b in bars:
            axes[1].text(b.get_x() + b.get_width() / 2, b.get_height() + 0.3,
                         f"{b.get_height():.1f}", ha="center", va="bottom", fontsize=7.5)

    # Panel 3: Test R^2
    bars_r2 = axes[2].bar(models, comp_df["R²"], color=colors, width=0.52)
    axes[2].set_ylim(max(0.0, comp_df["R²"].min() - 0.05), 1.015)
    axes[2].set_ylabel("R² Score")
    axes[2].set_title("Test Set R² (Higher is Better)")
    for b in bars_r2:
        axes[2].text(b.get_x() + b.get_width() / 2, b.get_height() + 0.002,
                     f"{b.get_height():.4f}", ha="center", va="bottom", fontsize=9)

    fig.suptitle("Regression Model Performance Comparison (Educational Level-1 NMOS)", fontsize=13, y=1.02)
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "model_performance_comparison.png")
    plt.close(fig)


def plot_error_distribution(y_test: np.ndarray, predictions: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.7))
    records = []
    for name in ["KNN", "Decision Tree", "Random Forest"]:
        err_mv = (y_test - predictions[name]["y_pred_test"]) * 1e3
        sns.kdeplot(err_mv, ax=axes[0], label=name, color=MODEL_COLORS[name], linewidth=2.0, fill=True, alpha=0.14)
        for e in err_mv:
            records.append({"Model": name, "Error_mV": e})
    axes[0].axvline(0, color="k", linestyle="--", linewidth=1.2)
    axes[0].set_title("Error Density (Actual − Predicted, mV)")
    axes[0].set_xlabel("Prediction Error (mV)")
    axes[0].set_ylabel("Density")
    axes[0].legend()

    err_df = pd.DataFrame(records)
    err_df["AbsError_mV"] = err_df["Error_mV"].abs()
    sns.boxplot(data=err_df, x="Model", y="AbsError_mV", hue="Model", palette=MODEL_COLORS, legend=False, ax=axes[1])
    axes[1].set_title("Absolute Error Distribution on Test Set")
    axes[1].set_xlabel("")
    axes[1].set_ylabel("|Actual − Predicted| (mV)")

    fig.suptitle("Test Set Prediction Error Distribution Analysis", fontsize=13, y=1.02)
    fig.savefig(PLOT_DIR / "model_error_distribution.png")
    plt.close(fig)


def plot_feature_importance(models: dict, feature_cols: list[str], X_test: pd.DataFrame, y_test: np.ndarray) -> None:
    dt_imp = models["Decision Tree"].named_steps["model"].feature_importances_
    rf_imp = models["Random Forest"].named_steps["model"].feature_importances_

    # Permutation importance on held-out test set for Random Forest (more cautious than MDI alone)
    perm = permutation_importance(
        models["Random Forest"], X_test, y_test, n_repeats=25, random_state=42,
        scoring="neg_root_mean_squared_error", n_jobs=-1,
    )
    imp_df = pd.DataFrame(
        {
            "feature": feature_cols,
            "dt_mdi_importance": dt_imp,
            "rf_mdi_importance": rf_imp,
            "rf_perm_importance_rmse_V": perm.importances_mean,
            "rf_perm_std_V": perm.importances_std,
        }
    ).sort_values("rf_mdi_importance", ascending=False)
    imp_df.to_csv(METRICS_DIR / "feature_importance.csv", index=False)

    top_n = 12
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.4))

    sub_dt = imp_df.sort_values("dt_mdi_importance", ascending=False).head(top_n).iloc[::-1]
    axes[0].barh(sub_dt["feature"], sub_dt["dt_mdi_importance"], color=MODEL_COLORS["Decision Tree"])
    axes[0].set_title("Decision Tree (MDI Importance)")
    axes[0].set_xlabel("Impurity Decrease Share")

    sub_rf = imp_df.head(top_n).iloc[::-1]
    axes[1].barh(sub_rf["feature"], sub_rf["rf_mdi_importance"], color=MODEL_COLORS["Random Forest"])
    axes[1].set_title("Random Forest (MDI Importance)")
    axes[1].set_xlabel("Impurity Decrease Share")

    sub_pm = imp_df.sort_values("rf_perm_importance_rmse_V", ascending=False).head(top_n).iloc[::-1]
    axes[2].barh(
        sub_pm["feature"], sub_pm["rf_perm_importance_rmse_V"] * 1e3,
        xerr=sub_pm["rf_perm_std_V"] * 1e3, color="#4c78a8", ecolor="black", capsize=2.5
    )
    axes[2].set_title("Random Forest (Permutation, Test Set)")
    axes[2].set_xlabel("RMSE Increase When Shuffled (mV)")

    fig.suptitle(
        "Feature Importance Comparison (Interpret Cautiously: Correlated ID(VGS) Features Share Credit)",
        fontsize=12.5, y=1.02,
    )
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "model_feature_importance.png")
    plt.close(fig)


def plot_knn_hyperparameter() -> None:
    cv_path = METRICS_DIR / "knn_cv_results.csv"
    if not cv_path.exists():
        return
    cv_df = pd.read_csv(cv_path)
    cv_df["cv_rmse_mV"] = -cv_df["mean_test_score"] * 1e3
    cv_df["cv_std_mV"] = cv_df["std_test_score"] * 1e3

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.6), sharey=True)
    for ax, p_val, title in zip(axes, [1, 2], ["Manhattan Distance (p = 1)", "Euclidean Distance (p = 2)"]):
        sub = cv_df[cv_df["param_model__p"] == p_val]
        for w_mode, style in [("uniform", "o-"), ("distance", "s--")]:
            g = sub[sub["param_model__weights"] == w_mode].sort_values("param_model__n_neighbors")
            ax.errorbar(
                g["param_model__n_neighbors"], g["cv_rmse_mV"], yerr=g["cv_std_mV"],
                fmt=style, capsize=3, linewidth=1.8, markersize=6, label=f"weights = {w_mode}"
            )
        ax.set_title(title)
        ax.set_xlabel("Number of Neighbors, K")
        ax.set_xticks(sorted(cv_df["param_model__n_neighbors"].unique()))
        ax.legend()
    axes[0].set_ylabel("5-Fold CV RMSE (mV)")
    fig.suptitle("KNN Regressor Hyperparameter Tuning (StandardScaler + GridSearchCV)", fontsize=13, y=1.02)
    fig.savefig(PLOT_DIR / "model_knn_hyperparameter.png")
    plt.close(fig)


def plot_vgs_proximity_sensitivity(results: dict) -> None:
    models = ["KNN", "Decision Tree", "Random Forest"]
    full_rmse = [results[m]["test_metrics"]["RMSE"] * 1e3 for m in models]
    high_rmse = [results[m]["high_vgs_only_test_metrics"]["RMSE"] * 1e3 for m in models]

    x = np.arange(len(models))
    w = 0.34
    fig, ax = plt.subplots(figsize=(8.8, 4.7))
    b1 = ax.bar(x - w / 2, full_rmse, w, label="Full Features (incl. VGS = 0.5–1.0 V)", color="#2b6cb0")
    b2 = ax.bar(x + w / 2, high_rmse, w, label="High-VGS Only (VGS ≥ 1.2 V; no turn-on knee)", color="#dd6b20")
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.set_ylabel("Test RMSE (mV)")
    ax.set_ylim(0, max(high_rmse) * 1.24)
    ax.set_title("Bias-Point Proximity Sensitivity: Full Curve vs Above-Threshold Features Only")
    ax.legend(fontsize=9, loc="upper right")
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.35,
                    f"{b.get_height():.2f} mV", ha="center", va="bottom", fontsize=8.5)
    fig.savefig(PLOT_DIR / "model_vgs_proximity_sensitivity.png")
    plt.close(fig)


def main() -> None:
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    art = joblib.load(MODELS_DIR / "training_artifacts.joblib")
    y_test = art["y_test"]
    X_test = art["X_test"]
    predictions = art["predictions"]
    results = art["results"]
    models = art["models"]
    feature_cols = art["feature_cols"]

    rows = []
    for name in ["KNN", "Decision Tree", "Random Forest"]:
        r = results[name]
        tm = r["test_metrics"]
        rows.append(
            {
                "Model": name,
                "MAE": tm["MAE"],
                "MSE": tm["MSE"],
                "RMSE": tm["RMSE"],
                "R²": tm["R2"],
                "CV_RMSE": r["cv_rmse_mean"],
                "CV_RMSE_STD": r["cv_rmse_std"],
                "GroupKFold_RMSE": r["group_kfold_rmse_mean"],
                "GroupKFold_R2": r["group_kfold_r2_mean"],
                "HighVGS_Test_RMSE": r["high_vgs_only_test_metrics"]["RMSE"],
                "HighVGS_Test_R2": r["high_vgs_only_test_metrics"]["R2"],
            }
        )
    comp_df = pd.DataFrame(rows)
    comp_path = PROJECT_ROOT / "results" / "model_comparison.csv"
    comp_df.to_csv(comp_path, index=False)

    # Save detailed evaluation JSON
    eval_summary = {
        "best_model_name": art["best_model_name"],
        "n_train": int(len(art["y_train"])),
        "n_test": int(len(y_test)),
        "n_features_full": len(feature_cols),
        "n_features_high_vgs": len(art["high_vgs_cols"]),
        "comparison": rows,
    }
    (METRICS_DIR / "detailed_evaluation.json").write_text(
        json.dumps(eval_summary, indent=2), encoding="utf-8"
    )

    # Generate all required plots
    plot_actual_vs_predicted(y_test, predictions, results)
    plot_residuals(y_test, predictions)
    plot_performance_comparison(comp_df)
    plot_error_distribution(y_test, predictions)
    plot_feature_importance(models, feature_cols, X_test, y_test)
    plot_knn_hyperparameter()
    plot_vgs_proximity_sensitivity(results)

    print("=== FINAL MODEL COMPARISON (80:20 TEST SET, N = 60) ===")
    print(comp_df[["Model", "MAE", "MSE", "RMSE", "R²"]].to_string(index=False))
    print("\n=== GENERALIZATION & HIGH-VGS SENSITIVITY CHECK ===")
    print(comp_df[["Model", "CV_RMSE", "GroupKFold_RMSE", "HighVGS_Test_RMSE", "HighVGS_Test_R2"]].to_string(index=False))
    print(f"\nBest model (selected via 5-fold CV RMSE): {art['best_model_name']}")
    print(f"Saved comparison table -> {comp_path}")
    print(f"Saved all plots        -> {PLOT_DIR}")


if __name__ == "__main__":
    main()
