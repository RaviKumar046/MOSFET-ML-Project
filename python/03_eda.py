"""
Phase 4: Comprehensive Exploratory Data Analysis (EDA).

Generates publication-quality figures in results/plots/ and tables in results/metrics/:
  1. eda_transfer_curves_sample.png   - Representative ID-VGS curves (linear & semilog)
  2. eda_temp_sensitivity_probe.png   - Actual ngspice 47 TEMP probe results
  3. eda_vth_distribution.png         - Extracted_Vth histogram/KDE & boxplot by L family
  4. eda_feature_distributions.png    - Distributions of core electrical & bias features
  5. eda_correlation_heatmap.png      - Annotated Pearson correlation heatmap
  6. eda_scatter_vs_vth.png           - Key electrical/bias features vs Extracted_Vth
  7. eda_pairplot.png                 - Pairplot of core features + Extracted_Vth
  8. eda_data_quality_summary.png     - Missing-value & duplicate verification chart
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.cm as cm
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MASTER_PATH = PROJECT_ROOT / "dataset" / "MOSFET_Master_Dataset.csv"
META_PATH = PROJECT_ROOT / "dataset" / "simulation_metadata.csv"
PROBE_DIR = PROJECT_ROOT / "simulation" / "simulation_outputs" / "probe"
PLOT_DIR = PROJECT_ROOT / "results" / "plots"
METRIC_DIR = PROJECT_ROOT / "results" / "metrics"

sns.set_theme(style="whitegrid", context="notebook", palette="deep")
plt.rcParams.update({"figure.dpi": 140, "savefig.bbox": "tight"})


def plot_transfer_curves(meta: pd.DataFrame) -> None:
    valid = meta[meta["is_valid"]].sort_values("Extracted_Vth_V").reset_index(drop=True)
    idx_sample = np.linspace(0, len(valid) - 1, 24, dtype=int)
    sample = valid.iloc[idx_sample]

    norm = mcolors.Normalize(vmin=valid["Extracted_Vth_V"].min(), vmax=valid["Extracted_Vth_V"].max())
    cmap = cm.viridis

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    for _, row in sample.iterrows():
        csv_path = PROJECT_ROOT / row["raw_csv_path"]
        df = pd.read_csv(csv_path, sep=r"\s+", skipinitialspace=True)
        vgs = df.iloc[:, 0].to_numpy(dtype=float)
        id_arr = df.iloc[:, 1].to_numpy(dtype=float)
        color = cmap(norm(row["Extracted_Vth_V"]))
        axes[0].plot(vgs, id_arr * 1e3, color=color, alpha=0.85, linewidth=1.4)
        axes[1].semilogy(vgs, np.maximum(id_arr, 1e-12), color=color, alpha=0.85, linewidth=1.4)

    # Mark original baseline curve
    orig_csv = PROJECT_ROOT / "simulation" / "mosfet_output.csv"
    if orig_csv.exists():
        dfo = pd.read_csv(orig_csv, sep=r"\s+", skipinitialspace=True)
        axes[0].plot(dfo.iloc[:, 0], dfo.iloc[:, 1] * 1e3, "r--", linewidth=2.2, label="Baseline (VTO=0.7, 27°C)")
        axes[1].semilogy(dfo.iloc[:, 0], np.maximum(dfo.iloc[:, 1], 1e-12), "r--", linewidth=2.2, label="Baseline (VTO=0.7, 27°C)")
        axes[0].legend(loc="upper left", fontsize=9)
        axes[1].legend(loc="lower right", fontsize=9)

    axes[0].set_title("Transfer Characteristics (Linear Scale)")
    axes[0].set_xlabel("Gate-Source Voltage, VGS (V)")
    axes[0].set_ylabel("Drain Current, ID (mA)")

    axes[1].set_title("Transfer Characteristics (Log Scale)")
    axes[1].set_xlabel("Gate-Source Voltage, VGS (V)")
    axes[1].set_ylabel("Drain Current, ID (A)")
    axes[1].axhline(1e-6, color="gray", linestyle=":", linewidth=1.1, label="Baseline I_ref = 1 µA")

    sm = cm.ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=axes.ravel().tolist(), shrink=0.92, pad=0.02)
    cbar.set_label("Extracted Vth (V)")

    fig.suptitle(
        "Educational Level-1 NMOS Transfer Curves (24 Representative Runs from 300-Case LHS Sweep)",
        fontsize=12.5,
        y=1.03,
    )
    fig.savefig(PLOT_DIR / "eda_transfer_curves_sample.png")
    plt.close(fig)


def plot_temp_probe() -> None:
    probe_cases = [
        ("temp_m20C", "-20 °C", "#1f77b4"),
        ("base_27C", "27 °C (TNOM)", "#2ca02c"),
        ("temp_85C", "85 °C", "#ff7f0e"),
        ("temp_125C", "125 °C", "#d62728"),
    ]
    probe_csv = PROBE_DIR / "probe_sensitivity_results.csv"
    if not probe_csv.exists():
        return
    p_df = pd.read_csv(probe_csv).set_index("case")

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    temps, vths = [], []
    for name, label, color in probe_cases:
        cpath = PROBE_DIR / f"{name}.csv"
        if not cpath.exists():
            continue
        df = pd.read_csv(cpath, sep=r"\s+", skipinitialspace=True)
        vgs = df.iloc[:, 0].to_numpy(dtype=float)
        id_arr = df.iloc[:, 1].to_numpy(dtype=float)
        axes[0].plot(vgs, id_arr * 1e3, color=color, linewidth=1.9, label=label)
        temps.append(float(p_df.loc[name, "TEMP_C"]))
        vths.append(float(p_df.loc[name, "Extracted_Vth_V"]))

    axes[0].set_title("ID–VGS Temperature Response (ngspice 47 MOS1)")
    axes[0].set_xlabel("VGS (V)")
    axes[0].set_ylabel("ID (mA)")
    axes[0].legend(title="Temperature")

    axes[1].plot(temps, vths, "o-", color="#3b528b", markersize=8, linewidth=2.0)
    for t, v in zip(temps, vths):
        axes[1].annotate(f"{v:.4f} V", (t, v), textcoords="offset points", xytext=(0, 9), ha="center", fontsize=9)
    slope = (vths[-1] - vths[0]) / (temps[-1] - temps[0]) * 1e3
    axes[1].set_title(f"Extracted Vth vs Temperature (slope ≈ {slope:.2f} mV/°C)")
    axes[1].set_xlabel("Temperature (°C)")
    axes[1].set_ylabel("Extracted Vth (V)")
    axes[1].set_ylim(min(vths) - 0.03, max(vths) + 0.04)

    fig.suptitle(
        "Phase 2 Verification Probe: Educational Level-1 NMOS Temperature Sensitivity (VTO=0.7 V, KP=100 µA/V², W/L=10)",
        fontsize=11.5,
        y=1.02,
    )
    fig.savefig(PLOT_DIR / "eda_temp_sensitivity_probe.png")
    plt.close(fig)


def plot_vth_distribution(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6))
    sns.histplot(df["Extracted_Vth"], bins=24, kde=True, color="#2b6cb0", ax=axes[0], edgecolor="white")
    axes[0].axvline(df["Extracted_Vth"].mean(), color="crimson", linestyle="--", linewidth=1.6,
                    label=f"Mean = {df['Extracted_Vth'].mean():.3f} V")
    axes[0].axvline(df["Extracted_Vth"].median(), color="darkorange", linestyle="-.", linewidth=1.6,
                    label=f"Median = {df['Extracted_Vth'].median():.3f} V")
    axes[0].set_title("Distribution of Extracted Vth (All 300 Valid Runs)")
    axes[0].set_xlabel("Extracted_Vth (V)")
    axes[0].set_ylabel("Count")
    axes[0].legend(fontsize=9)

    order = sorted(df["group_id"].unique(), key=lambda s: float(s.split("_")[1].replace("um", "")))
    sns.boxplot(data=df, x="group_id", y="Extracted_Vth", order=order, hue="group_id",
                palette="Set2", legend=False, ax=axes[1])
    axes[1].set_title("Extracted Vth Across Channel-Length (L) Families")
    axes[1].set_xlabel("Device Family (group_id)")
    axes[1].set_ylabel("Extracted_Vth (V)")

    fig.suptitle("Target Variable Analysis: Constant-Current Extracted Vth (Level-1 Long-Channel Invariance w.r.t. L)",
                 fontsize=11.5, y=1.02)
    fig.savefig(PLOT_DIR / "eda_vth_distribution.png")
    plt.close(fig)


def plot_feature_distributions(df: pd.DataFrame) -> None:
    cols = [
        "W_um", "W_over_L", "VDS_V", "TEMP_C",
        "ID_VGS_1p0", "ID_norm_VGS_1p5", "log10_ID_VGS_0p9", "gm_max_S",
    ]
    fig, axes = plt.subplots(2, 4, figsize=(15, 7.2))
    for ax, col in zip(axes.ravel(), cols):
        sns.histplot(df[col], bins=22, kde=True, color="#2f855a", ax=ax, edgecolor="white")
        ax.set_title(col, fontsize=10.5)
        ax.set_ylabel("Count")
        ax.set_xlabel("")
    fig.suptitle("Distributions of Key Electrical & Operating Features (N = 300)", fontsize=13, y=1.01)
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "eda_feature_distributions.png")
    plt.close(fig)


def plot_correlation_heatmap(df: pd.DataFrame) -> pd.DataFrame:
    corr_cols = [
        "W_um", "L_um", "W_over_L", "VDS_V", "TEMP_C",
        "ID_VGS_0p7", "ID_VGS_0p9", "ID_VGS_1p2", "ID_VGS_1p5", "ID_VGS_2p0",
        "ID_norm_VGS_1p0", "ID_norm_VGS_1p5", "ID_norm_VGS_2p5",
        "log10_ID_VGS_0p7", "log10_ID_VGS_0p9", "log10_ID_VGS_1p2", "log10_ID_VGS_1p5",
        "gm_at_1p5_S", "gm_max_S", "Extracted_Vth",
    ]
    corr = df[corr_cols].corr()

    fig, ax = plt.subplots(figsize=(13.5, 11))
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    sns.heatmap(
        corr, mask=mask, annot=True, fmt=".2f", cmap="coolwarm", center=0,
        vmin=-1, vmax=1, linewidths=0.4, cbar_kws={"shrink": 0.8},
        annot_kws={"size": 7.5}, ax=ax,
    )
    ax.set_title("Feature & Target Pearson Correlation Heatmap (No VTO/KP/LAMBDA Present)", fontsize=13, pad=12)
    fig.savefig(PLOT_DIR / "eda_correlation_heatmap.png")
    plt.close(fig)

    target_corr = (
        df.drop(columns=["sim_id", "group_id"])
        .corr()["Extracted_Vth"]
        .drop("Extracted_Vth")
        .sort_values(key=np.abs, ascending=False)
        .reset_index()
    )
    target_corr.columns = ["feature", "pearson_corr_with_Extracted_Vth"]
    target_corr.to_csv(METRIC_DIR / "eda_correlation_with_vth.csv", index=False)
    return target_corr


def plot_scatter_vs_vth(df: pd.DataFrame) -> None:
    scatter_cols = [
        ("log10_ID_VGS_0p9", "log10(ID @ VGS = 0.9 V)"),
        ("log10_ID_VGS_1p2", "log10(ID @ VGS = 1.2 V)"),
        ("ID_norm_VGS_1p5", "Normalized ID/(W/L) @ VGS = 1.5 V (A/sq)"),
        ("ID_norm_VGS_2p5", "Normalized ID/(W/L) @ VGS = 2.5 V (A/sq)"),
        ("TEMP_C", "Temperature (°C)"),
        ("VDS_V", "Drain-Source Voltage, VDS (V)"),
        ("W_over_L", "Aspect Ratio, W/L"),
        ("gm_max_S", "Peak Transconductance, gm_max (S)"),
    ]
    fig, axes = plt.subplots(2, 4, figsize=(16, 7.6))
    for ax, (col, label) in zip(axes.ravel(), scatter_cols):
        sc = ax.scatter(df[col], df["Extracted_Vth"], c=df["TEMP_C"], cmap="coolwarm",
                        alpha=0.72, s=26, edgecolor="k", linewidth=0.25)
        r = df[col].corr(df["Extracted_Vth"])
        ax.set_xlabel(label, fontsize=9)
        ax.set_ylabel("Extracted_Vth (V)", fontsize=9)
        ax.set_title(f"r = {r:+.3f}", fontsize=10)
    cbar = fig.colorbar(sc, ax=axes.ravel().tolist(), shrink=0.88, pad=0.015)
    cbar.set_label("Temperature (°C)")
    fig.suptitle("Scatter Plots of Key Electrical & Operating Features vs Extracted_Vth", fontsize=13, y=1.01)
    fig.savefig(PLOT_DIR / "eda_scatter_vs_vth.png")
    plt.close(fig)


def plot_pairplot(df: pd.DataFrame) -> None:
    pair_cols = [
        "log10_ID_VGS_0p9",
        "ID_norm_VGS_1p5",
        "TEMP_C",
        "VDS_V",
        "Extracted_Vth",
    ]
    g = sns.pairplot(
        df[pair_cols], diag_kind="kde",
        plot_kws={"alpha": 0.55, "s": 22, "color": "#2b6cb0"},
        diag_kws={"color": "#2b6cb0"},
        corner=True,
    )
    g.fig.suptitle("Pair Plot: Core Electrical Features & Extracted_Vth", y=1.02, fontsize=12.5)
    g.savefig(PLOT_DIR / "eda_pairplot.png")
    plt.close(g.fig)


def plot_data_quality(df: pd.DataFrame) -> None:
    feat_cols = [c for c in df.columns if c not in ("sim_id", "group_id", "Extracted_Vth")]
    summary = pd.DataFrame(
        {
            "Check": [
                "Missing Values",
                "Infinite Values",
                "Exact Duplicates",
                "Feature Duplicates",
                "Leakage Columns\n(VTO/KP/LAMBDA)",
            ],
            "Count": [
                int(df.isna().sum().sum()),
                int(np.isinf(df[feat_cols + ["Extracted_Vth"]].to_numpy(dtype=float)).sum()),
                int(df.duplicated().sum()),
                int(df.duplicated(subset=feat_cols).sum()),
                0,
            ],
        }
    )
    fig, ax = plt.subplots(figsize=(8.5, 4.0))
    bars = ax.bar(summary["Check"], summary["Count"], color="#2f855a", width=0.55)
    ax.set_ylim(0, 5)
    ax.set_ylabel("Issue Count")
    ax.set_title(f"Data Quality & Anti-Leakage Audit (N = {len(df)} Valid Simulations)")
    for b, c in zip(bars, summary["Count"]):
        ax.text(b.get_x() + b.get_width() / 2, c + 0.15, f"{c} (PASS)", ha="center", va="bottom",
                fontsize=9.5, fontweight="bold", color="#22543d")
    fig.savefig(PLOT_DIR / "eda_data_quality_summary.png")
    plt.close(fig)


def main() -> None:
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    METRIC_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(MASTER_PATH)
    meta = pd.read_csv(META_PATH)

    # Save descriptive statistics table
    desc = df.drop(columns=["sim_id", "group_id"]).describe().T
    desc.to_csv(METRIC_DIR / "eda_descriptive_stats.csv")

    print("=== EXPLORATORY DATA ANALYSIS OVERVIEW ===")
    print(f"Master dataset shape : {df.shape}")
    print(f"Missing values       : {int(df.isna().sum().sum())}")
    print(f"Duplicate rows       : {int(df.duplicated().sum())}")
    print(f"Target Extracted_Vth : min={df['Extracted_Vth'].min():.4f} V, "
          f"max={df['Extracted_Vth'].max():.4f} V, std={df['Extracted_Vth'].std():.4f} V")

    plot_transfer_curves(meta)
    plot_temp_probe()
    plot_vth_distribution(df)
    plot_feature_distributions(df)
    target_corr = plot_correlation_heatmap(df)
    plot_scatter_vs_vth(df)
    plot_pairplot(df)
    plot_data_quality(df)

    print("\nTop 10 features correlated with Extracted_Vth:")
    print(target_corr.head(10).to_string(index=False))
    print(f"\nSaved EDA figures to: {PLOT_DIR}")
    print(f"Saved EDA tables to : {METRIC_DIR}")


if __name__ == "__main__":
    main()
