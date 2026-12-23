"""
Phase 3 (Step 2): Data Preprocessing & Validation Pipeline.

Validates dataset/MOSFET_Master_Dataset.csv for:
  - Schema integrity & anti-leakage check (no VTO/KP/LAMBDA/analytical cols)
  - Missing values, infinite values, negative currents
  - Duplicate rows (both exact and feature-only)
  - Physical plausibility (monotonic ID vs VGS bias, target range, variation)
  - Constant-current extraction audit against metadata
Saves a structured validation summary to results/metrics/data_validation_report.json.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MASTER_PATH = PROJECT_ROOT / "dataset" / "MOSFET_Master_Dataset.csv"
META_PATH = PROJECT_ROOT / "dataset" / "simulation_metadata.csv"
REPORT_PATH = PROJECT_ROOT / "results" / "metrics" / "data_validation_report.json"

ID_BIAS_COLS = [
    "ID_VGS_0p5",
    "ID_VGS_0p6",
    "ID_VGS_0p7",
    "ID_VGS_0p8",
    "ID_VGS_0p9",
    "ID_VGS_1p0",
    "ID_VGS_1p2",
    "ID_VGS_1p5",
    "ID_VGS_1p8",
    "ID_VGS_2p0",
    "ID_VGS_2p5",
]
FORBIDDEN_LEAK_TERMS = ("vto", "kp_", "lambda", "analytical")


def main() -> None:
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(MASTER_PATH)
    meta = pd.read_csv(META_PATH)

    feature_cols = [c for c in df.columns if c not in ("sim_id", "group_id", "Extracted_Vth")]
    num_df = df[feature_cols + ["Extracted_Vth"]]

    # 1. Missing / Inf / Negatives
    missing_total = int(df.isna().sum().sum())
    inf_total = int(np.isinf(num_df.to_numpy(dtype=float)).sum())
    neg_id_count = int((df[ID_BIAS_COLS] < -1e-15).sum().sum())
    neg_gm_count = int((df[["gm_at_1p2_S", "gm_at_1p5_S", "gm_at_2p0_S", "gm_max_S"]] < -1e-12).sum().sum())

    # 2. Duplicates
    exact_dups = int(df.duplicated().sum())
    feature_dups = int(df.duplicated(subset=feature_cols).sum())
    sim_id_dups = int(df["sim_id"].duplicated().sum())

    # 3. Leakage check
    flagged_leak_cols = [
        c for c in feature_cols if any(term in c.lower() for term in FORBIDDEN_LEAK_TERMS)
    ]

    # 4. Physical monotonicity check: ID should be non-decreasing across VGS bias points
    id_mat = df[ID_BIAS_COLS].to_numpy(dtype=float)
    non_monotonic_rows = int((np.diff(id_mat, axis=1) < -1e-12).any(axis=1).sum())

    # 5. Geometry consistency: W_over_L == W_um / L_um
    wl_err = float(np.max(np.abs(df["W_over_L"] - (df["W_um"] / df["L_um"]))))

    # 6. Target plausibility & variation
    vth = df["Extracted_Vth"]
    vth_stats = {
        "min_V": float(vth.min()),
        "max_V": float(vth.max()),
        "mean_V": float(vth.mean()),
        "std_V": float(vth.std()),
        "iqr_V": float(vth.quantile(0.75) - vth.quantile(0.25)),
        "unique_values": int(vth.nunique()),
    }

    # 7. Group balance
    group_counts = df["group_id"].value_counts().sort_index().to_dict()

    # 8. Temperature & VDS correlations with metadata (sanity check on simulator physics)
    merged = df[["sim_id", "TEMP_C", "VDS_V", "W_over_L", "Extracted_Vth"]].merge(
        meta[["sim_id", "VTO_spice_V", "KP_spice_uA_V2", "LAMBDA_spice_invV"]],
        on="sim_id",
        how="inner",
    )
    phys_corrs = {
        "corr_Vth_vs_VTO_spice_AUDIT_ONLY": float(merged["Extracted_Vth"].corr(merged["VTO_spice_V"])),
        "corr_Vth_vs_TEMP_C": float(merged["Extracted_Vth"].corr(merged["TEMP_C"])),
        "corr_Vth_vs_KP_spice_AUDIT_ONLY": float(merged["Extracted_Vth"].corr(merged["KP_spice_uA_V2"])),
        "corr_Vth_vs_W_over_L": float(merged["Extracted_Vth"].corr(merged["W_over_L"])),
        "corr_Vth_vs_VDS_V": float(merged["Extracted_Vth"].corr(merged["VDS_V"])),
    }

    all_passed = (
        missing_total == 0
        and inf_total == 0
        and neg_id_count == 0
        and exact_dups == 0
        and feature_dups == 0
        and sim_id_dups == 0
        and len(flagged_leak_cols) == 0
        and non_monotonic_rows == 0
        and wl_err < 1e-4
        and vth_stats["std_V"] > 0.05
    )

    report = {
        "model_type": "Educational_Level_1_NMOS",
        "not_tsmc_180nm_bsim3v3": True,
        "dataset_path": str(MASTER_PATH.relative_to(PROJECT_ROOT)),
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "n_ml_features": len(feature_cols),
        "missing_values": missing_total,
        "infinite_values": inf_total,
        "negative_id_entries": neg_id_count,
        "negative_gm_entries": neg_gm_count,
        "exact_duplicate_rows": exact_dups,
        "duplicate_feature_rows": feature_dups,
        "duplicate_sim_ids": sim_id_dups,
        "flagged_leakage_columns": flagged_leak_cols,
        "non_monotonic_id_vgs_rows": non_monotonic_rows,
        "max_w_over_l_consistency_err": wl_err,
        "target_stats": vth_stats,
        "group_counts": group_counts,
        "physics_audit_correlations": phys_corrs,
        "all_validation_checks_passed": bool(all_passed),
    }

    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("=== DATA VALIDATION REPORT ===")
    print(f"Rows x Cols              : {report['rows']} x {report['columns']} ({report['n_ml_features']} ML features)")
    print(f"Missing / Inf values     : {missing_total} / {inf_total}")
    print(f"Negative ID / gm entries : {neg_id_count} / {neg_gm_count}")
    print(f"Duplicates (exact/feat)  : {exact_dups} / {feature_dups}")
    print(f"Leakage columns found    : {flagged_leak_cols}")
    print(f"Non-monotonic ID(VGS)    : {non_monotonic_rows}")
    print(f"Max W/L calc error       : {wl_err:.3e}")
    print(
        f"Target Extracted_Vth (V) : min={vth_stats['min_V']:.4f}, max={vth_stats['max_V']:.4f}, "
        f"mean={vth_stats['mean_V']:.4f}, std={vth_stats['std_V']:.4f}, unique={vth_stats['unique_values']}"
    )
    print(f"Group counts             : {group_counts}")
    print("Physics audit correlations (VTO/KP shown for sanity check ONLY, excluded from ML):")
    for k, v in phys_corrs.items():
        print(f"  {k:36s}: {v:+.4f}")
    print(f"\nALL VALIDATION CHECKS PASSED: {all_passed}")
    print(f"Saved report -> {REPORT_PATH}")


if __name__ == "__main__":
    main()
