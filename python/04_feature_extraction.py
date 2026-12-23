"""
Phase 3 & 4: Electrical Feature Extraction & Master Dataset Builder.

Reads every valid raw ngspice transfer curve (simulation/simulation_outputs/run_*.csv)
and builds dataset/MOSFET_Master_Dataset.csv with one row per simulation.

CRITICAL LEAKAGE PREVENTION:
  - VTO, KP, LAMBDA (spice-only model parameters) are intentionally EXCLUDED
    from MOSFET_Master_Dataset.csv (they remain in dataset/simulation_metadata.csv
    solely for audit and reproducibility).
  - Extracted_Vth is the sole target variable (y) and never used as an input feature.
  - Consistent constant-current extraction: I_ref = 100e-9 * (W / L).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
META_PATH = PROJECT_ROOT / "dataset" / "simulation_metadata.csv"
MASTER_PATH = PROJECT_ROOT / "dataset" / "MOSFET_Master_Dataset.csv"

# Fixed characterization bias points (V)
VGS_ID_POINTS = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.2, 1.5, 1.8, 2.0, 2.5]
VGS_NORM_POINTS = [1.0, 1.5, 2.0, 2.5]
VGS_LOG_POINTS = [0.7, 0.9, 1.2, 1.5]
VGS_GM_POINTS = [1.2, 1.5, 2.0]
ID_FLOOR = 1e-12  # Floor for numerical log10 stability (matches ngspice gmin floor)

FORBIDDEN_IN_MASTER = {
    "VTO_spice_V",
    "KP_spice_A_V2",
    "KP_spice_uA_V2",
    "LAMBDA_spice_invV",
    "analytical_Vth_27C_V",
    "delta_vs_27C_analytical_mV",
}


def vgs_tag(v: float) -> str:
    return f"{v:.1f}".replace(".", "p")


def extract_vth_constant_current(
    vgs: np.ndarray, id_arr: np.ndarray, w_um: float, l_um: float
) -> float:
    """Constant-current Vth extraction using first crossing of I_ref = 100e-9 * (W / L)."""
    i_ref = 100e-9 * (w_um / l_um)
    order = np.argsort(vgs)
    vgs_s = vgs[order]
    id_s = id_arr[order]
    if not (id_s.min() < i_ref < id_s.max()):
        return float("nan")
    idx = int(np.searchsorted(id_s, i_ref, side="left"))
    if idx == 0:
        return float("nan")
    return float(np.interp(i_ref, [id_s[idx - 1], id_s[idx]], [vgs_s[idx - 1], vgs_s[idx]]))


def extract_features_from_curve(row: pd.Series, curve: pd.DataFrame) -> dict:
    order = np.argsort(curve["VGS"].to_numpy(dtype=float))
    vgs = curve["VGS"].to_numpy(dtype=float)[order]
    id_arr = curve["ID"].to_numpy(dtype=float)[order]

    w_um = float(row["W_um"])
    l_um = float(row["L_um"])
    w_over_l = w_um / l_um

    # Numerical transconductance gm = dID / dVGS (S)
    gm = np.gradient(id_arr, vgs)

    feat: dict = {
        "sim_id": row["sim_id"],
        "group_id": row["group_id"],
        # Device geometry & operating conditions
        "W_um": w_um,
        "L_um": l_um,
        "W_over_L": round(w_over_l, 6),
        "VDS_V": float(row["VDS_V"]),
        "TEMP_C": float(row["TEMP_C"]),
    }

    # Raw drain current at fixed VGS bias points (A)
    for v in VGS_ID_POINTS:
        feat[f"ID_VGS_{vgs_tag(v)}"] = float(np.interp(v, vgs, id_arr))

    # Geometry-normalized drain current ID / (W/L) (A per square)
    for v in VGS_NORM_POINTS:
        id_val = float(np.interp(v, vgs, id_arr))
        feat[f"ID_norm_VGS_{vgs_tag(v)}"] = id_val / w_over_l

    # Log10-compressed drain current for subthreshold/weak-inversion sensitivity
    for v in VGS_LOG_POINTS:
        id_val = max(float(np.interp(v, vgs, id_arr)), ID_FLOOR)
        feat[f"log10_ID_VGS_{vgs_tag(v)}"] = float(np.log10(id_val))

    # Summary & transconductance features derived strictly from the transfer curve
    feat["ID_max_A"] = float(id_arr.max())
    for v in VGS_GM_POINTS:
        feat[f"gm_at_{vgs_tag(v)}_S"] = float(np.interp(v, vgs, gm))
    feat["gm_max_S"] = float(gm.max())

    # Target: re-extracted identically from raw curve and verified against metadata
    vth = extract_vth_constant_current(vgs, id_arr, w_um, l_um)
    feat["Extracted_Vth"] = vth
    return feat


def main() -> None:
    meta = pd.read_csv(META_PATH)
    valid_meta = meta[meta["is_valid"]].copy().reset_index(drop=True)
    print(f"Extracting electrical features from {len(valid_meta)} valid transfer curves...")

    rows = []
    max_diff_vs_meta = 0.0
    for _, row in valid_meta.iterrows():
        csv_path = PROJECT_ROOT / row["raw_csv_path"]
        raw = pd.read_csv(csv_path, sep=r"\s+", skipinitialspace=True)
        curve = raw.iloc[:, :2].copy()
        curve.columns = ["VGS", "ID"]
        feat = extract_features_from_curve(row, curve)
        diff = abs(feat["Extracted_Vth"] - float(row["Extracted_Vth_V"]))
        max_diff_vs_meta = max(max_diff_vs_meta, diff)
        rows.append(feat)

    master = pd.DataFrame(rows)

    # Hard anti-leakage assertion
    leaked = FORBIDDEN_IN_MASTER.intersection(master.columns)
    if leaked:
        raise RuntimeError(f"LEAKAGE GUARD TRIGGERED: forbidden columns present: {leaked}")

    # Verify zero duplicate feature rows
    feature_cols = [c for c in master.columns if c not in ("sim_id", "group_id", "Extracted_Vth")]
    n_dups = int(master.duplicated(subset=feature_cols).sum())
    if n_dups > 0:
        print(f"WARNING: Found {n_dups} duplicate feature rows; dropping duplicates.")
        master = master.drop_duplicates(subset=feature_cols).reset_index(drop=True)

    master.to_csv(MASTER_PATH, index=False)

    print("=== MASTER DATASET CREATED ===")
    print(f"Saved to                 : {MASTER_PATH}")
    print(f"Shape                    : {master.shape}")
    print(f"Feature columns count    : {len(feature_cols)}")
    print(f"Target column            : Extracted_Vth")
    print(f"Missing values total     : {int(master.isna().sum().sum())}")
    print(f"Duplicate feature rows   : {n_dups}")
    print(f"Max Vth diff vs metadata : {max_diff_vs_meta:.3e} V")
    print(f"Leakage guard passed     : NO VTO/KP/LAMBDA/analytical cols in master CSV")
    print(f"\nColumns ({len(master.columns)}):")
    for col in master.columns:
        print(f"  - {col}")


if __name__ == "__main__":
    main()
