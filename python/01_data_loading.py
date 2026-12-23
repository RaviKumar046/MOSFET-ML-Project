"""
Phase 3 (Step 1): Data Loading & Raw Simulation Audit.

Loads:
  - dataset/simulation_metadata.csv (provenance & validation status)
  - Raw ngspice CSV transfer curves from simulation/simulation_outputs/
Verifies file existence, schema, dimensions, missing values, and basic ranges.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
META_PATH = PROJECT_ROOT / "dataset" / "simulation_metadata.csv"
RAW_SIM_DIR = PROJECT_ROOT / "simulation" / "simulation_outputs"


def load_metadata(meta_path: Path = META_PATH) -> pd.DataFrame:
    if not meta_path.exists():
        raise FileNotFoundError(
            f"Missing metadata file: {meta_path}. Run python/00_generate_simulations.py first."
        )
    meta = pd.read_csv(meta_path)
    return meta


def load_transfer_curve(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path, sep=r"\s+", skipinitialspace=True)
    if df.shape[1] < 2:
        raise ValueError(f"Expected >= 2 columns in {csv_path}, got {df.shape[1]}")
    out = df.iloc[:, :2].copy()
    out.columns = ["VGS", "ID"]
    out["VGS"] = pd.to_numeric(out["VGS"], errors="coerce")
    out["ID"] = pd.to_numeric(out["ID"], errors="coerce")
    return out


def audit_all_simulations() -> dict:
    meta = load_metadata()
    n_total = len(meta)
    n_valid = int(meta["is_valid"].sum())
    n_invalid = n_total - n_valid

    missing_files = 0
    nan_curves = 0
    row_counts = set()
    vgs_min, vgs_max = float("inf"), float("-inf")
    id_min, id_max = float("inf"), float("-inf")

    for row in meta.itertuples(index=False):
        csv_path = PROJECT_ROOT / row.raw_csv_path
        if not csv_path.exists():
            missing_files += 1
            continue
        curve = load_transfer_curve(csv_path)
        row_counts.add(len(curve))
        if curve.isna().any().any() or not np.isfinite(curve.to_numpy()).all():
            nan_curves += 1
        vgs_min = min(vgs_min, float(curve["VGS"].min()))
        vgs_max = max(vgs_max, float(curve["VGS"].max()))
        id_min = min(id_min, float(curve["ID"].min()))
        id_max = max(id_max, float(curve["ID"].max()))

    summary = {
        "total_simulations": n_total,
        "valid_simulations": n_valid,
        "invalid_simulations": n_invalid,
        "missing_csv_files": missing_files,
        "curves_with_nan_or_inf": nan_curves,
        "unique_row_counts": sorted(row_counts),
        "vgs_range_V": (vgs_min, vgs_max),
        "id_range_A": (id_min, id_max),
        "unique_groups": sorted(meta["group_id"].unique().tolist()),
    }
    return summary


def main() -> None:
    meta = load_metadata()
    summary = audit_all_simulations()

    print("=== DATA LOADING & RAW SIMULATION AUDIT ===")
    print(f"Model type          : {meta['model_type'].iloc[0]}")
    print(f"Metadata shape      : {meta.shape}")
    print(f"Total simulations   : {summary['total_simulations']}")
    print(f"Valid simulations   : {summary['valid_simulations']}")
    print(f"Invalid simulations : {summary['invalid_simulations']}")
    print(f"Missing CSV files   : {summary['missing_csv_files']}")
    print(f"Curves w/ NaN/Inf   : {summary['curves_with_nan_or_inf']}")
    print(f"Points per curve    : {summary['unique_row_counts']}")
    print(f"VGS range (V)       : {summary['vgs_range_V'][0]:.3f} to {summary['vgs_range_V'][1]:.3f}")
    print(f"ID range (A)        : {summary['id_range_A'][0]:.3e} to {summary['id_range_A'][1]:.3e}")
    print(f"Device L families   : {summary['unique_groups']}")
    print("\nCounts per L family:")
    print(meta.groupby(["group_id", "is_valid"]).size().unstack(fill_value=0).to_string())

    valid_vth = meta.loc[meta["is_valid"], "Extracted_Vth_V"]
    print("\nExtracted_Vth summary (valid runs):")
    print(valid_vth.describe().to_string())

    # Show baseline original file check
    orig = PROJECT_ROOT / "simulation" / "mosfet_output.csv"
    if orig.exists():
        df_orig = load_transfer_curve(orig)
        print(f"\nOriginal baseline CSV preserved: {orig} | shape={df_orig.shape}")


if __name__ == "__main__":
    main()
