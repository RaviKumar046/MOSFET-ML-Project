"""
Phase 2 & 3: Reproducible 300-Case LHS ngspice 47 Simulation Sweep Generator.

Model: Educational SPICE Level-1 (Shichman-Hodges) NMOS (NOT TSMC 180 nm BSIM3v3).
Sampling: Stratified Latin Hypercube Sampling (seed=42) with 5 discrete L families
          (60 simulations per L family -> clean group_id for GroupKFold validation).

Outputs:
  - simulation/simulation_outputs/run_001.cir ... run_300.cir
  - simulation/simulation_outputs/run_001.csv ... run_300.csv
  - dataset/raw/baseline_mosfet_output.csv  (unmodified copy of original run)
  - dataset/simulation_metadata.csv         (FULL provenance incl. spice VTO/KP/LAMBDA; NOT for ML X)

Note: Existing simulation/mosfet.cir, simulation/mosfet_output.csv, and
      python/analyze_data.py are NEVER modified or overwritten.
"""

from __future__ import annotations

import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import qmc

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SIM_DIR = PROJECT_ROOT / "simulation"
OUT_DIR = SIM_DIR / "simulation_outputs"
DATASET_DIR = PROJECT_ROOT / "dataset"
RAW_DIR = DATASET_DIR / "raw"

SEED = 42
N_TOTAL = 300
L_FAMILIES_UM = [0.5, 1.0, 1.8, 3.0, 5.0]
N_PER_FAMILY = N_TOTAL // len(L_FAMILIES_UM)
assert N_PER_FAMILY * len(L_FAMILIES_UM) == N_TOTAL

VGS_START = 0.0
VGS_STOP = 2.5
VGS_STEP = 0.005
EXPECTED_POINTS = int(round((VGS_STOP - VGS_START) / VGS_STEP)) + 1  # 501
TNOM_C = 27.0

NGSPICE_CANDIDATES = [
    shutil.which("ngspice_con"),
    r"C:\Users\ravi9\Downloads\ngspice-47_64\Spice64\bin\ngspice_con.exe",
    shutil.which("ngspice"),
]


def find_ngspice() -> str:
    for cand in NGSPICE_CANDIDATES:
        if cand and Path(cand).exists():
            return str(cand)
    raise FileNotFoundError("Could not locate ngspice_con.exe.")


def build_parameter_table() -> pd.DataFrame:
    """Create 300 unique LHS parameter configurations stratified across 5 L families."""
    # Dimensions: [VTO, KP_uA_V2, LAMBDA, log10(W_um), VDS, TEMP_C]
    sampler = qmc.LatinHypercube(d=6, seed=SEED)
    u = sampler.random(n=N_TOTAL)

    vto = np.round(0.40 + u[:, 0] * (1.00 - 0.40), 5)
    kp_u = np.round(60.0 + u[:, 1] * (180.0 - 60.0), 4)
    lam = np.round(0.005 + u[:, 2] * (0.06 - 0.005), 5)
    w_um = np.round(10.0 ** (np.log10(2.0) + u[:, 3] * (np.log10(50.0) - np.log10(2.0))), 4)
    vds = np.round(0.50 + u[:, 4] * (2.50 - 0.50), 4)
    temp_c = np.round(-20.0 + u[:, 5] * (125.0 - (-20.0)), 2)

    # Shuffle L family assignment deterministically so LHS coverage holds within every family
    rng = np.random.default_rng(SEED)
    l_arr = np.repeat(L_FAMILIES_UM, N_PER_FAMILY)
    rng.shuffle(l_arr)

    df = pd.DataFrame(
        {
            "sim_id": [f"run_{i:03d}" for i in range(1, N_TOTAL + 1)],
            "group_id": [f"L_{l:.1f}um" for l in l_arr],
            "model_type": "Educational_Level_1_NMOS",
            "VTO_spice_V": vto,
            "KP_spice_A_V2": kp_u * 1e-6,
            "KP_spice_uA_V2": kp_u,
            "LAMBDA_spice_invV": lam,
            "W_um": w_um,
            "L_um": l_arr,
            "W_over_L": np.round(w_um / l_arr, 6),
            "VDS_V": vds,
            "TEMP_C": temp_c,
            "TNOM_C": TNOM_C,
            "VGS_start_V": VGS_START,
            "VGS_stop_V": VGS_STOP,
            "VGS_step_V": VGS_STEP,
            "sampling_seed": SEED,
        }
    )

    param_cols = ["VTO_spice_V", "KP_spice_uA_V2", "LAMBDA_spice_invV", "W_um", "L_um", "VDS_V", "TEMP_C"]
    n_dups = int(df.duplicated(subset=param_cols).sum())
    if n_dups > 0:
        raise ValueError(f"Detected {n_dups} duplicate parameter configurations!")
    return df


def extract_vth_cc(vgs: np.ndarray, id_arr: np.ndarray, w_um: float, l_um: float) -> dict:
    """Consistent constant-current extraction on the first crossing interval."""
    i_ref = 100e-9 * (w_um / l_um)
    order = np.argsort(vgs)
    vgs_s = vgs[order]
    id_s = id_arr[order]

    if not (id_s.min() < i_ref < id_s.max()):
        return {
            "I_ref_A": i_ref,
            "Extracted_Vth_V": float("nan"),
            "VGS_low_V": float("nan"),
            "VGS_high_V": float("nan"),
            "ID_low_A": float("nan"),
            "ID_high_A": float("nan"),
            "bracketed": False,
        }

    idx = int(np.searchsorted(id_s, i_ref, side="left"))
    if idx == 0:
        return {
            "I_ref_A": i_ref,
            "Extracted_Vth_V": float("nan"),
            "VGS_low_V": float("nan"),
            "VGS_high_V": float("nan"),
            "ID_low_A": float("nan"),
            "ID_high_A": float("nan"),
            "bracketed": False,
        }

    v_lo, v_hi = float(vgs_s[idx - 1]), float(vgs_s[idx])
    i_lo, i_hi = float(id_s[idx - 1]), float(id_s[idx])
    vth = float(np.interp(i_ref, [i_lo, i_hi], [v_lo, v_hi]))
    return {
        "I_ref_A": i_ref,
        "Extracted_Vth_V": vth,
        "VGS_low_V": v_lo,
        "VGS_high_V": v_hi,
        "ID_low_A": i_lo,
        "ID_high_A": i_hi,
        "bracketed": True,
    }


def run_one(ngspice_exe: str, row: dict) -> dict:
    sim_id = row["sim_id"]
    cir_path = OUT_DIR / f"{sim_id}.cir"
    csv_path = OUT_DIR / f"{sim_id}.csv"

    netlist = f"""* Educational Level-1 NMOS Simulation: {sim_id}
* Group: {row['group_id']} | Seed: {SEED}
* NOTE: NOT a TSMC 180 nm BSIM3v3 model.
.option TEMP={row['TEMP_C']} TNOM={TNOM_C}

VDS d 0 DC {row['VDS_V']}
VGS g 0 DC 0

M1 d g 0 0 NMOS W={row['W_um']}u L={row['L_um']}u

.model NMOS NMOS LEVEL=1
+ VTO={row['VTO_spice_V']}
+ KP={row['KP_spice_A_V2']:.10e}
+ LAMBDA={row['LAMBDA_spice_invV']}

.control
set noaskquit
set wr_singlescale
set wr_vecnames
dc VGS {VGS_START} {VGS_STOP} {VGS_STEP}
wrdata {csv_path.name} -i(VDS)
.endc
.end
"""
    cir_path.write_text(netlist, encoding="utf-8")

    result = dict(row)
    result["netlist_path"] = f"simulation/simulation_outputs/{cir_path.name}"
    result["raw_csv_path"] = f"simulation/simulation_outputs/{csv_path.name}"
    result["extraction_method"] = "constant_current_linear_interp_first_crossing"
    result["I_ref_formula"] = "100e-9 * (W / L)"

    try:
        proc = subprocess.run(
            [ngspice_exe, "-b", cir_path.name],
            cwd=str(OUT_DIR),
            capture_output=True,
            text=True,
            timeout=30,
        )
    except Exception as exc:
        result.update(
            {
                "returncode": -1,
                "n_points": 0,
                "has_nan_or_inf": True,
                "has_negative_id": False,
                "is_valid": False,
                "validation_error": f"subprocess_error: {exc}",
            }
        )
        return result

    result["returncode"] = proc.returncode
    if proc.returncode != 0 or not csv_path.exists() or csv_path.stat().st_size == 0:
        result.update(
            {
                "n_points": 0,
                "has_nan_or_inf": True,
                "has_negative_id": False,
                "is_valid": False,
                "validation_error": f"ngspice_failed_rc_{proc.returncode}: {proc.stderr.strip()[:200]}",
            }
        )
        return result

    df = pd.read_csv(csv_path, sep=r"\s+", skipinitialspace=True)
    vgs = df.iloc[:, 0].to_numpy(dtype=float)
    id_arr = df.iloc[:, 1].to_numpy(dtype=float)

    n_points = len(df)
    has_nan_inf = bool(not (np.isfinite(vgs).all() and np.isfinite(id_arr).all()))
    has_neg = bool((id_arr < -1e-15).any())

    ext = extract_vth_cc(vgs, id_arr, row["W_um"], row["L_um"])
    result.update(ext)
    result["n_points"] = n_points
    result["has_nan_or_inf"] = has_nan_inf
    result["has_negative_id"] = has_neg
    result["ID_min_A"] = float(np.nanmin(id_arr))
    result["ID_max_A"] = float(np.nanmax(id_arr))

    # Nominal 27 C analytical check (informational only; excludes TEMP shift)
    beta_eff_27 = row["KP_spice_A_V2"] * row["W_over_L"] * (1.0 + row["LAMBDA_spice_invV"] * row["VDS_V"])
    vth_analyt_27 = row["VTO_spice_V"] + np.sqrt(2.0 * ext["I_ref_A"] / beta_eff_27)
    result["analytical_Vth_27C_V"] = float(vth_analyt_27)
    result["delta_vs_27C_analytical_mV"] = float((ext["Extracted_Vth_V"] - vth_analyt_27) * 1e3)

    errors = []
    if n_points != EXPECTED_POINTS:
        errors.append(f"n_points={n_points}!={EXPECTED_POINTS}")
    if has_nan_inf:
        errors.append("nan_or_inf")
    if has_neg:
        errors.append("negative_id")
    if not ext["bracketed"]:
        errors.append("i_ref_not_bracketed")
    if not (0.0 < ext["Extracted_Vth_V"] < VGS_STOP):
        errors.append("vth_out_of_range")

    result["is_valid"] = len(errors) == 0
    result["validation_error"] = ";".join(errors) if errors else ""
    return result


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    # Preserve an unmodified archive copy of the user's original baseline CSV
    orig_csv = SIM_DIR / "mosfet_output.csv"
    archive_csv = RAW_DIR / "baseline_mosfet_output.csv"
    if orig_csv.exists() and not archive_csv.exists():
        shutil.copy2(orig_csv, archive_csv)
        print(f"Archived original baseline CSV -> {archive_csv}")

    ngspice_exe = find_ngspice()
    print(f"Using ngspice: {ngspice_exe}")

    params_df = build_parameter_table()
    print(f"Generated {len(params_df)} unique LHS configurations across {len(L_FAMILIES_UM)} L families.")

    t0 = time.perf_counter()
    records = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        futures = [pool.submit(run_one, ngspice_exe, row) for row in params_df.to_dict(orient="records")]
        for done_idx, fut in enumerate(as_completed(futures), start=1):
            records.append(fut.result())
            if done_idx % 50 == 0 or done_idx == len(futures):
                print(f"  Completed {done_idx}/{len(futures)} simulations ({time.perf_counter() - t0:.1f}s)")

    meta_df = pd.DataFrame(records).sort_values("sim_id").reset_index(drop=True)
    meta_path = DATASET_DIR / "simulation_metadata.csv"
    meta_df.to_csv(meta_path, index=False)

    n_valid = int(meta_df["is_valid"].sum())
    n_invalid = len(meta_df) - n_valid
    print("\n=== SIMULATION SWEEP SUMMARY ===")
    print(f"Total runs : {len(meta_df)}")
    print(f"Valid runs : {n_valid}")
    print(f"Failed runs: {n_invalid}")
    if n_invalid > 0:
        print(meta_df.loc[~meta_df["is_valid"], ["sim_id", "validation_error"]].to_string(index=False))

    valid_vth = meta_df.loc[meta_df["is_valid"], "Extracted_Vth_V"]
    print(
        f"Extracted_Vth range: [{valid_vth.min():.5f}, {valid_vth.max():.5f}] V | "
        f"mean={valid_vth.mean():.5f} V | std={valid_vth.std():.5f} V"
    )
    print(f"Saved metadata to: {meta_path}")


if __name__ == "__main__":
    main()
