"""
Phase 2 Step 1: ngspice 47 Educational Level-1 NMOS Probe & Parameter Sensitivity Check.

Tests:
  1. Temperature sweep (TEMP = -20, 27, 85, 125 C) at baseline parameters
     to verify whether ngspice 47 MOS1 scales KP and/or VTO with temperature.
  2. One-at-a-time (OAT) sensitivity checks for VTO, KP, W/L, VDS, and TEMP.
  3. Also verifies whether adding TOX/NSUB/TPG is needed or how default MOS1 behaves.

Outputs are saved under simulation/simulation_outputs/probe/.
Existing files (simulation/mosfet.cir, simulation/mosfet_output.csv) are NOT touched.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROBE_DIR = PROJECT_ROOT / "simulation" / "simulation_outputs" / "probe"
NGSPICE_CANDIDATES = [
    shutil.which("ngspice_con"),
    r"C:\Users\ravi9\Downloads\ngspice-47_64\Spice64\bin\ngspice_con.exe",
    shutil.which("ngspice"),
]


def find_ngspice() -> str:
    for cand in NGSPICE_CANDIDATES:
        if cand and Path(cand).exists():
            return str(cand)
    raise FileNotFoundError(
        "Could not locate ngspice_con.exe. Checked PATH and default ngspice-47_64 path."
    )


def extract_vth_cc(vgs: np.ndarray, id_arr: np.ndarray, w_um: float, l_um: float) -> tuple[float, float]:
    """Constant-current Vth extraction on first crossing interval."""
    i_ref = 100e-9 * (w_um / l_um)
    order = np.argsort(vgs)
    vgs_s = vgs[order]
    id_s = id_arr[order]
    if not (id_s.min() < i_ref < id_s.max()):
        return float("nan"), i_ref
    idx = int(np.searchsorted(id_s, i_ref, side="left"))
    if idx == 0:
        return float(vgs_s[0]), i_ref
    vth = float(np.interp(i_ref, [id_s[idx - 1], id_s[idx]], [vgs_s[idx - 1], vgs_s[idx]]))
    return vth, i_ref


def run_case(
    ngspice_exe: str,
    name: str,
    vto: float,
    kp: float,
    lam: float,
    w_um: float,
    l_um: float,
    vds: float,
    temp_c: float,
    tnom_c: float = 27.0,
    extra_model_lines: str = "",
) -> dict:
    cir_path = PROBE_DIR / f"{name}.cir"
    csv_path = PROBE_DIR / f"{name}.csv"
    netlist = f"""* Educational Level-1 NMOS Probe: {name}
.option TEMP={temp_c} TNOM={tnom_c}

VDS d 0 DC {vds}
VGS g 0 DC 0

M1 d g 0 0 NMOS W={w_um}u L={l_um}u

.model NMOS NMOS LEVEL=1
+ VTO={vto}
+ KP={kp}
+ LAMBDA={lam}
{extra_model_lines}

.control
set noaskquit
set wr_singlescale
set wr_vecnames
dc VGS 0 2.5 0.005
wrdata {csv_path.name} -i(VDS)
.endc
.end
"""
    cir_path.write_text(netlist, encoding="utf-8")
    proc = subprocess.run(
        [ngspice_exe, "-b", cir_path.name],
        cwd=str(PROBE_DIR),
        capture_output=True,
        text=True,
        timeout=30,
    )
    if proc.returncode != 0 or not csv_path.exists():
        return {
            "case": name,
            "ok": False,
            "returncode": proc.returncode,
            "stderr": proc.stderr.strip()[:300],
        }

    df = pd.read_csv(csv_path, sep=r"\s+", skipinitialspace=True)
    vgs = df.iloc[:, 0].to_numpy(dtype=float)
    id_arr = df.iloc[:, 1].to_numpy(dtype=float)
    vth, i_ref = extract_vth_cc(vgs, id_arr, w_um, l_um)

    id_at_1p0 = float(np.interp(1.0, vgs, id_arr))
    id_at_1p5 = float(np.interp(1.5, vgs, id_arr))
    id_at_2p0 = float(np.interp(2.0, vgs, id_arr))
    id_at_2p5 = float(np.interp(2.5, vgs, id_arr))

    # Analytical saturation Vth check (assuming VDS >= Vth - VTO)
    beta_eff = kp * (w_um / l_um) * (1.0 + lam * vds)
    vth_analyt = vto + np.sqrt(2.0 * i_ref / beta_eff)

    return {
        "case": name,
        "ok": True,
        "VTO_V": vto,
        "KP_uA_V2": kp * 1e6,
        "LAMBDA": lam,
        "W_um": w_um,
        "L_um": l_um,
        "W_over_L": w_um / l_um,
        "VDS_V": vds,
        "TEMP_C": temp_c,
        "n_points": len(df),
        "I_ref_uA": i_ref * 1e6,
        "Extracted_Vth_V": vth,
        "Analytical_Vth_27C_V": vth_analyt,
        "ID_1p0V_uA": id_at_1p0 * 1e6,
        "ID_1p5V_uA": id_at_1p5 * 1e6,
        "ID_2p0V_uA": id_at_2p0 * 1e6,
        "ID_2p5V_uA": id_at_2p5 * 1e6,
        "ID_min_A": float(id_arr.min()),
        "ID_max_mA": float(id_arr.max() * 1e3),
    }


def main() -> None:
    PROBE_DIR.mkdir(parents=True, exist_ok=True)
    ngspice_exe = find_ngspice()
    print(f"Using ngspice: {ngspice_exe}")

    ver = subprocess.run([ngspice_exe, "--version"], capture_output=True, text=True, timeout=10)
    first_line = (ver.stdout or ver.stderr).strip().splitlines()[:2]
    print("Version:", " | ".join(first_line))

    base = dict(vto=0.70, kp=100e-6, lam=0.02, w_um=10.0, l_um=1.0, vds=1.0, temp_c=27.0)

    cases = [
        ("base_27C", dict(**base)),
        # TEMP sweep (default MOS1 card, no NSUB/TOX)
        ("temp_m20C", dict(**{**base, "temp_c": -20.0})),
        ("temp_85C", dict(**{**base, "temp_c": 85.0})),
        ("temp_125C", dict(**{**base, "temp_c": 125.0})),
        # TEMP check with explicit PHI=0.6 & GAMMA=0.4 (testing MOS1 physics flag)
        ("temp_27C_phi", dict(**base, extra_model_lines="+ PHI=0.6 GAMMA=0.4")),
        ("temp_125C_phi", dict(**{**base, "temp_c": 125.0}, extra_model_lines="+ PHI=0.6 GAMMA=0.4")),
        # VTO sensitivity
        ("vto_0p40", dict(**{**base, "vto": 0.40})),
        ("vto_1p00", dict(**{**base, "vto": 1.00})),
        # KP sensitivity
        ("kp_60u", dict(**{**base, "kp": 60e-6})),
        ("kp_180u", dict(**{**base, "kp": 180e-6})),
        # W/L sensitivity (varying W and L)
        ("wl_2", dict(**{**base, "w_um": 2.0, "l_um": 1.0})),
        ("wl_50", dict(**{**base, "w_um": 50.0, "l_um": 1.0})),
        ("l_5u", dict(**{**base, "w_um": 10.0, "l_um": 5.0})),
        # VDS sensitivity
        ("vds_0p5", dict(**{**base, "vds": 0.5})),
        ("vds_2p5", dict(**{**base, "vds": 2.5})),
    ]

    results = []
    for name, kwargs in cases:
        res = run_case(ngspice_exe, name, **kwargs)
        results.append(res)
        if not res.get("ok"):
            print(f"FAILED {name}: {res}")

    df_res = pd.DataFrame(results)
    out_csv = PROBE_DIR / "probe_sensitivity_results.csv"
    df_res.to_csv(out_csv, index=False)

    cols = [
        "case",
        "VTO_V",
        "KP_uA_V2",
        "W_over_L",
        "VDS_V",
        "TEMP_C",
        "Extracted_Vth_V",
        "ID_1p5V_uA",
        "ID_2p0V_uA",
        "ID_max_mA",
    ]
    print("\n=== PROBE & OAT SENSITIVITY RESULTS ===")
    print(df_res[cols].to_string(index=False))

    # Quantify TEMP effect explicitly
    ok_df = df_res.set_index("case")
    vth_m20 = ok_df.loc["temp_m20C", "Extracted_Vth_V"]
    vth_27 = ok_df.loc["base_27C", "Extracted_Vth_V"]
    vth_125 = ok_df.loc["temp_125C", "Extracted_Vth_V"]
    id_m20 = ok_df.loc["temp_m20C", "ID_1p5V_uA"]
    id_27 = ok_df.loc["base_27C", "ID_1p5V_uA"]
    id_125 = ok_df.loc["temp_125C", "ID_1p5V_uA"]

    print("\n=== TEMPERATURE SCALING SUMMARY (Default MOS1) ===")
    print(f"TEMP -20 C -> 125 C: dVth = {(vth_125 - vth_m20)*1e3:+.3f} mV (from {vth_m20:.5f} V to {vth_125:.5f} V)")
    print(f"  (base 27 C Vth = {vth_27:.5f} V)")
    print(f"TEMP -20 C -> 125 C: ID(1.5V) ratio = {id_125 / id_m20:.4f} (expected (T1/T2)^-1.5 = {((125+273.15)/(-20+273.15))**-1.5:.4f})")
    print(f"  ID(1.5V): -20C={id_m20:.2f} uA, 27C={id_27:.2f} uA, 125C={id_125:.2f} uA")
    print(f"Saved probe table to: {out_csv}")


if __name__ == "__main__":
    main()
