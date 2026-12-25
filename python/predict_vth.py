"""
Predict MOSFET threshold voltage from a transfer-characteristic CSV.

Expected project layout:
MOSFET-ML-Project/
    models/
        best_model.pkl
    python/
        04_feature_extraction.py
        predict_vth.py

CSV input:
    VGS,ID
0.00,0.000000001
0.01,0.000000002
0.02,0.000000003
0.03,0.000000004

Run from the project root:
python python/predict_vth.py --csv path/to/transfer_curve.csv --w 10 --l 1 --vds 1 --temp 27
"""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import joblib
import pandas as pd


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
MODEL_PATH = PROJECT_ROOT / "models" / "best_model.pkl"
EXTRACTOR_PATH = SCRIPT_DIR / "04_feature_extraction.py"


def load_feature_extractor():
    if not EXTRACTOR_PATH.exists():
        raise FileNotFoundError(
            f"Feature extractor not found: {EXTRACTOR_PATH}\n"
            "Place predict_vth.py beside 04_feature_extraction.py."
        )

    spec = importlib.util.spec_from_file_location(
        "mosfet_feature_extraction", EXTRACTOR_PATH
    )
    if spec is None or spec.loader is None:
        raise ImportError("Could not load 04_feature_extraction.py")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.extract_features_from_curve


def main():
    parser = argparse.ArgumentParser(
        description="Estimate MOSFET Vth from a VGS-ID transfer curve."
    )
    parser.add_argument("--csv", required=True, help="CSV containing VGS and ID columns")
    parser.add_argument("--w", required=True, type=float, help="MOSFET width in micrometres")
    parser.add_argument("--l", required=True, type=float, help="MOSFET length in micrometres")
    parser.add_argument("--vds", required=True, type=float, help="Drain-source voltage in volts")
    parser.add_argument("--temp", required=True, type=float, help="Temperature in Celsius")
    args = parser.parse_args()

    if args.w <= 0 or args.l <= 0:
        parser.error("--w and --l must be positive values.")

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Trained model not found: {MODEL_PATH}\n"
            "Copy best_model.pkl into the project's models/ folder."
        )

    # Load the exact feature-extraction function used to build the dataset.
    extract_features = load_feature_extractor()

    # Accept a comma-separated CSV with VGS and ID column names.
    curve = pd.read_csv(args.csv)
    required_curve_columns = {"VGS", "ID"}
    if not required_curve_columns.issubset(curve.columns):
        raise ValueError(
            "Input CSV must contain columns named exactly VGS and ID. "
            f"Found: {list(curve.columns)}"
        )

    curve = curve[["VGS", "ID"]].apply(pd.to_numeric, errors="coerce").dropna()
    if len(curve) < 3:
        raise ValueError("The transfer curve must contain at least 3 valid VGS-ID rows.")

    # The extractor expects these metadata fields.
    metadata = pd.Series(
        {
            "sim_id": "user_input",
            "group_id": "user_input",
            "W_um": args.w,
            "L_um": args.l,
            "VDS_V": args.vds,
            "TEMP_C": args.temp,
        }
    )

    features = extract_features(metadata, curve)
    extracted_vth = features.get("Extracted_Vth")

    model = joblib.load(MODEL_PATH)

    # Use the feature order stored in the trained estimator itself.
    if not hasattr(model, "feature_names_in_"):
        raise RuntimeError(
            "The saved model does not contain feature_names_in_. "
            "Use the matching training_artifacts.joblib to recover feature order."
        )

    feature_names = list(model.feature_names_in_)
    missing = [name for name in feature_names if name not in features]
    if missing:
        raise ValueError(f"Feature extraction did not produce required features: {missing}")

    X_new = pd.DataFrame(
        [[features[name] for name in feature_names]],
        columns=feature_names,
    )

    predicted_vth = float(model.predict(X_new)[0])

    print("\n========== MOSFET Vth Prediction ==========")
    print(f"Model              : {type(model.named_steps.get('model')).__name__}")
    print(f"Input curve rows   : {len(curve)}")
    print(f"W / L              : {args.w:g} / {args.l:g} um")
    print(f"VDS                : {args.vds:g} V")
    print(f"Temperature        : {args.temp:g} C")
    print(f"Predicted Vth      : {predicted_vth:.6f} V")

    if pd.notna(extracted_vth):
        print(f"Curve-extracted Vth: {float(extracted_vth):.6f} V")
        print(
            "Difference         : "
            f"{abs(predicted_vth - float(extracted_vth)):.6f} V"
        )
    else:
        print("Curve-extracted Vth: unavailable (reference current not crossed)")

    print("\nScope: trained on educational ngspice Level-1 simulation data.")
    print("Do not interpret this result as validated prediction for arbitrary real MOSFETs.")
    print("============================================\n")


if __name__ == "__main__":
    main()
