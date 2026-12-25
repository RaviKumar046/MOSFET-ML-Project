"""Streamlit demo: estimate NMOS threshold voltage from an ID-VGS curve."""
import importlib.util
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="MOSFET Vth predictor", layout="wide")


@st.cache_resource
def load():
    spec = importlib.util.spec_from_file_location("fx", ROOT / "python" / "04_feature_extraction.py")
    fx = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fx)
    return fx.extract_features_from_curve, joblib.load(ROOT / "models" / "best_model.pkl")


extract, model = load()
samples = pd.read_csv(ROOT / "samples" / "conditions.csv").set_index("name")

st.title("MOSFET threshold voltage predictor")
st.write("A Random Forest estimates Vth from an NMOS transfer curve (ID vs VGS).")
st.caption("Trained on ngspice Level-1 simulations. Not validated for real devices.")

with st.sidebar:
    source = st.radio("Curve", ["Sample from the test set", "Upload a CSV"])
    if source == "Upload a CSV":
        file = st.file_uploader("CSV with two columns: VGS (V), ID (A)", type="csv")
        defaults = dict(W=10.0, L=1.0, VDS=1.0, TEMP=27.0)
        key = "upload"
    else:
        key = st.selectbox("Sample device", samples.index)
        file = ROOT / "samples" / f"{key}.csv"
        defaults = samples.loc[key].to_dict()
    w = st.number_input("Width W (µm)", 0.1, 1000.0, float(defaults["W"]), format="%.4f", key=f"w{key}")
    l = st.number_input("Length L (µm)", 0.1, 100.0, float(defaults["L"]), key=f"l{key}")
    vds = st.number_input("VDS (V)", 0.0, 10.0, float(defaults["VDS"]), format="%.4f", key=f"v{key}")
    temp = st.number_input("Temperature (°C)", -55.0, 200.0, float(defaults["TEMP"]), key=f"t{key}")

if file is None:
    st.info("Upload a transfer curve in the sidebar, or switch to a sample.")
    st.stop()

try:
    curve = pd.read_csv(file).iloc[:, :2]
    curve.columns = ["VGS", "ID"]
    curve = curve.apply(pd.to_numeric, errors="coerce").dropna().sort_values("VGS")
    curve = curve.drop_duplicates("VGS")
except Exception:
    st.error("Could not read the file. Use a comma-separated CSV with VGS and ID columns.")
    st.stop()

if len(curve) < 20 or curve.VGS.min() > 0.5 or curve.VGS.max() < 2.5:
    st.error("The curve needs at least 20 points and must cover VGS from 0.5 V to 2.5 V.")
    st.stop()

ranges = {"W": (w, 2, 50), "L": (l, 0.5, 5), "VDS": (vds, 0.5, 2.5), "Temperature": (temp, -20, 125)}
outside = [n for n, (x, lo, hi) in ranges.items() if not lo <= x <= hi]
if outside:
    st.warning(f"Outside the training range: {', '.join(outside)}. Treat the estimate with caution.")

meta = pd.Series(dict(sim_id="x", group_id="x", W_um=w, L_um=l, VDS_V=vds, TEMP_C=temp))
feats = extract(meta, curve)
pred = float(model.predict(pd.DataFrame([feats])[list(model.feature_names_in_)])[0])
ref = feats["Extracted_Vth"]

a, b, c = st.columns(3)
a.metric("Predicted Vth", f"{pred:.4f} V")
b.metric("Constant-current Vth", f"{ref:.4f} V" if pd.notna(ref) else "Not found")
c.metric("Difference", f"{abs(pred - ref) * 1000:.1f} mV" if pd.notna(ref) else "Not found")

fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
for ax, scale in zip(axes, ["linear", "log"]):
    ax.plot(curve.VGS, curve.ID.clip(lower=1e-12), color="#1f4e9c")
    ax.axvline(pred, color="#c0392b", linestyle="--", label="Predicted Vth")
    ax.set(xlabel="VGS (V)", ylabel="ID (A)", yscale=scale, title=f"{scale.title()} scale")
    ax.grid(alpha=0.25)
axes[0].legend()
fig.tight_layout()
st.pyplot(fig)

st.subheader("Model comparison on 60 held-out devices")
res = pd.read_csv(ROOT / "results" / "model_comparison.csv")
table = pd.DataFrame({"Model": res.Model, "MAE (mV)": res.MAE * 1000,
                      "RMSE (mV)": res.RMSE * 1000, "R²": res["R²"]})
st.dataframe(table.round(3), hide_index=True)
