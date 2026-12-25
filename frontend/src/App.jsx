import React, { useEffect, useMemo, useState } from "react";

const API_BASE = (import.meta.env.VITE_API_URL || "").replace(/\/+$/, "");

async function request(path, options) {
  if (!API_BASE) {
    throw new Error("Prediction API is not configured. Set VITE_API_URL to your deployed API URL.");
  }
  let response;
  try {
    response = await fetch(`${API_BASE}${path}`, options);
  } catch {
    throw new Error(
      API_BASE
        ? "Could not reach the prediction API. Check its URL and deployment status."
        : "Prediction API is not configured. Set VITE_API_URL to your deployed API URL.",
    );
  }
  const body = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error(body.detail || `The API returned ${response.status}.`);
  }
  return body;
}

function formatNumber(value, digits = 4) {
  return Number(value).toFixed(digits);
}

function CurveChart({ curve, predictedVth }) {
  const [scale, setScale] = useState("linear");
  const chart = useMemo(() => {
    if (!curve?.length) return null;
    const width = 720;
    const height = 300;
    const margin = { top: 20, right: 20, bottom: 42, left: 74 };
    const values = curve.map((point) =>
      scale === "log" ? Math.log10(Math.max(Number(point.ID), 1e-12)) : Number(point.ID),
    );
    const minX = Math.min(...curve.map((point) => Number(point.VGS)));
    const maxX = Math.max(...curve.map((point) => Number(point.VGS)));
    const minY = Math.min(...values);
    const maxY = Math.max(...values);
    const x = (value) => margin.left + ((value - minX) / (maxX - minX || 1)) * (width - margin.left - margin.right);
    const y = (value) => height - margin.bottom - ((value - minY) / (maxY - minY || 1)) * (height - margin.top - margin.bottom);
    return {
      width,
      height,
      margin,
      path: curve.map((point, index) => `${index ? "L" : "M"}${x(Number(point.VGS)).toFixed(2)},${y(values[index]).toFixed(2)}`).join(" "),
      x,
      y,
      minX,
      maxX,
      minY,
      maxY,
      ticksX: [0, 0.25, 0.5, 0.75, 1].map((step) => minX + (maxX - minX) * step),
      ticksY: [0, 0.25, 0.5, 0.75, 1].map((step) => minY + (maxY - minY) * step),
    };
  }, [curve, scale]);

  if (!chart) return null;
  const { width, height, margin, path, x, y, minX, maxX, minY, maxY, ticksX, ticksY } = chart;
  return (
    <section className="chart-card">
      <div className="section-heading chart-heading">
        <div>
          <div className="eyebrow">TRANSFER CHARACTERISTIC</div>
          <h2>Drain current vs. gate voltage</h2>
        </div>
        <div className="segmented" aria-label="Chart scale">
          {["linear", "log"].map((item) => (
            <button key={item} className={scale === item ? "selected" : ""} onClick={() => setScale(item)}>
              {item}
            </button>
          ))}
        </div>
      </div>
      <div className="chart-wrap">
        <svg viewBox={`0 0 ${width} ${height}`} role="img" aria-label={`${scale} scale transfer curve`}>
          {ticksY.map((tick, index) => (
            <g key={`y-${index}`}>
              <line x1={margin.left} x2={width - margin.right} y1={y(tick)} y2={y(tick)} className="grid-line" />
              <text x={margin.left - 12} y={y(tick) + 4} textAnchor="end" className="axis-label">
                {scale === "log" ? tick.toFixed(1) : tick.toExponential(1)}
              </text>
            </g>
          ))}
          {ticksX.map((tick, index) => (
            <g key={`x-${index}`}>
              <line x1={x(tick)} x2={x(tick)} y1={margin.top} y2={height - margin.bottom} className="grid-line vertical" />
              <text x={x(tick)} y={height - margin.bottom + 22} textAnchor="middle" className="axis-label">
                {tick.toFixed(1)}
              </text>
            </g>
          ))}
          {predictedVth >= minX && predictedVth <= maxX && (
            <g>
              <line x1={x(predictedVth)} x2={x(predictedVth)} y1={margin.top} y2={height - margin.bottom} className="vth-line" />
              <text x={Math.min(x(predictedVth) + 7, width - 95)} y={margin.top + 13} className="vth-label">
                Predicted Vth
              </text>
            </g>
          )}
          <path d={path} className="curve-line" />
          <text x={(margin.left + width - margin.right) / 2} y={height - 5} textAnchor="middle" className="axis-title">
            Gate voltage VGS (V)
          </text>
          <text transform={`translate(18 ${(height + margin.top - margin.bottom) / 2}) rotate(-90)`} textAnchor="middle" className="axis-title">
            Drain current ID (A){scale === "log" ? " · log₁₀" : ""}
          </text>
        </svg>
      </div>
      <div className="chart-legend"><span className="legend-dot" /> Measured transfer curve <span className="legend-dash" /> Predicted Vth</div>
      <span className="chart-range">{minY.toExponential(1)} — {maxY.toExponential(1)} {scale === "log" ? "log₁₀(A)" : "A"}</span>
    </section>
  );
}

function App() {
  const [health, setHealth] = useState("checking");
  const [samples, setSamples] = useState([]);
  const [source, setSource] = useState("sample");
  const [sampleName, setSampleName] = useState("");
  const [curveCsv, setCurveCsv] = useState("");
  const [fileName, setFileName] = useState("");
  const [form, setForm] = useState({ w: 8.5572, l: 1, vds: 1.3919, temp: 56.3 });
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    request("/api/health")
      .then((data) => setHealth(data.status === "ok" ? "online" : "offline"))
      .catch(() => setHealth("offline"));
    request("/api/samples")
      .then((items) => {
        setSamples(items);
        if (items.length) {
          setSampleName(items[0].name);
          setCurveCsv(items[0].curve_csv);
          setForm({ w: items[0].w, l: items[0].l, vds: items[0].vds, temp: items[0].temp });
        }
      })
      .catch((cause) => setError(cause.message));
  }, []);

  function chooseSample(name) {
    const sample = samples.find((item) => item.name === name);
    if (!sample) return;
    setSampleName(name);
    setCurveCsv(sample.curve_csv);
    setFileName("");
    setForm({ w: sample.w, l: sample.l, vds: sample.vds, temp: sample.temp });
    setResult(null);
    setError("");
  }

  async function onFileChange(event) {
    const file = event.target.files?.[0];
    if (!file) return;
    setError("");
    setResult(null);
    try {
      setCurveCsv(await file.text());
      setFileName(file.name);
      setSource("upload");
    } catch {
      setError("Could not read that file. Please choose a CSV file.");
    }
  }

  async function onSubmit(event) {
    event.preventDefault();
    setError("");
    setResult(null);
    if (!curveCsv) {
      setError("Choose a sample curve or upload a CSV before predicting.");
      return;
    }
    setLoading(true);
    try {
      const prediction = await request("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ ...form, curve_csv: curveCsv }),
      });
      setResult(prediction);
    } catch (cause) {
      setError(cause.message);
    } finally {
      setLoading(false);
    }
  }

  function updateField(event) {
    const { name, value } = event.target;
    setForm((current) => ({ ...current, [name]: value }));
    setResult(null);
    setError("");
  }

  const deviceFields = [
    { name: "w", label: "Width · W", unit: "µm", min: "0.1", max: "1000", step: "any" },
    { name: "l", label: "Length · L", unit: "µm", min: "0.1", max: "100", step: "any" },
    { name: "vds", label: "Drain voltage · VDS", unit: "V", min: "0", max: "10", step: "any" },
    { name: "temp", label: "Temperature", unit: "°C", min: "-55", max: "200", step: "any" },
  ];

  return (
    <div className="app-shell">
      <header className="topbar">
        <a className="brand" href="#" aria-label="MOSFET Lab home">
          <span className="brand-mark"><span /></span>
          <span>MOSFET<span className="brand-light">LAB</span></span>
        </a>
        <div className="topbar-right">
          <span className={`status-pill ${health}`}><i />{health === "checking" ? "Connecting" : health === "online" ? "API online" : "API offline"}</span>
          <a className="repo-link" href="https://github.com/RaviKumar046/MOSFET-ML-Project" target="_blank" rel="noreferrer">Project source <span>↗</span></a>
        </div>
      </header>

      <main>
        <section className="hero">
          <div className="hero-copy">
            <div className="eyebrow"><span className="eyebrow-line" /> DEVICE CHARACTERIZATION · ML ESTIMATE</div>
            <h1>Threshold voltage,<br /><span>from the curve.</span></h1>
            <p>Estimate NMOS Vth from a transfer characteristic using the project’s trained Random Forest model.</p>
            <div className="hero-meta"><span><i className="tiny-dot" /> Random Forest</span><span className="meta-divider" /><span>ngspice Level-1 dataset</span></div>
          </div>
          <div className="hero-art" aria-hidden="true">
            <div className="art-glow" />
            <svg viewBox="0 0 360 224" className="device-illustration">
              <path d="M25 168H119M241 168H335M25 54H119M241 54H335" />
              <path d="M119 35V187M241 35V187M134 47V175M226 47V175" />
              <path d="M155 168V204M205 168V204M180 20V54M180 168V204" />
              <path d="M150 80H210M150 108H210M150 136H210" className="chip-detail" />
              <circle cx="180" cy="108" r="67" className="chip-ring" />
              <circle cx="180" cy="108" r="3" className="chip-center" />
            </svg>
            <span className="art-label">ID / VGS</span>
          </div>
        </section>

        <div className="dashboard-grid">
          <aside className="input-card">
            <div className="card-title-row">
              <div><div className="eyebrow">PREDICTION SETUP</div><h2>Device & curve</h2></div>
              <span className="step-number">01</span>
            </div>
            <form onSubmit={onSubmit}>
              <div className="field-group">
                <label className="field-label">TRANSFER CURVE</label>
                <div className="source-switch">
                    <button type="button" className={source === "sample" ? "active" : ""} onClick={() => { setSource("sample"); chooseSample(sampleName || samples[0]?.name); }}>Sample data</button>
                    <button type="button" className={source === "upload" ? "active" : ""} onClick={() => { setSource("upload"); setCurveCsv(""); setFileName(""); setResult(null); setError(""); }}>Upload CSV</button>
                </div>
                {source === "sample" ? (
                  <label className="select-wrap">
                    <select value={sampleName} onChange={(event) => chooseSample(event.target.value)} disabled={!samples.length}>
                      {samples.length ? samples.map((item) => <option value={item.name} key={item.name}>{item.name.replace("_", " ")} sample</option>) : <option>Loading samples…</option>}
                    </select><span className="select-chevron">⌄</span>
                  </label>
                ) : (
                  <label className="upload-zone">
                    <input type="file" accept=".csv,text/csv" onChange={onFileChange} />
                    <span className="upload-icon">↑</span>
                    <span className="upload-copy"><b>{fileName || "Choose a CSV file"}</b><small>Header row must include VGS and ID</small></span>
                    <span className="upload-browse">Browse</span>
                  </label>
                )}
              </div>

              <div className="field-group">
                <div className="field-section-title"><span className="field-label">DEVICE CONDITIONS</span><span className="units-note">Set units shown</span></div>
                <div className="fields-grid">
                  {deviceFields.map((field) => (
                    <label className="number-field" key={field.name}>
                      <span>{field.label}</span>
                      <div><input name={field.name} type="number" min={field.min} max={field.max} step={field.step} value={form[field.name]} onChange={updateField} required /><em>{field.unit}</em></div>
                    </label>
                  ))}
                </div>
              </div>

              <button className="predict-button" type="submit" disabled={loading}>
                {loading ? <><span className="spinner" /> Estimating…</> : <>Estimate threshold voltage <span>→</span></>}
              </button>
              <p className="form-note">At least 20 valid points, covering VGS 0.5–2.5 V.</p>
            </form>
          </aside>

          <section className="results-column">
            {error && <div className="error-banner" role="alert"><span>!</span><div><b>Could not run prediction</b><p>{error}</p></div></div>}
            {!result ? (
              <div className="empty-result">
                <div className="empty-icon"><span>V<sub>th</sub></span></div>
                <div className="eyebrow">READY WHEN YOU ARE</div>
                <h2>Your estimate will appear here</h2>
                <p>Select a sample curve or upload your own VGS–ID CSV, then run an estimate.</p>
                <div className="empty-stats"><span><b>29</b> model inputs</span><i /><span><b>300</b> simulated devices</span></div>
              </div>
            ) : (
              <>
                <div className="result-card">
                  <div className="result-topline"><div className="eyebrow">PREDICTION RESULT</div><span className="model-badge"><i /> {result.model}</span></div>
                  <div className="result-main">
                    <div><div className="result-label">ESTIMATED THRESHOLD VOLTAGE</div><div className="result-value">{formatNumber(result.predicted_vth)}<span>V</span></div></div>
                    <div className="result-chip">V<sub>th</sub><span>ML</span></div>
                  </div>
                  <div className="result-divider" />
                  <div className="result-comparison">
                    <div><span>Constant-current extraction</span><b>{result.extracted_vth == null ? "Not crossed" : `${formatNumber(result.extracted_vth)} V`}</b></div>
                    <div><span>Absolute difference</span><b>{result.difference_v == null ? "—" : `${(result.difference_v * 1000).toFixed(1)} mV`}</b></div>
                    <div><span>Valid curve points</span><b>{result.row_count}</b></div>
                  </div>
                  {result.outside_training_range.length > 0 && (
                    <div className="range-warning"><span>ⓘ</span><p>Conditions outside the model’s training range ({result.outside_training_range.join(", ")}). Interpret this estimate cautiously.</p></div>
                  )}
                  <p className="result-disclaimer">Educational estimate from ngspice Level-1 simulation data · Not validated for real devices</p>
                </div>
                <CurveChart curve={result.curve} predictedVth={result.predicted_vth} />
              </>
            )}
          </section>
        </div>

        <section className="model-strip">
          <div className="strip-intro"><div className="eyebrow">ABOUT THIS MODEL</div><h2>Simulation-trained.<br />Use with context.</h2><p>Educational results only. Not a substitute for measured silicon characterization.</p></div>
          <div className="model-stat"><span className="stat-icon">◎</span><b>0.013 <small>V</small></b><span>Test MAE</span><small className="stat-sub">Random Forest · held-out 60</small></div>
          <div className="model-stat"><span className="stat-icon">↗</span><b>0.991</b><span>Test R²</span><small className="stat-sub">80:20 held-out test set</small></div>
          <div className="model-stat"><span className="stat-icon">⌁</span><b>300</b><span>Simulated devices</span><small className="stat-sub">Educational Level-1 NMOS</small></div>
        </section>
      </main>
      <footer><span>© MOSFET LAB <i /> Vth predictor</span><span>Built for learning and exploration <b>·</b> Results are not silicon-validated</span></footer>
    </div>
  );
}

export default App;
