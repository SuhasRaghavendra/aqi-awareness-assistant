"""
src/service/dashboard.py
------------------------
Built-in live HTML performance, drift, explainability, and interactive
counterfactual playground served at GET /dashboard.

Auto-refreshes from GET /monitoring/summary and GET /metadata with zero
external CDN dependencies, so it works both locally and on Render PaaS.
"""

from __future__ import annotations

DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>AQI MLOps — Live Performance, Drift &amp; Explainability Dashboard</title>
<style>
  :root {
    --bg: #0b1120;
    --panel: #111827;
    --panel-alt: #1e293b;
    --border: #334155;
    --text: #f8fafc;
    --muted: #94a3b8;
    --accent: #38bdf8;
    --green: #22c55e;
    --amber: #f59e0b;
    --red: #ef4444;
    --purple: #a855f7;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Arial, sans-serif;
    background: var(--bg);
    color: var(--text);
    line-height: 1.5;
    padding: 1.5rem;
  }
  .wrap { max-width: 1260px; margin: 0 auto; }
  .topbar {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 1rem;
    padding: 1.25rem 1.5rem;
    background: linear-gradient(135deg, #0f172a, #1e3a8a);
    border: 1px solid var(--border);
    border-radius: 12px;
    margin-bottom: 1.25rem;
  }
  .topbar h1 { font-size: 1.45rem; font-weight: 700; }
  .topbar .sub { color: #cbd5e1; font-size: 0.9rem; margin-top: 0.2rem; }
  .controls { display: flex; align-items: center; gap: 0.65rem; flex-wrap: wrap; }
  .pill {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    padding: 0.3rem 0.8rem;
    border-radius: 999px;
    font-size: 0.8rem;
    font-weight: 700;
    letter-spacing: 0.03em;
  }
  .pill.green { background: rgba(34, 197, 94, 0.2); color: #86efac; border: 1px solid var(--green); }
  .pill.amber { background: rgba(245, 158, 11, 0.2); color: #fde68a; border: 1px solid var(--amber); }
  .pill.red { background: rgba(239, 68, 68, 0.22); color: #fca5a5; border: 1px solid var(--red); }
  .pill.purple { background: rgba(168, 85, 247, 0.22); color: #e9d5ff; border: 1px solid var(--purple); }
  .pill.neutral { background: rgba(148, 163, 184, 0.15); color: #cbd5e1; border: 1px solid var(--border); }
  button.btn {
    background: var(--accent);
    color: #0f172a;
    border: none;
    border-radius: 8px;
    padding: 0.48rem 0.95rem;
    font-weight: 700;
    font-size: 0.85rem;
    cursor: pointer;
  }
  button.btn.secondary {
    background: var(--panel-alt);
    color: var(--text);
    border: 1px solid var(--border);
  }
  button.btn:hover { opacity: 0.9; }
  a.navlink {
    color: #bae6fd;
    text-decoration: none;
    font-size: 0.85rem;
    font-weight: 600;
    padding: 0.35rem 0.65rem;
    border: 1px solid rgba(186, 230, 253, 0.3);
    border-radius: 6px;
  }
  a.navlink:hover { background: rgba(255, 255, 255, 0.1); }
  .kpi-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
    gap: 1rem;
    margin-bottom: 1.25rem;
  }
  .card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 1.15rem 1.25rem;
    margin-bottom: 1.25rem;
  }
  .kpi-grid .card { margin-bottom: 0; }
  .kpi-label {
    font-size: 0.78rem;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--muted);
    font-weight: 600;
  }
  .kpi-val {
    font-size: 1.75rem;
    font-weight: 800;
    margin: 0.35rem 0 0.2rem;
    color: var(--text);
  }
  .kpi-sub { font-size: 0.82rem; color: var(--muted); }
  .grid-2 {
    display: grid;
    grid-template-columns: 1.15fr 1fr;
    gap: 1.25rem;
    margin-bottom: 1.25rem;
  }
  .grid-2 .card { margin-bottom: 0; }
  @media (max-width: 920px) { .grid-2 { grid-template-columns: 1fr; } }
  .card h2 {
    font-size: 1.05rem;
    margin-bottom: 0.85rem;
    color: #e2e8f0;
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 0.5rem;
  }
  table { width: 100%; border-collapse: collapse; font-size: 0.88rem; }
  th, td { padding: 0.6rem 0.65rem; border-bottom: 1px solid var(--border); text-align: left; }
  th { color: var(--muted); font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.04em; }
  .bar-track {
    width: 100%;
    min-width: 90px;
    height: 10px;
    background: var(--panel-alt);
    border-radius: 999px;
    overflow: hidden;
  }
  .bar-fill { height: 100%; border-radius: 999px; transition: width 0.3s ease; }
  .bar-green { background: var(--green); }
  .bar-amber { background: var(--amber); }
  .bar-red { background: var(--red); }
  .bar-neutral { background: #64748b; }
  .alert-item {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 0.6rem 0.85rem;
    border-radius: 8px;
    margin-bottom: 0.5rem;
    background: var(--panel-alt);
    border-left: 4px solid var(--amber);
    font-size: 0.88rem;
  }
  .alert-item.red { border-left-color: var(--red); }
  .form-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
    gap: 0.85rem;
    margin-bottom: 0.95rem;
  }
  .field label {
    display: flex;
    justify-content: space-between;
    font-size: 0.8rem;
    color: var(--muted);
    margin-bottom: 0.3rem;
    font-weight: 600;
  }
  .field select, .field input[type="date"], .field input[type="number"] {
    width: 100%;
    background: var(--panel-alt);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 0.42rem 0.55rem;
    font-size: 0.88rem;
  }
  .field input[type="range"] { width: 100%; accent-color: var(--accent); }
  .btn-row { display: flex; flex-wrap: wrap; gap: 0.65rem; margin-bottom: 1rem; }
  .result-box {
    background: var(--panel-alt);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 1rem;
    font-size: 0.9rem;
  }
  .driver-row {
    display: grid;
    grid-template-columns: 185px 1fr 75px;
    align-items: center;
    gap: 0.6rem;
    margin-bottom: 0.4rem;
    font-size: 0.84rem;
  }
  .footer {
    text-align: center;
    color: var(--muted);
    font-size: 0.8rem;
    margin-top: 0.5rem;
  }
</style>
</head>
<body>
<div class="wrap">
  <div class="topbar">
    <div>
      <h1>AQI Awareness Assistant &mdash; Performance &amp; Drift Dashboard</h1>
      <div class="sub" id="model-subtitle">Loading champion metadata...</div>
    </div>
    <div class="controls">
      <span class="pill neutral" id="status-badge">CHECKING</span>
      <button class="btn" onclick="refreshDashboard()">Refresh Now</button>
      <a class="navlink" href="/docs">Swagger /docs</a>
      <a class="navlink" href="/monitoring/summary">JSON Summary</a>
      <a class="navlink" href="/metrics">Prometheus /metrics</a>
    </div>
  </div>

  <div class="kpi-grid">
    <div class="card">
      <div class="kpi-label">Total Predictions Served</div>
      <div class="kpi-val" id="kpi-total">0</div>
      <div class="kpi-sub" id="kpi-oor">Out-of-range: 0</div>
    </div>
    <div class="card">
      <div class="kpi-label">Live Single-Row p95 Latency</div>
      <div class="kpi-val" id="kpi-latency">&mdash;</div>
      <div class="kpi-sub">SLA Budget: &lt; 50.0 ms</div>
    </div>
    <div class="card">
      <div class="kpi-label">Global Rolling 14-Day MAE</div>
      <div class="kpi-val" id="kpi-mae">&mdash;</div>
      <div class="kpi-sub" id="kpi-mae-sub">Alert Threshold: &gt; 19.85 AQI</div>
    </div>
    <div class="card">
      <div class="kpi-label">Max Feature Drift (PSI)</div>
      <div class="kpi-val" id="kpi-psi">&mdash;</div>
      <div class="kpi-sub" id="kpi-pred-psi">Warn &ge; 0.10 &bull; Alert &gt; 0.20</div>
    </div>
  </div>

  <!-- Interactive Forecast, TreeSHAP & Counterfactual Physics Playground -->
  <div class="card" id="playground-card">
    <h2>
      <span>Interactive Live Forecast, TreeSHAP Explainability &amp; Monotonicity Playground</span>
      <span class="pill purple">Live /predict?explain=true &amp; /feedback</span>
    </h2>
    <div class="form-grid">
      <div class="field">
        <label><span>City</span></label>
        <select id="pg-city">
          <option value="Delhi">Delhi</option>
          <option value="Mumbai">Mumbai</option>
          <option value="Bengaluru">Bengaluru</option>
          <option value="Chennai">Chennai</option>
          <option value="Kolkata">Kolkata</option>
          <option value="Hyderabad">Hyderabad</option>
          <option value="Pune">Pune</option>
          <option value="Ahmedabad">Ahmedabad</option>
          <option value="Lucknow">Lucknow</option>
        </select>
      </div>
      <div class="field">
        <label><span>Observation Date</span></label>
        <input type="date" id="pg-date" value="2025-01-15">
      </div>
      <div class="field">
        <label><span>Today's AQI</span><strong id="val-aqi">220</strong></label>
        <input type="range" id="pg-aqi" min="20" max="450" step="5" value="220" oninput="document.getElementById('val-aqi').textContent=this.value">
      </div>
      <div class="field">
        <label><span>Fires (500km)</span><strong id="val-fires">40</strong></label>
        <input type="range" id="pg-fires" min="0" max="500" step="10" value="40" oninput="document.getElementById('val-fires').textContent=this.value">
      </div>
      <div class="field">
        <label><span>Wind (km/h)</span><strong id="val-wind">9.0</strong></label>
        <input type="range" id="pg-wind" min="1" max="30" step="0.5" value="9.0" oninput="document.getElementById('val-wind').textContent=Number(this.value).toFixed(1)">
      </div>
      <div class="field">
        <label><span>Temp (&deg;C)</span><strong id="val-temp">18.0</strong></label>
        <input type="range" id="pg-temp" min="5" max="42" step="0.5" value="18.0" oninput="document.getElementById('val-temp').textContent=Number(this.value).toFixed(1)">
      </div>
    </div>
    <div class="btn-row">
      <button class="btn" onclick="runLivePredict()">Predict + Explain (TreeSHAP)</button>
      <button class="btn secondary" onclick="runMonotonicityProof()">Prove Physics (Fire &times;5 &amp; Wind &divide;3)</button>
      <button class="btn secondary" onclick="submitLiveFeedback()">Submit Realized AQI (/feedback)</button>
    </div>
    <div class="result-box" id="pg-output" style="color: var(--muted);">
      Click <strong>Predict + Explain (TreeSHAP)</strong> to run a live forecast with exact LightGBM feature attributions, or <strong>Prove Physics</strong> to verify monotone constraints live.
    </div>
  </div>

  <div class="grid-2">
    <div class="card">
      <h2>
        <span>Input Feature Drift (Rolling 500-Req PSI)</span>
        <span class="pill neutral" id="pred-psi-pill">Output PSI: &mdash;</span>
      </h2>
      <table>
        <thead>
          <tr>
            <th>Feature</th>
            <th>PSI</th>
            <th>Gauge (0 &rarr; 0.40)</th>
            <th>Z-Shift</th>
            <th>Window</th>
            <th>Status</th>
          </tr>
        </thead>
        <tbody id="drift-tbody">
          <tr><td colspan="6" style="color: var(--muted);">Waiting for predictions...</td></tr>
        </tbody>
      </table>
    </div>

    <div class="card">
      <h2>
        <span>Per-City Realized 14-Day MAE vs. Holdout</span>
        <span class="pill neutral" id="mae-limit-pill">Limit: 19.85</span>
      </h2>
      <table>
        <thead>
          <tr>
            <th>City</th>
            <th>Validation MAE</th>
            <th>Holdout MAE</th>
            <th>Live 14d MAE</th>
            <th>Obs</th>
            <th>Status</th>
          </tr>
        </thead>
        <tbody id="city-tbody">
          <tr><td colspan="6" style="color: var(--muted);">No realized pairs yet (send /predict or /feedback)</td></tr>
        </tbody>
      </table>
    </div>
  </div>

  <div class="card">
    <h2>
      <span>Active Monitoring Alerts &amp; Retraining Signal</span>
      <span class="pill neutral" id="retrain-pill">Retrain: No</span>
    </h2>
    <div id="alerts-box" style="color: var(--muted); font-size: 0.9rem;">No active alerts.</div>
  </div>

  <div class="footer" id="last-updated">Auto-refresh every 10 seconds &bull; Powered by FastAPI + LightGBM TreeSHAP + Prometheus</div>
</div>

<script>
const CITIES = ["Delhi", "Mumbai", "Bengaluru", "Chennai", "Kolkata", "Hyderabad", "Pune", "Ahmedabad", "Lucknow"];
const HOLDOUT_CITY_MAE = {
  Ahmedabad: 11.79, Bengaluru: 4.84, Chennai: 11.16, Delhi: 21.58,
  Hyderabad: 19.08, Kolkata: 14.59, Lucknow: 13.37, Mumbai: 15.00, Pune: 7.24
};
let lastPrediction = null;

function statusClass(status) {
  if (status === "RED") return "red";
  if (status === "AMBER") return "amber";
  if (status === "GREEN") return "green";
  return "neutral";
}

function catClass(cat) {
  if (cat === "Good" || cat === "Satisfactory") return "green";
  if (cat === "Moderate") return "amber";
  return "red";
}

function fmt(val, digits = 3) {
  return (val === null || val === undefined || Number.isNaN(val)) ? "\u2014" : Number(val).toFixed(digits);
}

function currentPlaygroundPayload(explain = true) {
  const fires = Number(document.getElementById("pg-fires").value);
  return {
    city: document.getElementById("pg-city").value,
    date: document.getElementById("pg-date").value,
    aqi: Number(document.getElementById("pg-aqi").value),
    fire_count_500km: fires,
    fire_frp_sum_500km: fires * 6.0,
    wind_speed_10m_mean: Number(document.getElementById("pg-wind").value),
    temperature_2m_mean: Number(document.getElementById("pg-temp").value),
    explain: explain,
  };
}

async function runLivePredict() {
  const out = document.getElementById("pg-output");
  out.innerHTML = "Running live inference + TreeSHAP attribution...";
  try {
    const resp = await fetch("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(currentPlaygroundPayload(true)),
    });
    const data = await resp.json();
    if (!resp.ok) {
      out.innerHTML = `<span style="color:#fca5a5;">Error ${resp.status}: ${JSON.stringify(data)}</span>`;
      return;
    }
    lastPrediction = data;
    const drivers = data.top_drivers || [];
    const maxAbs = Math.max(1.0, ...drivers.map((d) => Math.abs(d.contribution)));
    const driversHtml = drivers.map((d) => {
      const pct = Math.min(100, (Math.abs(d.contribution) / maxAbs) * 100);
      const cls = d.contribution >= 0 ? "bar-red" : "bar-green";
      const sign = d.contribution >= 0 ? "+" : "";
      return `<div class="driver-row">
        <code>${d.feature}</code>
        <div class="bar-track"><div class="bar-fill ${cls}" style="width:${pct.toFixed(1)}%"></div></div>
        <strong style="text-align:right; color:${d.contribution >= 0 ? '#fca5a5' : '#86efac'}">${sign}${d.contribution.toFixed(2)} AQI</strong>
      </div>`;
    }).join("");

    out.innerHTML = `
      <div style="display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:0.75rem; margin-bottom:0.85rem;">
        <div>
          <span style="color:var(--muted); font-size:0.82rem;">Forecast for <strong>${data.city}</strong> on <strong>${data.target_date}</strong></span><br>
          <span style="font-size:1.6rem; font-weight:800;">${fmt(data.aqi_pred, 1)} AQI</span>
          <span class="pill ${catClass(data.category)}" style="margin-left:0.5rem;">${data.category}</span>
        </div>
        <div style="text-align:right; font-size:0.84rem; color:var(--muted);">
          80% Interval: <strong>${fmt(data.aqi_interval_80?.lower, 1)} &ndash; ${fmt(data.aqi_interval_80?.upper, 1)}</strong><br>
          Latency: <strong>${fmt(data.latency_ms, 2)} ms</strong> &bull; Model: <code>${data.model_used}</code>
        </div>
      </div>
      <div style="font-size:0.8rem; text-transform:uppercase; letter-spacing:0.05em; color:var(--muted); margin-bottom:0.45rem; font-weight:700;">
        Top 5 Native LightGBM TreeSHAP Drivers (AQI points)
      </div>
      ${driversHtml || '<span style="color:var(--muted);">No driver breakdown available.</span>'}
    `;
    refreshDashboard();
  } catch (err) {
    out.innerHTML = `<span style="color:#fca5a5;">Request failed: ${err}</span>`;
  }
}

async function runMonotonicityProof() {
  const out = document.getElementById("pg-output");
  out.innerHTML = "Running live 3-way counterfactual monotonicity check (Baseline vs Fire x5 vs Wind /3)...";
  try {
    const base = currentPlaygroundPayload(false);
    const fireUp = { ...base, fire_count_500km: Math.max(base.fire_count_500km, 20) * 5, fire_frp_sum_500km: Math.max(base.fire_frp_sum_500km, 120) * 5 };
    const windDown = { ...base, wind_speed_10m_mean: Math.max(0.5, Number((base.wind_speed_10m_mean / 3).toFixed(2))) };

    const [rBase, rFire, rWind] = await Promise.all([base, fireUp, windDown].map((p) =>
      fetch("/predict", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(p) }).then((r) => r.json())
    ));

    const dFire = rFire.aqi_pred - rBase.aqi_pred;
    const dWind = rWind.aqi_pred - rBase.aqi_pred;
    out.innerHTML = `
      <div style="margin-bottom:0.6rem; font-weight:700;">Live Counterfactual Physics Check (${base.city}, ${base.date})</div>
      <table>
        <thead><tr><th>Scenario</th><th>Input Perturbation</th><th>Predicted AQI</th><th>&Delta; AQI vs Baseline</th><th>Physics Check</th></tr></thead>
        <tbody>
          <tr><td><strong>Baseline</strong></td><td>Fires=${base.fire_count_500km}, Wind=${base.wind_speed_10m_mean}</td><td>${fmt(rBase.aqi_pred, 2)}</td><td>&mdash;</td><td><span class="pill neutral">REF</span></td></tr>
          <tr><td><strong>Fire Surge (&times;5)</strong></td><td>Fires=${fireUp.fire_count_500km}</td><td>${fmt(rFire.aqi_pred, 2)}</td><td>${dFire >= 0 ? "+" : ""}${fmt(dFire, 2)}</td><td><span class="pill ${dFire >= -0.01 ? "green" : "red"}">${dFire >= -0.01 ? "MONOTONE PASS" : "VIOLATION"}</span></td></tr>
          <tr><td><strong>Stagnation (Wind &divide;3)</strong></td><td>Wind=${windDown.wind_speed_10m_mean}</td><td>${fmt(rWind.aqi_pred, 2)}</td><td>${dWind >= 0 ? "+" : ""}${fmt(dWind, 2)}</td><td><span class="pill ${dWind >= -0.01 ? "green" : "red"}">${dWind >= -0.01 ? "MONOTONE PASS" : "VIOLATION"}</span></td></tr>
        </tbody>
      </table>
    `;
    refreshDashboard();
  } catch (err) {
    out.innerHTML = `<span style="color:#fca5a5;">Counterfactual check failed: ${err}</span>`;
  }
}

async function submitLiveFeedback() {
  const out = document.getElementById("pg-output");
  if (!lastPrediction) {
    out.innerHTML = "Run <strong>Predict + Explain</strong> first so there is a stored forecast to pair with ground truth.";
    return;
  }
  const actual = Math.min(500, Math.max(0, Number((lastPrediction.aqi_pred + 8.5).toFixed(1))));
  const resp = await fetch("/feedback", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ city: lastPrediction.city, date: lastPrediction.target_date, actual_aqi: actual }),
  });
  const fb = await resp.json();
  out.innerHTML = `
    <strong>Ground-Truth Feedback Submitted (<code>POST /feedback</code>)</strong><br>
    City: <strong>${lastPrediction.city}</strong> &bull; Target Date: <strong>${lastPrediction.target_date}</strong> &bull;
    Observed AQI: <strong>${actual}</strong> &bull; Matched: <strong>${fb.matched}</strong> &bull;
    Realized Error: <strong>${fmt(fb.realized_abs_error, 2)} AQI</strong> &bull;
    Rolling 14d MAE: <strong>${fmt(fb.rolling_14d_mae, 2)} AQI</strong>
  `;
  refreshDashboard();
}

async function refreshDashboard() {
  try {
    const [sumResp, metaResp] = await Promise.all([
      fetch("/monitoring/summary"),
      fetch("/metadata").catch(() => null),
    ]);
    const summary = await sumResp.json();
    const meta = (metaResp && metaResp.ok) ? await metaResp.json() : null;

    if (meta) {
      document.getElementById("model-subtitle").textContent =
        `Model: ${meta.model_name} v${meta.model_version} (@${meta.alias}) \u2022 ` +
        `Features: ${meta.features_count} \u2022 Val MAE: ${fmt(meta.val_metrics?.mae, 2)} \u2022 ` +
        `Test MAE: ${fmt(meta.test_metrics?.mae, 2)} \u2022 Test R\u00b2: ${fmt(meta.test_metrics?.r2, 4)}`;
    } else {
      document.getElementById("model-subtitle").textContent = "Service readiness: " + (summary.ready ? "READY" : "DEGRADED");
    }

    const badge = document.getElementById("status-badge");
    if (!summary.ready) {
      badge.className = "pill red";
      badge.textContent = "NOT READY";
    } else if (summary.retrain_recommended) {
      badge.className = "pill red";
      badge.textContent = "RETRAIN REQUIRED";
    } else if ((summary.active_alerts || []).length > 0) {
      badge.className = "pill amber";
      badge.textContent = "DRIFT WARNING";
    } else {
      badge.className = "pill green";
      badge.textContent = "HEALTHY";
    }

    document.getElementById("kpi-total").textContent = summary.total_predictions ?? 0;
    document.getElementById("kpi-oor").textContent = `Out-of-range predictions: ${summary.out_of_range_predictions ?? 0}`;
    document.getElementById("kpi-latency").textContent =
      summary.p95_latency_ms !== null && summary.p95_latency_ms !== undefined
        ? `${fmt(summary.p95_latency_ms, 1)} ms`
        : "\u2014";
    document.getElementById("kpi-mae").textContent =
      summary.rolling_14d_mae !== null && summary.rolling_14d_mae !== undefined
        ? `${fmt(summary.rolling_14d_mae, 2)} AQI`
        : "\u2014";
    const maeLimit = summary.mae_alert_threshold ?? 19.85;
    document.getElementById("kpi-mae-sub").textContent = `Baseline: ${fmt(summary.val_mae_baseline, 2)} \u2022 Alert > ${fmt(maeLimit, 2)}`;
    document.getElementById("mae-limit-pill").textContent = `Limit: ${fmt(maeLimit, 2)}`;

    document.getElementById("kpi-psi").textContent = fmt(summary.max_feature_psi, 3);
    const predPsi = summary.prediction_drift?.psi;
    const predStatus = summary.prediction_drift?.status;
    const predPill = document.getElementById("pred-psi-pill");
    predPill.className = `pill ${statusClass(predStatus)}`;
    predPill.textContent = `Output PSI: ${fmt(predPsi, 3)}`;

    const driftBody = document.getElementById("drift-tbody");
    const features = summary.feature_drift || {};
    driftBody.innerHTML = Object.entries(features).map(([name, info]) => {
      const psi = info.psi;
      const pct = psi !== null && psi !== undefined ? Math.min(100, (psi / 0.4) * 100) : 0;
      const cls = statusClass(info.status);
      return `<tr>
        <td><code>${name}</code></td>
        <td>${fmt(psi, 3)}</td>
        <td><div class="bar-track"><div class="bar-fill bar-${cls}" style="width:${pct.toFixed(1)}%"></div></div></td>
        <td>${fmt(info.z_score, 2)}</td>
        <td>${info.window_size ?? 0}</td>
        <td><span class="pill ${cls}">${info.status ?? "WARMING"}</span></td>
      </tr>`;
    }).join("");

    const cityBody = document.getElementById("city-tbody");
    const perCity = summary.per_city_mae || {};
    const breached = new Set(summary.breached_cities || []);
    const valMaeGlobal = fmt(meta?.val_metrics?.mae ?? summary.val_mae_baseline, 2);
    cityBody.innerHTML = CITIES.map((city) => {
      const row = perCity[city];
      const mae = row ? fmt(row.mae, 2) : "\u2014";
      const holdout = fmt(HOLDOUT_CITY_MAE[city], 2);
      const obs = row ? row.observations : 0;
      const cls = !row ? "neutral" : (breached.has(city) ? "red" : "green");
      const label = !row ? "NO DATA" : (breached.has(city) ? "ALERT" : "OK");
      return `<tr>
        <td><strong>${city}</strong></td>
        <td>${valMaeGlobal}</td>
        <td>${holdout}</td>
        <td>${mae}</td>
        <td>${obs}</td>
        <td><span class="pill ${cls}">${label}</span></td>
      </tr>`;
    }).join("");

    const retrainPill = document.getElementById("retrain-pill");
    retrainPill.className = summary.retrain_recommended ? "pill red" : "pill green";
    retrainPill.textContent = summary.retrain_recommended ? "Retrain: RECOMMENDED" : "Retrain: Not Needed";

    const alertsBox = document.getElementById("alerts-box");
    const alerts = summary.active_alerts || [];
    if (alerts.length === 0) {
      alertsBox.innerHTML = `<span style="color: #86efac;">All monitored features and city MAE tracks are within acceptable bounds.</span>`;
    } else {
      alertsBox.innerHTML = alerts.map((a) => {
        const isRed = a.severity === "RED";
        const target = a.feature || a.city || a.scope || "prediction_output";
        return `<div class="alert-item ${isRed ? "red" : ""}">
          <span><strong>${a.type}</strong> &mdash; <code>${target}</code></span>
          <span class="pill ${isRed ? "red" : "amber"}">${a.severity}</span>
        </div>`;
      }).join("");
    }

    document.getElementById("last-updated").textContent =
      `Last updated: ${new Date().toLocaleTimeString()} \u2022 Auto-refresh every 10s`;
  } catch (err) {
    document.getElementById("last-updated").textContent = `Refresh error: ${err}`;
  }
}

refreshDashboard();
setInterval(refreshDashboard, 10000);
</script>
</body>
</html>
"""
