# Live Presentation Demo Cheat Sheet — Links & Copy-Paste Commands

Keep this file open on a side window during your presentation. Every URL and PowerShell command below has been tested against your live Render deployment (`v1.1.1`) and your local `docker compose` Prometheus + Grafana stack.

---

## 1. Exact Browser Tabs to Open (Before Presenting)

| Tab | What It Shows | Exact URL |
| :--- | :--- | :--- |
| **Tab 1** | **Live Cloud Dashboard & Playground** (TreeSHAP, Monotonicity Proof, PSI, MAE) | `https://aqi-predictor-gxbd.onrender.com/dashboard` |
| **Tab 2** | **Live Cloud Swagger OpenAPI Docs** | `https://aqi-predictor-gxbd.onrender.com/docs` |
| **Tab 3** | **Local Grafana (8-Panel Dashboard, zoomed to 5m + 5s auto-refresh)** | `http://localhost:3000/d/aqi-mlops-overview?from=now-5m&to=now&refresh=5s` |
| **Tab 4** | **Local Prometheus (5 Live Alert Rules)** | `http://localhost:9090/alerts` |
| **Tab 5** | **GitHub Actions (Green CI & Hands-Free CD `v1.1.1`)** | `https://github.com/SuhasRaghavendra/aqi-awareness-assistant/actions` |
| **Tab 6** | **DagsHub MLflow (15 Model Versions, Registry Aliases, Drift & Evidently Runs)** | `https://dagshub.com/SuhasRaghavendra/aqi-awareness-assistant.mlflow` |
| **Tab 7** | **Evidently AI Interactive HTML Reports** (open locally in Chrome/Edge) | `reports/monitoring/evidently_data_drift_report.html`<br>`reports/monitoring/evidently_shifted_drift_report.html`<br>`reports/monitoring/evidently_regression_performance.html` |

**Quick Bonus Links (if asked during Q&A):**
- Live Cloud JSON Telemetry: `https://aqi-predictor-gxbd.onrender.com/monitoring/summary`
- Live Cloud Prometheus Metrics: `https://aqi-predictor-gxbd.onrender.com/metrics`
- Local Built-In Dashboard: `http://localhost:8000/dashboard`
- Local Prometheus Scrape Targets (`UP`): `http://localhost:9090/targets`
- DagsHub MLflow Evidently Run: `https://dagshub.com/SuhasRaghavendra/aqi-awareness-assistant.mlflow/#/experiments/5/runs/6aeef951fb974eb69ade0b2e4e0b80be`
- DagsHub MLflow Drift Experiment Run: `https://dagshub.com/SuhasRaghavendra/aqi-awareness-assistant.mlflow/#/experiments/5/runs/26ddbbb84d53434db7dedf6da830c486`
- DagsHub MLflow 15-Version Comparison Run: `https://dagshub.com/SuhasRaghavendra/aqi-awareness-assistant.mlflow/#/experiments/5/runs/9226090c65d440f8ab19f414b4f3229c`

---

## 2. Five Minutes Before Presenting — Pre-Flight Startup

### Step 2.1 — Start Docker Desktop & Launch FastAPI + Prometheus + Grafana
Open **Docker Desktop**, wait until it is running, then open PowerShell in `c:\Users\Suhas Raghavendra\Desktop\MLOPS Project` and run:

```powershell
docker compose --profile monitoring up -d
```

Verify all 3 containers (`aqi-api`, `aqi-prometheus`, `aqi-grafana`) are `Up`:
```powershell
docker ps --format "table {{.Names}}\t{{.Status}}\t{{.Ports}}"
```

### Step 2.2 — Wake Up Render Cloud Service (So Live Demo Responds in ~13 ms)
```powershell
Invoke-RestMethod -Uri "https://aqi-predictor-gxbd.onrender.com/health"
```

### Step 2.3 — Seed Smooth Normal Baseline Traffic into Local Grafana (~45 seconds)
Run this once before presenting so **all 8 Grafana panels** already show clean, realistic multi-city baseline curves (across multiple 15-second Prometheus scrapes) with healthy green MAE:

```powershell
$cities = @(
  @{ city="Delhi";     aqi=185; temp=20; wind=9;  hum=55; fire=12; frp=120; actual=180 },
  @{ city="Mumbai";    aqi=95;  temp=28; wind=14; hum=70; fire=2;  frp=15;  actual=92  },
  @{ city="Bengaluru"; aqi=68;  temp=24; wind=11; hum=62; fire=1;  frp=8;   actual=70  }
)
1..12 | ForEach-Object {
  foreach ($c in $cities) {
    $body = "{`"city`":`"$($c.city)`",`"date`":`"2026-11-29`",`"aqi`":$($c.aqi),`"temperature_2m_mean`":$($c.temp),`"wind_speed_10m_mean`":$($c.wind),`"relative_humidity_2m_mean`":$($c.hum),`"precipitation_sum`":0,`"surface_pressure_mean`":1013,`"fire_count_500km`":$($c.fire),`"fire_frp_sum_500km`":$($c.frp)}"
    Invoke-RestMethod -Method Post -Uri "http://localhost:8000/predict" -ContentType "application/json" -Body $body | Out-Null
  }
  Start-Sleep -Seconds 3
}
foreach ($c in $cities) {
  $fb = "{`"city`":`"$($c.city)`",`"date`":`"2026-11-30`",`"actual_aqi`":$($c.actual)}"
  Invoke-RestMethod -Method Post -Uri "http://localhost:8000/feedback" -ContentType "application/json" -Body $fb | Out-Null
}
Write-Host "Baseline traffic seeded! Open http://localhost:3000/d/aqi-mlops-overview?from=now-5m&to=now&refresh=5s" -ForegroundColor Green
```

---

## 3. Live Commands to Run While Presenting

### Demo A — Interactive Cloud Playground (Tab 1: Render `/dashboard`)
No terminal needed — do this directly in the browser on `https://aqi-predictor-gxbd.onrender.com/dashboard`:
1. Scroll to **Interactive Forecast & TreeSHAP Playground** → select **Delhi** → click **Run Live Forecast**.
   - Show predicted AQI, CPCB risk badge, 80% conformal interval, and the **TreeSHAP Driver Waterfall** (~13 ms, 0 extra deps).
2. Click **Run 1-Click Monotonicity Proof**.
   - Show **Fire ×5** and **Wind ÷3** both producing `ΔAQI ≥ 0` live against production.
3. Submit a **Ground-Truth Feedback** value using the **Target Date** (`forecast date + 1 day`), then click **Refresh Now**.

---

### Demo B — Induce Live Drift in Grafana & Prometheus (Tab 3 & Tab 4)
Run this while showing **Tab 3 (Grafana)** so the panel watches **Input Feature PSI**, **Prediction Output PSI**, **Out-of-Range Warnings**, and **Global & Per-City Rolling 14-Day MAE** spike into the **RED alert zone** smoothly over ~30 seconds:

```powershell
1..15 | ForEach-Object {
  1..3 | ForEach-Object {
    Invoke-RestMethod -Method Post -Uri "http://localhost:8000/predict" -ContentType "application/json" -Body '{"city":"Delhi","date":"2026-11-29","aqi":480,"temperature_2m_mean":12,"wind_speed_10m_mean":0.5,"relative_humidity_2m_mean":90,"precipitation_sum":0,"surface_pressure_mean":1018,"fire_count_500km":900,"fire_frp_sum_500km":25000}' | Out-Null
  }
  Start-Sleep -Seconds 2
}
Invoke-RestMethod -Method Post -Uri "http://localhost:8000/predict" -ContentType "application/json" -Body '{"city":"Delhi","date":"2026-11-28","aqi":480,"temperature_2m_mean":12,"wind_speed_10m_mean":0.5,"relative_humidity_2m_mean":90,"precipitation_sum":0,"surface_pressure_mean":1018,"fire_count_500km":900,"fire_frp_sum_500km":25000}' | Out-Null
Invoke-RestMethod -Method Post -Uri "http://localhost:8000/feedback" -ContentType "application/json" -Body '{"city":"Delhi","date":"2026-11-29","actual_aqi":100}'
Write-Host "Drift induced on local Grafana & Prometheus!" -ForegroundColor Yellow
```

Then switch to **Tab 4 (`http://localhost:9090/alerts`)** to show Prometheus alert rules (`AQIHighFeatureDriftPSI`, `AQIHighPredictionDriftPSI`, `AQIHighRollingMAE`) transitioning to **PENDING / FIRING**.

---

### Demo C — Induce Live Drift on Render Cloud Dashboard (Tab 1)
Run this if you also want to flip the **live public Render dashboard** (`https://aqi-predictor-gxbd.onrender.com/dashboard`) from `HEALTHY` → **`RETRAIN RECOMMENDED`** with `RED` PSI gauges and live `Global Rolling 14-Day MAE`:

```powershell
1..35 | ForEach-Object {
  Invoke-RestMethod -Method Post -Uri "https://aqi-predictor-gxbd.onrender.com/predict" -ContentType "application/json" -Body '{"city":"Delhi","date":"2026-11-29","aqi":480,"temperature_2m_mean":12,"wind_speed_10m_mean":0.5,"relative_humidity_2m_mean":90,"precipitation_sum":0,"surface_pressure_mean":1018,"fire_count_500km":900,"fire_frp_sum_500km":25000}' | Out-Null
}
Invoke-RestMethod -Method Post -Uri "https://aqi-predictor-gxbd.onrender.com/feedback" -ContentType "application/json" -Body '{"city":"Delhi","date":"2026-11-30","actual_aqi":100}'
Write-Host "Drift induced on live Render! Click Refresh Now on /dashboard." -ForegroundColor Yellow
```

---

## 4. Cleanup & Reset After Presenting

### Stop Local Docker Stack (FastAPI + Prometheus + Grafana)
```powershell
docker compose --profile monitoring down
```

### Reset Live Render Cloud Dashboard Back to Clean `HEALTHY`
- **Instant (~25s):** Go to `https://dashboard.render.com` → your `aqi-predictor` service → **Manual Deploy** → **Deploy latest image** (or **Restart**).
- **Automatic:** Leave it idle for **15 minutes** and Render's free tier automatically spins down and resets cleanly on next visit.
