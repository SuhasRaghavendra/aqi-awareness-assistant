# Spectacular Upgrade Plan — Turning an A+ MLOps Project into a Top-1% Production Showcase

## Why These 5 Upgrades (and Why NOT Celery)
Every core Milestone 1, 2, and 3 requirement is already **100% complete and verified** (190/190 tests, 64/64 integrity checks, 7/7 CI jobs green, 24/24 logbook entries, live Render `/dashboard` + `/monitoring/summary` + `/docs`, DagsHub MLflow + DVC).

The 5 upgrades below are specifically chosen for **maximum evaluator wow-factor, real engineering depth, and zero architectural bloat**:
- **Zero Serving Bloat:** Heavy offline libraries (like Evidently) stay strictly in `requirements-dev.txt`, keeping the production Docker image at ~362 MB and live p95 latency at ~13 ms.
- **Zero Fragile Infra:** Instead of adding Redis + Celery workers (overkill for a 13 ms synchronous API on free-tier PaaS), scheduled monitoring and automated retraining alerts use serverless **GitHub Actions Cron (`schedule`)** + automatic GitHub Issue creation.

```mermaid
flowchart LR
    subgraph LiveDemo ["1 & 3 · Interactive Live Demo on Render"]
        PLAY["/dashboard Interactive Playground<br/>City · AQI · Fire · Wind Sliders"] --> PRED["POST /predict?explain=true<br/>Exact LightGBM TreeSHAP"]
        PRED --> WATER["Live Waterfall Drivers +<br/>Monotonicity Proof (Fire ×5, Wind ÷3)"]
    end

    subgraph OfflineDrift ["2 · Evidently AI Reports (Offline)"]
        EV["scripts/generate_evidently_report.py"] --> HTML1["evidently_data_drift_report.html"]
        EV --> HTML2["evidently_regression_performance.html"]
        HTML1 & HTML2 --> DAG["Uploaded to DagsHub MLflow"]
    end

    subgraph Automation ["4 & 5 · Zero-Touch Cloud Automation"]
        CRON["scheduled-monitoring.yml<br/>Weekly Cron + Manual Button"] --> PROBE["Probe Live Render /monitoring/summary<br/>+ Run T1-T4 Trigger"]
        PROBE --> ISSUE["Auto-Open GitHub Issue on Drift"]
        CD["cd.yml on v* Tag"] --> HOOK["Render Deploy Hook → Live Smoke Test"]
    end
```

---

## Upgrade 1 — Interactive "Live Forecast & Counterfactual Physics Playground" inside `/dashboard`

### What It Adds
An interactive control panel directly on **`https://aqi-predictor-gxbd.onrender.com/dashboard`** so an evaluator can test your entire ML system live in 10 seconds without touching `curl` or JSON:
1. **Live Prediction Form:** Dropdown for all 9 Indian cities + sliders for `aqi`, `fire_count_500km`, `wind_speed_10m_mean`, and `temperature_2m_mean` → calls `POST /predict` and displays:
   - Predicted tomorrow AQI + color-coded CPCB hazard badge (`Good` → `Severe`)
   - 80% confidence interval gauge (`lower – median – upper`)
   - Category probability distribution bars
   - Exact server latency (`ms`)
2. **One-Click Monotonicity Proof Button (`Prove Physics: Fire ×5 & Wind ÷3`):**
   - Fires 3 real requests against the live API (Baseline, Fire ×5, Wind ÷3) and renders a live side-by-side table showing $\Delta\text{AQI} \ge 0$ in real time!
3. **One-Click Feedback Simulator (`Submit Ground-Truth AQI`):**
   - Calls `POST /feedback` and immediately refreshes the Per-City 14-Day Rolling MAE table so evaluators can watch live accuracy tracking work before their eyes.

### Files Modified
- `src/service/dashboard.py` (self-contained HTML/CSS/JS — zero external CDN dependencies)
- `tests/test_dashboard.py` (verify playground controls present in `/dashboard`)

---

## Upgrade 2 — Evidently AI Interactive HTML Drift & Regression Reports

### What It Adds
Industry-standard **Evidently AI** interactive HTML reports (kept offline in `requirements-dev.txt` so the production Docker container stays lean and fast):
1. **`scripts/generate_evidently_report.py`:**
   - Compares **Train (`data/processed/train.parquet`)** vs. **Holdout Test (`data/processed/test.parquet`)** AND vs. **Covariate-Shifted Regime** (`fire ×4, wind ÷2.5, aqi +110`).
   - Generates two standalone interactive HTML reports:
     - `reports/monitoring/evidently_data_drift_report.html` (Data Drift Preset: KS-test, Wasserstein distance, Jensen-Shannon divergence, interactive per-feature distribution plots).
     - `reports/monitoring/evidently_regression_performance.html` (Regression Preset: Predicted vs. Actual scatter, residual distribution, error normality, top-error analysis).
   - Logs both HTML reports + summary drift metrics to **DagsHub MLflow** (`aqi-monitoring-experiments`).
2. **Dependency Isolation:**
   - Added only to `requirements-dev.txt` (never `requirements-serve.txt`), preserving 362 MB image size and 0 Trivy CVEs.

### Files Added / Modified
- `requirements-dev.txt` (add pinned `evidently`)
- `scripts/generate_evidently_report.py` (new)
- `reports/monitoring/evidently_data_drift_report.html` & `evidently_regression_performance.html` (generated)
- `tests/test_evidently_report.py` (new — verifies script produces valid HTML & drift metrics)

---

## Upgrade 3 — Real-Time Per-Prediction Explainability (Native LightGBM TreeSHAP)

### What It Adds
Explainability ("*Why did the model predict AQI 264 for Delhi tomorrow?*") with **zero extra libraries** and **< 1 ms overhead**:
1. **Native LightGBM `pred_contrib=True`:**
   - LightGBM's C++ core computes exact **TreeSHAP** values natively via `booster.predict(X, pred_contrib=True)` — no `shap` package required!
2. **100% Backwards-Compatible API Extension:**
   - Add optional field `explain: bool = False` on `PredictRequest` (`src/service/schemas.py`).
   - When `explain=False` (default), zero extra compute runs — existing latency & parity tests are untouched.
   - When `explain=True`, `PredictResponse` returns `top_drivers: list[FeatureDriver]` (top 5 features pushing AQI up/down with their exact AQI-point contribution, e.g. `aqi_lag_1: +14.2`, `fire_count_500km: +5.8`, `wind_speed_10m_mean: -3.9`).
3. **Dashboard Visualization:**
   - Renders a clean horizontal positive/negative driver bar chart right inside the `/dashboard` Live Forecast Playground!

### Files Modified
- `src/service/schemas.py` (`FeatureDriver` model + optional `explain: bool = False` and `top_drivers`)
- `src/service/predictor.py` (compute native `pred_contrib=True` only when `explain=True`)
- `src/service/dashboard.py` (render Top 5 AQI Drivers chart)
- `tests/test_service.py` (test `explain=True` returns top drivers summing cleanly with prediction)

---

## Upgrade 4 — Serverless Scheduled Monitoring & Automated Retraining Alert Workflow

### What It Adds
A cloud-native, zero-cost alternative to Celery + Redis that runs automatically on GitHub's infrastructure:
- **[NEW] `.github/workflows/scheduled-monitoring.yml`:**
  - Triggers every Sunday at 02:00 UTC (`schedule: cron`) **and** via a one-click **`Run workflow`** button (`workflow_dispatch`) for live demos!
  - Steps:
    1. Probes live `https://aqi-predictor-gxbd.onrender.com/health`, `/ready`, and `/monitoring/summary`.
    2. Runs `scripts/retraining_trigger.py` against the live summary (evaluates rules T1–T4).
    3. Uploads the monitoring snapshot + trigger report as a downloadable GitHub Actions artifact.
    4. If `retrain_recommended == true`, automatically creates a labeled **`drift-alert`** GitHub Issue with the exact breached features/cities and retraining checklist!

---

## Upgrade 5 — Zero-Touch End-to-End CD (Render Deploy Hook + Live Smoke Test)

### What It Adds
Closes the final manual click in `.github/workflows/cd.yml`:
1. Configure `RENDER_DEPLOY_HOOK_URL` (from Render → `aqi-predictor` → Settings → Deploy Hook) and `SERVICE_URL` (`https://aqi-predictor-gxbd.onrender.com`) as GitHub Repository Secrets.
2. Extend `scripts/smoke_test.py` to also assert `GET /dashboard` (200, HTML) and `GET /monitoring/summary` (200, JSON).
3. Whenever a new tag (`v1.0.x`) is pushed, GitHub Actions builds → Trivy-scans → pushes to GHCR → triggers Render deploy automatically → runs the full live smoke test!

---

## Execution Order & Verification Plan
1. **Upgrade 3** (Native LightGBM TreeSHAP `explain=True` on `/predict`) + unit tests.
2. **Upgrade 1** (Interactive Live Forecast, Monotonicity Proof, Feedback & SHAP Drivers inside `/dashboard`) + tests.
3. **Upgrade 2** (Evidently AI offline drift & regression HTML reports + DagsHub MLflow upload) + tests.
4. **Upgrade 4 & 5** (`scheduled-monitoring.yml` + `smoke_test.py` `/dashboard` & `/monitoring/summary` assertions).
5. **Final Governance & Verification:**
   - `black --check .` & `ruff check .` (0 errors)
   - `pytest -q` (all 195+ tests pass)
   - `scripts/audit_integrity.py` (64/64 checks pass)
   - Logbook Step 025 + ADR D-043 + `scripts/check_logbook.py` pass
   - Tag `v1.1.0` → full CD → Render live deploy verified!
