# AQI Forecasting Service — Operations Runbook

> **Target Audience:** MLOps Engineers, On-Call Engineers, Model Maintainers.  
> **Service Name:** `aqi-predictor` (`aqi-awareness-assistant`)  
> **Repository:** `https://github.com/SuhasRaghavendra/aqi-awareness-assistant`  
> **Live Production Base URL:** `https://aqi-predictor-gxbd.onrender.com`  
> **Live Performance & Drift Dashboard:** `https://aqi-predictor-gxbd.onrender.com/dashboard`  
> **Documentation (Swagger UI):** `https://aqi-predictor-gxbd.onrender.com/docs`  
> **Metrics (Prometheus):** `https://aqi-predictor-gxbd.onrender.com/metrics`  
> **Container Registry:** `ghcr.io/suhasraghavendra/aqi-awareness-assistant:latest` (tagged `v1.1.0`)  

---

## 1. System Overview & Architecture

The Air Quality Index (AQI) Forecasting Inference Service serves continuous next-day AQI forecasts and CPCB health risk classifications for 9 major Indian metropolitan cities (Ahmedabad, Bengaluru, Chennai, Delhi, Hyderabad, Kolkata, Lucknow, Mumbai, Pune).

### Architecture Diagram
```
                     +----------------------------------------------+
                     |             Client / Edge Caller             |
                     +----------------------------------------------+
                                            |
                                  HTTPS (Cloudflare / TLS)
                                            v
                     +----------------------------------------------+
                     |           Render Web Service (PaaS)          |
                     |  - Host: 0.0.0.0:8000                        |
                     |  - User: appuser (UID 10001, non-root)       |
                     |  - Process: Uvicorn + FastAPI                |
                     |  - Engine: LightGBM Monotone + Calibrator    |
                     +----------------------------------------------+
                             /            |             \
                            v             v              v
                     +------------+ +------------+ +------------+
                     |  /health   | |  /predict  | |  /metrics  |
                     |  /ready    | | (Inference)| |(Prometheus)|
                     |  /metadata | |            | |            |
                     +------------+ +------------+ +------------+
```

---

## 2. Production Service Endpoints

| Endpoint | Method | Expected Status | Purpose |
|---|---|---|---|
| `/health` | `GET` | `200 OK` | Liveness probe: returns `{"status":"healthy"}`. Used by Render health checker. |
| `/ready` | `GET` | `200 OK` | Readiness probe: asserts model, scaler, feature manifest, and 45-day history seed are in RAM. |
| `/metadata`| `GET` | `200 OK` | Model lineage: returns model name, version, champion alias, feature count, validation metrics, and gate status. |
| `/predict` | `POST` | `200 OK` | Single-city prediction: returns `aqi_pred`, `category`, `category_probs`, `aqi_interval_80`, latency, and optional native LightGBM TreeSHAP `top_drivers` when `explain=true`. |
| `/predict/batch` | `POST` | `200 OK` | Vectorized batch prediction for all 9 cities. |
| `/dashboard` | `GET` | `200 OK` | Built-in live Performance, Drift, TreeSHAP & Monotonicity Playground HTML dashboard. |
| `/metrics` | `GET` | `200 OK` | Prometheus scrape endpoint (requests, latency, predictions, PSI drift, realized MAE, out-of-range counts). |
| `/monitoring/summary` | `GET` | `200 OK` | Worker-local input and prediction drift, realized MAE, out-of-range counts, and active alerts. |
| `/feedback` | `POST` | `200 OK` | Pair a measured AQI value with a pending city and target date. The response reports whether a forecast matched. |
| `/docs` | `GET` | `200 OK` | Interactive OpenAPI / Swagger documentation. |

---

## 3. SLA & Performance Targets

- **Single-City Prediction Latency:** $p95 < 50\text{ ms}$ (Production observed: $\sim 13\text{ ms}$).
- **9-City Batch Latency:** $p95 < 100\text{ ms}$ (Production observed: $\sim 76\text{ ms}$).
- **Availability:** $\ge 99.5\%$ (Render free-tier instances sleep after 15 min of inactivity; cold-start wake-up takes $\approx 30\text{ s}$).
- **Error Budget:** Zero unhandled 500 errors; invalid schemas must return 422 Unprocessable Entity; unphysical bounds return 400 Bad Request.

---

## 4. Drift Monitoring & Alerting Protocol

### 4.1 Input Feature Drift (Population Stability Index - PSI)
The worker monitors six inputs over its most recent 500 prediction rows.
Each feature needs at least 10 valid values in that window. PSI uses normal
quintiles from the loaded bundle's training reference statistics. The summary
also reports how far each recent feature mean is from its training mean in
training standard deviations. Prediction PSI (`aqi_prediction_drift_psi`)
uses the same window and compares the served forecast against the training
`target_aqi` reference.

$$\text{PSI} = \sum \left( P_i - Q_i \right) \times \ln\left( \frac{P_i}{Q_i} \right)$$

*Where $P_i$ is the production request distribution and $Q_i$ is the training reference distribution.*

| PSI Range | Severity | Action Required |
|---|---|---|
| $\text{PSI} < 0.1$ | **Green (Normal)** | No action needed. Natural seasonal fluctuation. |
| $0.1 \le \text{PSI} \le 0.2$ | **Amber (Moderate Shift)** | Log warning in monitoring dashboard; observe feature trends over 7 days. |
| $\text{PSI} > 0.2$ | **Red (Significant Drift)** | Alert on-call; trigger data validation audit; initiate Model Retraining Workflow. |

### 4.2 Out-of-Range Metric (`aqi_out_of_range_total`)
When a feature value falls outside $[\min_{\text{train}}, \max_{\text{train}}]$, the inference service increments `aqi_out_of_range_total{field="<feature_name>"}` and attaches a warning in the response.
- **Alert Rule:** If $\text{rate}(aqi\_out\_of\_range\_total[1h]) > 5\%$ of total requests, investigate sensor calibration drift or regional anomaly.

### 4.3 Realized Model Performance Drift (Rolling 14-Day MAE)
The worker pairs measured AQI with the corresponding forecast by city and target
date. Actuals arrive with the next prediction request or through `POST /feedback`.
A retry for an already matched forecast returns `matched: false`. Each worker
keeps its own in-memory state.

The window spans the latest matched target date and the preceding 13 calendar
days. City and global alerts require at least three matched observations in
their respective windows. The champion validation MAE is 13.233 AQI and the
alert threshold is 19.85 AQI.

```bash
curl -fsS http://localhost:8000/monitoring/summary
curl -fsS http://localhost:8000/feedback \
  -H 'Content-Type: application/json' \
  -d '{"city":"Delhi","date":"2025-01-02","actual_aqi":180}'
```

The example feedback matches a pending Delhi forecast with target date
`2025-01-02`.

---

## 5. Model Retraining & Release Workflow

Treat a monitoring alert as a signal to evaluate a candidate. Run the trigger in a private staging directory with a documented training split that ends before validation. The trigger verifies the frozen split hashes before training, selects a monotone model on validation, and evaluates the selected artifact on the frozen holdout. It records all five gates, the training fingerprints, and the two saved models' RMSE on the same validation rows. A failing gate rejects the candidate and preserves its evidence. A passing and pre-accepted candidate can register as @challenger in staging SQLite.

Production promotion requires separate explicit approval, validated bundle identity, and improved validation RMSE. The [model card](model_card.md#staged-retraining-rehearsal) lists thresholds and measurements. Use the [staging commands](#continuous-monitoring-and-registry-evidence) to reproduce the rehearsal.

---

## 6. Rollback Procedures

If an incident or regression occurs post-deployment:

### 1-Click Rollback via Render Dashboard
1. Open **[dashboard.render.com](https://dashboard.render.com)** $\to$ select `aqi-predictor`.
2. Navigate to **Settings** $\to$ **Image URL**.
3. Change image tag from `:latest` to the previous stable commit SHA tag:
   ```text
   ghcr.io/suhasraghavendra/aqi-awareness-assistant:sha-11cd466
   ```
4. Click **Save Changes**; Render will restart the service with the previous verified container within 20 seconds.

---

## 7. Incident Response Playbook

| Symptom | Diagnostic Step | Immediate Fix |
|---|---|---|
| **502 / 504 Bad Gateway** | Check Render Logs tab for unhandled container crash or out-of-memory. | Check if RAM exceeded 512 MB. Verify `WORKERS=1` in environment. Restart instance. |
| **503 Service Unavailable** | Query `/ready` endpoint. | Model bundle or history seed failed to load from disk. Verify bundle integrity and file permissions. |
| **High Latency ($> 100\text{ ms}$)** | Inspect Prometheus `aqi_http_request_duration_seconds`. | Check CPU usage. If cold start, send synthetic keepalive pings every 10 min using a cron monitor. |
| **422 Validation Errors** | Inspect client payload structure against `/docs`. | Client payload missing mandatory pollutant/weather features or bad date format (`YYYY-MM-DD`). |


## Continuous monitoring and registry evidence

From the repository root, run the following in the project Python environment.

```powershell
Invoke-RestMethod http://localhost:8000/monitoring/summary
Start-Process http://localhost:8000/dashboard
Invoke-RestMethod -Method Post -Uri http://localhost:8000/feedback -ContentType application/json -Body '{"city":"Delhi","date":"2025-01-03","actual_aqi":210}'
python scripts/run_drift_experiment.py
python scripts/retraining_trigger.py reports/metrics/drift_experiment.json
python scripts/compare_model_versions.py
python -m dotenv run -- python -m src.models.compare_runs
```

Feedback pairs an observation with an existing prediction for that city and target date. The local smoke test submitted a forecast, matched feedback once, checked duplicate and invalid feedback, and verified the change in the summary and Prometheus metrics. Render returned HTTP 200 for health and HTTP 404 for the dashboard and monitoring summary. Its OpenAPI document also lacked feedback. [Monitoring verification](../reports/metrics/monitoring_stack_verification.json)

For the containerized monitoring profile, run `docker compose --profile monitoring up --build`. The datasource UID `Prometheus` is shared by the provisioning file and all eight dashboard panels. The native Windows smoke test used the same configuration with loopback host and path substitutions. `promtool` passed, Prometheus scraped the API and loaded five rules, and Grafana provisioned `aqi-mlops-overview`. The Grafana datasource returned the same global MAE as the API for the synthetic workload. [Monitoring verification](../reports/metrics/monitoring_stack_verification.json)

The staging command below materializes the real 2020–2023 subset under `reports/staging/` and uses that directory's SQLite registry. For a different dataset, use `--training-data PATH_TO_UPDATED_TRAIN.parquet` in place of `--training-variant`. The rehearsal registered `Indian-AQI-Predictor` v1 as `@challenger` in staging, scored 20.4959 RMSE versus the incumbent's 20.2661 and passed G1–G5. [Staging evidence](../reports/metrics/staged_challenger_evaluation.json)

```powershell
python scripts/retraining_trigger.py reports/metrics/drift_experiment.json --execute-retrain --training-variant data-v3-recent-2020plus --output reports/metrics/staged_challenger_evaluation.json
python scripts/evaluate_version_metamorphic.py
python scripts/sync_monitoring_evidence.py --verify-only
```

The retrospective command downloads the 12 saved estimators, verifies the four logged validation metrics, and measures two counterfactuals on 540 common rows. It updates the local comparison chart and labels the new scores as retrospective. The hosted verification command loads `.env` and checks each artifact against its local SHA-256. Run it without `--verify-only` when publishing missing files. [Hosted drift run](https://dagshub.com/SuhasRaghavendra/aqi-awareness-assistant.mlflow/#/experiments/5/runs/26ddbbb84d53434db7dedf6da830c486) · [Hosted comparison run](https://dagshub.com/SuhasRaghavendra/aqi-awareness-assistant.mlflow/#/experiments/5/runs/9226090c65d440f8ab19f414b4f3229c) · [SHA-256 inventory](../reports/metrics/hosted_monitoring_evidence.json)

The January baseline benchmark triggered input PSI, prediction PSI, and per-city MAE. Out-of-range requests stayed at 0%. Review the [baseline threshold table](model_card.md#10-continuous-monitoring-and-retraining-governance) before interpreting an alert as evidence of a recent shift. The live summary can display warnings before the decision report's minimum sample counts are met.
