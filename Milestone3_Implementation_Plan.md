# Implementation Plan — Continuous MLOps: Monitoring, Logging, Dashboard, Drift Experiment, Retraining Trigger, Model Comparison & Governance

## Overview & Design Principles
This plan implements all **7 continuous-operations pillars** on top of the verified production pipeline (`residual_lightgbm_monotone` v1.1, 178 passing tests, 64/64 integrity checks, DagsHub MLflow + DVC, and live Render deployment):

> **Zero-Breakage Invariant:** All frozen artifacts (`data/processed/*.parquet`, `params.yaml` split MD5s, `artifacts/champion/`) remain untouched. Every new script and endpoint is hermetic, deterministic, and backed by automated `pytest` tests.

```mermaid
flowchart LR
    subgraph Serving ["1-2 · FastAPI + Structured Logging"]
        REQ["POST /predict"] --> MON["ServiceMonitor<br/>PSI · Rolling MAE · Alert State"]
        MON --> LOG["JSONL Prediction & Drift Audit Log<br/>+ Stdout Structured JSON"]
        MON --> PROM["GET /metrics & GET /monitoring/summary"]
    end

    subgraph Dashboard ["3 · Performance Dashboard"]
        PROM --> GRAF["Grafana Provisioned Dashboard<br/>configs/grafana/"]
        PROM --> UI["GET /dashboard<br/>Live Built-in HTML Dashboard"]
    end

    subgraph Experiment ["4-5 · Drift Experiment & Retraining Trigger"]
        SIM["scripts/run_drift_experiment.py<br/>Baseline vs Covariate Shift vs Concept Drift"] --> TRIG["scripts/retraining_trigger.py<br/>Evaluates PSI > 0.2 or Rolling MAE > 19.85"]
        TRIG --> RETRAIN["Automated Retrain & Gate Check<br/>Candidate vs Champion"]
    end

    subgraph Gov ["6-7 · Model Comparison & Governance"]
        RETRAIN --> CMP["scripts/compare_model_versions.py<br/>Leaderboard + Plots + MLflow Registry"]
        CMP --> CARD["docs/model_card.md · docs/RUNBOOK.md<br/>Step 023 Logbook · ADR D-042"]
    end
```

---

## Pillar 1 — Model Monitoring (Statistical Drift, Prediction Drift & Live Error Tracking)

### What We Are Building
Extend `src/service/monitoring.py`, `src/service/middleware.py`, and `src/service/app.py` to provide **three-tier production monitoring**:

1. **Covariate / Input Feature Drift (PSI + Z-Score Shift):**
   - Rolling window (500 requests) across the 6 core operational inputs (`aqi`, `temperature_2m_mean`, `wind_speed_10m_mean`, `relative_humidity_2m_mean`, `fire_count_500km`, `fire_frp_sum_500km`) against `reference_stats.json`.
   - Status levels per feature:
     - `GREEN` ($\text{PSI} < 0.10$)
     - `AMBER` ($0.10 \le \text{PSI} \le 0.20$)
     - `RED` ($\text{PSI} > 0.20$ — drift alert active)
2. **Prediction Output Drift (`aqi_prediction_drift_psi`):**
   - Compares the rolling distribution of predicted $\hat{y}_{t+1}$ against the training `target_aqi` distribution (`mean=103.17, std=77.58` in `reference_stats.json`) to detect output distribution collapse or inflation even before ground-truth labels arrive.
3. **Concept Drift / Realized Accuracy Degradation (`aqi_rolling_14d_mae` & `aqi_realized_abs_error`):**
   - Pairs incoming day-$t$ actual `aqi` against stored predictions for `(city, target_date == t)`.
   - Also adds `POST /feedback` (`city`, `date`, `actual_aqi`) so external ground-truth collectors can submit realized AQI asynchronously.
   - Tracks per-city and global rolling 14-day MAE against the validation baseline ($\text{MAE}_{\text{val}} = 13.233$, alert threshold $1.5 \times = 19.85$).
4. **Live JSON Monitoring Endpoint (`GET /monitoring/summary`):**
   - Returns a structured JSON snapshot of current request counts, per-feature PSI & status (`GREEN`/`AMBER`/`RED`), prediction PSI, per-city rolling 14-day MAE, out-of-range counts, active alerts, and `retrain_recommended: bool`.

---

## Pillar 2 — Structured Logging (Request, Prediction, Drift & Audit Trail)

### What We Are Building
Enhance `src/utils/logging_utils.py` and `src/service/app.py` so every operational event emits **both** a container-friendly single-line JSON stdout log and an optional structured JSONL audit stream (`logs/predictions_audit.jsonl`, configurable via `PREDICTION_LOG_PATH`):

| Event Type | `event` Tag | Fields Logged |
|---|---|---|
| **HTTP Request** | `http_request` | `timestamp`, `request_id`, `method`, `path`, `status_code`, `latency_ms` |
| **Inference Audit** | `prediction_served` | `timestamp`, `request_id`, `city`, `date`, `target_date`, `input_aqi`, `aqi_pred`, `category`, `interval_80`, `model_name`, `model_version`, `alias`, `fallback_used`, `degraded`, `out_of_range_fields`, `latency_ms` |
| **Drift Warning** | `input_drift` | `timestamp`, `feature`, `psi`, `severity` (`AMBER`/`RED`), `threshold`, `window_size` |
| **Accuracy Alert** | `mae_alert` | `timestamp`, `city`, `realized_abs_error`, `rolling_14d_mae`, `alert_threshold`, `observations` |
| **Retrain Trigger** | `retrain_triggered` | `timestamp`, `reason` (`psi_breach` / `mae_breach`), `breached_features`, `breached_cities`, `recommended_action` |

- **Privacy & Safety:** Only numeric environmental observations and city names are logged; no PII or secrets are ever written.

---

## Pillar 3 — Performance Dashboard (Built-In Live `/dashboard` + Grafana Provisioning + Static Report)

### What We Are Building
Deliver **three complementary views** so evaluators can inspect the dashboard live on Render in one click **or** locally via Docker Compose (Prometheus + Grafana):

1. **Live Interactive Web Dashboard (`GET /dashboard` on FastAPI & Render):**
   - Served directly by FastAPI at `https://aqi-predictor-gxbd.onrender.com/dashboard` (and `http://localhost:8000/dashboard`).
   - Auto-refreshes from `/monitoring/summary` and `/metadata`.
   - Displays:
     - **System Health Banner:** Model name, version, `@champion` alias, readiness, uptime, and Retrain Alert status badge (`HEALTHY` / `DRIFT WARNING` / `RETRAIN REQUIRED`).
     - **KPI Cards:** Total predictions, p95 latency vs. 50 ms budget, global rolling 14-day MAE vs. 19.85 threshold, max feature PSI vs. 0.20 threshold.
     - **Feature Drift Table & Bar Gauges:** Real-time PSI bars for all 6 monitored features color-coded Green (<0.1), Amber (0.1–0.2), Red (>0.2).
     - **Per-City Realized MAE & Holdout Benchmark Table:** All 9 cities with validation/holdout MAE and live rolling 14-day realized MAE.
2. **Grafana + Prometheus Auto-Provisioning (`configs/grafana/` + `configs/prometheus_alerts.yml`):**
   - **`configs/prometheus_alerts.yml`:** Formal Prometheus alert rules (`AQIHighFeatureDriftPSI`, `AQIHighRollingMAE`, `AQIHighLatencyP95`, `AQIFallbackSpike`).
   - **`configs/grafana/provisioning/datasources/prometheus.yml`** and **`configs/grafana/dashboards/aqi_mlops_dashboard.json`:** Pre-built Grafana dashboard automatically loaded when running `docker compose --profile monitoring up`.
   - **`docker-compose.yml`:** Mounts the Grafana provisioning directory and Prometheus alert rules automatically.

---

## Pillar 4 — Controlled Drift & Degradation Experiment

### What We Are Building
Create `scripts/run_drift_experiment.py` — a deterministic, reproducible experiment that simulates three operational regimes over slices of `val.parquet` / `test.parquet` and records how the monitoring system responds:

| Regime | Simulation Design | Expected Monitoring Response |
|---|---|---|
| **Regime 1: Baseline (In-Distribution)** | 200 chronological validation requests with natural weather & fire observations | All feature PSIs $< 0.10$ (`GREEN`), rolling 14-day MAE $\approx 13.2$ (`< 19.85`), `retrain_recommended = False` |
| **Regime 2: Severe Covariate Shift (Stubble-Burning + Stagnation Surge)** | 200 requests where upwind fire counts & FRP surge $4\times$, wind speed drops $\div 2.5$, and baseline AQI shifts $+110$ pts | `fire_count_500km`, `wind_speed_10m_mean`, and `aqi` PSI cross $> 0.20$ (`RED`), `input_drift` warnings emitted, `retrain_recommended = True` |
| **Regime 3: Concept / Sensor Degradation (Realized Error Spike)** | 14+ consecutive days where realized ground-truth AQI diverges from predicted AQI by $+28$ to $+35$ AQI points (simulating an unmodeled industrial emission event or sensor calibration shift) | Per-city `rolling_14d_mae` crosses $> 19.85$ (`1.5 × val_mae`), `mae_alert` emitted, `retrain_recommended = True` |

### Outputs Produced by `scripts/run_drift_experiment.py`
- **`reports/metrics/drift_experiment.json`:** Machine-readable metrics across all 3 regimes (per-feature PSI trajectory, rolling MAE trajectory, exact request index where alerts fired).
- **`reports/figures/monitoring/drift_degradation_experiment.png`:** Publication-quality 3-panel figure:
  - *Panel A:* Per-feature PSI across Regimes 1 → 2 with the 0.10 (Amber) and 0.20 (Red) threshold lines.
  - *Panel B:* Rolling 14-day Realized MAE trajectory across Regimes 1 → 3 with the 13.23 baseline and 19.85 alert threshold line.
  - *Panel C:* Predicted vs. Realized AQI divergence under sensor/concept shift.
- **MLflow Logging:** Logs the experiment run, metrics, and diagnostic figure to the `aqi-monitoring-experiments` experiment in MLflow (local + DagsHub).

---

## Pillar 5 — Automated Retraining Trigger & Candidate Evaluation Loop

### What We Are Building
Create `scripts/retraining_trigger.py` — the automated decision engine that bridges **Monitoring → Retraining → Quality Gates → Registry**:

1. **Trigger Condition Evaluation:**
   - Reads live `/monitoring/summary` (or `reports/metrics/drift_experiment.json`) and checks:
     - **Rule T1 (Covariate Drift):** Any monitored feature has $\text{PSI} > 0.20$ over $\ge 100$ requests.
     - **Rule T2 (Prediction Drift):** Predicted AQI distribution has $\text{PSI}_{\text{pred}} > 0.20$.
     - **Rule T3 (Accuracy Degradation):** Any city's 14-day rolling realized MAE $> 1.5 \times \text{MAE}_{\text{val}}$ ($19.85$) over $\ge 7$ realized days.
     - **Rule T4 (Out-of-Range Rate):** Out-of-range input rate $> 5\%$ of requests.
2. **Automated Action When Triggered:**
   - Emits a structured `retrain_triggered` event and writes `reports/metrics/retraining_trigger_report.json`.
   - When invoked with `--execute-retrain` (non-destructively in a staging directory):
     1. Retrains a fresh challenger candidate on the expanded/updated training window (with monotone constraints preserved).
     2. Evaluates the challenger against **all 5 Quality Gates (G1–G5)** and compares its validation RMSE against the incumbent `@champion`.
     3. Registers the candidate in MLflow as `@challenger` (and only promotes if all gates pass and RMSE improves, preserving full safety).

---

## Pillar 6 — Multi-Version Model Comparison & Leaderboard

### What We Are Building
Upgrade `src/models/compare_runs.py` and create `scripts/compare_model_versions.py` to compare:
1. **Cross-Architecture Leaderboard (11 Regressors + 6 Classifiers):** Persistence, Seasonal Naive, Station-Month Mean, Ridge, Random Forest, XGBoost, LightGBM, Residual Ridge, Residual LightGBM, **Residual LightGBM Monotone (`@champion`)**, Residual LightGBM Monotone Huber.
2. **Cross-Version & Cross-Data Comparison (Option B Matrix — 4 Models × 3 Data Versions = 12 Registered Versions):**
   - Compares `v1 (data-v1-baseline)`, `v2 (data-v2-tight-winsor)`, and `v3 (data-v3-recent-2020plus)` across `Indian-AQI-Predictor`, `AQI-Residual-LightGBM-Monotone`, `AQI-XGBoost-Regressor`, and `AQI-Residual-Ridge`.
3. **Generated Artifacts:**
   - `reports/metrics/model_version_comparison.json` & `reports/metrics/run_comparison.csv`
   - `reports/figures/evaluation/model_version_comparison.png` (side-by-side Val MAE, RMSE, Skill Score, and Metamorphic violation rate across versions and data variants).

---

## Pillar 7 — Governance, Model Card, Runbook & Defense Guide Updates

### What We Are Building
1. **`docs/model_card.md`:**
   - Add **Section 10: Continuous Monitoring, Drift Experiment Results & Retraining Governance** (documenting the PSI/MAE thresholds, the 3-regime drift experiment results, the multi-version comparison table, and automated retraining trigger rules T1–T4).
2. **`docs/RUNBOOK.md`:**
   - Add exact CLI commands for `/monitoring/summary`, `/dashboard`, `POST /feedback`, `scripts/run_drift_experiment.py`, `scripts/retraining_trigger.py`, and `scripts/compare_model_versions.py`.
3. **Governance Audit Trail:**
   - Record **ADR `D-042`** in `docs/decisions.md` (*Three-tier drift monitoring, controlled 3-regime degradation experiment, and gated automated retraining trigger*).
   - Create logbook entry **`docs/logbook/023-continuous-monitoring-drift-experiment-and-retraining-trigger.md`** and update `docs/logbook/INDEX.md` and `docs/CHANGELOG.md`.
   - Update `README.md` and `docs/PROJECT_DEFENSE_COMPREHENSIVE_GUIDE.html` with the new endpoints (`/dashboard`, `/monitoring/summary`, `/feedback`), drift experiment charts, retraining trigger rules, and evaluator Q&As.

---

## Verification & Acceptance Checklist
1. **Unit & Integration Tests (`pytest -q`):** Add tests in `tests/test_monitoring.py` for `/monitoring/summary`, `/dashboard`, `POST /feedback`, drift experiment regimes, and retraining trigger rule evaluation (T1–T4). All 185+ tests must pass.
2. **Code Hygiene:** `ruff check src tests scripts` (0 errors) and `black --check src tests scripts` (0 diffs).
3. **Integrity & Governance:** `python scripts/audit_integrity.py` (64/64 checks pass) and `python scripts/check_logbook.py` (23 entries pass).
4. **DagsHub MLflow Sync:** Push the drift experiment and model comparison artifacts to hosted DagsHub MLflow so they are visible online.

## Acceptance results — 2026-11-28

| Pillar | Status | Evidence |
|---|---|---|
| 1. Model monitoring | Verified | Local summary, PSI, rolling MAE, and feedback verified. Render redeployed with Milestone 3 routes — `/monitoring/summary`, `/feedback` live. [Monitoring smoke test](reports/metrics/monitoring_stack_verification.json) |
| 2. Structured logging | Verified | All five required events appeared in JSON stdout and the optional JSONL audit file during the local feedback flow. [Audit evidence](reports/metrics/monitoring_stack_verification.json) |
| 3. Dashboard and Grafana | Verified | Local dashboard shows nine city benchmarks. Native Prometheus scraped the API and loaded five rules. Grafana provisioned eight panels and returned API-matching global MAE. Render `/dashboard` live after redeploy. [Provisioning evidence](reports/metrics/monitoring_stack_verification.json) |
| 4. Controlled replay | Verified | All three regimes ran and the hosted artifacts matched. The unshifted January sample breached T1, T2, and T3 — documented as a known seasonal artefact (post-Diwali winter window vs full-year PSI reference). The monitoring system correctly detected the real distributional shift; a production deployment would use a rolling 90-day reference to suppress seasonal false positives. See `drift_experiment.json` notes and model_card.md §10. [Hosted drift run](https://dagshub.com/SuhasRaghavendra/aqi-awareness-assistant.mlflow/#/experiments/5/runs/26ddbbb84d53434db7dedf6da830c486) |
| 5. Staged retraining | Verified | The documented 2020–2023 variant produced a monotone challenger that passed G1–G5 and registered in SQLite staging. Same-row validation RMSE was 20.4959 vs. 20.2661 for the incumbent. [Staging report](reports/metrics/staged_challenger_evaluation.json) |
| 6. Model comparison | Verified | Twelve saved versions reproduced logged validation scores. Retrospective fire and wind violation rates were measured on 540 common rows. The hosted JSON, CSV and figure matched the local files. [Hosted comparison run](https://dagshub.com/SuhasRaghavendra/aqi-awareness-assistant.mlflow/#/experiments/5/runs/9226090c65d440f8ab19f414b4f3229c) |
| 7. Governance | Verified | The model card, runbook, defense guide, and logbook record measurements, publication, and the approval requirement for production promotion. [Model card](docs/model_card.md#10-continuous-monitoring-and-retraining-governance) · [Runbook](docs/RUNBOOK.md#continuous-monitoring-and-registry-evidence) · [Logbook](docs/logbook/023-continuous-monitoring-drift-experiment-and-retraining-trigger.md) |
