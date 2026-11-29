# AQI Awareness Assistant

[![Python 3.12](https://img.shields.io/badge/python-3.12-3776AB.svg?logo=python&logoColor=white)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-009688.svg?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![LightGBM](https://img.shields.io/badge/LightGBM-Monotone-2E7D32.svg)](https://lightgbm.readthedocs.io/)
[![DVC](https://img.shields.io/badge/DVC-Data%20Versioned-945DD6.svg?logo=dvc&logoColor=white)](https://dvc.org/)
[![MLflow](https://img.shields.io/badge/MLflow-3.17-0194E2.svg?logo=mlflow&logoColor=white)](https://mlflow.org/)
[![CI](https://github.com/SuhasRaghavendra/aqi-awareness-assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/SuhasRaghavendra/aqi-awareness-assistant/actions/workflows/ci.yml)
[![CD](https://github.com/SuhasRaghavendra/aqi-awareness-assistant/actions/workflows/cd.yml/badge.svg)](https://github.com/SuhasRaghavendra/aqi-awareness-assistant/actions/workflows/cd.yml)
[![Live Dashboard](https://img.shields.io/badge/Live%20Dashboard-Render-10B981.svg?logo=render&logoColor=white)](https://aqi-predictor-gxbd.onrender.com/dashboard)
[![GHCR](https://img.shields.io/badge/Container-GHCR-2088FF.svg?logo=github&logoColor=white)](https://github.com/SuhasRaghavendra/aqi-awareness-assistant/pkgs/container/aqi-awareness-assistant)
[![License: MIT](https://img.shields.io/badge/License-MIT-F59E0B.svg)](LICENSE)

**Production next-day Air Quality Index (AQI) forecasting and CPCB health-risk classification platform for 9 major Indian metropolitan cities.**

Built with leak-free chronological pipelines, monotone-constrained residual gradient boosting, native TreeSHAP explainability, cryptographic artifact verification, hardened non-root containers, automated CI/CD quality gates, and 3-tier real-time drift monitoring.

---

## Live Production Endpoints

| Service | URL |
|---|---|
| **Live Performance, Drift & TreeSHAP Playground** | https://aqi-predictor-gxbd.onrender.com/dashboard |
| **Interactive OpenAPI / Swagger Docs** | https://aqi-predictor-gxbd.onrender.com/docs |
| **Real-Time Monitoring JSON Summary** | https://aqi-predictor-gxbd.onrender.com/monitoring/summary |
| **Prometheus Metrics Exposition** | https://aqi-predictor-gxbd.onrender.com/metrics |
| **Hosted MLflow Registry & Experiments (DagsHub)** | https://dagshub.com/SuhasRaghavendra/aqi-awareness-assistant/models |
| **Container Image (GHCR)** | `ghcr.io/suhasraghavendra/aqi-awareness-assistant:latest` (`v1.1.0`) |

> **Note:** Hosted on Render free tier — idle instances spin down after 15 minutes and wake in ~30 seconds on the first request.

---

## System Architecture

```mermaid
flowchart TD
    subgraph Ingestion ["1. Multimodal Data Ingestion"]
        A["XKDR / CPCB CAAQM<br/>Daily AQI (9 Cities)"]:::source --> V["Schema & Sentinel<br/>Validation"]:::process
        B["ECMWF ERA5<br/>Meteorology"]:::source --> V
        C["NASA FIRMS VIIRS<br/>Fire Radiative Power"]:::source --> V
    end

    subgraph Features ["2. Leak-Free Feature Pipeline (DVC)"]
        V --> CL["Train-Only Winsorization<br/>& Single Fitted Scaler"]:::process
        CL --> FE["103 Multimodal Features<br/>Lags · Rollings · Fire · Wind · Policy"]:::process
        FE --> SP["Chronological Split<br/>Train ≤ 2023 | Val 2024 | Test 2025–26"]:::store
    end

    subgraph Training ["3. Modeling, Gating & Registry"]
        SP --> TR["Persistence-Anchored<br/>Monotone Residual LightGBM"]:::model
        TR --> QG["Quality Gates G1–G5<br/>Skill · Floor · Physics · Latency"]:::gate
        QG --> MLF[("MLflow Registry<br/>@champion · @challenger")]:::store
        QG --> BDL["SHA-256 Verified Bundle<br/>artifacts/champion/ (v1.1)"]:::store
    end

    subgraph Serving ["4. Hardened Container & Inference API"]
        BDL --> API["FastAPI + Uvicorn (Non-Root 362 MB)<br/>/predict · TreeSHAP · /feedback · /dashboard"]:::serve
        API --> CI["GitHub Actions CI/CD<br/>7 Jobs · Trivy Scan · GHCR"]:::cicd
        CI --> LIVE["Render Production Service<br/>p95 Latency: 13.2 ms"]:::live
    end

    subgraph Observability ["5. Real-Time Monitoring & Retraining"]
        LIVE --> MON["3-Tier Drift Monitor<br/>Input PSI · Output PSI · 14d MAE"]:::monitor
        MON --> DASH["Live /dashboard · Grafana ·<br/>Evidently AI HTML Reports"]:::monitor
        MON --> TRIG["Automated Trigger (T1–T4)<br/>& Weekly Cron Issue Alerts"]:::gate
    end

    classDef source fill:#0f766e,stroke:#14b8a6,stroke-width:2px,color:#ffffff;
    classDef process fill:#1e3a8a,stroke:#60a5fa,stroke-width:2px,color:#ffffff;
    classDef store fill:#334155,stroke:#94a3b8,stroke-width:2px,color:#f8fafc;
    classDef model fill:#4338ca,stroke:#818cf8,stroke-width:2px,color:#ffffff;
    classDef gate fill:#b45309,stroke:#fbbf24,stroke-width:2px,color:#ffffff;
    classDef serve fill:#0369a1,stroke:#38bdf8,stroke-width:2px,color:#ffffff;
    classDef cicd fill:#6d28d9,stroke:#a78bfa,stroke-width:2px,color:#ffffff;
    classDef live fill:#15803d,stroke:#4ade80,stroke-width:2px,color:#ffffff;
    classDef monitor fill:#9f1239,stroke:#fb7185,stroke-width:2px,color:#ffffff;
```

---

## Champion Model & Evaluation

**Production Champion:** `residual_lightgbm_monotone` (`v1.1`, MLflow alias `@champion`)

Instead of predicting raw AQI levels directly (where unconstrained trees routinely lose to naive persistence and violate atmospheric physics), the champion predicts the **day-over-day residual** ($\Delta\text{AQI} = y_{t+1} - y_t$) with:
- **29 Monotone Constraints** enforcing physical directionality (`+1` on fire count/FRP & stagnation interactions, `-1` on wind speed & dispersion lags) — achieving a **0.0% non-monotone violation rate** under counterfactual perturbations (`fire ×5`, `wind ÷3`).
- **Forward-Chained Per-City Calibration** fitted strictly on validation folds to eliminate systematic city bias without test leakage.
- **Zero Online/Offline Skew:** Training and FastAPI serving share the exact same feature builder ([`src/features/serving_features.py`](src/features/serving_features.py)), verified to `1e-6` numerical parity across all 103 features.

### Holdout Test Leaderboard (`2025-01-01` to `2026-03-26` · 1,852 rows · 9 cities)

| Model | Test RMSE | Test MAE | Test R² | Skill vs. Persistence | Metamorphic Violations |
|---|---:|---:|---:|---:|---:|
| **`residual_lightgbm_monotone`** (`@champion`) | **23.886** | **14.028** | **0.8772** | **+6.40%** | **0.0%** |
| `residual_lightgbm` (unconstrained) | 23.821 | 14.114 | 0.8779 | +6.65% | 6.6% |
| `xgboost_reg` | 23.898 | 13.990 | 0.8771 | +6.35% | 12.8–24.4% |
| `lightgbm_reg` | 23.898 | 14.109 | 0.8771 | +6.35% | — |
| `random_forest_reg` | 24.026 | 14.255 | 0.8757 | +5.85% | — |
| `residual_ridge` | 24.127 | 14.239 | 0.8747 | +5.45% | 6.5–8.9% |
| `persistence` (benchmark $\hat{y}_{t+1}=y_t$) | 25.518 | 14.720 | 0.8598 | 0.00% | — |

### Automated Quality Gates

| Gate | Requirement | Measured Result | Status |
|---|---|---|---|
| **G1 — Skill** | RMSE skill vs. persistence $> 0$ (val & test) | Val `+8.74%`, Test `+6.40%` (95% CI `[0.036, 0.088]`) | ✅ Pass |
| **G2 — Floor** | Holdout $R^2 \ge 0.65$ and $\text{MAE} \le 30$ | $R^2 = 0.8772$, $\text{MAE} = 14.028$ | ✅ Pass |
| **G3 — Per-City** | City MAE $\le 1.05\times$ persistence MAE | 8/9 cities pass; Kolkata `1.0597×` | ⚠️ Formally Waived ([ADR D-038](docs/decisions.md)) |
| **G4 — Safety** | Within-one CPCB category rate $\ge 0.95$ | `99.51%` (`0.9951`) | ✅ Pass |
| **G5 — Latency** | Single-row p95 $< 50\text{ ms}$, 9-city batch $< 100\text{ ms}$ | `13.2 ms` single / `76.4 ms` batch | ✅ Pass |
| **Integrity** | Hash-verified bundle, frozen splits, zero leakage | **64 / 64** automated audit checks pass | ✅ Pass |

---

## Inference API & Native TreeSHAP Explainability

The FastAPI service loads the cryptographically verified bundle once at startup (`MANIFEST.sha256` → `MANIFEST.json` → `bundle.joblib` verified **before** unpickling) along with a 45-day per-city history seed.

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` / `/ready` | Liveness & readiness probes (`503` until model + history seed loaded) |
| `GET` | `/metadata` | Model lineage, version, feature count, val/test metrics, gate status |
| `POST` | `/predict` | Single city-day forecast (only 3 required fields; optional `explain: true` for TreeSHAP) |
| `POST` | `/predict/batch` | Vectorised batch inference (up to 63 rows = 9 cities × 7 days) |
| `POST` | `/feedback` | Submit realized AQI to track live 14-day rolling MAE |
| `GET` | `/monitoring/summary` | Real-time JSON snapshot of input/output PSI, rolling MAE, alerts & retrain signal |
| `GET` | `/dashboard` | Built-in live Performance, Drift, TreeSHAP & Counterfactual Physics Playground |
| `GET` | `/metrics` | Prometheus metrics exposition |
| `GET` | `/docs` | Interactive OpenAPI / Swagger UI |

### Example Request & Response (Only 3 Required Fields)

```jsonc
// POST /predict
{
  "city": "Delhi",
  "date": "2026-11-12",
  "aqi": 285.0,
  "explain": true
}
```

```jsonc
// 200 OK
{
  "city": "Delhi",
  "target_date": "2026-11-13",
  "aqi_pred": 258.79,
  "category": "Poor",
  "aqi_interval_80": { "lower": 214.9, "median": 258.8, "upper": 302.6 },
  "model_name": "residual_lightgbm_monotone",
  "model_version": "1.1",
  "alias": "champion",
  "latency_ms": 13.5,
  "top_drivers": [
    { "feature": "aqi", "value": 285.0, "contribution": 12.41, "direction": "up" },
    { "feature": "wind_speed_10m_mean", "value": 9.9, "contribution": -3.82, "direction": "down" }
  ]
}
```

**Supported Cities:** `Delhi`, `Mumbai`, `Bengaluru`, `Chennai`, `Kolkata`, `Hyderabad`, `Pune`, `Ahmedabad`, `Lucknow`.

---

## Observability, Drift Monitoring & Retraining Governance

- **Live Web Dashboard (`/dashboard`):** Displays KPI cards, live single-row p95 latency, rolling 500-request feature PSI bars (`GREEN < 0.10`, `AMBER 0.10–0.20`, `RED > 0.20`), output prediction PSI, 9-city rolling 14-day realized MAE, and an interactive **Forecast + TreeSHAP + Monotonicity Proof (`Fire ×5`, `Wind ÷3`) Playground**.
- **Structured Logging:** Dual single-line JSON stdout + JSONL audit stream (`PREDICTION_LOG_PATH`) recording `http_request`, `prediction_served`, `input_drift`, `mae_alert`, and `retrain_triggered` events with state-transition deduplication.
- **Prometheus & Grafana:** 10 custom Prometheus metrics (`aqi_http_requests_total`, `aqi_http_request_duration_seconds`, `aqi_predictions_total`, `aqi_prediction_value`, `aqi_out_of_range_total`, `aqi_feature_drift_psi`, `aqi_prediction_drift_psi`, `aqi_realized_abs_error`, `aqi_rolling_14d_mae`, `aqi_rolling_14d_global_mae`), 5 alert rules (`configs/prometheus_alerts.yml`), and an 8-panel auto-provisioned Grafana dashboard (`docker compose --profile monitoring up`).
- **Evidently AI Offline Reports:** [`scripts/generate_evidently_report.py`](scripts/generate_evidently_report.py) generates interactive HTML Data Drift (Train vs. Holdout & Train vs. Covariate Shift) and Regression Performance reports uploaded to DagsHub MLflow.
- **Automated Retraining Governance:** [`scripts/retraining_trigger.py`](scripts/retraining_trigger.py) evaluates rules T1–T4 (input PSI > 0.20, output PSI > 0.20, city 14-day MAE > 19.85, out-of-range > 5%), trains a staged challenger candidate, verifies all 5 quality gates, and requires improved validation RMSE before promotion. Weekly live audits run automatically via [`.github/workflows/scheduled-monitoring.yml`](.github/workflows/scheduled-monitoring.yml).

---

## Container Security & CI/CD

- **Docker (`Dockerfile`):** Multi-stage build on `python:3.12-slim-bookworm`, **362 MB** runtime image (< 500 MB budget), runs strictly as unprivileged non-root `appuser` (UID `10001`), built-in `urllib` healthcheck, `pyarrow==23.0.1` (CVE-2026-25087 patched).
- **Continuous Integration (`ci.yml`):** 7 automated jobs on every push & PR — `Lint & Code Style` (`black`/`ruff`), `Unit Tests`, `Service Contract & Latency`, `Model Gate & Bundle Integrity`, `Registry Parity`, `Container Build & Smoke`, and `DVC Consistency`. Required status checks block broken-model PRs from merging.
- **Continuous Delivery (`cd.yml`):** Triggered on `v*` release tags — builds image, runs Aqua Trivy security scan, and publishes `latest`, `vX.Y.Z`, and `sha-<commit>` to GHCR.

```bash
# Pull & run the production container locally
docker pull ghcr.io/suhasraghavendra/aqi-awareness-assistant:latest
docker run -p 8000:8000 ghcr.io/suhasraghavendra/aqi-awareness-assistant:latest
```

---

## Quick Start

```bash
# 1. Clone & install
git clone https://github.com/SuhasRaghavendra/aqi-awareness-assistant.git
cd aqi-awareness-assistant
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt -r requirements-dev.txt

# 2. Verify tests (193 tests), integrity (64 checks) & code style
pytest -q
python scripts/audit_integrity.py
ruff check . && black --check .

# 3. Run the inference service & open http://localhost:8000/dashboard
uvicorn src.service.app:app --host 0.0.0.0 --port 8000

# 4. Run full local Prometheus + Grafana monitoring stack
docker compose --profile monitoring up

# 5. Run live smoke test
python scripts/smoke_test.py --url http://localhost:8000
```

---

## Repository Structure & Documentation

```text
aqi-awareness-assistant/
├── .github/workflows/       # ci.yml (7 jobs), cd.yml (GHCR + Trivy), scheduled-monitoring.yml
├── artifacts/champion/      # SHA-256 verified champion bundle (model, scaler, manifest, 45d history seed)
├── configs/                 # CPCB cutoffs, GRAP calendar, Prometheus alert rules, Grafana provisioning
├── data/                    # DVC-managed datasets (synced to DagsHub remote)
├── docs/
│   ├── model_card.md        # Intended use, metrics, G3 waiver, monitoring & retraining governance
│   ├── data_card.md         # Data provenance, schemas & licensing
│   ├── RUNBOOK.md           # Production ops: alerts, retraining workflow, rollback & incident playbook
│   ├── decisions.md         # 43 Architectural Decision Records (D-001 to D-043)
│   └── logbook/             # 25 step-close engineering audit entries (INDEX.md)
├── reports/                 # Stage metrics, risk card, drift replay, Evidently reports & evaluation plots
├── scripts/                 # smoke_test, audit_integrity, run_drift_experiment, retraining_trigger, evidently
├── src/
│   ├── data/                # Ingestion, validation, daily CPCB aggregation, cleaning
│   ├── features/            # Offline build_features & shared serving_features (1e-6 parity)
│   ├── models/              # Baselines, monotone residual training, calibration, packaging & registry
│   ├── service/             # FastAPI app, schemas, predictor, monitoring, dashboard, middleware
│   ├── serving/             # AqiBundle loader (pre-unpickle hash verify + native TreeSHAP)
│   └── utils/               # Structured JSON/JSONL logging, atomic I/O, MLflow helpers
├── tests/                   # 193 automated pytest tests
├── Dockerfile               # Multi-stage hardened non-root runtime (362 MB)
├── docker-compose.yml       # API + Prometheus + Grafana + optional MLflow profiles
├── dvc.yaml / params.yaml   # 11-stage reproducible DVC DAG & frozen split digests
└── render.yaml              # Render deployment specification
```

---

## Data Sources & Licensing

- **Air Quality:** XKDR India Air Quality Database (CPCB CAAQM ground monitoring network).
- **Meteorology:** ECMWF ERA5 Reanalysis via Open-Meteo ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)).
- **Active Fires:** NASA FIRMS VIIRS SNPP (Public Domain).
- **Statutory Standard:** Central Pollution Control Board (CPCB) NAQI Breakpoints, Govt. of India.
- **License:** [MIT License](LICENSE).
