# Changelog

All notable changes to this project will be documented here.
Format: [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
adhering to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

Commit messages follow [Conventional Commits](https://www.conventionalcommits.org/)
and include the step number, e.g. `feat(step-008): baseline models and MLflow tracking`.

## [1.1.0] - 2026-11-29 — Milestone 3 & Showcase Release

### Added
- **Step 025** (Phase 6 Showcase): Interactive `/dashboard` Forecast, TreeSHAP Driver Waterfall, Monotonicity Proof (`Fire ×5` & `Wind ÷3`) & `/feedback` Playground; native LightGBM TreeSHAP (`explain=true` on `/predict`, 0 extra deps); 3 offline Evidently AI `0.7.23` HTML drift & regression reports uploaded to DagsHub MLflow; serverless weekly `scheduled-monitoring.yml` workflow; extended `smoke_test.py`; ADR `D-043` — [025-interactive-playground-treeshap-evidently-and-scheduled-monitoring.md](logbook/025-interactive-playground-treeshap-evidently-and-scheduled-monitoring.md) — 2026-11-29
- **Step 024** (Phase 6 Governance): Ordered `docs/model_card.md` Section 10 before Section 11, moved ADR `D-042` into ADR table, recorded `scripts/populate_registry.py` — [024-milestone3-registry-population-and-governance-polish.md](logbook/024-milestone3-registry-population-and-governance-polish.md) — 2026-11-29
- **Step 023** (Milestone 3): 3-tier drift monitoring (input PSI + Z-score, prediction PSI, 14-day realized MAE, `POST /feedback`, `GET /monitoring/summary`), structured JSON & JSONL audit logging (5 event types), live `/dashboard` + Grafana 8-panel auto-provisioning + 5 Prometheus alert rules, 3-regime drift replay experiment, automated retraining trigger (T1–T4) + staged challenger rehearsal, 12-version retrospective model comparison, ADR `D-042` — [023-continuous-monitoring-drift-experiment-and-retraining-trigger.md](logbook/023-continuous-monitoring-drift-experiment-and-retraining-trigger.md) — 2026-11-29
- **Step 022** (Phase 6): Render cloud deployment, live smoke test and drift monitoring runbook — all 7 endpoint checks pass, V9 acceptance criterion met; `docs/RUNBOOK.md` with PSI drift protocol, 14-day rolling MAE alert rule, retraining workflow, and incident playbook — [022-render-cloud-deployment-and-monitoring.md](logbook/022-render-cloud-deployment-and-monitoring.md) — 2026-11-12
- **Step 021** (Phase 5): GitHub Actions CI/CD pipeline (`ci.yml` 7 jobs, `cd.yml`) and GHCR publishing; broken-model PR blocked; green tag `v1.0.2` deployed; tags `latest`, `v1.0.2`, `sha-11cd466` published — [021-github-actions-ci-cd-and-ghcr.md](logbook/021-github-actions-ci-cd-and-ghcr.md) — 2026-11-12
- **Step 020** (Phase 4): Multi-stage Docker build on `python:3.12-slim-bookworm`; non-root `appuser` (UID 10001); 362 MB image (< 500 MB budget); pyarrow 23.0.1 resolves CVE-2026-25087; Trivy clean (0 Critical, 0 High); container smoke test passes all endpoints — [020-docker-containerization-and-hardening.md](logbook/020-docker-containerization-and-hardening.md) — 2026-11-12
- **Step 019** (Phases 0–3): Gate 4 — model card (intended use, metrics, `category_probs` method, G3 waiver, limitations), ADR table cleanup, live `uvicorn` latency probe (`scripts/latency_probe.py`) and final verification; tag `phase3-final` — [019-gate4-model-card-and-final-verification.md](logbook/019-gate4-model-card-and-final-verification.md) — 2026-11-12
- **Step 018** (Phases 0–3): Gate 3 — monotone-constrained LightGBM restores the 5% metamorphic gate, uniform per-city calibration and a single-shot holdout report; G3 improves to 1.0597 and remains waived (D-038) — [018-gate3-monotone-and-calibration.md](logbook/018-gate3-monotone-and-calibration.md) — 2026-11-12
- **Step 017** (Phases 0–3): CI/CD repair — seven hermetic GitHub Actions jobs, hash-pinned validation snapshot, bundle-only audit mode, temporary-registry parity check, valid Docker action namespaces and a failing Trivy gate — [017-ci-and-hermetic-gates.md](logbook/017-ci-and-hermetic-gates.md) — 2026-11-12
- **Step 016** (Phases 0–3): Integrity hardening — hash-verified bundle load (before unpickling), atomic artifact writes, staging-swap publish, frozen split hashes, 64-check integrity audit, and 26 new corruption/leak/serving-safety tests — [016-integrity-and-serving-safety.md](logbook/016-integrity-and-serving-safety.md) — 2026-11-12
- **Step 015** (Phase 3): FastAPI inference service with training-identical feature rebuild, 1e-6 offline parity (50/50 rows), and 11 ms / 63 ms p95 latency — [015-fastapi-inference-service.md](logbook/015-fastapi-inference-service.md) — 2026-11-12
- **Step 014** (Phases 1/2): Validation-selected G4 gate and deterministic, reproducible manifest — [014-validation-g4-and-deterministic-manifest.md](logbook/014-validation-g4-and-deterministic-manifest.md) — 2026-11-10
- **Step 013** (Phase 2): Byte-stable champion bundle — `MANIFEST.sha256` now verifies on any checkout — [013-bundle-byte-stability.md](logbook/013-bundle-byte-stability.md) — 2026-11-10
- **Step 012** (Phase 2): Champion bundle packaging and MLflow registry with challenger/champion aliases — [012-registry-and-bundling.md](logbook/012-registry-and-bundling.md) — 2026-11-10
- **Step 011** (Phase 0): Phase 0 baseline fixes — [011-phase-0-baseline-fixes.md](logbook/011-phase-0-baseline-fixes.md) — 2026-11-10

<!-- Future steps for Milestone 2 will be appended here automatically -->

---

## [0.1.0] - 2026-10-15 — Milestone 1 Release

### Added
- **Step 010** (Phase 9): Milestone 1 synthesis report and release tagging — [010-milestone-1-synthesis-report-and-release-tagging.md](logbook/010-milestone-1-synthesis-report-and-release-tagging.md) — 2026-10-15
- **Step 009** (Phase 7): Feature ablation studies and MLflow experiment comparison — [009-feature-ablation-studies-and-mlflow-experiment-comparison.md](logbook/009-feature-ablation-studies-and-mlflow-experiment-comparison.md) — 2026-10-15
- **Step 008** (Phase 6 & 8): Baseline models evaluation, out-of-sample test evaluation, and MLflow tracking — [008-baseline-models-evaluation-and-mlflow-tracking.md](logbook/008-baseline-models-evaluation-and-mlflow-tracking.md) — 2026-10-15
- **Step 007** (Phase 5): Feature engineering, winsorisation, imputation, and chronological split — [007-feature-engineering-and-split.md](logbook/007-feature-engineering-and-split.md) — 2026-10-15
- **Step 006** (Phase 4): Hourly to daily panel, CPCB AQI sub-index calculation, and 15-figure EDA notebook — [006-hourly-to-daily-aqi-and-eda.md](logbook/006-hourly-to-daily-aqi-and-eda.md) — 2026-10-15
- **Step 005** (Phase 3): DVC dataset versioning (`data-v1`, `data-v2`), local remote setup, and pipeline DAG — [005-dvc-dataset-versioning.md](logbook/005-dvc-dataset-versioning.md) — 2026-10-15
- **Step 004** (Phase 1): Data validation rules, sentinel handling, and formal data card — [004-data-validation-and-data-card.md](logbook/004-data-validation-and-data-card.md) — 2026-10-15
- **Step 003** (Phase 1): Data acquisition modules for OpenAQ S3 public archive and Open-Meteo ERA5 weather — [003-data-acquisition-openaq-and-weather.md](logbook/003-data-acquisition-openaq-and-weather.md) — 2026-10-15
- **Step 002** (Phase 1): Indian station discovery, selection rules, and coverage metrics — [002-station-discovery-and-selection.md](logbook/002-station-discovery-and-selection.md) — 2026-10-15
- **Step 001** (Phase 2): Repository scaffold, logging utilities, context-managed stage statistics, and Makefile — [001-repo-scaffold-and-logging-scaffold.md](logbook/001-repo-scaffold-and-logging-scaffold.md) — 2026-10-14

### Data
- Frozen 24-station regulatory monitoring dataset across 8 major Indian cities spanning 2019 to 2026.
- 13,763 station-days aggregated with 9,565 valid CPCB AQI records.
- 129 multimodal engineered features across chronological train (3,023 rows), val (2,998 rows), and test (2,331 rows) splits.

### Models & Results
- **Task A (Regression):** Ridge Regression achieves Test RMSE **44.05** (R²: 0.6607), outperforming Persistence (**47.22**, R²: 0.6101) with **+6.72% skill score**.
- **Task B (Classification):** Random Forest Classifier achieves **71.30% Accuracy** (Macro-F1: 0.5581), with Regress-Then-Bucket achieving **97.21% within-one-category accuracy**.
- **MLflow Tracking:** 22 tracked runs in `sqlite:///mlflow.db` across `aqi-regression-baselines`, `aqi-classification-baselines`, and `aqi-ablations`.

Milestone 3 verified hosted drift and comparison artifacts, staged monotone retraining, retrospective measurements for 12 saved model versions, and local Grafana provisioning. [Step 023 evidence](logbook/023-continuous-monitoring-drift-experiment-and-retraining-trigger.md)
