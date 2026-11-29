# Step 025 — Interactive Dashboard Playground, Native TreeSHAP, Evidently AI Reports & Scheduled Monitoring

- **Date/time:** 2026-11-29T13:25:00+05:30
- **Author:** <student-A>      **Reviewer:** <student-B>
- **Phase:** 6 (Showcase Upgrades)           **Branch / PR:** `main`
- **Git commit(s):** `3c9e6a0`

## 1. Objective

Implement all 5 high-impact showcase upgrades from `docs/Spectacular_Upgrade_Plan.md` with zero serving bloat:
1. Native LightGBM TreeSHAP explainability (`explain=True` on `POST /predict`, zero extra dependencies).
2. Interactive Live Forecast, TreeSHAP Driver Waterfall, One-Click Monotonicity Proof (`Fire ×5` & `Wind ÷3`), and Feedback Simulator inside `GET /dashboard`.
3. Offline Evidently AI interactive HTML Data Drift & Regression Performance reports (`scripts/generate_evidently_report.py`, uploaded to DagsHub MLflow).
4. Serverless Scheduled Monitoring & Drift Alert GitHub Actions workflow (`.github/workflows/scheduled-monitoring.yml`).
5. Extended `scripts/smoke_test.py` verifying `GET /dashboard` and `GET /monitoring/summary`.

## 2. What Changed

| Type | Path / object | Change summary |
|---|---|---|
| serving | `src/serving/bundle.py`, `src/service/schemas.py`, `src/service/predictor.py` | Added `AqiBundle.explain_row()` using native LightGBM `pred_contrib=True`, optional `explain: bool = False`, and `top_drivers` in `PredictResponse`. |
| ui | `src/service/dashboard.py` | Added interactive Forecast, TreeSHAP Waterfall, Monotonicity Physics Proof, and `/feedback` Playground directly inside `/dashboard`. |
| monitoring | `scripts/generate_evidently_report.py`, `requirements-monitoring.txt` | Offline Evidently 0.7.23 HTML drift (Train vs Test & Train vs Covariate Shift) and regression performance reports + DagsHub MLflow upload. |
| ci/cd | `.github/workflows/scheduled-monitoring.yml`, `scripts/smoke_test.py` | Weekly cron + manual dispatch live service audit workflow opening `drift-alert` GitHub Issues; smoke test now verifies `/dashboard` and `/monitoring/summary`. |
| tests | `tests/test_explainability_and_upgrades.py` | Automated tests for `explain=True/False`, `/dashboard` Playground, and scheduled monitoring workflow YAML. |
| docs | `docs/Spectacular_Upgrade_Plan.md`, `docs/decisions.md` (D-043), `docs/logbook/025-*.md` | Architecture decision and step-close audit trail. |
