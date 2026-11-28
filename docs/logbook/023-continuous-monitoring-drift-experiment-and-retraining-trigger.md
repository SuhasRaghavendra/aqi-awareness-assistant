# Step 023 — Continuous monitoring, drift experiment and retraining trigger

Date: 2026-11-28

The local implementation adds a three-regime replay, T1–T4 decision report, version comparison, and explicit MLflow metadata artifacts. Each existing version can receive metadata from its own source run. New versioned training records the ordered features, data fingerprint, training window, code revision and validation metrics.

The nine-city latency test initially failed at 138.1 ms p95. The history store now skips repeated identical observations and inserts new observations in date order. The full suite passed all 189 tests with the existing latency budgets. Black, Ruff, the 64-check integrity audit and the logbook check passed. SHA-256 hashes matched for all 45 frozen data and champion files.

The unshifted January 1–23 validation replay activated T1, T2 and T3. The covariate replay also activated T4, with 64% out-of-range requests. The concept replay kept the same predictions and feature PSI as the baseline while raising final rolling MAE from 19.11 to 31.52. The model card records the results and the limits of this sample as a baseline.

The comparison verified 12 validation runs, 15 registered versions across the four versioned families, and 45 runs in the CSV export. The DagsHub metadata backfill covered 24 existing source runs across 13 registered models. All 12 saved versioned models subsequently reproduced their logged validation scores and received retrospective fire and wind violation rates on 540 common rows. The measurements live in the comparison evidence. The historical runs retain their original training metrics.

The staging trigger trained and registered a monotone challenger on the documented 2020–2023 subset of 12,588 real training rows. G1–G5 passed. The challenger scored 20.4959 RMSE versus the incumbent's 20.2661 on the same 3,289 frozen validation rows. The SQLite registry contains the `@challenger` alias. [Staged evaluation](../../reports/metrics/staged_challenger_evaluation.json)

DagsHub hosted two evidence runs. All eight artifacts matched their local SHA-256 values after download. [Drift run](https://dagshub.com/SuhasRaghavendra/aqi-awareness-assistant.mlflow/#/experiments/5/runs/26ddbbb84d53434db7dedf6da830c486) · [Comparison run](https://dagshub.com/SuhasRaghavendra/aqi-awareness-assistant.mlflow/#/experiments/5/runs/9226090c65d440f8ab19f414b4f3229c)

The local HTTP smoke test exercised dashboard, summary, feedback, and all five JSON audit events in stdout and JSONL. Prometheus loaded all five rules and scraped the API. Grafana provisioned eight panels, and its Prometheus datasource returned the same synthetic global MAE as the API. The Render service still exposes `residual_lightgbm_monotone` v1.1 as `@champion`. Monitoring endpoints are absent from the deployed OpenAPI document. [Local and Render verification](../../reports/metrics/monitoring_stack_verification.json)

The final suite passed 190 tests, including the added January replay regression. Black, Ruff, all 64 integrity checks and the 23-entry logbook check passed. All 48 frozen and integrity-input hashes matched. Both monitoring evidence runs were also mirrored into the isolated staging SQLite experiment and all eight local artifact hashes verified there.
