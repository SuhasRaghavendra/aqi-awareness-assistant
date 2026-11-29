"""
scripts/generate_evidently_report.py
------------------------------------
Offline Evidently AI interactive HTML drift & regression performance report
generator (kept out of the serving container so image size & latency stay lean).

Generates:
  - reports/monitoring/evidently_data_drift_report.html       (Train vs Holdout Test)
  - reports/monitoring/evidently_shifted_drift_report.html    (Train vs Severe Covariate Shift)
  - reports/monitoring/evidently_regression_performance.html  (Champion Holdout Regression Report)
  - reports/metrics/evidently_summary.json                    (Structured summary metrics)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

# ADR D-015: import lightgbm before pandas/pyarrow on Windows
import lightgbm  # noqa: F401
import numpy as np
import pandas as pd
from evidently import DataDefinition, Dataset, Regression, Report
from evidently.presets import DataDriftPreset, RegressionPreset

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.serving.bundle import AqiBundle  # noqa: E402

KEY_DRIFT_COLUMNS: list[str] = [
    "aqi",
    "temperature_2m_mean",
    "wind_speed_10m_mean",
    "relative_humidity_2m_mean",
    "fire_count_500km",
    "fire_frp_sum_500km",
    "surface_pressure_mean",
    "precipitation_sum",
]


def _load_dotenv_if_available() -> None:
    env_path = REPO_ROOT / ".env"
    if not env_path.exists():
        return
    try:
        from dotenv import load_dotenv

        load_dotenv(env_path, override=False)
    except ImportError:
        pass


def _extract_drift_summary(snapshot_dict: dict[str, Any]) -> dict[str, Any]:
    """Extract clean dataset-drift share & count from an Evidently 0.7 snapshot dict."""
    metrics = snapshot_dict.get("metrics", [])
    summary: dict[str, Any] = {"drifted_columns_count": 0, "drifted_columns_share": 0.0}
    for m in metrics:
        name = str(m.get("metric_name", ""))
        val = m.get("value")
        if "DriftedColumnsCount" in name and isinstance(val, dict):
            summary["drifted_columns_count"] = int(val.get("count", 0))
            summary["drifted_columns_share"] = round(float(val.get("share", 0.0)), 4)
            break
    return summary


def generate_reports(
    out_dir: Path | None = None,
    metrics_out: Path | None = None,
    upload_mlflow: bool = False,
) -> dict[str, Any]:
    out_dir = out_dir or (REPO_ROOT / "reports/monitoring")
    metrics_out = metrics_out or (REPO_ROOT / "reports/metrics/evidently_summary.json")
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_out.parent.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_parquet(REPO_ROOT / "data/processed/train.parquet")
    test_df = pd.read_parquet(REPO_ROOT / "data/processed/test.parquet")
    bundle = AqiBundle.load(REPO_ROOT / "artifacts/champion")

    cols = [c for c in KEY_DRIFT_COLUMNS if c in train_df.columns and c in test_df.columns]
    ref_slice = train_df[cols].copy()
    cur_test_slice = test_df[cols].copy()

    # 1. Data Drift Report: Train vs Holdout Test
    drift_test_report = Report(metrics=[DataDriftPreset()])
    drift_test_snap = drift_test_report.run(current_data=cur_test_slice, reference_data=ref_slice)
    drift_test_path = out_dir / "evidently_data_drift_report.html"
    drift_test_snap.save_html(str(drift_test_path))

    # 2. Data Drift Report: Train vs Severe Covariate Shift (stubble burning + stagnation)
    shifted_slice = cur_test_slice.copy()
    if "fire_count_500km" in shifted_slice.columns:
        shifted_slice["fire_count_500km"] = shifted_slice["fire_count_500km"] * 4.0 + 40.0
    if "fire_frp_sum_500km" in shifted_slice.columns:
        shifted_slice["fire_frp_sum_500km"] = shifted_slice["fire_frp_sum_500km"] * 4.0 + 250.0
    if "wind_speed_10m_mean" in shifted_slice.columns:
        shifted_slice["wind_speed_10m_mean"] = np.clip(
            shifted_slice["wind_speed_10m_mean"] / 2.5, 0.5, None
        )
    if "aqi" in shifted_slice.columns:
        shifted_slice["aqi"] = np.clip(shifted_slice["aqi"] + 110.0, 0.0, 500.0)

    drift_shift_report = Report(metrics=[DataDriftPreset()])
    drift_shift_snap = drift_shift_report.run(current_data=shifted_slice, reference_data=ref_slice)
    drift_shift_path = out_dir / "evidently_shifted_drift_report.html"
    drift_shift_snap.save_html(str(drift_shift_path))

    # 3. Regression Performance Report: Champion predictions on Train vs Holdout Test
    train_sample = train_df.tail(2500).copy()
    train_sample["prediction"] = bundle.predict(train_sample)
    test_eval = test_df.copy()
    test_eval["prediction"] = bundle.predict(test_eval)

    reg_cols = ["target_aqi", "prediction", *cols]
    data_def = DataDefinition(regression=[Regression(target="target_aqi", prediction="prediction")])
    ref_reg_ds = Dataset.from_pandas(train_sample[reg_cols], data_definition=data_def)
    cur_reg_ds = Dataset.from_pandas(test_eval[reg_cols], data_definition=data_def)

    reg_report = Report(metrics=[RegressionPreset()])
    reg_snap = reg_report.run(current_data=cur_reg_ds, reference_data=ref_reg_ds)
    reg_path = out_dir / "evidently_regression_performance.html"
    reg_snap.save_html(str(reg_path))

    summary = {
        "evidently_version": __import__("evidently").__version__,
        "monitored_columns": cols,
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "train_vs_test_drift": _extract_drift_summary(drift_test_snap.dict()),
        "train_vs_covariate_shift_drift": _extract_drift_summary(drift_shift_snap.dict()),
        "reports": {
            "data_drift_test": str(drift_test_path.relative_to(REPO_ROOT)).replace("\\", "/"),
            "data_drift_shifted": str(drift_shift_path.relative_to(REPO_ROOT)).replace("\\", "/"),
            "regression_performance": str(reg_path.relative_to(REPO_ROOT)).replace("\\", "/"),
        },
    }
    metrics_out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("[OK] Generated Evidently AI reports:")
    for label, rel in summary["reports"].items():
        print(f"  - {label}: {rel}")
    print(f"  - train_vs_test drift: {summary['train_vs_test_drift']}")
    print(f"  - train_vs_shift drift: {summary['train_vs_covariate_shift_drift']}")

    if upload_mlflow:
        _load_dotenv_if_available()
        import mlflow

        uri = os.getenv(
            "MLFLOW_TRACKING_URI",
            "https://dagshub.com/SuhasRaghavendra/aqi-awareness-assistant.mlflow",
        )
        mlflow.set_tracking_uri(uri)
        mlflow.set_experiment("aqi-monitoring-experiments")
        with mlflow.start_run(run_name="evidently-drift-and-regression-reports"):
            mlflow.log_params(
                {
                    "evidently_version": summary["evidently_version"],
                    "monitored_columns": ",".join(cols),
                    "test_rows": summary["test_rows"],
                }
            )
            mlflow.log_metrics(
                {
                    "test_drifted_columns_share": summary["train_vs_test_drift"][
                        "drifted_columns_share"
                    ],
                    "shifted_drifted_columns_share": summary["train_vs_covariate_shift_drift"][
                        "drifted_columns_share"
                    ],
                }
            )
            mlflow.log_artifact(str(drift_test_path), artifact_path="evidently")
            mlflow.log_artifact(str(drift_shift_path), artifact_path="evidently")
            mlflow.log_artifact(str(reg_path), artifact_path="evidently")
            mlflow.log_artifact(str(metrics_out), artifact_path="evidently")
        print(f"[OK] Uploaded Evidently HTML reports to MLflow ({uri})")

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--upload-mlflow",
        action="store_true",
        help="Upload generated Evidently HTML reports to the configured MLflow server.",
    )
    args = parser.parse_args()
    generate_reports(upload_mlflow=args.upload_mlflow)


if __name__ == "__main__":
    main()
