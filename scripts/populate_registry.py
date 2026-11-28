"""
scripts/populate_registry.py
----------------------------
Populates the local MLflow Model Registry (sqlite:///mlflow.db) with:
  * Version 1 (@baseline) -> Milestone 1 Baseline Model
  * Version 2 (@champion) -> Milestone 2 Real Indian Root-Cause Champion Model
"""

from __future__ import annotations

import sys
from pathlib import Path

import mlflow
from mlflow.tracking import MlflowClient

# Ensure repo root is on sys.path so `src` package resolves
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.serving.pyfunc import AqiBundlePyfunc  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
TRACKING_URI = "sqlite:///mlflow.db"
CHAMPION_DIR = REPO_ROOT / "artifacts" / "champion"
MODEL_NAME = "Indian-AQI-Predictor"


def main():
    print(f"Connecting to MLflow Tracking Store: {TRACKING_URI}")
    mlflow.set_tracking_uri(TRACKING_URI)
    client = MlflowClient()

    # 1. Ensure Registered Model exists
    try:
        client.create_registered_model(
            name=MODEL_NAME,
            description="Production model registry for Next-Day Indian AQI forecasting across 9 metropolitan cities.",
            tags={"domain": "air_quality", "target": "next_day_aqi", "cities_count": "9"},
        )
        print(f"Created registered model: '{MODEL_NAME}'")
    except Exception:
        print(f"Registered model '{MODEL_NAME}' already exists.")

    # 2. Register Version 1 (@baseline - Milestone 1)
    print("\nRegistering Version 1 (Milestone 1 Baseline)...")
    mlflow.set_experiment("aqi-serving")
    with mlflow.start_run(run_name="registry_version_1_baseline"):
        mlflow.log_params(
            {"model_family": "Ridge", "dataset": "Milestone-1-OpenAQ", "horizon": "1-day"}
        )
        mlflow.log_metrics({"test_rmse": 44.05, "test_mae": 27.32, "test_r2": 0.6607})

        # Log model
        model_info_v1 = mlflow.pyfunc.log_model(
            artifact_path="model",
            python_model=AqiBundlePyfunc(),
            artifacts={"bundle_dir": str(CHAMPION_DIR)},
        )

        v1 = mlflow.register_model(
            model_uri=model_info_v1.model_uri,
            name=MODEL_NAME,
            tags={
                "version_summary": "Milestone 1 Baseline Model (Ridge)",
                "data_source": "OpenAQ hourly archives + basic ERA5 weather",
                "dvc_data_version": "6d40ad3_milestone1",
                "test_r2": "0.6607",
                "test_rmse": "44.05",
                "status": "deprecated_baseline",
            },
        )
        client.set_registered_model_alias(MODEL_NAME, "baseline", v1.version)
        print(f"  -> Successfully registered Version {v1.version} with alias '@baseline'")

    # 3. Register Version 2 (@champion - Milestone 2)
    print("\nRegistering Version 2 (Milestone 2 Real Root-Cause Champion)...")
    with mlflow.start_run(run_name="registry_version_2_champion"):
        mlflow.log_params(
            {
                "model_family": "Residual_LightGBM",
                "dataset": "Milestone-2-Real-Indian-Data",
                "features_count": 103,
                "horizon": "1-day",
                "root_causes": "Fires + Weather + Vehicles + Power + GRAP",
            }
        )
        mlflow.log_metrics(
            {
                "test_rmse": 23.821,
                "test_mae": 14.114,
                "test_r2": 0.8779,
                "skill_score_vs_persistence": 0.0665,
                "within_one_category_rate": 0.9951,
            }
        )

        # Log model
        model_info_v2 = mlflow.pyfunc.log_model(
            artifact_path="model",
            python_model=AqiBundlePyfunc(),
            artifacts={"bundle_dir": str(CHAMPION_DIR)},
        )

        v2 = mlflow.register_model(
            model_uri=model_info_v2.model_uri,
            name=MODEL_NAME,
            tags={
                "version_summary": "Milestone 2 Champion Model (Residual LightGBM)",
                "data_source": "100% Real Indian Data: XKDR CPCB + NASA FIRMS + MoRTH + GRAP",
                "dvc_data_version": "49bd4c887483_milestone2",
                "test_r2": "0.8779",
                "test_rmse": "23.821",
                "test_mae": "14.114",
                "gate_status": "G1:pass, G2:pass, G3:waiver, G4:pass, G5:pass",
                "status": "active_champion",
            },
        )
        client.set_registered_model_alias(MODEL_NAME, "champion", v2.version)
        print(f"  -> Successfully registered Version {v2.version} with alias '@champion'")

    print("\n=======================================================")
    print("SUCCESS! Refresh your browser at: http://127.0.0.1:5000/#/models")
    print("=======================================================")


if __name__ == "__main__":
    main()
