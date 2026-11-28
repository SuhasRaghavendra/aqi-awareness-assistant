"""Retrospectively evaluate the saved Option B regressors on common validation rows."""

import argparse
import hashlib
import sys
import warnings
from pathlib import Path

import joblib
import lightgbm  # noqa: F401 - load before pandas on Windows
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from mlflow.tracking import MlflowClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.compare_model_versions import write_comparison  # noqa: E402
from scripts.log_versioned_experiments import build_data_versions, eval_predictions  # noqa: E402
from src.config import load_params  # noqa: E402
from src.models import model_risk as mr  # noqa: E402
from src.models.final_eval import verify_split_hashes  # noqa: E402
from src.models.metamorphic import (  # noqa: E402
    DECREASE_TOLERANCE_AQI,
    measure_violations,
    prepare_validation_panels,
)
from src.utils.io import atomic_write_json  # noqa: E402

COMPARISON = ROOT / "reports/metrics/model_version_comparison.json"
OUTPUT = ROOT / "reports/metrics/retrospective_metamorphic.json"


def artifact_for(row, cache, client=None):
    run_id = row["run_id"]
    relative = f"model/{row['model_name']}_{row['variant']}.joblib"
    path = cache / run_id / Path(relative).name
    if client is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path = Path(client.download_artifacts(run_id, relative, str(path.parent)))
    if not path.is_file():
        raise FileNotFoundError(f"Saved artifact {relative} for run {run_id} is missing")
    return path, relative


def evaluation(rows, cache, client=None):
    split_hashes = verify_split_hashes(ROOT)
    processed = ROOT / "data/processed"
    scaler_path = processed / "scaler.joblib"
    feature_path = processed / "feature_list.json"
    params = load_params(ROOT / "params.yaml")
    features = mr.load_manifest(feature_path)["feature_names"]
    scaler = mr.load_scaler(scaler_path)
    if list(scaler.feature_names_in_) != features:
        raise ValueError("The frozen scaler feature order differs from the feature manifest")
    train_path = processed / "train.parquet"
    train = pd.read_parquet(train_path)
    val = pd.read_parquet(processed / "val.parquet")
    versions = build_data_versions(train, features, train_path)
    medians = train[features].median().fillna(0).to_dict()
    panels = prepare_validation_panels(val, features, params, medians)
    inputs = [val, *panels.values()]
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="X does not have valid feature names")
        matrices = {
            id(frame): scaler.transform(frame[features].to_numpy(dtype=np.float64))
            for frame in inputs
        }
    truth = val["target_aqi"].to_numpy(dtype=float)
    persist_rmse = mr.regression_metrics(truth, val["aqi"].to_numpy(dtype=float))["rmse"]
    results = []
    for row in rows:
        if versions[row["data_version"]]["md5"] != row["data_md5"]:
            raise ValueError(f"Training data fingerprint differs for {row['run_id']}")
        path, relative = artifact_for(row, cache, client)
        model = joblib.load(path)
        if model.n_features_in_ != len(features):
            raise ValueError(f"Feature count differs for {row['run_id']}")
        residual = row["model_name"] != "AQI-XGBoost-Regressor"

        def predict(frame, model=model, residual=residual):
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="X does not have valid feature names")
                preds = model.predict(matrices[id(frame)])
            if residual:
                preds = preds + frame["aqi"].to_numpy(dtype=float)
            return np.clip(preds, 0.0, 500.0)

        reproduced = eval_predictions(truth, predict(val), persist_rmse)
        recorded = {key: row["validation_metrics"][key] for key in reproduced}
        if recorded != reproduced:
            raise ValueError(f"Recorded validation metrics did not reproduce for {row['run_id']}")
        results.append(
            {
                "model_name": row["model_name"],
                "registry_version": row["registry_version"],
                "run_id": row["run_id"],
                "data_version": row["data_version"],
                "training_data_md5": row["data_md5"],
                "artifact": relative,
                "artifact_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "recorded_validation_metrics_reproduced": reproduced,
                **measure_violations(predict, panels),
            }
        )
    return {
        "evaluation_type": "retrospective",
        "validation_split_md5": split_hashes["val"],
        "validation_rows_for_parity": len(val),
        "window": "Last 60 calendar days per city in the frozen validation split",
        "perturbations": {
            "fire_x5": "Fire counts and FRP times five",
            "wind_div3": "Wind speed divided by three",
        },
        "violation": f"Prediction decrease strictly greater than {DECREASE_TOLERANCE_AQI:g} AQI points",
        "preprocessing": {
            "ordered_feature_count": len(features),
            "feature_manifest_md5": mr.file_md5(feature_path),
            "scaler_md5": mr.file_md5(scaler_path),
            "train_md5_for_feature_medians": split_hashes["train"],
        },
        "versions": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=ROOT / "reports/staging/version-models")
    parser.add_argument("--use-cache", action="store_true", help="Use existing trusted downloads")
    args = parser.parse_args()
    comparison = mr.read_json(COMPARISON)
    rows = [row for row in comparison["versions"] if row["experiment"] == "aqi-versioned-models"]
    if not rows:
        parser.error("The comparison needs saved Option B version rows")
    load_dotenv(ROOT / ".env")
    report = evaluation(rows, args.cache_dir, None if args.use_cache else MlflowClient())
    atomic_write_json(OUTPUT, report)
    write_comparison(comparison["versions"], retrospective=report)
    print(f"Reproduced validation metrics and measured counterfactuals for {len(rows)} versions.")


if __name__ == "__main__":
    main()
