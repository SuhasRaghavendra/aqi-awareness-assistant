"""Run the existing training, evaluation and packaging pipeline in a private staging tree."""

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import lightgbm  # noqa: F401
import pandas as pd
import yaml

from src.models import model_risk as mr
from src.models.final_eval import verify_split_hashes
from src.models.train import _mark_selected
from src.serving.bundle import AqiBundle

ROOT = Path(__file__).resolve().parents[1]


def run_candidate(training_path, tracking_uri, *, variant=None):
    if tracking_uri and not tracking_uri.startswith("sqlite:///"):
        raise ValueError("The rehearsal requires a local SQLite staging registry")
    hashes = verify_split_hashes(ROOT)
    original_path = ROOT / "data/processed/train.parquet"
    original = pd.read_parquet(original_path)
    val = pd.read_parquet(ROOT / "data/processed/val.parquet")
    manifest = mr.load_manifest(ROOT / "data/processed/feature_list.json")
    features = manifest["feature_names"]
    lineage = {
        "source_train_md5": hashes["train"],
        "retained_preprocessing": "frozen scaler and feature order",
    }
    if variant:
        from scripts.log_versioned_experiments import build_data_versions

        definition = build_data_versions(original, features, original_path)[variant]
        train = definition["df"]
        lineage.update(
            variant=variant,
            feature_matrix_md5=definition["md5"],
            description=definition["description"],
        )
    else:
        train = pd.read_parquet(training_path)
    dates = pd.to_datetime(train["date"])
    if train.empty or dates.isna().any() or dates.max() >= pd.to_datetime(val["date"]).min():
        raise ValueError("Training needs dated rows strictly before the frozen validation period")
    keys = ["city", "date"]
    if train.duplicated(keys).any():
        raise ValueError("Duplicate city/date rows in updated training split")
    if (
        train.sort_values(keys)
        .reset_index(drop=True)
        .equals(original.sort_values(keys).reset_index(drop=True))
    ):
        raise ValueError("Training observations are unchanged")
    parent = ROOT / "reports/staging"
    parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix="challenger-", dir=parent))
    for folder in ("src", "configs", "scripts", "data/processed"):
        shutil.copytree(ROOT / folder, stage / folder, ignore=shutil.ignore_patterns("__pycache__"))
    stage_train = stage / "data/processed/train.parquet"
    if variant:
        train.to_parquet(stage_train, index=False)
    else:
        shutil.copyfile(training_path, stage_train)
    digest = mr.file_md5(stage_train)
    lineage.update(
        parquet_md5=digest,
        rows=int(len(train)),
        source_rows=int(len(original)),
        first_observation=str(dates.min().date()),
        last_observation=str(dates.max().date()),
        scaler_md5=mr.file_md5(stage / "data/processed/scaler.joblib"),
        features_md5=mr.file_md5(stage / "data/processed/feature_list.json"),
    )
    params = yaml.safe_load((ROOT / "params.yaml").read_text(encoding="utf-8"))
    params["integrity"]["train_md5"] = digest
    (stage / "params.yaml").write_text(yaml.safe_dump(params))
    lock = yaml.safe_load((ROOT / "dvc.lock").read_text())
    for entry in lock["stages"].values():
        for output in entry.get("outs", []):
            if output["path"] == "data/processed/train.parquet":
                output.update(md5=digest, size=stage_train.stat().st_size)
    (stage / "dvc.lock").write_text(yaml.safe_dump(lock))
    database = (
        Path(tracking_uri.removeprefix("sqlite:///")) if tracking_uri else stage / "mlflow.db"
    )
    local_uri = "sqlite:///" + database.resolve().as_posix()
    env = dict(
        os.environ,
        PYTHONPATH=str(stage),
        MLFLOW_TRACKING_URI=local_uri,
        MLFLOW_REGISTRY_URI=local_uri,
    )

    def execute(*command):
        subprocess.run([sys.executable, *command], cwd=stage, env=env, check=True)

    execute("-m", "src.models.train", "--tracking-uri", local_uri)
    leaderboard_path = stage / "reports/metrics/val_metrics.json"
    leaderboard = mr.read_json(leaderboard_path)
    monotone = [entry for entry in leaderboard if entry.get("monotone_constraints")]
    if not monotone:
        raise RuntimeError("Staging training produced no monotone candidates")
    candidate = _mark_selected(monotone)
    for entry in leaderboard:
        if entry not in monotone and entry.get("selected"):
            entry["selected"] = False
    leaderboard_path.write_text(json.dumps(leaderboard, indent=2), encoding="utf-8")

    # Freeze the staged model choice on validation before the single holdout evaluation.
    incumbent = AqiBundle.load(ROOT / "artifacts/champion")
    challenger = mr.load_champion_artifact(stage)
    scaler = mr.load_scaler(stage / "data/processed/scaler.joblib")
    candidate_pred = mr.predict_regression(
        challenger.name, challenger.model, val, scaler, features, float(train["target_aqi"].max())
    )
    truth = val["target_aqi"].to_numpy(dtype=float)
    candidate_rmse = mr.regression_metrics(truth, candidate_pred)["rmse"]
    incumbent_rmse = mr.regression_metrics(truth, incumbent.predict(val))["rmse"]

    execute("scripts/final_test_eval.py", "--allow-new-candidate")
    execute("-m", "src.models.model_risk")
    risk = mr.read_json(stage / "reports/metrics/model_risk_card.json")
    gates = risk["gates"]
    gates["G5"]["value"]["p95_ms"] = mr.read_json(stage / "reports/metrics/latency.json")["p95_ms"]
    failed = [key for key, gate in gates.items() if gate["status"] != "pass"]
    result = {
        "stage": stage.relative_to(ROOT).as_posix(),
        "training_data": lineage,
        "model": challenger.name,
        "candidate_artifact_md5": mr.file_md5(challenger.path),
        "monotone_constraints": candidate["monotone_constraints"],
        "validation": {
            "rows": int(len(val)),
            "split_md5": hashes["val"],
            "incumbent_bundle_sha256": hashlib.sha256(
                (ROOT / "artifacts/champion/MANIFEST.json").read_bytes()
            ).hexdigest(),
            "incumbent_rmse": incumbent_rmse,
            "candidate_rmse": candidate_rmse,
            "candidate_minus_incumbent": candidate_rmse - incumbent_rmse,
            "selection_uses_forward_calibration": True,
        },
        "holdout": {"split_md5": hashes["test"], "rows": risk["test_counts"]["rows"]},
        "pre_registered_acceptance": candidate["pre_registered_acceptance"],
        "gates": gates,
        "failed_gates": failed,
        "outcome": (
            "rejected"
            if failed or not candidate["pre_registered_acceptance"]["passed"]
            else "accepted_for_staging"
        ),
        "registered": False,
        "promoted": False,
    }
    if result["outcome"] == "accepted_for_staging":
        execute("-m", "src.models.package_model")
        execute("-m", "src.models.register_model", "--tracking-uri", local_uri)
        result["registered"] = True
    return result
