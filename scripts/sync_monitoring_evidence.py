"""Publish and verify the Milestone 3 evidence on the configured DagsHub project."""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit

from dotenv import load_dotenv
from mlflow.tracking import MlflowClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.utils.io import atomic_write_json  # noqa: E402

EXPERIMENT = "aqi-monitoring-experiments"
ARTIFACTS = {
    "controlled-drift": (
        "metrics/drift_experiment.json",
        "metrics/retraining_trigger_report.json",
        "metrics/staged_challenger_evaluation.json",
        "figures/monitoring/drift_degradation_experiment.png",
    ),
    "model-version-comparison": (
        "metrics/model_version_comparison.json",
        "metrics/run_comparison.csv",
        "metrics/retrospective_metamorphic.json",
        "figures/evaluation/model_version_comparison.png",
    ),
}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def downloaded_sha(client, run_id, name):
    with TemporaryDirectory() as folder:
        return sha256(Path(client.download_artifacts(run_id, name, folder)))


def sync_run(client, experiment, name, expected, metrics, verify_only):
    run = None
    present = set()
    for candidate in client.search_runs(
        [experiment], filter_string=f"tags.mlflow.runName = '{name}'"
    ):
        run_id = candidate.info.run_id
        existing = {item.path for item in client.list_artifacts(run_id) if not item.is_dir}
        known = existing.intersection(expected)
        if (not verify_only or known == set(expected)) and all(
            downloaded_sha(client, run_id, file) == expected[file][1] for file in known
        ):
            run, present = candidate, known
            break

    if run is None:
        if verify_only:
            raise RuntimeError(f"No matching complete hosted evidence run for {name}")
        run = client.create_run(experiment, run_name=name, tags={"milestone": "3"})

    run_id = run.info.run_id
    for file, (path, checksum) in expected.items():
        if file not in present:
            client.log_artifact(run_id, str(path))
        if downloaded_sha(client, run_id, file) != checksum:
            raise RuntimeError(f"Downloaded {file} differs from the local output")
    if not verify_only:
        for metric, value in metrics.items():
            if run.data.metrics.get(metric) != value:
                client.log_metric(run_id, metric, value)
    if not verify_only and run.info.status != "FINISHED":
        client.set_terminated(run_id)
    return run_id


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    load_dotenv(ROOT / ".env")
    uri = os.environ.get("MLFLOW_TRACKING_URI", "")
    parsed = urlsplit(uri)
    if (
        (parsed.scheme, parsed.hostname) != ("https", "dagshub.com")
        or not parsed.path.endswith(".mlflow")
        or any((parsed.username, parsed.password, parsed.query, parsed.fragment))
    ):
        parser.error("MLFLOW_TRACKING_URI must be a plain HTTPS DagsHub tracking URI")
    expected = {}
    for name, paths in ARTIFACTS.items():
        files = [ROOT / "reports" / path for path in paths]
        expected[name] = {file.name: (file, sha256(file)) for file in files}
    client = MlflowClient(tracking_uri=uri)
    hosted = client.get_experiment_by_name(EXPERIMENT)
    if not hosted and args.verify_only:
        parser.error(f"Hosted experiment {EXPERIMENT} is missing")
    experiment = hosted.experiment_id if hosted else client.create_experiment(EXPERIMENT)
    records = {}
    drift = json.loads(
        expected["controlled-drift"]["drift_experiment.json"][0].read_text(encoding="utf-8")
    )
    comparison = json.loads(
        expected["model-version-comparison"]["model_version_comparison.json"][0].read_text(
            encoding="utf-8"
        )
    )
    metrics = {
        "controlled-drift": {
            f"{name}_mae": row["summary"]["rolling_14d_mae"]
            for name, row in drift["regimes"].items()
        },
        "model-version-comparison": {
            "registry_versions": len(comparison["versions"]),
            "retrospective_versions": len(comparison["retrospective_metamorphic"]["versions"]),
        },
    }
    for name, files in expected.items():
        run = sync_run(client, experiment, name, files, metrics[name], args.verify_only)
        url = f"{uri.rstrip('/')}/#/experiments/{experiment}/runs/{run}"
        records[name] = {
            "run_id": run,
            "url": url,
            "artifact_sha256": {file: check for file, (_, check) in files.items()},
        }
        print(f"Verified {len(files)} hosted artifacts for {name}. {url}", flush=True)
    atomic_write_json(ROOT / "reports/metrics/hosted_monitoring_evidence.json", records)


if __name__ == "__main__":
    main()
