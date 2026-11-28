"""Compare registered variants and optionally publish evidence to their source runs."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib.pyplot as plt
import mlflow
from dotenv import load_dotenv
from mlflow.tracking import MlflowClient

ROOT = Path(__file__).resolve().parents[1]
NAMES = (
    "Indian-AQI-Predictor",
    "AQI-Residual-LightGBM-Monotone",
    "AQI-XGBoost-Regressor",
    "AQI-Residual-Ridge",
)
LEGACY_TEST_EXPERIMENTS = {"aqi-regression-models", "aqi-classification-models"}
ARTIFACT_NAME = "model_metadata.json"
CHART_METRICS = (
    "val_mae",
    "val_rmse",
    "skill_score_vs_persistence",
    "metamorphic_violation_rate",
)


def registered_versions(client):
    versions = []
    page = client.search_model_versions()
    while True:
        versions.extend(page)
        if not page.token:
            return sorted(versions, key=lambda version: (version.name, int(version.version)))
        page = client.search_model_versions(page_token=page.token)


def metadata_rows(client, versions):
    experiments = {
        experiment.experiment_id: experiment.name for experiment in client.search_experiments()
    }
    dataset_ids = [key for key, name in experiments.items() if name == "aqi-data-versions"]
    windows = {}
    if dataset_ids:
        for run in client.search_runs(dataset_ids):
            params = run.data.params
            if all(params.get(key) for key in ("data_version", "data_md5", "train_window")):
                windows[(params["data_version"], params["data_md5"])] = params["train_window"]

    runs = {}
    for version in versions:
        if not version.run_id:
            raise ValueError(f"{version.name} v{version.version} has no MLflow source run")
        if version.run_id not in runs:
            runs[version.run_id] = client.get_run(version.run_id)
        run = runs[version.run_id]
        params, tags, metrics = run.data.params, run.data.tags, run.data.metrics
        experiment = experiments.get(run.info.experiment_id)
        data_version = params.get("data_version") or tags.get("dvc_data_version")
        data_md5 = params.get("data_md5") or tags.get("data_md5") or tags.get("split_train_md5")
        validation = {key: value for key, value in metrics.items() if key.startswith("val_")}
        test = {key: value for key, value in metrics.items() if key.startswith("test_")}
        if experiment in LEGACY_TEST_EXPERIMENTS:
            # register_all_models.py imported these metrics from test_metrics.json.
            test = dict(metrics)
        elif validation:
            for key in ("skill_score_vs_persistence", "metamorphic_violation_rate"):
                if key in metrics:
                    validation[key] = metrics[key]
        yield {
            "model_name": version.name,
            "registry_version": str(version.version),
            "run_id": run.info.run_id,
            "experiment": experiment,
            "variant": params.get("variant") or tags.get("model_variant"),
            "parameters": params,
            "metrics": metrics,
            "validation_metrics": validation,
            "test_metrics": test,
            "training_commit": tags.get("git_commit") or tags.get("mlflow.source.git.commit"),
            "data_version": data_version,
            "data_md5": data_md5,
            "training_window": params.get("train_window") or windows.get((data_version, data_md5)),
            "features_count": tags.get("features_count") or params.get("features_count"),
        }


def publish_and_verify_metadata(client, rows):
    by_run = defaultdict(list)
    for row in rows:
        by_run[row["run_id"]].append(row)

    published = 0
    for run_id, versions in by_run.items():
        metadata = dict(versions[0])
        if len(versions) > 1:
            metadata["registered_versions"] = [
                {"model_name": row["model_name"], "registry_version": row["registry_version"]}
                for row in versions
            ]
        missing = ARTIFACT_NAME not in {item.path for item in client.list_artifacts(run_id)}
        if missing:
            client.log_dict(run_id, metadata, ARTIFACT_NAME)
            published += 1
        with TemporaryDirectory() as directory:
            downloaded = Path(client.download_artifacts(run_id, ARTIFACT_NAME, directory))
            payload = json.loads(downloaded.read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or payload.get("run_id") != run_id:
            raise ValueError(f"Metadata does not identify its source run {run_id}")
        if missing and payload != metadata:
            raise ValueError(f"Published metadata differs from the source fields for run {run_id}")
        print(
            f"{'Published and verified' if missing else 'Verified existing'} metadata for {run_id}"
        )
    print(f"Published {published} missing artifacts and verified {len(by_run)} source runs.")


def write_comparison(rows, *, retrospective=None):
    directory = ROOT / "reports/metrics"
    report = directory / "model_version_comparison.json"
    leaderboard = json.loads((directory / "val_metrics.json").read_text(encoding="utf-8"))
    comparison = {"versions": rows, "leaderboard": leaderboard}
    retrospective_rates = {}
    if retrospective:
        source_ids = {row["run_id"] for row in rows}
        measurements = [row for row in retrospective["versions"] if row["run_id"] in source_ids]
        comparison["retrospective_metamorphic"] = {**retrospective, "versions": measurements}
        retrospective_rates = {
            f"{row['model_name']} v{row['registry_version']}": row["max_non_monotone_rate"]
            for row in measurements
        }
    report.write_text(json.dumps(comparison, indent=2, allow_nan=False), encoding="utf-8")
    chart = ROOT / "reports/figures/evaluation/model_version_comparison.png"
    chart.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(16, 10), constrained_layout=True)
    for ax, metric in zip(axes.flat, CHART_METRICS, strict=True):
        values = {
            f"{r['model_name']} v{r['registry_version']}": r["validation_metrics"][metric]
            for r in rows
            if metric in r["validation_metrics"]
        }
        if metric == "metamorphic_violation_rate" and retrospective_rates:
            values = retrospective_rates
            ax.set_title("Metamorphic violation rate (retrospective)")
            ax.axvline(0.05, color="grey", linestyle="--", label="5% tolerance")
            ax.legend(loc="lower right")
            ax.set_xlabel("Maximum of fire and wind violation rates")
        else:
            ax.set_title(metric)
        if values:
            ax.barh(list(values), list(values.values()))
        else:
            ax.text(0.5, 0.5, "No recorded measurements", ha="center")
    fig.savefig(chart, dpi=160)
    plt.close(fig)
    print(f"Wrote comparison JSON and chart for {len(rows)} registered versions.")
    return report, chart


def main():
    load_dotenv(ROOT / ".env")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--publish-metadata", action="store_true")
    parser.add_argument("--log-mlflow", action="store_true")
    args = parser.parse_args()
    client = MlflowClient()
    versions = registered_versions(client)
    comparison = [version for version in versions if version.name in NAMES]
    if not comparison:
        parser.error("The configured MLflow registry has no model versions to compare")
    rows = list(metadata_rows(client, versions if args.publish_metadata else comparison))
    retrospective_path = ROOT / "reports/metrics/retrospective_metamorphic.json"
    retrospective = (
        json.loads(retrospective_path.read_text(encoding="utf-8"))
        if retrospective_path.exists()
        else None
    )
    report, chart = write_comparison(
        [row for row in rows if row["model_name"] in NAMES], retrospective=retrospective
    )
    if args.publish_metadata:
        publish_and_verify_metadata(client, rows)
    if args.log_mlflow:
        mlflow.set_experiment("aqi-monitoring-experiments")
        with mlflow.start_run(run_name="model-version-comparison"):
            for path in (report, chart):
                mlflow.log_artifact(str(path))


if __name__ == "__main__":
    main()
