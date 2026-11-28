"""Replay three independent validation scenarios through the production monitor."""

import argparse
import json
import os
import sys
from pathlib import Path

import lightgbm  # noqa: F401
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.retraining_trigger import evaluate  # noqa: E402
from src.service.monitoring import (  # noqa: E402
    DEFAULT_MAE_ALERT_MULTIPLIER,
    DEFAULT_PSI_AMBER_THRESHOLD,
    DEFAULT_PSI_WARN_THRESHOLD,
    DEFAULT_VAL_MAE,
    MONITORED_FEATURES,
    ServiceMonitor,
)
from src.service.predictor import reference_range_warnings  # noqa: E402
from src.serving.bundle import AqiBundle  # noqa: E402


def replay(frame, bundle, regime, val_mae):
    frame = frame.copy()
    if regime == "covariate":
        frame["aqi"] += 110
        frame["wind_speed_10m_mean"] /= 2.5
        for feature in ("fire_count_500km", "fire_frp_sum_500km"):
            frame[feature] *= 4
    predictions = bundle.predict(frame)
    monitor = ServiceMonitor(val_mae_baseline=val_mae)
    monitor.configure(bundle.reference_stats)
    trajectory = []
    first_alert = {}
    for index, (row, prediction) in enumerate(
        zip(frame.to_dict("records"), predictions, strict=True), 1
    ):
        day = pd.Timestamp(row["date"])
        target = (day + pd.Timedelta(days=1)).date().isoformat()
        _, fields = reference_range_warnings(row, bundle.reference_stats)
        monitor.observe(
            row, row["city"], day.date().isoformat(), target, prediction, out_of_range_fields=fields
        )
        actual = prediction + 28 + index % 8 if regime == "concept" else row["target_aqi"]
        monitor.observe_actual(row["city"], target, actual)
        snapshot = monitor.summary()
        for rule, breached in evaluate(snapshot)["rules"].items():
            if breached:
                first_alert.setdefault(rule, index)
        trajectory.append(
            {
                "request": index,
                "prediction": float(prediction),
                "actual": float(actual),
                "mae": snapshot["rolling_14d_mae"],
                "psi": {key: value["psi"] for key, value in snapshot["feature_drift"].items()},
            }
        )
    return {"trajectory": trajectory, "first_alert": first_alert, "summary": monitor.summary()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log-mlflow", action="store_true")
    args = parser.parse_args()
    os.environ["PREDICTION_LOG_PATH"] = ""
    champion = ROOT / "artifacts/champion"
    bundle = AqiBundle.load(champion)
    val_mae = float(bundle.manifest["model"].get("val_metrics", {}).get("mae") or DEFAULT_VAL_MAE)
    frame = pd.read_parquet(ROOT / "data/processed/val.parquet").sort_values(["date", "city"])
    sample = frame.head(200)
    regimes = {
        name: replay(sample, bundle, name, val_mae) for name in ("baseline", "covariate", "concept")
    }
    report = ROOT / "reports/metrics/drift_experiment.json"
    sample_info = {
        "source": "data/processed/val.parquet",
        "rows_per_regime": len(sample),
        "first_observation": str(pd.Timestamp(sample["date"].min()).date()),
        "last_observation": str(pd.Timestamp(sample["date"].max()).date()),
        "baseline_validation_mae": val_mae,
    }
    report.write_text(
        json.dumps({"sample": sample_info, "regimes": regimes}, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    fig, axes = plt.subplots(3, 1, figsize=(12, 10), constrained_layout=True)
    combined = regimes["baseline"]["trajectory"] + regimes["covariate"]["trajectory"]
    for feature in MONITORED_FEATURES:
        axes[0].plot(
            range(1, len(combined) + 1), [row["psi"][feature] for row in combined], label=feature
        )
    for limit in (DEFAULT_PSI_AMBER_THRESHOLD, DEFAULT_PSI_WARN_THRESHOLD):
        axes[0].axhline(limit, linestyle="--", color="grey")
    axes[0].axvline(len(sample) + 0.5, linestyle=":", color="grey")
    axes[0].set_title("Feature PSI: baseline followed by covariate shift with a fresh monitor")
    for name, regime in regimes.items():
        trajectory = regime["trajectory"]
        axes[1].plot(
            [row["request"] for row in trajectory], [row["mae"] for row in trajectory], label=name
        )
    for limit in (val_mae, val_mae * DEFAULT_MAE_ALERT_MULTIPLIER):
        axes[1].axhline(limit, linestyle="--", color="grey")
    axes[1].set_title("Realized rolling MAE by regime")
    concept = regimes["concept"]["trajectory"]
    for field in ("prediction", "actual"):
        axes[2].plot(
            [row["request"] for row in concept], [row[field] for row in concept], label=field
        )
    axes[2].set_title("Concept drift: predicted and simulated realized AQI")
    for axis in axes:
        axis.legend()
        axis.set_xlabel("Request index")
    figure = ROOT / "reports/figures/monitoring/drift_degradation_experiment.png"
    figure.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(figure, dpi=160)
    plt.close(fig)
    if args.log_mlflow:
        import mlflow

        mlflow.set_experiment("aqi-monitoring-experiments")
        with mlflow.start_run(run_name="controlled-drift"):
            mlflow.log_artifact(str(report))
            mlflow.log_artifact(str(figure))
            for name, regime in regimes.items():
                mlflow.log_metric(f"{name}_mae", regime["summary"]["rolling_14d_mae"])


if __name__ == "__main__":
    main()
