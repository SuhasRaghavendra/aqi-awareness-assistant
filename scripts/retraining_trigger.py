"""Evaluate the four retraining rules on a service snapshot or experiment report."""

import argparse
import json
import sys
from pathlib import Path
from urllib.request import urlopen

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils.io import atomic_write_text  # noqa: E402
from src.utils.logging_utils import log_audit_event  # noqa: E402


def evaluate(summary):
    threshold = summary["mae_alert_threshold"]
    features = [
        name
        for name, row in summary["feature_drift"].items()
        if row["window_size"] >= 100 and (row["psi"] or 0) > 0.2
    ]
    cities = [
        name
        for name, row in summary["per_city_mae"].items()
        if row["observations"] >= 7 and row["mae"] > threshold
    ]
    total = summary["total_predictions"]
    rate = summary["out_of_range_predictions"] / total if total else 0
    rules = {
        "T1": bool(features),
        "T2": (summary["prediction_drift"]["psi"] or 0) > 0.2,
        "T3": bool(cities),
        "T4": rate > 0.05,
    }
    return {
        "rules": rules,
        "retrain_recommended": any(rules.values()),
        "breached_features": features,
        "breached_cities": cities,
        "out_of_range_rate": rate,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", help="Summary URL, summary JSON, or experiment JSON")
    parser.add_argument("--execute-retrain", action="store_true")
    training = parser.add_mutually_exclusive_group()
    training.add_argument(
        "--training-data", type=Path, help="Updated, pre-validation training split"
    )
    training.add_argument("--training-variant", choices=("data-v3-recent-2020plus",))
    parser.add_argument("--tracking-uri", help="Optional SQLite staging registry URI")
    parser.add_argument(
        "--output", type=Path, default=Path("reports/metrics/retraining_trigger_report.json")
    )
    args = parser.parse_args()
    if args.source.startswith(("http://", "https://")):
        with urlopen(args.source, timeout=20) as response:
            document = json.load(response)
    else:
        document = json.loads(Path(args.source).read_text())
    snapshots = document.get("regimes")
    report = (
        {name: evaluate(regime["summary"]) for name, regime in snapshots.items()}
        if snapshots
        else evaluate(document)
    )
    decisions = report.values() if snapshots else (report,)
    if args.execute_retrain and any(item["retrain_recommended"] for item in decisions):
        if not (args.training_data or args.training_variant):
            parser.error("--execute-retrain requires --training-data or --training-variant")
        from scripts.stage_challenger import run_candidate

        log_audit_event(
            "retrain_triggered",
            reason="threshold_breach",
            breached_features=sorted(
                {key for item in decisions for key in item["breached_features"]}
            ),
            breached_cities=sorted({key for item in decisions for key in item["breached_cities"]}),
            recommended_action="evaluate monotone challenger in SQLite staging",
        )
        report["candidate"] = run_candidate(
            args.training_data.resolve() if args.training_data else None,
            args.tracking_uri,
            variant=args.training_variant,
        )
    payload = json.dumps(report, indent=2)
    if not args.output.exists() or args.output.read_text(encoding="utf-8") != payload:
        atomic_write_text(args.output, payload)
    print(json.dumps(report))


if __name__ == "__main__":
    main()
