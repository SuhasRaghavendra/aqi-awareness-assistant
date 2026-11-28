from scripts.retraining_trigger import evaluate


def test_trigger_boundaries():
    summary = {
        "mae_alert_threshold": 19.85,
        "feature_drift": {"aqi": {"psi": 0.21, "window_size": 99}},
        "per_city_mae": {"Delhi": {"mae": 20, "observations": 6}},
        "prediction_drift": {"psi": 0.2},
        "total_predictions": 100,
        "out_of_range_predictions": 5,
    }
    assert not evaluate(summary)["retrain_recommended"]
    summary["feature_drift"]["aqi"]["window_size"] = 100
    summary["per_city_mae"]["Delhi"]["observations"] = 7
    summary["prediction_drift"]["psi"] = 0.201
    summary["out_of_range_predictions"] = 6
    assert all(evaluate(summary)["rules"].values())
