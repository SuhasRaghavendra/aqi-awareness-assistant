"""Shared fire and wind counterfactuals for AQI regression evaluation."""

from collections.abc import Callable

import numpy as np
import pandas as pd

from src.features.serving_features import build_feature_frame

DECREASE_TOLERANCE_AQI = 2.0


def prepare_validation_panels(val_df, feature_names, params, train_medians):
    """Rebuild a common baseline and two shifts on each city's last 60 calendar days."""
    frame = val_df.copy()
    frame["date"] = pd.to_datetime(frame["date"])
    last = frame.groupby("city")["date"].transform("max")
    sample = frame[frame["date"] >= last - pd.Timedelta(days=59)].copy()
    fires = sample.assign(
        fire_count_500km=sample["fire_count_500km"] * 5.0,
        fire_frp_sum_500km=sample["fire_frp_sum_500km"] * 5.0,
    )
    wind = sample.assign(wind_speed_10m_mean=sample["wind_speed_10m_mean"] / 3.0)
    return {
        name: build_feature_frame(panel, feature_names, params, train_medians)
        for name, panel in (("baseline", sample), ("fire_x5", fires), ("wind_div3", wind))
    }


def measure_violations(
    predict: Callable[[pd.DataFrame], np.ndarray], panels: dict[str, pd.DataFrame]
) -> dict:
    """Count decreases greater than two AQI points in either counterfactual."""
    baseline = predict(panels["baseline"])
    checks = {}
    for name in ("fire_x5", "wind_div3"):
        delta = predict(panels[name]) - baseline
        checks[name] = {
            "mean_delta": round(float(delta.mean()), 4),
            "non_monotone_rate": round(float(np.mean(delta < -DECREASE_TOLERANCE_AQI)), 4),
        }
    max_rate = max(check["non_monotone_rate"] for check in checks.values())
    min_mean = min(check["mean_delta"] for check in checks.values())
    return {
        "passed": bool(max_rate <= 0.05 and min_mean >= 0.0),
        "tolerance": 0.05,
        "rows": int(len(baseline)),
        "checks": checks,
        "max_non_monotone_rate": max_rate,
        "min_mean_delta": min_mean,
    }
