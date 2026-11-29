"""Tests for TreeSHAP explainability, /dashboard Playground, and scheduled monitoring workflow."""

from __future__ import annotations

from pathlib import Path

import yaml
from fastapi.testclient import TestClient

from src.service.app import app
from src.service.monitoring import monitor

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_predict_explain_returns_top_treeshap_drivers() -> None:
    monitor.reset()
    with TestClient(app) as client:
        # Default explain=False -> top_drivers omitted / None
        resp_default = client.post(
            "/predict",
            json={"city": "Delhi", "date": "2025-01-10", "aqi": 240.0},
        )
        assert resp_default.status_code == 200
        assert resp_default.json()["top_drivers"] is None

        # explain=True -> top 5 native LightGBM TreeSHAP drivers
        resp_explain = client.post(
            "/predict",
            json={
                "city": "Delhi",
                "date": "2025-01-11",
                "aqi": 260.0,
                "fire_count_500km": 80.0,
                "wind_speed_10m_mean": 4.5,
                "explain": True,
            },
        )
        assert resp_explain.status_code == 200
        body = resp_explain.json()
        drivers = body["top_drivers"]
        assert isinstance(drivers, list)
        assert len(drivers) == 5
        for d in drivers:
            assert set(d.keys()) == {"feature", "value", "contribution", "direction"}
            assert d["direction"] in ("up", "down")


def test_dashboard_includes_interactive_playground_and_physics_proof() -> None:
    with TestClient(app) as client:
        html = client.get("/dashboard").text
        assert "Interactive Live Forecast" in html
        assert "runLivePredict()" in html
        assert "runMonotonicityProof()" in html
        assert "submitLiveFeedback()" in html
        assert "TreeSHAP" in html


def test_scheduled_monitoring_workflow_is_valid_yaml() -> None:
    wf_path = REPO_ROOT / ".github/workflows/scheduled-monitoring.yml"
    wf = yaml.safe_load(wf_path.read_text(encoding="utf-8"))
    # PyYAML parses top-level key `on:` as boolean True
    triggers = wf.get("on") or wf.get(True)
    assert "schedule" in triggers
    assert "workflow_dispatch" in triggers
    assert "monitor-live-service" in wf["jobs"]
