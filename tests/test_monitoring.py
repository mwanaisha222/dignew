from __future__ import annotations

import importlib
import os
import re
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient


def _artifact_dir() -> Path:
    return Path(__file__).resolve().parents[1] / "artifacts" / "digams-amr-serving-bundle-v1"


def _load_metric_sum(metrics_text: str, metric_name: str) -> float:
    total = 0.0
    pattern = re.compile(rf"^{re.escape(metric_name)}(?:\{{[^}}]*\}})?\s+([0-9.eE+-]+)$")
    for line in metrics_text.splitlines():
        if line.startswith("#"):
            continue
        matched = pattern.match(line.strip())
        if matched:
            total += float(matched.group(1))
    return total


@pytest.fixture(scope="module")
def client() -> TestClient:
    artifact_dir = _artifact_dir()
    if not artifact_dir.exists():
        pytest.skip("Local serving bundle v1 artifacts are not available for tests.")

    os.environ["MODEL_SOURCE"] = "local"
    os.environ["DIGAMS_LOCAL_ARTIFACTS_DIR"] = str(artifact_dir)
    os.environ["DIGAMS_MODEL_VERSION"] = "test-local-v1"
    os.environ["DIGAMS_APPLICATION_VERSION"] = "test-app-v1"

    for module_name in [
        "apps.api_gateway.app.main",
        "apps.api_gateway.app.artifacts",
        "apps.api_gateway.app.config",
    ]:
        if module_name in sys.modules:
            del sys.modules[module_name]

    module = importlib.import_module("apps.api_gateway.app.main")

    def fake_recommend(patient_payload: dict) -> dict:
        return {
            "species": patient_payload["species"],
            "model_version": os.environ["DIGAMS_MODEL_VERSION"],
            "antibiotics_evaluated": 3,
            "recommendations": {
                "recommended": [
                    {
                        "antibiotic": "SyntheticDrugA",
                        "resistance_probability": 0.15,
                        "success_probability": 0.85,
                        "category": "Recommended",
                    }
                ],
                "moderate": [
                    {
                        "antibiotic": "SyntheticDrugB",
                        "resistance_probability": 0.45,
                        "success_probability": 0.55,
                        "category": "Use with Caution",
                    }
                ],
                "avoid": [
                    {
                        "antibiotic": "SyntheticDrugC",
                        "resistance_probability": 0.9,
                        "success_probability": 0.1,
                        "category": "Avoid",
                    }
                ],
            },
        }

    module.recommendation_service.recommend = fake_recommend

    test_client = TestClient(module.app)
    with test_client as ctx:
        yield ctx


def _valid_payload(client: TestClient) -> dict:
    options = client.get("/valid-options").json()
    year_min = options["year_range"]["min"]
    year_max = options["year_range"]["max"]
    return {
        "species": options["species"][0],
        "family": options["family"][0],
        "country": options["country"][0],
        "age_group": options["age_group"][0],
        "source": options["source"][0],
        "year": year_min if year_min <= year_max else year_max,
        "phenotype": options["phenotype"][0],
        "in_out_patient": "unknown",
    }


def test_metrics_endpoint_returns_200(client: TestClient) -> None:
    response = client.get("/metrics")
    assert response.status_code == 200


def test_expected_metrics_present(client: TestClient) -> None:
    metrics_text = client.get("/metrics").text
    expected = [
        "digams_http_requests_total",
        "digams_http_request_duration_seconds",
        "digams_predictions_total",
        "digams_prediction_duration_seconds",
        "digams_prediction_confidence",
        "digams_prediction_errors_total",
        "digams_governance_decisions_total",
        "digams_model_info",
        "digams_application_up",
        "digams_model_loaded",
    ]
    for metric_name in expected:
        assert metric_name in metrics_text


def test_liveness_endpoint(client: TestClient) -> None:
    response = client.get("/health/live")
    assert response.status_code == 200
    assert "X-Request-ID" in response.headers
    assert response.headers["X-Request-ID"]
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["application_version"] == "test-app-v1"
    assert "timestamp" in payload


def test_readiness_endpoint(client: TestClient) -> None:
    response = client.get("/health/ready")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ready"
    assert payload["model_loaded"] is True
    assert payload["model_version"] == "test-local-v1"
    assert payload["model_source"] == "local"


def test_successful_prediction_increments_counter(client: TestClient) -> None:
    before_metrics = client.get("/metrics").text
    before_total = _load_metric_sum(before_metrics, "digams_predictions_total")

    response = client.post("/recommend", json=_valid_payload(client))
    assert response.status_code == 200

    after_metrics = client.get("/metrics").text
    after_total = _load_metric_sum(after_metrics, "digams_predictions_total")
    assert after_total >= before_total + 1


def test_invalid_request_increments_error_counter(client: TestClient) -> None:
    before_metrics = client.get("/metrics").text
    before_total = _load_metric_sum(before_metrics, "digams_prediction_errors_total")

    payload = _valid_payload(client)
    payload["year"] = 9999
    payload["species"] = "synthetic-invalid-species"
    response = client.post("/recommend", json=payload)
    assert response.status_code == 422

    after_metrics = client.get("/metrics").text
    after_total = _load_metric_sum(after_metrics, "digams_prediction_errors_total")
    assert after_total >= before_total + 1


def test_normalized_routes_used(client: TestClient) -> None:
    client.get("/health/live")
    client.post("/recommend", json=_valid_payload(client))

    metrics_text = client.get("/metrics").text
    assert 'route="/recommend"' in metrics_text
    assert 'route="/health/live"' in metrics_text


def test_sensitive_data_not_in_metrics(client: TestClient) -> None:
    marker = "patient-secret-identifier-123"
    payload = _valid_payload(client)
    payload["species"] = marker
    client.post("/recommend", json=payload)

    metrics_text = client.get("/metrics").text
    assert marker not in metrics_text
