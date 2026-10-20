from __future__ import annotations

from datetime import datetime, timezone

from fastapi import Request
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
from starlette.responses import Response


HTTP_REQUESTS_TOTAL = Counter(
    "digams_http_requests_total",
    "Total HTTP requests handled by DIGAMS API.",
    ["method", "route", "status_code"],
)

HTTP_REQUEST_DURATION_SECONDS = Histogram(
    "digams_http_request_duration_seconds",
    "HTTP request latency in seconds for DIGAMS API.",
    ["method", "route"],
)

PREDICTIONS_TOTAL = Counter(
    "digams_predictions_total",
    "Total DIGAMS prediction requests.",
    ["predicted_class", "model_version", "status"],
)

PREDICTION_DURATION_SECONDS = Histogram(
    "digams_prediction_duration_seconds",
    "Prediction execution latency in seconds.",
    ["model_version"],
)

PREDICTION_CONFIDENCE = Histogram(
    "digams_prediction_confidence",
    "Distribution of top recommendation confidence.",
    ["model_version"],
)

PREDICTION_ERRORS_TOTAL = Counter(
    "digams_prediction_errors_total",
    "Total prediction-related errors.",
    ["error_type", "route"],
)

GOVERNANCE_DECISIONS_TOTAL = Counter(
    "digams_governance_decisions_total",
    "Counts of governance decision outcomes.",
    ["decision", "model_version"],
)

MODEL_INFO = Gauge(
    "digams_model_info",
    "DIGAMS model metadata exposed as labels.",
    ["model_name", "model_version", "model_source", "artifact_alias"],
)

APPLICATION_UP = Gauge(
    "digams_application_up",
    "Application liveness indicator.",
)

MODEL_LOADED = Gauge(
    "digams_model_loaded",
    "Model load state indicator.",
)


APPLICATION_UP.set(1)


def utc_timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def normalized_route(request: Request) -> str:
    route = request.scope.get("route")
    if route is None:
        return "unmatched"

    path = getattr(route, "path", None)
    if path:
        return str(path)

    path_format = getattr(route, "path_format", None)
    if path_format:
        return str(path_format)

    return "unmatched"


def metrics_response() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
