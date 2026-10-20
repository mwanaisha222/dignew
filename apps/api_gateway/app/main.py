import time
import uuid

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from engine.valid_values import (
    MAX_YEAR,
    MIN_YEAR,
    VALID_AGE_GROUP,
    VALID_COUNTRY,
    VALID_FAMILY,
    VALID_PHENOTYPE,
    VALID_SOURCE,
)

from .artifacts import load_artifacts
from .config import settings
from .logging_utils import configure_logging
from .monitoring import (
    APPLICATION_UP,
    GOVERNANCE_DECISIONS_TOTAL,
    HTTP_REQUEST_DURATION_SECONDS,
    HTTP_REQUESTS_TOTAL,
    MODEL_INFO,
    MODEL_LOADED,
    PREDICTION_CONFIDENCE,
    PREDICTION_DURATION_SECONDS,
    PREDICTION_ERRORS_TOTAL,
    PREDICTIONS_TOTAL,
    metrics_response,
    normalized_route,
    utc_timestamp,
)
from .schemas import build_patient_input_model
from .services import RecommendationService

logger = configure_logging()
artifacts = load_artifacts()
recommendation_service = RecommendationService.from_artifacts(artifacts, settings)
PatientInput = build_patient_input_model(artifacts.valid_species)

app = FastAPI(title=settings.app_title)


def _prediction_outcome_label(response: dict) -> str:
    recommendations = response.get("recommendations", {})
    if recommendations.get("recommended"):
        return "recommended"
    if recommendations.get("moderate"):
        return "use_with_caution"
    return "avoid"


def _top_confidence(response: dict) -> float:
    recommendations = response.get("recommendations", {})
    max_confidence = 0.0
    for decision in ("recommended", "moderate", "avoid"):
        for item in recommendations.get(decision, []):
            confidence = item.get("success_probability")
            if isinstance(confidence, (float, int)):
                max_confidence = max(max_confidence, float(confidence))
    return max_confidence


@app.middleware("http")
async def request_context_and_metrics(request: Request, call_next):
    request_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
    request.state.request_id = request_id
    request.state.model_version = settings.model_version
    request.state.prediction_status = "not_applicable"
    request.state.governance_applied = False
    request.state.error_category = "none"

    start = time.perf_counter()
    status_code = 500

    try:
        response = await call_next(request)
        status_code = response.status_code
    except Exception:
        request.state.error_category = "internal_error"
        route = normalized_route(request)
        HTTP_REQUEST_DURATION_SECONDS.labels(method=request.method, route=route).observe(
            time.perf_counter() - start
        )
        HTTP_REQUESTS_TOTAL.labels(
            method=request.method,
            route=route,
            status_code=str(status_code),
        ).inc()
        raise

    route = normalized_route(request)
    elapsed = time.perf_counter() - start
    HTTP_REQUEST_DURATION_SECONDS.labels(method=request.method, route=route).observe(elapsed)
    HTTP_REQUESTS_TOTAL.labels(
        method=request.method,
        route=route,
        status_code=str(status_code),
    ).inc()

    response.headers["X-Request-ID"] = request_id

    logger.info(
        "request_complete",
        extra={
            "event_data": {
                "request_id": request_id,
                "method": request.method,
                "route": route,
                "status_code": status_code,
                "latency_ms": round(elapsed * 1000, 2),
                "model_version": request.state.model_version,
                "prediction_status": request.state.prediction_status,
                "governance_applied": bool(request.state.governance_applied),
                "error_category": request.state.error_category,
            }
        },
    )

    return response


@app.on_event("startup")
def log_startup() -> None:
    APPLICATION_UP.set(1)
    MODEL_LOADED.set(1)
    MODEL_INFO.labels(
        model_name="lightgbm",
        model_version=settings.model_version,
        model_source=settings.model_source,
        artifact_alias=settings.wandb_model_alias,
    ).set(1)
    logger.info(
        "startup_complete",
        extra={
            "event_data": {
                "request_id": "startup",
                "method": "SYSTEM",
                "route": "startup",
                "status_code": 200,
                "latency_ms": 0.0,
                "model_version": settings.model_version,
                "prediction_status": "not_applicable",
                "governance_applied": False,
                "error_category": "none",
            }
        },
    )


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(
    request: Request, exc: RequestValidationError
) -> JSONResponse:
    """Return human-readable validation errors."""
    field_errors = {}
    for err in exc.errors():
        loc = err.get("loc", ())
        field = loc[-1] if loc else "unknown"
        msg = err.get("msg", "Invalid value")
        if msg.startswith("Value error, "):
            msg = msg[len("Value error, ") :]
        field_errors[str(field)] = msg

    summary = "; ".join(f"{field}: {message}" for field, message in field_errors.items())
    route = normalized_route(request)
    request.state.prediction_status = "validation_error"
    request.state.error_category = "validation_error"
    PREDICTION_ERRORS_TOTAL.labels(error_type="validation_error", route=route).inc()

    logger.warning(
        "request_validation_failed",
        extra={
            "event_data": {
                "request_id": getattr(request.state, "request_id", "unknown"),
                "method": request.method,
                "route": route,
                "status_code": 422,
                "latency_ms": 0.0,
                "model_version": settings.model_version,
                "prediction_status": "validation_error",
                "governance_applied": False,
                "error_category": "validation_error",
            }
        },
    )

    return JSONResponse(
        status_code=422,
        content={
            "error": f"Invalid input: {summary}",
            "field_errors": field_errors,
        },
    )


@app.post("/recommend")
def recommend_antibiotics(request: Request, patient: PatientInput) -> dict:
    start = time.perf_counter()
    patient_payload = patient.model_dump()
    try:
        response = recommendation_service.recommend(patient_payload)
    except Exception as exc:
        route = normalized_route(request)
        request.state.prediction_status = "error"
        request.state.error_category = "prediction_error"
        PREDICTION_ERRORS_TOTAL.labels(error_type=type(exc).__name__, route=route).inc()
        raise

    duration_seconds = time.perf_counter() - start
    model_version = response.get("model_version", settings.model_version)
    predicted_class = _prediction_outcome_label(response)
    confidence = _top_confidence(response)

    PREDICTIONS_TOTAL.labels(
        predicted_class=predicted_class,
        model_version=model_version,
        status="success",
    ).inc()
    PREDICTION_DURATION_SECONDS.labels(model_version=model_version).observe(duration_seconds)
    PREDICTION_CONFIDENCE.labels(model_version=model_version).observe(confidence)

    recommendations = response.get("recommendations", {})
    for decision, items in recommendations.items():
        GOVERNANCE_DECISIONS_TOTAL.labels(
            decision=decision,
            model_version=model_version,
        ).inc(len(items))

    request.state.model_version = model_version
    request.state.prediction_status = "success"
    request.state.governance_applied = True

    logger.info(
        "recommendation_completed",
        extra={
            "event_data": {
                "request_id": getattr(request.state, "request_id", "unknown"),
                "method": request.method,
                "route": normalized_route(request),
                "status_code": 200,
                "latency_ms": round(duration_seconds * 1000, 2),
                "model_version": model_version,
                "prediction_status": "success",
                "governance_applied": True,
                "error_category": "none",
            }
        },
    )
    return response


@app.get("/metrics")
def get_metrics():
    return metrics_response()


@app.get("/health/live")
def health_live() -> dict:
    return {
        "status": "ok",
        "service": settings.app_title,
        "application_version": settings.application_version,
        "timestamp": utc_timestamp(),
    }


@app.get("/health/ready")
def health_ready() -> dict:
    loaded = MODEL_LOADED.collect()[0].samples[0].value == 1.0
    return {
        "status": "ready" if loaded else "not_ready",
        "model_loaded": bool(loaded),
        "model_version": settings.model_version,
        "model_source": settings.model_source,
        "timestamp": utc_timestamp(),
    }


@app.get("/valid-options")
def get_valid_options() -> dict:
    """Return all valid dropdown values so the frontend can populate selects."""
    return {
        "species": sorted(artifacts.valid_species),
        "family": VALID_FAMILY,
        "country": VALID_COUNTRY,
        "age_group": VALID_AGE_GROUP,
        "source": VALID_SOURCE,
        "phenotype": VALID_PHENOTYPE,
        "year_range": {"min": MIN_YEAR, "max": MAX_YEAR},
    }
