"""FastAPI: batch inference API for churn prediction."""

import time

import os

from fastapi import FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import JSONResponse
from prometheus_fastapi_instrumentator import Instrumentator

from src.api.metrics import (
    CHURN_PROBABILITY,
    MODEL_LOADED,
    PREDICTION_CONFIDENCE,
    PREDICTION_ERRORS_TOTAL,
    PREDICTION_LATENCY,
    PREDICTIONS_TOTAL,
    REQUEST_ERRORS_TOTAL,
    REQUEST_LATENCY,
    REQUESTS_TOTAL,
)
from src.api.model_info import build_model_info
from src.api.monitoring import get_drift_monitor, reset_drift_monitor
from src.api.predictor import get_predictor, reset_predictor
from src.models import registry
from src.monitoring.drift import compute_drift
from src.api.schemas import (
    BatchPredictRequest,
    BatchPredictResponse,
    DriftStatusResponse,
    HealthResponse,
)
from src.utils.logging_config import get_logger

logger = get_logger(__name__)

app = FastAPI(
    title="Churn Prediction API",
    description="Batch inference API for telecom customer churn prediction.",  # noqa: E501
    version="1.0.0",
)

Instrumentator().instrument(app).expose(app)


@app.middleware("http")
async def latency_middleware(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    latency_s = time.perf_counter() - start
    
    # Request latency metric
    REQUEST_LATENCY.labels(endpoint=request.url.path).observe(latency_s)
    
    # Total requests metric
    REQUESTS_TOTAL.labels(
        endpoint=request.url.path,
        method=request.method,
        status=response.status_code,
    ).inc()
    
    logger.info(
        "%s %s -> %d  latency=%.1fms",
        request.method,
        request.url.path,
        response.status_code,
        latency_s * 1000,
    )
    response.headers["X-Latency-Ms"] = f"{latency_s * 1000:.1f}"
    return response


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    error_type = type(exc).__name__
    
    # Error metric
    REQUEST_ERRORS_TOTAL.labels(
        endpoint=request.url.path,
        error_type=error_type,
    ).inc()
    
    logger.error("Unhandled error at %s: %s", request.url.path, exc, exc_info=True)
    return JSONResponse(
        status_code=500, content={"detail": "Internal server error."}
    )


@app.get("/health", response_model=HealthResponse, tags=["Health"])
def health():
    """Check that the API and the model are available."""
    predictor = get_predictor()
    
    # Loaded-model status metric
    MODEL_LOADED.labels(model_name=predictor.model_name).set(1)
    
    return HealthResponse(
        status="ok",
        model=predictor.model_name,
        model_version=getattr(predictor, "model_version", None),
        model_path=predictor.model_path,
        model_uri=predictor.model_uri,
        threshold=predictor.threshold,
    )


@app.get("/model/info", tags=["Health"])
def model_info():
    """
    What is served and how it was built: inputs, hyperparameters, cross-validation metrics
    from the Optuna study, the ROI threshold optimisation and the drift reference.
    """
    predictor = get_predictor()
    return build_model_info(predictor.settings)


@app.post("/predict", response_model=BatchPredictResponse, tags=["Predict"])
def predict_batch(
    body: BatchPredictRequest,
    track: bool = Query(
        True,
        description="Feed this batch to drift monitoring. Set false for what-if or test "
        "scenarios that are not real customers.",
    ),
):
    """
    Batch churn prediction.

    Takes a list of customer records and returns the churn probability
    and churn label for each one.
    """
    predictor = get_predictor()
    logger.info("Received batch request with %d records.", len(body.records))
    
    start_time = time.perf_counter()
    try:
        predictions = predictor.predict_batch(body.records)
        prediction_latency = time.perf_counter() - start_time
        
        # Prediction latency metric
        PREDICTION_LATENCY.labels(model=predictor.model_name).observe(prediction_latency)
        
        # Prediction count metric
        PREDICTIONS_TOTAL.labels(model=predictor.model_name).inc(len(predictions))
        
        # Collect probabilities for the metrics
        probabilities = []
        for pred in predictions:
            CHURN_PROBABILITY.observe(pred.churn_probability)
            probabilities.append(pred.churn_probability)
        
        # Average confidence metric
        if probabilities:
            avg_confidence = sum(probabilities) / len(probabilities)
            PREDICTION_CONFIDENCE.labels(model=predictor.model_name).set(avg_confidence)
        
    except Exception as e:
        # Prediction error metric
        PREDICTION_ERRORS_TOTAL.labels(
            model=predictor.model_name,
            error_type=type(e).__name__,
        ).inc()
        raise
    
    if track:
        _observe_drift(predictor, body.records, probabilities)

    return BatchPredictResponse(
        model=predictor.model_name,
        model_version=getattr(predictor, "model_version", None),
        threshold=predictor.threshold,
        n_records=len(body.records),
        predictions=predictions,
    )


def _observe_drift(predictor, records, probabilities) -> None:
    """Feed scored records to the drift monitor; never fail the request."""
    try:
        monitor = get_drift_monitor()
        if monitor.enabled:
            monitor.observe(predictor.records_to_frame(records), probabilities)
    except Exception:  # noqa: BLE001 - monitoring must not break predictions
        logger.exception("Could not record the batch for drift monitoring")


@app.get("/monitoring/drift", response_model=DriftStatusResponse, tags=["Monitoring"])
def drift_status(
    refresh: bool = Query(False, description="Recompute drift on the current window now."),
):
    """
    Latest data-drift check for the records scored by this API instance.

    Inputs and probabilities are compared with the training reference profile using PSI
    (and chi-square for categorical inputs) over a rolling window of recent records.
    """
    monitor = get_drift_monitor()
    report = monitor.check() if (refresh and monitor.enabled) else monitor.last_report
    return DriftStatusResponse(
        enabled=monitor.enabled,
        window_records=monitor.window_count,
        report=report,
    )


@app.post("/monitoring/drift/check", response_model=DriftStatusResponse, tags=["Monitoring"])
def drift_check_batch(body: BatchPredictRequest):
    """
    Drift check for a given batch of customers, without adding it to the live window.

    Scores the batch and compares its inputs and probabilities with the training reference
    profile. Batches below `min_samples` rows report `insufficient_data`.
    """
    monitor = get_drift_monitor()
    if not monitor.enabled:
        return DriftStatusResponse(enabled=False, window_records=0, report=None)

    predictor = get_predictor()
    predictions = predictor.predict_batch(body.records)
    report = compute_drift(
        monitor.profile,
        predictor.records_to_frame(body.records),
        [prediction.churn_probability for prediction in predictions],
        monitor.thresholds,
    )
    return DriftStatusResponse(
        enabled=True,
        window_records=monitor.window_count,
        report=report,
    )


# ---------------------------------------------------------------------------
# Model versions (MLflow Model Registry)
# ---------------------------------------------------------------------------


def require_admin(token: str | None) -> None:
    """Version changes need X-Admin-Token when API_ADMIN_TOKEN is set (open in local dev)."""
    expected = os.environ.get("API_ADMIN_TOKEN")
    if expected and token != expected:
        raise HTTPException(status_code=401, detail="Missing or wrong X-Admin-Token.")


def _reload() -> dict:
    reset_predictor()
    reset_drift_monitor()
    predictor = get_predictor()
    MODEL_LOADED.labels(model_name=predictor.model_name).set(1)
    return {
        "model": predictor.model_name,
        "model_version": getattr(predictor, "model_version", None),
        "threshold": predictor.threshold,
    }


def _registry_call(action, *args):
    try:
        return action(*args)
    except registry.RegistryError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001 - registry unreachable or misconfigured
        logger.exception("Model registry call failed")
        raise HTTPException(status_code=503, detail=f"Model registry unavailable: {exc}") from exc


@app.get("/models", tags=["Models"])
def list_models():
    """Registered versions, newest first, with aliases (champion, challenger, previous)."""
    state = _registry_call(registry.list_versions)
    state["serving"] = getattr(get_predictor(), "model_version", None)
    return state


@app.post("/model/reload", tags=["Models"])
def reload_model(x_admin_token: str | None = Header(None)):
    """Load models/production again (after `make promote` or `make train --promote`)."""
    require_admin(x_admin_token)
    return _reload()


@app.post("/models/{version}/promote", tags=["Models"])
def promote_model(version: str, x_admin_token: str | None = Header(None)):
    """Serve a registered version: copy it into models/production, move `champion`, reload."""
    require_admin(x_admin_token)
    result = _registry_call(registry.promote, version)
    return {**_reload(), "previous": result["previous"]}


@app.post("/models/rollback", tags=["Models"])
def rollback_model(x_admin_token: str | None = Header(None)):
    """Serve the previous champion again."""
    require_admin(x_admin_token)
    result = _registry_call(registry.rollback)
    return {**_reload(), "previous": result["previous"]}
