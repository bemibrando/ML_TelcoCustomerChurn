"""FastAPI: batch inference API for churn prediction."""

import time

from fastapi import FastAPI, Request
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
from src.api.predictor import get_predictor
from src.api.schemas import BatchPredictRequest, BatchPredictResponse, HealthResponse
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
        model_path=predictor.model_path,
        model_uri=predictor.model_uri,
        threshold=predictor.threshold,
    )


@app.post("/predict", response_model=BatchPredictResponse, tags=["Predict"])
def predict_batch(body: BatchPredictRequest):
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
    
    return BatchPredictResponse(
        model=predictor.model_name,
        threshold=predictor.threshold,
        n_records=len(body.records),
        predictions=predictions,
    )
