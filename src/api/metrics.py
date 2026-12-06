"""Custom Prometheus metrics for the churn API."""

from prometheus_client import Counter, Histogram, Gauge

PREDICTIONS_TOTAL = Counter(
    "churn_predictions_total",
    "Total churn predictions served",
    ["model"],
)

CHURN_PROBABILITY = Histogram(
    "churn_probability",
    "Distribution of the returned churn probabilities",
    buckets=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
)

# Latency metrics
REQUEST_LATENCY = Histogram(
    "churn_api_request_latency_seconds",
    "Churn API request latency in seconds",
    ["endpoint"],
    buckets=[0.001, 0.005, 0.01, 0.025, 0.05, 0.075, 0.1, 0.25, 0.5, 0.75, 1.0, 2.5, 5.0, 7.5, 10.0],
)

PREDICTION_LATENCY = Histogram(
    "churn_prediction_latency_seconds",
    "Time spent making predictions in seconds",
    ["model"],
    buckets=[0.001, 0.005, 0.01, 0.025, 0.05, 0.075, 0.1, 0.25, 0.5, 0.75, 1.0],
)

# Error metrics
REQUESTS_TOTAL = Counter(
    "churn_api_requests_total",
    "Total requests to the churn API",
    ["endpoint", "method", "status"],
)

REQUEST_ERRORS_TOTAL = Counter(
    "churn_api_request_errors_total",
    "Total API request errors",
    ["endpoint", "error_type"],
)

PREDICTION_ERRORS_TOTAL = Counter(
    "churn_prediction_errors_total",
    "Total errors during predictions",
    ["model", "error_type"],
)

# Model status metric
MODEL_LOADED = Gauge(
    "churn_model_loaded",
    "Whether the model loaded successfully (1 = loaded, 0 = not loaded)",
    ["model_name"],
)

MODEL_LOAD_TIME = Gauge(
    "churn_model_load_time_seconds",
    "Time spent loading the model in seconds",
    ["model_name"],
)

# Prediction confidence metric
PREDICTION_CONFIDENCE = Gauge(
    "churn_prediction_confidence",
    "Average confidence (probability) of the latest predictions",
    ["model"],
)
