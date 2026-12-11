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

# ---------------------------------------------------------------------------
# Drift metrics (src/monitoring/live.py), computed on a rolling window of the
# latest scored records against the training reference profile.
# ---------------------------------------------------------------------------

FEATURE_PSI = Gauge(
    "churn_feature_psi",
    "Population stability index of each input feature vs. the training reference",
    ["feature"],
)

PREDICTION_PSI = Gauge(
    "churn_prediction_psi",
    "Population stability index of the predicted probabilities vs. the training reference",
)

DRIFT_SHARE = Gauge(
    "churn_drift_share",
    "Share of input features whose PSI is at or above the drift threshold",
)

DATASET_DRIFT = Gauge(
    "churn_dataset_drift",
    "Whether the latest drift check flagged dataset drift (1 = drift, 0 = no drift)",
)

DRIFT_STATUS = Gauge(
    "churn_drift_status",
    "Latest drift status (-1 = insufficient data, 0 = ok, 1 = warning, 2 = drift)",
)

DRIFT_WINDOW_SIZE = Gauge(
    "churn_drift_window_records",
    "Number of records in the window used by the latest drift check",
)

DRIFT_CHECKS_TOTAL = Counter(
    "churn_drift_checks_total",
    "Drift checks run by the API, by resulting status",
    ["status"],
)

DRIFT_METRICS = {
    "feature_psi": FEATURE_PSI,
    "prediction_psi": PREDICTION_PSI,
    "drift_share": DRIFT_SHARE,
    "dataset_drift": DATASET_DRIFT,
    "drift_status": DRIFT_STATUS,
    "window_size": DRIFT_WINDOW_SIZE,
    "checks_total": DRIFT_CHECKS_TOTAL,
}
