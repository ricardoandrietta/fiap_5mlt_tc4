"""
Prometheus Metrics

Defines all Prometheus metrics for the API.
"""

from prometheus_client import Counter, Gauge, Histogram

# ============================================================================
# HTTP Request Metrics
# ============================================================================

REQUEST_COUNT = Counter(
    "http_requests_total",
    "Total number of HTTP requests",
    ["method", "path", "status_code"],
)

REQUEST_LATENCY = Histogram(
    "http_request_duration_seconds",
    "HTTP request latency in seconds",
    ["method", "path"],
)

# ============================================================================
# Prediction Metrics
# ============================================================================

PREDICTION_COUNT = Counter(
    "predictions_total",
    "Total number of predictions made",
)

PREDICTION_LATENCY = Histogram(
    "prediction_duration_seconds",
    "Prediction latency in seconds",
)

MODEL_LOADED = Gauge(
    "model_loaded",
    "Whether the model is loaded (1) or not (0)",
)

# ============================================================================
# Training Metrics
# ============================================================================

TRAINING_COUNT = Counter(
    "training_jobs_total",
    "Total number of training jobs initiated",
)

TRAINING_DURATION = Histogram(
    "training_duration_seconds",
    "Training job duration in seconds",
)

TRAINING_SUCCESS_COUNT = Counter(
    "training_success_total",
    "Total number of successful training jobs",
)

TRAINING_FAILURE_COUNT = Counter(
    "training_failure_total",
    "Total number of failed training jobs",
)

# ============================================================================
# Model Evaluation Metrics
# ============================================================================

MODEL_MAE = Gauge(
    "model_mae",
    "Mean Absolute Error of the trained model",
)

MODEL_RMSE = Gauge(
    "model_rmse",
    "Root Mean Square Error of the trained model",
)

MODEL_MAPE = Gauge(
    "model_mape",
    "Mean Absolute Percentage Error of the trained model",
)

# ============================================================================
# Data Collection Metrics
# ============================================================================

DATA_COLLECTION_COUNT = Counter(
    "data_collection_jobs_total",
    "Total number of data collection jobs initiated",
    ["symbol"],
)

DATA_COLLECTION_DURATION = Histogram(
    "data_collection_duration_seconds",
    "Data collection job duration in seconds",
)

DATA_COLLECTION_SUCCESS_COUNT = Counter(
    "data_collection_success_total",
    "Total number of successful data collection jobs",
    ["symbol"],
)

DATA_COLLECTION_FAILURE_COUNT = Counter(
    "data_collection_failure_total",
    "Total number of failed data collection jobs",
    ["symbol"],
)
