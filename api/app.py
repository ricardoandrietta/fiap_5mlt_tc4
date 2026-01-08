"""
LSTM Stock Price Predictor API

FastAPI application for serving stock price predictions.
"""

import os
import sys
import time
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path

from fastapi import APIRouter, FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from loguru import logger

# OpenTelemetry imports and configuration
try:
    from opentelemetry import trace
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
    from opentelemetry.instrumentation.httpx import HTTPXClientInstrumentor
    from opentelemetry.instrumentation.requests import RequestsInstrumentor
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor

    OPENTELEMETRY_AVAILABLE = True
except ImportError as e:
    OPENTELEMETRY_AVAILABLE = False
    logger.warning(f"OpenTelemetry instrumentation not available: {e}")

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

# Import core modules
from api.core.config import settings
from api.core.metrics import MODEL_LOADED, REQUEST_COUNT, REQUEST_LATENCY
from api.core.state import get_model, set_model, set_preprocessor

# Import routes
from api.routes import (
    auth_router,
    data_router,
    health_router,
    prediction_router,
    training_router,
)
from api.schemas.health import ErrorResponse

# Import model loading utilities
from src.models import load_model
from src.preprocessing import ModularStockDataPreprocessor


# ============================================================================
# OpenTelemetry Setup
# ============================================================================

def configure_opentelemetry():
    """Configure OpenTelemetry TracerProvider if not already configured."""
    if not OPENTELEMETRY_AVAILABLE:
        return

    try:
        # Configure TracerProvider if not already configured (needed for uvicorn --reload)
        if not isinstance(trace.get_tracer_provider(), TracerProvider):
            resource = Resource.create({"service.name": settings.otel_service_name})
            provider = TracerProvider(resource=resource)

            otlp_exporter = OTLPSpanExporter(
                endpoint=f"{settings.otel_endpoint}/v1/traces"
            )
            provider.add_span_processor(BatchSpanProcessor(otlp_exporter))

            trace.set_tracer_provider(provider)
            logger.info(
                f"OpenTelemetry TracerProvider configured with endpoint: {settings.otel_endpoint}"
            )
    except Exception as e:
        logger.error(f"Failed to configure OpenTelemetry: {e}")


# Configure OpenTelemetry at module load
configure_opentelemetry()


# ============================================================================
# Lifespan Management
# ============================================================================


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan context manager for startup/shutdown."""
    logger.info("Starting up LSTM Stock Predictor API...")

    # Try to load model and preprocessor
    try:
        model_path = Path(settings.model_path)
        preprocessor_path = Path(settings.preprocessor_path)

        if model_path.exists() and preprocessor_path.exists():
            model, additional_config = load_model(str(model_path), settings.device)
            preprocessor = ModularStockDataPreprocessor.load(str(preprocessor_path))

            model_info = {
                **model.get_config(),
                "window_size": preprocessor.config.sequence.window_size,
                "parameters_count": model.count_parameters(),
                "training_id": additional_config.get("training_id"),
            }

            set_model(model, model_info)
            set_preprocessor(preprocessor)

            MODEL_LOADED.set(1)
            logger.info(f"Model loaded successfully from {model_path}")
            logger.info(f"Preprocessor loaded from {preprocessor_path}")
        else:
            MODEL_LOADED.set(0)
            logger.warning(
                f"Model or preprocessor not found. "
                f"Model path: {model_path}, Preprocessor path: {preprocessor_path}"
            )
    except Exception as e:
        MODEL_LOADED.set(0)
        logger.error(f"Error loading model: {e}")

    yield

    # Cleanup
    logger.info("Shutting down LSTM Stock Predictor API...")


# ============================================================================
# FastAPI Application
# ============================================================================

app = FastAPI(
    title="LSTM Stock Price Predictor API",
    description="API for predicting stock prices using LSTM neural networks. Authentication required for protected endpoints.",
    version="1.0.0",
    lifespan=lifespan,
)

# Store reference to original openapi method
original_openapi = app.openapi


def custom_openapi():
    """Customize OpenAPI schema to include security requirements."""
    try:
        if app.openapi_schema:
            return app.openapi_schema

        openapi_schema = original_openapi()
        app.openapi_schema = openapi_schema
        return app.openapi_schema
    except Exception as e:
        logger.error(f"Error generating OpenAPI schema: {e}")
        return original_openapi()


app.openapi = custom_openapi

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize OpenTelemetry instrumentation
if OPENTELEMETRY_AVAILABLE:
    try:
        FastAPIInstrumentor.instrument_app(app)
        logger.info("OpenTelemetry FastAPI instrumentation enabled")

        RequestsInstrumentor().instrument()
        HTTPXClientInstrumentor().instrument()
        logger.info("OpenTelemetry HTTP client instrumentation enabled")

    except Exception as e:
        logger.error(f"Failed to initialize OpenTelemetry instrumentation: {e}")
else:
    logger.warning("OpenTelemetry not available - telemetry will not be collected")


# ============================================================================
# Middleware
# ============================================================================


@app.middleware("http")
async def metrics_middleware(request, call_next):
    """Middleware to collect request metrics."""
    start = time.perf_counter()
    response = None
    try:
        response = await call_next(request)
        return response
    finally:
        duration = time.perf_counter() - start
        path = request.url.path
        method = request.method
        status_code = getattr(response, "status_code", 500)

        REQUEST_COUNT.labels(method=method, path=path, status_code=str(status_code)).inc()
        REQUEST_LATENCY.labels(method=method, path=path).observe(duration)


# ============================================================================
# Exception Handlers
# ============================================================================


@app.exception_handler(ValueError)
async def value_error_handler(request, exc):
    """Handle ValueError exceptions."""
    return Response(
        content=ErrorResponse(
            error="Validation Error",
            detail=str(exc),
            timestamp=datetime.now().isoformat(),
        ).model_dump_json(),
        status_code=400,
        media_type="application/json",
    )


@app.exception_handler(Exception)
async def general_exception_handler(request, exc):
    """Handle general exceptions."""
    logger.error(f"Unhandled exception: {exc}")
    return Response(
        content=ErrorResponse(
            error="Internal Server Error",
            detail="An unexpected error occurred",
            timestamp=datetime.now().isoformat(),
        ).model_dump_json(),
        status_code=500,
        media_type="application/json",
    )


# ============================================================================
# API Versioning and Routes
# ============================================================================

# Create versioned API router
api_v1_router = APIRouter(prefix="/api/v1")

# Include all routers under v1
api_v1_router.include_router(auth_router)
api_v1_router.include_router(health_router)
api_v1_router.include_router(prediction_router)
api_v1_router.include_router(training_router)
api_v1_router.include_router(data_router)

# Mount versioned router
app.include_router(api_v1_router)


# ============================================================================
# Root Endpoint
# ============================================================================


@app.get("/", response_model=dict, tags=["Root"])
async def root():
    """Root endpoint with API information."""
    return {
        "message": "LSTM Stock Price Predictor API",
        "version": "1.0.0",
        "api_version": "v1",
        "docs": "/docs",
        "health": "/api/v1/health",
        "endpoints": {
            "auth": "/api/v1/auth",
            "health": "/api/v1/health",
            "model_info": "/api/v1/model/info",
            "predict": "/api/v1/predict",
            "training": "/api/v1/training",
            "data": "/api/v1/data/collect",
            "metrics": "/api/v1/metrics",
        },
    }


# ============================================================================
# Entry Point
# ============================================================================

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
