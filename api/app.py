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
from typing import Optional

import numpy as np
import torch
from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from loguru import logger
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)
from pydantic import BaseModel, Field, field_validator

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.model import LSTMStockPredictor, load_model
from src.preprocess import StockDataPreprocessor

# ============================================================================
# Configuration
# ============================================================================

MODEL_PATH = os.getenv("MODEL_PATH", "data/models/lstm_model.pth")
PREPROCESSOR_PATH = os.getenv("PREPROCESSOR_PATH", "data/models/preprocessor.pkl")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Global model and preprocessor instances
model: Optional[LSTMStockPredictor] = None
preprocessor: Optional[StockDataPreprocessor] = None
model_info: dict = {}


# ============================================================================
# Prometheus Metrics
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
# Pydantic Models
# ============================================================================

class PredictionRequest(BaseModel):
    """Request model for stock price prediction."""
    
    prices: list[float] = Field(
        ...,
        description="Historical closing prices for prediction",
        min_length=1,
    )
    
    @field_validator("prices")
    @classmethod
    def validate_prices(cls, v: list[float]) -> list[float]:
        if any(p < 0 for p in v):
            raise ValueError("Prices cannot be negative")
        if any(p == 0 for p in v):
            raise ValueError("Prices cannot be zero")
        return v


class PredictionResponse(BaseModel):
    """Response model for stock price prediction."""
    
    predicted_price: float = Field(..., description="Predicted stock price")
    input_prices_count: int = Field(..., description="Number of input prices")
    window_size: int = Field(..., description="Model window size used")
    timestamp: str = Field(..., description="Prediction timestamp")


class HealthResponse(BaseModel):
    """Response model for health check."""
    
    status: str
    service: str
    model_loaded: bool
    timestamp: str


class ModelInfoResponse(BaseModel):
    """Response model for model information."""
    
    model_type: str
    framework: str
    status: str
    input_size: Optional[int] = None
    hidden_size: Optional[int] = None
    num_layers: Optional[int] = None
    window_size: Optional[int] = None
    device: str
    parameters_count: Optional[int] = None


class ErrorResponse(BaseModel):
    """Response model for errors."""
    
    error: str
    detail: str
    timestamp: str


# ============================================================================
# Lifespan Management
# ============================================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan context manager for startup/shutdown."""
    global model, preprocessor, model_info
    
    logger.info("Starting up LSTM Stock Predictor API...")
    
    # Try to load model and preprocessor
    try:
        if Path(MODEL_PATH).exists() and Path(PREPROCESSOR_PATH).exists():
            model, additional_config = load_model(MODEL_PATH, DEVICE)
            preprocessor = StockDataPreprocessor.load(PREPROCESSOR_PATH)
            
            model_info = {
                **model.get_config(),
                "window_size": preprocessor.window_size,
                "parameters_count": model.count_parameters(),
            }
            
            MODEL_LOADED.set(1)
            logger.info(f"Model loaded successfully from {MODEL_PATH}")
            logger.info(f"Preprocessor loaded from {PREPROCESSOR_PATH}")
        else:
            MODEL_LOADED.set(0)
            logger.warning(
                f"Model or preprocessor not found. "
                f"Model path: {MODEL_PATH}, Preprocessor path: {PREPROCESSOR_PATH}"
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
    description="API for predicting stock prices using LSTM neural networks",
    version="1.0.0",
    lifespan=lifespan,
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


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

        # Update HTTP metrics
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
        status_code=status.HTTP_400_BAD_REQUEST,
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
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        media_type="application/json",
    )


# ============================================================================
# Endpoints
# ============================================================================

@app.get("/", response_model=dict)
async def root():
    """Root endpoint."""
    return {
        "message": "LSTM Stock Price Predictor API",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health",
    }


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    return HealthResponse(
        status="healthy",
        service="lstm-stock-predictor",
        model_loaded=model is not None,
        timestamp=datetime.now().isoformat(),
    )


@app.get("/model/info", response_model=ModelInfoResponse)
async def get_model_info():
    """Get model information."""
    if model is None:
        return ModelInfoResponse(
            model_type="LSTM",
            framework="PyTorch",
            status="not_loaded",
            device=str(DEVICE),
        )
    
    return ModelInfoResponse(
        model_type="LSTM",
        framework="PyTorch",
        status="loaded",
        input_size=model_info.get("input_size"),
        hidden_size=model_info.get("hidden_size"),
        num_layers=model_info.get("num_layers"),
        window_size=model_info.get("window_size"),
        device=str(DEVICE),
        parameters_count=model_info.get("parameters_count"),
    )


@app.post("/predict", response_model=PredictionResponse)
async def predict(request: PredictionRequest):
    """
    Predict the next stock price based on historical prices.
    
    The model expects a sequence of historical closing prices and returns
    the predicted next closing price.
    """
    if model is None or preprocessor is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model not loaded. Please train and save a model first.",
        )
    
    start_time = time.perf_counter()
    
    try:
        window_size = preprocessor.window_size
        prices = request.prices
        
        # Validate input length
        if len(prices) < window_size:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Need at least {window_size} prices for prediction. Got {len(prices)}.",
            )
        
        # Use the last window_size prices
        input_prices = np.array(prices[-window_size:]).reshape(-1, 1)
        
        # Scale the input using the same scaler used during training
        # We need to handle this carefully since we're scaling a single feature
        scaled_prices = preprocessor.feature_scaler.transform(input_prices)
        
        # Reshape for LSTM: (batch_size, sequence_length, features)
        X = scaled_prices.reshape(1, window_size, -1)
        X_tensor = torch.FloatTensor(X).to(DEVICE)
        
        # Make prediction
        model.eval()
        with torch.no_grad():
            prediction_scaled = model(X_tensor).cpu().numpy()
        
        # Inverse transform to get actual price
        prediction = preprocessor.inverse_transform_target(prediction_scaled)
        predicted_price = float(prediction[0, 0])
        
        # Update metrics
        PREDICTION_COUNT.inc()
        PREDICTION_LATENCY.observe(time.perf_counter() - start_time)
        
        logger.info(f"Prediction made: {predicted_price:.2f}")
        
        return PredictionResponse(
            predicted_price=round(predicted_price, 2),
            input_prices_count=len(prices),
            window_size=window_size,
            timestamp=datetime.now().isoformat(),
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Prediction failed: {str(e)}",
        )


@app.get("/metrics")
async def metrics():
    """Prometheus metrics endpoint."""
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


# ============================================================================
# Entry Point
# ============================================================================

if __name__ == "__main__":
    import uvicorn
    
    uvicorn.run(app, host="0.0.0.0", port=8000)
