"""
LSTM Stock Price Predictor API

FastAPI application for serving stock price predictions.
"""

import os
import sys
import time
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Literal, Optional

import numpy as np
import torch
from fastapi import BackgroundTasks, Depends, FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from loguru import logger
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

# Authentication imports
from jose import JWTError, jwt
from passlib.context import CryptContext

# OpenTelemetry imports and configuration
try:
    from opentelemetry import trace
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
    from opentelemetry.instrumentation.requests import RequestsInstrumentor
    from opentelemetry.instrumentation.httpx import HTTPXClientInstrumentor

    # Configure TracerProvider if not already configured (needed for uvicorn --reload)
    if not isinstance(trace.get_tracer_provider(), TracerProvider):
        resource = Resource.create({
            "service.name": os.getenv("OTEL_SERVICE_NAME", "lstm-stock-predictor")
        })
        provider = TracerProvider(resource=resource)

        # Configure OTLP exporter
        otlp_endpoint = os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://localhost:4318")
        otlp_exporter = OTLPSpanExporter(endpoint=f"{otlp_endpoint}/v1/traces")
        provider.add_span_processor(BatchSpanProcessor(otlp_exporter))

        trace.set_tracer_provider(provider)
        logger.info(f"OpenTelemetry TracerProvider configured with endpoint: {otlp_endpoint}")

    OPENTELEMETRY_AVAILABLE = True
except ImportError as e:
    OPENTELEMETRY_AVAILABLE = False
    logger.warning(f"OpenTelemetry instrumentation not available: {e}")

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models import LSTMStockPredictor, load_model
from src.preprocessing import ModularStockDataPreprocessor, PreprocessingConfig
from src.data_collection import StockDataCollector, collect_stock_data
from src.training import StockModelTrainer, MLflowTracker
from src.training.config import TrainingConfig, OptimizerConfig
from src.training.evaluate import evaluate_model

# ============================================================================
# Configuration
# ============================================================================

MODEL_PATH = os.getenv("MODEL_PATH", "data/models/lstm_model.pth")
PREPROCESSOR_PATH = os.getenv("PREPROCESSOR_PATH", "data/models/preprocessor.pkl")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Authentication configuration
SECRET_KEY = os.getenv("SECRET_KEY", "dev-secret-key-change-in-production")
ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = int(os.getenv("ACCESS_TOKEN_EXPIRE_MINUTES", "30"))

# Password hashing context
pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")

# Security scheme for Swagger
security = HTTPBearer()

# Global model and preprocessor instances
model: Optional[LSTMStockPredictor] = None
preprocessor: Optional[ModularStockDataPreprocessor] = None
model_info: dict = {}


# ============================================================================
# Training Status Manager
# ============================================================================

class TrainingStatusManager:
    """
    Thread-safe manager for training status.

    Provides atomic read/write operations for training state.
    In production, this could be backed by Redis for multi-worker support.
    """

    def __init__(self):
        """Initialize with default idle state."""
        import threading
        self._lock = threading.Lock()
        self._status = {
            "status": "idle",  # idle, training, completed, failed
            "progress": 0.0,
            "current_epoch": 0,
            "total_epochs": 0,
            "best_val_loss": None,
            "train_loss": None,
            "val_loss": None,
            "start_time": None,
            "error_message": None,
            "evaluation_metrics": None,
        }

    def get(self) -> dict:
        """
        Get a copy of the current training status.

        Returns:
            Dictionary with current training state
        """
        with self._lock:
            return self._status.copy()

    def update(self, **kwargs) -> None:
        """
        Update training status with provided values.

        Args:
            **kwargs: Key-value pairs to update
        """
        with self._lock:
            self._status.update(kwargs)

    def reset(self) -> None:
        """Reset training status to idle state."""
        with self._lock:
            self._status = {
                "status": "idle",
                "progress": 0.0,
                "current_epoch": 0,
                "total_epochs": 0,
                "best_val_loss": None,
                "train_loss": None,
                "val_loss": None,
                "start_time": None,
                "error_message": None,
                "evaluation_metrics": None,
            }

    def is_training(self) -> bool:
        """Check if training is currently in progress."""
        with self._lock:
            return self._status["status"] == "training"

    def start_training(self, total_epochs: int) -> None:
        """
        Initialize state for a new training run.

        Args:
            total_epochs: Total number of epochs to train
        """
        with self._lock:
            self._status = {
                "status": "training",
                "progress": 0.0,
                "current_epoch": 0,
                "total_epochs": total_epochs,
                "best_val_loss": None,
                "train_loss": None,
                "val_loss": None,
                "start_time": datetime.now(),
                "error_message": None,
                "evaluation_metrics": None,
            }

    def complete(self) -> None:
        """Mark training as completed."""
        with self._lock:
            self._status["status"] = "completed"
            self._status["progress"] = 100.0

    def fail(self, error_message: str) -> None:
        """
        Mark training as failed.

        Args:
            error_message: Description of the error
        """
        with self._lock:
            self._status["status"] = "failed"
            self._status["error_message"] = error_message


# Global training status manager instance
training_manager = TrainingStatusManager()

# Legacy compatibility - will be deprecated
training_status = training_manager._status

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

# Training metrics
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

# Model evaluation metrics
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

# Data collection metrics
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


# ============================================================================
# Pydantic Models
# ============================================================================

class PredictionRequest(BaseModel):
    """Request model for stock price prediction."""

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "prices": [
                        85.5, 86.2, 84.8, 87.1, 88.3, 86.9, 89.2, 90.1, 88.7, 91.3,
                        92.4, 90.8, 93.1, 94.2, 92.6, 95.3, 96.1, 94.8, 97.2, 98.3,
                        96.9, 99.1, 100.2, 98.7, 101.3, 102.1, 100.6, 103.2, 104.3, 102.8,
                        105.1, 106.2, 104.7, 107.3, 108.1, 106.8, 109.2, 110.3, 108.9, 111.1,
                        112.2, 110.7, 113.3, 114.1, 112.6, 115.2, 116.3, 114.8, 117.1, 118.2,
                        116.7, 119.3, 120.1, 118.6, 121.2, 122.3, 120.8, 123.1, 124.2, 122.7
                    ]
                }
            ]
        }
    )

    prices: list[float] = Field(
        ...,
        description="Historical closing prices for prediction (minimum 60 required)",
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

    model_config = {"protected_namespaces": ()}

    status: str
    service: str
    model_loaded: bool
    timestamp: str


class ModelInfoResponse(BaseModel):
    """Response model for model information."""

    model_config = {"protected_namespaces": ()}

    model_type: str
    framework: str
    status: str
    input_size: Optional[int] = None
    hidden_size: Optional[int] = None
    num_layers: Optional[int] = None
    window_size: Optional[int] = None
    device: str
    parameters_count: Optional[int] = None


class TrainingRequest(BaseModel):
    """Request model for training a new model."""

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "symbol": "DIS",
                    "start_date": "2018-01-01",
                    "end_date": "2024-12-31",
                    "provider": "auto",
                    "window_size": 60,
                    "hidden_size": 64,
                    "num_layers": 2,
                    "dropout": 0.2,
                    "activation": None,
                    "learning_rate": 0.001,
                    "epochs": 100,
                    "batch_size": 32,
                    "early_stopping_patience": 10,
                    "save_path": None,
                    "overwrite": False,
                }
            ]
        }
    )

    provider: Literal["auto", "yahoo", "stooq"] = Field(
        "auto",
        description="Data provider to use for fetching historical prices (Yahoo may be blocked; Stooq is a fallback).",
    )
    symbol: str = Field(
        ...,
        description="Stock ticker symbol (e.g., 'AAPL', 'GOOGL', 'DIS')",
        min_length=1,
        max_length=10,
    )
    start_date: str = Field(
        ...,
        description="Start date for data collection in 'YYYY-MM-DD' format",
        pattern=r"^\d{4}-\d{2}-\d{2}$",
    )
    end_date: str = Field(
        ...,
        description="End date for data collection in 'YYYY-MM-DD' format",
        pattern=r"^\d{4}-\d{2}-\d{2}$",
    )
    window_size: int = Field(
        60,
        description="Number of past days to use for prediction",
        ge=10,
        le=365,
    )
    hidden_size: int = Field(
        64,
        description="Number of hidden units in LSTM layers",
        ge=32,
        le=512,
    )
    num_layers: int = Field(
        2,
        description="Number of LSTM layers",
        ge=1,
        le=4,
    )
    dropout: float = Field(
        0.2,
        description="Dropout rate for regularization",
        ge=0.0,
        le=0.5,
    )
    activation: Optional[str] = Field(
        None,
        description="Activation function for output layer. Options: 'sigmoid', 'relu', 'tanh', 'leaky_relu', 'elu', 'selu', 'gelu', 'softplus', or None for linear",
    )
    learning_rate: float = Field(
        0.001,
        description="Learning rate for optimizer",
        gt=0.0,
        le=0.1,
    )
    epochs: int = Field(
        100,
        description="Maximum number of training epochs",
        ge=10,
        le=1000,
    )
    batch_size: int = Field(
        32,
        description="Batch size for training",
        ge=8,
        le=256,
    )
    early_stopping_patience: int = Field(
        10,
        description="Epochs to wait before early stopping",
        ge=5,
        le=50,
    )
    save_path: Optional[str] = Field(
        None,
        description="Optional custom path to save CSV data. Default: data/raw/{symbol}_stock_data.csv",
    )
    overwrite: bool = Field(
        False,
        description="Whether to overwrite existing CSV file when saving newly fetched data",
    )

    @model_validator(mode='after')
    def validate_dates(self) -> 'TrainingRequest':
        """Validate that end_date is after start_date."""
        if self.end_date <= self.start_date:
            raise ValueError("end_date must be after start_date")
        return self


class TrainingStatusResponse(BaseModel):
    """Response model for training status."""

    status: str = Field(..., description="Training status")
    progress: Optional[float] = Field(None, description="Training progress (0-100)")
    current_epoch: Optional[int] = Field(None, description="Current training epoch")
    total_epochs: Optional[int] = Field(None, description="Total number of epochs")
    best_val_loss: Optional[float] = Field(None, description="Best validation loss achieved")
    train_loss: Optional[float] = Field(None, description="Current training loss")
    val_loss: Optional[float] = Field(None, description="Current validation loss")
    evaluation_metrics: Optional[dict] = Field(None, description="Model evaluation metrics (MAE, RMSE, MAPE, R2)")
    timestamp: str = Field(..., description="Status timestamp")


class TrainingStartResponse(BaseModel):
    """Response model for starting training."""

    success: bool = Field(..., description="Whether training was started successfully")
    message: str = Field(..., description="Status message")
    training_id: str = Field(..., description="Unique identifier for this training run")


class TrainingResultResponse(BaseModel):
    """Response model for completed training."""

    success: bool = Field(..., description="Whether training was successful")
    message: str = Field(..., description="Result message")
    model_saved: bool = Field(..., description="Whether model was saved")
    preprocessor_saved: bool = Field(..., description="Whether preprocessor was saved")
    data_stats: dict = Field(..., description="Statistics about the training data")
    training_history: dict = Field(..., description="Training history and metrics")
    evaluation_metrics: Optional[dict] = Field(None, description="Model evaluation metrics (MAE, RMSE, MAPE, R2)")
    model_configuration: dict = Field(..., description="Final model configuration")
    training_duration: float = Field(..., description="Training duration in seconds")
    timestamp: str = Field(..., description="Completion timestamp")


class StockInfoResponse(BaseModel):
    """Response model for stock information."""

    symbol: str = Field(..., description="Stock ticker symbol")
    name: str = Field(..., description="Company name")
    sector: str = Field(..., description="Company sector")
    industry: str = Field(..., description="Company industry")
    currency: str = Field(..., description="Trading currency")
    exchange: str = Field(..., description="Stock exchange")
    data_available: bool = Field(..., description="Whether data is available")
    data_points: Optional[int] = Field(None, description="Number of data points available")


class DataCollectionRequest(BaseModel):
    """Request model for data collection."""
    
    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "provider": "auto",
                    "symbol": "DIS",
                    "start_date": "2018-01-01",
                    "end_date": "2024-12-31",
                    "save_path": None,
                    "overwrite": False,
                },
                {
                    "provider": "stooq",
                    "symbol": "AAPL",
                    "start_date": "2020-01-01",
                    "end_date": "2024-12-31",
                    "save_path": "data/raw/apple_custom.csv",
                    "overwrite": True,
                },
            ]
        }
    )
    
    provider: Literal["auto", "yahoo", "stooq"] = Field(
        "auto",
        description="Data provider to use for fetching historical prices (Yahoo may be blocked; Stooq is a fallback).",
    )
    symbol: str = Field(
        ...,
        description="Stock ticker symbol (e.g., 'AAPL', 'GOOGL', 'DIS')",
        min_length=1,
        max_length=10,
    )
    start_date: str = Field(
        ...,
        description="Start date for data collection in 'YYYY-MM-DD' format",
        pattern=r"^\d{4}-\d{2}-\d{2}$",
    )
    end_date: str = Field(
        ...,
        description="End date for data collection in 'YYYY-MM-DD' format",
        pattern=r"^\d{4}-\d{2}-\d{2}$",
    )
    save_path: Optional[str] = Field(
        None,
        description="Optional custom path to save CSV. Default: data/raw/{symbol}_stock_data.csv",
    )
    overwrite: bool = Field(
        False,
        description="Whether to overwrite existing file if it exists",
    )
    
    @model_validator(mode='after')
    def validate_dates(self) -> 'DataCollectionRequest':
        """Validate that end_date is after start_date."""
        if self.end_date <= self.start_date:
            raise ValueError("end_date must be after start_date")
        return self


class DataCollectionResponse(BaseModel):
    """Response model for data collection."""
    
    success: bool = Field(..., description="Whether collection was successful")
    symbol: str = Field(..., description="Stock ticker symbol")
    start_date: str = Field(..., description="Start date of collected data")
    end_date: str = Field(..., description="End date of collected data")
    data_points: int = Field(..., description="Number of data points collected")
    file_path: str = Field(..., description="Path where CSV file was saved")
    file_existed: bool = Field(..., description="Whether the file already existed")
    overwritten: bool = Field(..., description="Whether an existing file was overwritten")
    date_range: dict = Field(..., description="Actual date range in the data")
    columns: list[str] = Field(..., description="Columns in the collected data")
    timestamp: str = Field(..., description="Collection timestamp")


class ErrorResponse(BaseModel):
    """Response model for errors."""

    error: str
    detail: str
    timestamp: str


# ============================================================================
# Authentication Models
# ============================================================================

class User(BaseModel):
    """User model for authentication."""

    username: str
    email: Optional[str] = None
    full_name: Optional[str] = None
    disabled: Optional[bool] = None


class UserInDB(User):
    """User model with hashed password."""

    hashed_password: str


class Token(BaseModel):
    """Token response model."""

    access_token: str
    token_type: str


class TokenData(BaseModel):
    """Token data model."""

    username: Optional[str] = None


class UserLogin(BaseModel):
    """User login request model."""

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "username": "admin",
                    "password": "your-password-here"
                }
            ]
        }
    )

    username: str = Field(..., description="Username for authentication")
    password: str = Field(..., description="Password for authentication")


# ============================================================================
# Training Status Utilities
# ============================================================================

def update_training_status(updates: dict):
    """
    Update training status using the thread-safe manager.

    This is a compatibility wrapper around training_manager.update().
    """
    training_manager.update(**updates)

# ============================================================================
# Authentication Utilities
# ============================================================================

def verify_password(plain_password: str, hashed_password: str) -> bool:
    """Verify a password against its hash."""
    return pwd_context.verify(plain_password, hashed_password)


def get_password_hash(password: str) -> str:
    """Hash a password for storing."""
    return pwd_context.hash(password)


def create_access_token(data: dict, expires_delta: Optional[timedelta] = None):
    """Create JWT access token."""
    to_encode = data.copy()
    if expires_delta:
        expire = datetime.now(timezone.utc) + expires_delta
    else:
        expire = datetime.now(timezone.utc) + timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
    to_encode.update({"exp": expire})
    encoded_jwt = jwt.encode(to_encode, SECRET_KEY, algorithm=ALGORITHM)
    return encoded_jwt


def authenticate_user(username: str, password: str) -> Optional[User]:
    """
    Authenticate a user.

    Credentials are loaded from environment variables:
    - API_ADMIN_USERNAME: Admin username (default: admin)
    - API_ADMIN_PASSWORD: Admin password (required in production)
    - API_ADMIN_EMAIL: Admin email (default: admin@example.com)

    In production, this should be replaced with a proper user database.
    """
    admin_username = os.getenv("API_ADMIN_USERNAME", "admin")
    admin_password = os.getenv("API_ADMIN_PASSWORD")
    admin_email = os.getenv("API_ADMIN_EMAIL", "admin@example.com")

    if admin_password is None:
        logger.warning(
            "API_ADMIN_PASSWORD not set. Using default password. "
            "This is insecure and should not be used in production."
        )
        admin_password = "changeme"

    if username == admin_username and password == admin_password:
        return User(
            username=admin_username,
            email=admin_email,
            full_name="Administrator",
            disabled=False
        )
    return None


async def get_current_user(credentials: HTTPAuthorizationCredentials = Depends(security)) -> User:
    """Get current authenticated user from JWT token."""
    credentials_exception = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Could not validate credentials",
        headers={"WWW-Authenticate": "Bearer"},
    )
    try:
        payload = jwt.decode(credentials.credentials, SECRET_KEY, algorithms=[ALGORITHM])
        username: str = payload.get("sub")
        if username is None:
            raise credentials_exception
        token_data = TokenData(username=username)
    except JWTError:
        raise credentials_exception

    # In production, fetch user from database
    # For demo, return the user if token is valid
    user = User(username=token_data.username, email="admin@example.com", full_name="Administrator")
    return user


async def get_current_active_user(current_user: User = Depends(get_current_user)) -> User:
    """Get current active user (not disabled)."""
    if current_user.disabled:
        raise HTTPException(status_code=400, detail="Inactive user")
    return current_user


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
            preprocessor = ModularStockDataPreprocessor.load(PREPROCESSOR_PATH)

            model_info = {
                **model.get_config(),
                "window_size": preprocessor.config.sequence.window_size,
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
    description="API for predicting stock prices using LSTM neural networks. Authentication required for protected endpoints.",
    version="1.0.0",
    lifespan=lifespan,
)

# Store reference to original openapi method
original_openapi = app.openapi


# Custom OpenAPI schema to require authentication for Swagger UI
def custom_openapi():
    """Customize OpenAPI schema to include security requirements."""
    try:
        if app.openapi_schema:
            return app.openapi_schema

        # Use the original openapi method to avoid recursion
        openapi_schema = original_openapi()

        # FastAPI automatically handles the HTTPBearer security scheme
        # No need to manually add another BearerAuth scheme
        # Endpoints with Depends(get_current_active_user) will automatically show as requiring auth

        app.openapi_schema = openapi_schema
        return app.openapi_schema
    except Exception as e:
        logger.error(f"Error generating OpenAPI schema: {e}")
        # Fallback to original method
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
        # Instrument FastAPI
        FastAPIInstrumentor.instrument_app(app)
        logger.info("OpenTelemetry FastAPI instrumentation enabled")

        # Instrument HTTP clients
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


@app.post("/auth/login", response_model=Token)
async def login(form_data: UserLogin):
    """
    Authenticate user and return JWT token.

    Use this endpoint to get an access token for API authentication.
    Include the token in the Authorization header as: Bearer <token>
    """
    user = authenticate_user(form_data.username, form_data.password)
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect username or password",
            headers={"WWW-Authenticate": "Bearer"},
        )
    access_token = create_access_token(data={"sub": user.username})
    return Token(access_token=access_token, token_type="bearer")


@app.get("/auth/me", response_model=User)
async def read_users_me(current_user: User = Depends(get_current_active_user)):
    """Get current user information."""
    return current_user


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
async def predict(request: PredictionRequest, current_user: User = Depends(get_current_active_user)):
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
        window_size = preprocessor.config.sequence.window_size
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
        scaled_prices, _ = preprocessor.scaler.transform(input_prices, target=None)
        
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


@app.get("/training/status", response_model=TrainingStatusResponse)
async def get_training_status(current_user: User = Depends(get_current_active_user)):
    """
    Get the current training status.

    Returns the status of any ongoing or recently completed training job.
    """
    # Thread-safe read of current status
    current_status = training_manager.get()

    return TrainingStatusResponse(
        status=current_status["status"],
        progress=current_status["progress"],
        current_epoch=current_status["current_epoch"],
        total_epochs=current_status["total_epochs"],
        best_val_loss=current_status["best_val_loss"],
        train_loss=current_status["train_loss"],
        val_loss=current_status["val_loss"],
        evaluation_metrics=current_status.get("evaluation_metrics"),
        timestamp=datetime.now().isoformat(),
    )


def run_training_background(request: TrainingRequest):
    """Run training in background and update status."""
    global model, preprocessor, model_info

    try:
        # Initialize training state
        training_manager.start_training(total_epochs=request.epochs)

        TRAINING_COUNT.inc()
        start_time = time.perf_counter()

        logger.info(f"Starting background training for symbol {request.symbol}")

        # Step 1: Collect data
        update_training_status({"progress": 10.0})
        collector = StockDataCollector(
            symbol=request.symbol,
            start_date=request.start_date,
            end_date=request.end_date,
            provider=request.provider,
        )

        try:
            df = collector.fetch_or_load_data(
                save_path=request.save_path,
                overwrite=request.overwrite
            )
        except Exception as e:
            update_training_status({
                "status": "failed",
                "error_message": f"Data collection failed: {str(e)}",
            })
            TRAINING_FAILURE_COUNT.inc()
            return

        logger.info(f"Collected {len(df)} data points for {request.symbol}")

        # Step 2: Preprocess data
        update_training_status({"progress": 30.0})
        preprocessor_config = PreprocessingConfig(
            feature_columns=["Close"],
            target_column="Close",
        )
        preprocessor_config.sequence.window_size = request.window_size
        preprocessor_temp = ModularStockDataPreprocessor(preprocessor_config)

        try:
            train_data, val_data, test_data, df_clean, preprocessing_stats = preprocessor_temp.prepare_data(df)
        except Exception as e:
            update_training_status({
                "status": "failed",
                "error_message": f"Data preprocessing failed: {str(e)}",
            })
            TRAINING_FAILURE_COUNT.inc()
            return

        X_train, y_train = train_data
        X_val, y_val = val_data
        X_test, y_test = test_data

        logger.info(f"Data prepared: train={len(X_train)}, val={len(X_val)}, test={len(X_test)}")

        # Step 3: Train model
        update_training_status({"progress": 40.0})

        model_config = {
            "input_size": X_train.shape[2],
            "hidden_size": request.hidden_size,
            "num_layers": request.num_layers,
            "dropout": request.dropout,
            "activation": request.activation,
        }

        # Create training configuration
        training_config = TrainingConfig(
            epochs=request.epochs,
            batch_size=request.batch_size,
            optimizer=OptimizerConfig(
                name="adam",
                learning_rate=request.learning_rate,
            ),
            early_stopping_patience=request.early_stopping_patience,
        )

        # Create custom trainer to track progress
        trained_model = LSTMStockPredictor(**model_config)
        trainer = StockModelTrainer(
            model=trained_model,
            config=training_config,
        )

        # Custom training loop with progress tracking
        train_loader = trainer._create_dataloader(X_train, y_train, request.batch_size, shuffle=True)
        val_loader = trainer._create_dataloader(X_val, y_val, request.batch_size, shuffle=False)

        training_history = {
            "train_loss": [],
            "val_loss": [],
            "best_epoch": 0,
        }

        patience_counter = 0
        best_val_loss = float("inf")
        best_model_state = None

        for epoch in range(request.epochs):
            # Train epoch
            train_loss = trainer.train_epoch(train_loader)
            val_loss = trainer.validate(val_loader)

            training_history["train_loss"].append(train_loss)
            training_history["val_loss"].append(val_loss)

            # Update status (convert to Python floats for JSON serialization)
            status_updates = {
                "current_epoch": epoch + 1,
                "train_loss": float(train_loss),
                "val_loss": float(val_loss),
                "progress": 40.0 + (epoch / request.epochs) * 50.0  # 40-90% progress
            }

            # Check for improvement
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                status_updates["best_val_loss"] = float(best_val_loss)
                patience_counter = 0
                # IMPORTANT: state_dict().copy() is a shallow copy of the dict.
                # The tensors inside will be mutated by subsequent training steps,
                # which breaks "restore best model" semantics.
                best_model_state = {
                    k: v.detach().clone()
                    for k, v in trainer.model.state_dict().items()
                }
                training_history["best_epoch"] = epoch
            else:
                patience_counter += 1

            update_training_status(status_updates)

            # Early stopping check
            if patience_counter >= request.early_stopping_patience:
                logger.info(f"Early stopping triggered at epoch {epoch + 1}")
                break

        # Restore best model
        if best_model_state is not None:
            trainer.model.load_state_dict(best_model_state)

        # Step 3.5: Evaluate model on test data
        update_training_status({"progress": 92.0})
        evaluation_results = None
        try:
            logger.info("Evaluating model on test data...")
            evaluation_results = evaluate_model(
                model=trainer.model,
                X_test=X_test,
                y_test=y_test,
                preprocessor=preprocessor_temp,
                output_dir=Path("data/models") if request.save_path else None,
            )

            # Update training status with evaluation metrics
            if evaluation_results and "metrics" in evaluation_results:
                # Convert numpy floats to Python floats for JSON serialization
                update_training_status({
                    "evaluation_metrics": {
                        k: float(v) for k, v in evaluation_results["metrics"].items()
                    }
                })
                logger.info(f"Model evaluation completed. Metrics: {training_manager.get()['evaluation_metrics']}")

                # Log key metrics for monitoring
                if "MAE" in evaluation_results["metrics"]:
                    MODEL_MAE.set(evaluation_results["metrics"]["MAE"])
                if "RMSE" in evaluation_results["metrics"]:
                    MODEL_RMSE.set(evaluation_results["metrics"]["RMSE"])
                if "MAPE" in evaluation_results["metrics"]:
                    MODEL_MAPE.set(evaluation_results["metrics"]["MAPE"])

        except Exception as e:
            logger.warning(f"Model evaluation failed: {e}")
            # Don't fail the training for evaluation errors, just log the warning

        # Step 4: Save model and preprocessor
        update_training_status({"progress": 95.0})

        try:
            # Save model
            model_save_path = Path(MODEL_PATH)
            model_save_path.parent.mkdir(parents=True, exist_ok=True)

            from src.models import save_model
            save_model(
                trainer.model,
                model_save_path,
                config={
                    "learning_rate": request.learning_rate,
                    "epochs_trained": len(training_history["train_loss"]),
                    "best_epoch": training_history["best_epoch"],
                    "best_val_loss": best_val_loss,
                },
            )

            # Save preprocessor
            preprocessor_path = Path(PREPROCESSOR_PATH)
            preprocessor_temp.save(preprocessor_path)

            # Update global variables
            model = trainer.model
            preprocessor = preprocessor_temp
            model_info = {
                **model.get_config(),
                "window_size": preprocessor.config.sequence.window_size,
                "parameters_count": model.count_parameters(),
            }

            MODEL_LOADED.set(1)

        except Exception as e:
            update_training_status({
                "status": "failed",
                "error_message": f"Failed to save model: {str(e)}",
            })
            TRAINING_FAILURE_COUNT.inc()
            return

        # Calculate training duration
        training_duration = time.perf_counter() - start_time

        # Mark training as completed
        training_manager.complete()

        TRAINING_SUCCESS_COUNT.inc()
        TRAINING_DURATION.observe(training_duration)

        logger.info(
            f"Background training completed for {request.symbol} in {training_duration:.2f}s. "
            f"Best val loss: {best_val_loss:.6f}"
        )

    except Exception as e:
        logger.error(f"Background training failed: {e}")
        training_manager.fail(str(e))
        TRAINING_FAILURE_COUNT.inc()


@app.post("/training/start", response_model=TrainingStartResponse)
async def start_training(
    request: TrainingRequest,
    background_tasks: BackgroundTasks,
    current_user: User = Depends(get_current_active_user)
):
    """
    Start training a new LSTM model for stock price prediction asynchronously.

    This endpoint will start training in the background and return immediately.
    Use GET /training/status to monitor progress.
    """
    # Check if training is already in progress
    if training_manager.is_training():
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Training is already in progress. Please wait for completion or check status.",
        )

    # Start training in background
    background_tasks.add_task(run_training_background, request)

    # Return immediately
    return TrainingStartResponse(
        success=True,
        message=f"Training started for symbol {request.symbol}. Monitor progress with GET /training/status.",
        training_id=f"{request.symbol}_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
    )


@app.get("/stock/{symbol}/info", response_model=StockInfoResponse)
async def get_stock_info(symbol: str, current_user: User = Depends(get_current_active_user)):
    """
    Get information about a stock symbol.

    Returns basic information about the stock and whether data is available.
    """
    try:
        collector = StockDataCollector(symbol=symbol.upper())

        # Get basic stock info
        stock_info = collector.get_stock_info()

        # Try to fetch a small amount of data to check availability
        try:
            df = collector.fetch_data()
            data_available = True
            data_points = len(df)
        except Exception:
            data_available = False
            data_points = None

        return StockInfoResponse(
            symbol=stock_info["symbol"],
            name=stock_info["name"],
            sector=stock_info["sector"],
            industry=stock_info["industry"],
            currency=stock_info["currency"],
            exchange=stock_info["exchange"],
            data_available=data_available,
            data_points=data_points,
        )

    except Exception as e:
        logger.error(f"Failed to get stock info for {symbol}: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to get stock information: {str(e)}",
        )


@app.post("/data/collect", response_model=DataCollectionResponse)
async def collect_data(request: DataCollectionRequest, current_user: User = Depends(get_current_active_user)):
    """
    Collect historical stock data and save it to a CSV file.
    
    This endpoint fetches historical stock price data from Yahoo Finance
    and saves it to the data/raw directory (or custom path if provided).
    
    If the file already exists and overwrite is False, the request will fail.
    Set overwrite=True to replace an existing file.
    """
    symbol_upper = request.symbol.upper()
    DATA_COLLECTION_COUNT.labels(symbol=symbol_upper).inc()
    start_time = time.perf_counter()
    
    try:
        # Determine save path
        if request.save_path:
            save_path = Path(request.save_path)
        else:
            save_path = Path(f"data/raw/{request.symbol}_stock_data.csv")
        
        # Ensure directory exists
        save_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Check if file already exists
        file_existed = save_path.exists()
        overwritten = False
        
        if file_existed and not request.overwrite:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=(
                    f"File already exists at {save_path}. "
                    "Set 'overwrite': true to replace it, or use a different save_path."
                ),
            )
        
        if file_existed and request.overwrite:
            overwritten = True
            logger.info(f"File {save_path} exists and will be overwritten")
        
        # Collect data
        collector = StockDataCollector(
            symbol=request.symbol,
            start_date=request.start_date,
            end_date=request.end_date,
            provider=request.provider,
        )
        
        df = collector.fetch_data()
        
        # Save to CSV
        saved_path = collector.save_data(df, save_path)
        
        # Get date range from actual data
        date_range = {
            "first_date": str(df["Date"].min()),
            "last_date": str(df["Date"].max()),
        }
        
        # Calculate duration and update metrics
        duration = time.perf_counter() - start_time
        DATA_COLLECTION_DURATION.observe(duration)
        DATA_COLLECTION_SUCCESS_COUNT.labels(symbol=symbol_upper).inc()
        
        logger.info(
            f"Data collected successfully for {request.symbol}: "
            f"{len(df)} records saved to {saved_path} "
            f"(existed: {file_existed}, overwritten: {overwritten})"
        )
        
        return DataCollectionResponse(
            success=True,
            symbol=symbol_upper,
            start_date=request.start_date,
            end_date=request.end_date,
            data_points=len(df),
            file_path=str(saved_path),
            file_existed=file_existed,
            overwritten=overwritten,
            date_range=date_range,
            columns=list(df.columns),
            timestamp=datetime.now().isoformat(),
        )
        
    except HTTPException:
        DATA_COLLECTION_FAILURE_COUNT.labels(symbol=symbol_upper).inc()
        raise
    except ValueError as e:
        DATA_COLLECTION_FAILURE_COUNT.labels(symbol=symbol_upper).inc()
        detail = str(e)
        logger.error(f"Data collection validation error: {detail}")

        # If Yahoo is rate limiting, propagate a 429 so clients know to back off.
        if "HTTP 429" in detail or "Too Many Requests" in detail or "rate-limiting" in detail:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail=detail,
            )

        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=detail,
        )
    except Exception as e:
        DATA_COLLECTION_FAILURE_COUNT.labels(symbol=symbol_upper).inc()
        logger.error(f"Data collection failed: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to collect data: {str(e)}",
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
