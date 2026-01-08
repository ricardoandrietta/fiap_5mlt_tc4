"""
Pydantic Schemas for API requests and responses.
"""

from .auth import Token, TokenData, User, UserInDB, UserLogin
from .data import DataCollectionRequest, DataCollectionResponse, StockInfoResponse
from .health import ErrorResponse, HealthResponse, ModelInfoResponse
from .prediction import PredictionRequest, PredictionResponse
from .training import (
    TrainingRequest,
    TrainingResultResponse,
    TrainingStartResponse,
    TrainingStatusResponse,
)

__all__ = [
    # Auth
    "User",
    "UserInDB",
    "Token",
    "TokenData",
    "UserLogin",
    # Health
    "HealthResponse",
    "ModelInfoResponse",
    "ErrorResponse",
    # Prediction
    "PredictionRequest",
    "PredictionResponse",
    # Training
    "TrainingRequest",
    "TrainingStatusResponse",
    "TrainingStartResponse",
    "TrainingResultResponse",
    # Data
    "DataCollectionRequest",
    "DataCollectionResponse",
    "StockInfoResponse",
]
