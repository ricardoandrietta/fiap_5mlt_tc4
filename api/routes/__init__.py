"""
API Routes

All API route modules.
"""

from .auth import router as auth_router
from .data import router as data_router
from .health import router as health_router
from .prediction import router as prediction_router
from .training import router as training_router

__all__ = [
    "auth_router",
    "data_router",
    "health_router",
    "prediction_router",
    "training_router",
]
