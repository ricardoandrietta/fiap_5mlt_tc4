"""
Core module for API configuration and shared state.
"""

from .config import settings
from .dependencies import get_current_active_user, get_current_user, security
from .state import (
    TrainingStatusManager,
    get_model,
    get_model_info,
    get_preprocessor,
    set_model,
    set_preprocessor,
    training_manager,
)

__all__ = [
    # Config
    "settings",
    # State
    "TrainingStatusManager",
    "training_manager",
    "get_model",
    "set_model",
    "get_preprocessor",
    "set_preprocessor",
    "get_model_info",
    # Dependencies
    "get_current_user",
    "get_current_active_user",
    "security",
]
