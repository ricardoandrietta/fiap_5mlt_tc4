"""
Global State Management

Thread-safe state management for the API.
"""

import threading
from datetime import datetime
from typing import Optional

from src.models import LSTMStockPredictor
from src.preprocessing import ModularStockDataPreprocessor


# ============================================================================
# Model State
# ============================================================================

_model: Optional[LSTMStockPredictor] = None
_preprocessor: Optional[ModularStockDataPreprocessor] = None
_model_info: dict = {}
_state_lock = threading.Lock()


def get_model() -> Optional[LSTMStockPredictor]:
    """Get the current loaded model."""
    with _state_lock:
        return _model


def set_model(model: Optional[LSTMStockPredictor], info: dict = None) -> None:
    """Set the current model."""
    global _model, _model_info
    with _state_lock:
        _model = model
        if info:
            _model_info = info


def get_preprocessor() -> Optional[ModularStockDataPreprocessor]:
    """Get the current loaded preprocessor."""
    with _state_lock:
        return _preprocessor


def set_preprocessor(preprocessor: Optional[ModularStockDataPreprocessor]) -> None:
    """Set the current preprocessor."""
    global _preprocessor
    with _state_lock:
        _preprocessor = preprocessor


def get_model_info() -> dict:
    """Get model information."""
    with _state_lock:
        return _model_info.copy()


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
            "training_id": None,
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
                "training_id": None,
            }

    def is_training(self) -> bool:
        """Check if training is currently in progress."""
        with self._lock:
            return self._status["status"] == "training"

    def start_training(self, total_epochs: int, training_id: str = None) -> None:
        """
        Initialize state for a new training run.

        Args:
            total_epochs: Total number of epochs to train
            training_id: Unique identifier for this training run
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
                "training_id": training_id,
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
