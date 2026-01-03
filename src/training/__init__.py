"""
Training Module

This package provides modular, testable training functionality for LSTM stock prediction.

Public API:
    - StockModelTrainer: Main trainer class
    - TrainingConfig, OptimizerConfig, SchedulerConfig: Configuration classes
    - TrainingResult: Structured training result DTO
    - Callbacks: EarlyStoppingCallback, ModelCheckpointCallback, ProgressBarCallback
    - Trackers: MLflowTracker, NoOpTracker
"""

# Core trainer
from .trainer import StockModelTrainer

# Configuration
from .config import (
    OptimizerConfig,
    SchedulerConfig,
    TrainingConfig,
    get_config,
    set_config,
)

# Data transfer objects
from .dto import TrainingResult

# Callbacks
from .callbacks import (
    BaseCallback,
    EarlyStoppingCallback,
    ModelCheckpointCallback,
    ProgressBarCallback,
)

# Experiment trackers
from .trackers import (
    BaseExperimentTracker,
    MLflowTracker,
    NoOpTracker,
)

# Model registry utilities
from .model_registry import (
    list_model_versions,
    transition_model_stage,
    get_model_uri,
)

__all__ = [
    # Trainer
    "StockModelTrainer",
    # Config
    "TrainingConfig",
    "OptimizerConfig",
    "SchedulerConfig",
    "get_config",
    "set_config",
    # DTO
    "TrainingResult",
    # Callbacks
    "BaseCallback",
    "EarlyStoppingCallback",
    "ModelCheckpointCallback",
    "ProgressBarCallback",
    # Trackers
    "BaseExperimentTracker",
    "MLflowTracker",
    "NoOpTracker",
    # Model Registry
    "list_model_versions",
    "transition_model_stage",
    "get_model_uri",
]

