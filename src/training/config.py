"""
Training Configuration

This module provides configuration classes for the training pipeline.
"""

import os
from dataclasses import dataclass, field
from typing import Dict, Literal, Optional


@dataclass
class OptimizerConfig:
    """
    Configuration for optimizer.
    
    Attributes:
        name: Optimizer name ("adam", "sgd", "adamw", "rmsprop")
        learning_rate: Learning rate
        weight_decay: L2 regularization weight decay
        params: Additional optimizer-specific parameters
    """
    name: Literal["adam", "sgd", "adamw", "rmsprop"] = "adam"
    learning_rate: float = 0.001
    weight_decay: float = 0.0
    params: Dict = field(default_factory=dict)


@dataclass
class SchedulerConfig:
    """
    Configuration for learning rate scheduler.
    
    Attributes:
        enabled: Whether to use a scheduler
        name: Scheduler name ("step", "exponential", "cosine", "plateau")
        params: Scheduler-specific parameters
    """
    enabled: bool = False
    name: Literal["step", "exponential", "cosine", "plateau"] = "plateau"
    params: Dict = field(default_factory=dict)


@dataclass
class TrainingConfig:
    """
    Complete training configuration.
    
    Attributes:
        epochs: Maximum number of training epochs
        batch_size: Batch size for training
        optimizer: Optimizer configuration
        scheduler: Optional scheduler configuration
        gradient_clip_norm: Max norm for gradient clipping
        enable_early_stopping: Whether to use early stopping
        early_stopping_patience: Epochs to wait before early stopping
        early_stopping_min_delta: Minimum change to qualify as improvement
        enable_checkpointing: Whether to save checkpoints
        checkpoint_every_n_epochs: Save checkpoint every N epochs
        save_best_only: Only save best model checkpoint
        experiment_name: Name for experiment tracking
        enable_progress_bar: Show progress bar during training
        device: Device to train on ("auto", "cpu", "cuda", "mps")
    """
    
    # Training hyperparameters
    epochs: int = 100
    batch_size: int = 32
    
    # Optimizer settings
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    
    # Scheduler settings
    scheduler: Optional[SchedulerConfig] = None
    
    # Regularization
    gradient_clip_norm: float = 1.0
    
    # Early stopping
    enable_early_stopping: bool = True
    early_stopping_patience: int = 10
    early_stopping_min_delta: float = 0.0
    
    # Checkpointing
    enable_checkpointing: bool = True
    checkpoint_every_n_epochs: int = 5
    save_best_only: bool = True
    
    # Experiment tracking
    experiment_name: str = "lstm-stock-predictor"
    enable_progress_bar: bool = True
    
    # Device
    device: str = "auto"  # "auto", "cpu", "cuda", "mps"

    def __post_init__(self):
        """Validate training configuration."""
        if self.epochs < 1:
            raise ValueError(f"epochs must be >= 1, got {self.epochs}")
        if self.batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {self.batch_size}")
        if self.gradient_clip_norm < 0:
            raise ValueError(f"gradient_clip_norm must be >= 0, got {self.gradient_clip_norm}")
        if self.early_stopping_patience < 1:
            raise ValueError(f"early_stopping_patience must be >= 1, got {self.early_stopping_patience}")
        if self.device not in ("auto", "cpu", "cuda", "mps"):
            raise ValueError(f"device must be 'auto', 'cpu', 'cuda', or 'mps', got {self.device}")

    @classmethod
    def for_testing(cls) -> "TrainingConfig":
        """
        Create configuration optimized for testing.
        
        Returns:
            TrainingConfig with settings suitable for unit tests
        """
        return cls(
            epochs=3,
            batch_size=8,
            enable_early_stopping=False,
            enable_checkpointing=False,
            enable_progress_bar=False,
        )
    
    @classmethod
    def from_env(cls) -> "TrainingConfig":
        """
        Load configuration from environment variables.
        
        Environment variables:
            TRAINING_EPOCHS: Number of epochs
            TRAINING_BATCH_SIZE: Batch size
            TRAINING_LEARNING_RATE: Learning rate
            TRAINING_DEVICE: Device to use
        
        Returns:
            TrainingConfig instance with values from environment
        """
        optimizer_config = OptimizerConfig(
            learning_rate=float(os.getenv("TRAINING_LEARNING_RATE", "0.001"))
        )
        
        return cls(
            epochs=int(os.getenv("TRAINING_EPOCHS", "100")),
            batch_size=int(os.getenv("TRAINING_BATCH_SIZE", "32")),
            optimizer=optimizer_config,
            device=os.getenv("TRAINING_DEVICE", "auto"),
        )


# Global default configuration
_default_config: TrainingConfig = TrainingConfig()


def get_config() -> TrainingConfig:
    """Get the current global training configuration."""
    return _default_config


def set_config(config: TrainingConfig) -> None:
    """Set the global training configuration."""
    global _default_config
    _default_config = config

