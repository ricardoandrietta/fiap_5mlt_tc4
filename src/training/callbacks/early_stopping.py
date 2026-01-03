"""
Early Stopping Callback

This module implements early stopping to prevent overfitting.
"""

from typing import Dict

from loguru import logger

from .base import BaseCallback


class EarlyStoppingCallback(BaseCallback):
    """
    Stop training when validation loss stops improving.
    
    Attributes:
        patience: Number of epochs with no improvement after which training will be stopped
        min_delta: Minimum change in the monitored quantity to qualify as an improvement
        monitor: Metric to monitor (default: "val_loss")
    """
    
    def __init__(
        self,
        patience: int = 10,
        min_delta: float = 0.0,
        monitor: str = "val_loss",
    ):
        """
        Initialize early stopping callback.
        
        Args:
            patience: Number of epochs to wait for improvement
            min_delta: Minimum change to consider as improvement
            monitor: Metric name to monitor
        """
        self.patience = patience
        self.min_delta = min_delta
        self.monitor = monitor
        self.best_loss = float('inf')
        self.counter = 0
        self.stopped_epoch = None
    
    def on_train_begin(self, trainer, **kwargs) -> None:
        """Reset state at the beginning of training."""
        self.best_loss = float('inf')
        self.counter = 0
        self.stopped_epoch = None
    
    def on_epoch_end(self, epoch: int, metrics: Dict[str, float], **kwargs) -> bool:
        """
        Check if training should stop based on validation loss.
        
        Args:
            epoch: Current epoch number
            metrics: Dictionary containing training metrics
            **kwargs: Additional context
        
        Returns:
            True to stop training, False to continue
        """
        current_loss = metrics.get(self.monitor, float('inf'))
        
        # Check if loss improved
        if current_loss < self.best_loss - self.min_delta:
            self.best_loss = current_loss
            self.counter = 0
            logger.debug(
                f"Early stopping: Improvement detected. "
                f"Best {self.monitor}: {self.best_loss:.6f}"
            )
        else:
            self.counter += 1
            logger.debug(
                f"Early stopping: No improvement for {self.counter}/{self.patience} epochs"
            )
        
        # Check if we should stop
        if self.counter >= self.patience:
            self.stopped_epoch = epoch
            logger.info(
                f"Early stopping triggered at epoch {epoch + 1}. "
                f"Best {self.monitor}: {self.best_loss:.6f} "
                f"(epoch {epoch + 1 - self.counter})"
            )
            return True  # Stop training
        
        return False  # Continue training

