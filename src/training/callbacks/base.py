"""
Base Callback Interface

This module defines the abstract base class for training callbacks.
"""

from abc import ABC
from typing import Any, Dict, TYPE_CHECKING

if TYPE_CHECKING:
    from ..trainer import StockModelTrainer


class BaseCallback(ABC):
    """
    Abstract base class for training callbacks.
    
    Callbacks provide hooks into the training loop to inject custom behavior
    without modifying the trainer itself.
    """
    
    def on_train_begin(self, trainer: "StockModelTrainer", **kwargs) -> None:
        """
        Called at the beginning of training.
        
        Args:
            trainer: The trainer instance
            **kwargs: Additional context
        """
        pass
    
    def on_train_end(self, trainer: "StockModelTrainer", **kwargs) -> None:
        """
        Called at the end of training.
        
        Args:
            trainer: The trainer instance
            **kwargs: Additional context
        """
        pass
    
    def on_epoch_begin(self, epoch: int, **kwargs) -> None:
        """
        Called at the beginning of each epoch.
        
        Args:
            epoch: Current epoch number (0-indexed)
            **kwargs: Additional context
        """
        pass
    
    def on_epoch_end(
        self,
        epoch: int,
        metrics: Dict[str, float],
        **kwargs
    ) -> bool:
        """
        Called at the end of each epoch.
        
        Args:
            epoch: Current epoch number (0-indexed)
            metrics: Dictionary of metrics (e.g., {"train_loss": 0.5, "val_loss": 0.6})
            **kwargs: Additional context (may include 'trainer')
        
        Returns:
            True to stop training, False to continue
        """
        return False
    
    def on_batch_end(self, batch_idx: int, loss: float, **kwargs) -> None:
        """
        Called after each training batch.
        
        Args:
            batch_idx: Current batch index
            loss: Loss for the current batch
            **kwargs: Additional context
        """
        pass

