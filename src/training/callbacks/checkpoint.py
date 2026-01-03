"""
Model Checkpoint Callback

This module implements checkpointing to save model during training.
"""

from pathlib import Path
from typing import Dict, Optional, TYPE_CHECKING

from loguru import logger

from .base import BaseCallback

if TYPE_CHECKING:
    from ..trainer import StockModelTrainer


class ModelCheckpointCallback(BaseCallback):
    """
    Save model checkpoints during training.
    
    Can save either:
    - Best model only (based on validation loss)
    - Periodic checkpoints every N epochs
    - Both
    
    Attributes:
        save_dir: Directory to save checkpoints
        save_best_only: If True, only save when validation improves
        every_n_epochs: Save checkpoint every N epochs (if save_best_only=False)
        monitor: Metric to monitor for best model
    """
    
    def __init__(
        self,
        save_dir: Path,
        save_best_only: bool = True,
        every_n_epochs: int = 5,
        monitor: str = "val_loss",
    ):
        """
        Initialize checkpoint callback.
        
        Args:
            save_dir: Directory to save model checkpoints
            save_best_only: Only save when model improves
            every_n_epochs: Save periodic checkpoints every N epochs
            monitor: Metric to monitor for best model
        """
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.save_best_only = save_best_only
        self.every_n_epochs = every_n_epochs
        self.monitor = monitor
        self.best_loss = float('inf')
        self.best_state = None
        self.best_epoch = None
    
    def on_train_begin(self, trainer: "StockModelTrainer", **kwargs) -> None:
        """Reset state at training start."""
        self.best_loss = float('inf')
        self.best_state = None
        self.best_epoch = None
    
    def on_epoch_end(
        self,
        epoch: int,
        metrics: Dict[str, float],
        **kwargs
    ) -> bool:
        """
        Save checkpoint if conditions are met.
        
        Args:
            epoch: Current epoch number
            metrics: Dictionary containing training metrics
            **kwargs: Additional context (should include 'trainer')
        
        Returns:
            False (never stops training)
        """
        trainer = kwargs.get('trainer')
        if trainer is None:
            logger.warning("Trainer not provided to checkpoint callback")
            return False
        
        current_loss = metrics.get(self.monitor, float('inf'))
        
        # Save best model
        if self.save_best_only and current_loss < self.best_loss:
            self.best_loss = current_loss
            self.best_epoch = epoch
            # Deep copy the state dict (ensure CPU copy to avoid device issues)
            self.best_state = {
                k: v.detach().cpu().clone()
                for k, v in trainer.model.state_dict().items()
            }
            logger.info(
                f"Checkpoint: New best model at epoch {epoch + 1} "
                f"({self.monitor}: {current_loss:.6f})"
            )
        
        # Save periodic checkpoints
        if not self.save_best_only and (epoch + 1) % self.every_n_epochs == 0:
            checkpoint_path = self.save_dir / f"checkpoint_epoch_{epoch+1}.pth"
            self._save_checkpoint(trainer, checkpoint_path, epoch, metrics)
            logger.info(f"Checkpoint: Saved periodic checkpoint at epoch {epoch + 1}")
        
        return False  # Never stop training
    
    def on_train_end(self, trainer: "StockModelTrainer", **kwargs) -> None:
        """Save final best model at end of training."""
        if self.save_best_only and self.best_state is not None:
            # Restore and save best model
            trainer.model.load_state_dict(self.best_state)
            best_path = self.save_dir / "best_model.pth"
            self._save_checkpoint(
                trainer,
                best_path,
                self.best_epoch,
                {self.monitor: self.best_loss}
            )
            logger.info(
                f"Checkpoint: Saved best model from epoch {self.best_epoch + 1} "
                f"({self.monitor}: {self.best_loss:.6f})"
            )
    
    def _save_checkpoint(
        self,
        trainer: "StockModelTrainer",
        path: Path,
        epoch: int,
        metrics: Dict[str, float]
    ) -> None:
        """
        Save a checkpoint to disk.
        
        Args:
            trainer: Trainer instance
            path: Path to save checkpoint
            epoch: Current epoch
            metrics: Current metrics
        """
        from ...models import save_model
        
        save_model(
            trainer.model,
            path,
            config={
                "epoch": epoch,
                "metrics": metrics,
                "learning_rate": trainer.config.optimizer.learning_rate,
            }
        )

