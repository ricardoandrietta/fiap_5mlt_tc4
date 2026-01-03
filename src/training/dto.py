"""
Data Transfer Objects for Training

This module defines DTOs used across the training pipeline.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional


@dataclass
class TrainingResult:
    """
    Structured result from model training.
    
    Attributes:
        train_losses: Training loss per epoch
        val_losses: Validation loss per epoch
        best_epoch: Epoch with best validation loss
        best_val_loss: Best validation loss achieved
        total_epochs_run: Total number of epochs executed
        early_stopped: Whether training stopped early
        experiment_run_id: Experiment tracking run ID (if using tracker)
        model_path: Path where final model was saved (if saved)
    """
    
    # Training history
    train_losses: List[float]
    val_losses: List[float]
    
    # Best model info
    best_epoch: int
    best_val_loss: float
    
    # Training metadata
    total_epochs_run: int
    early_stopped: bool
    experiment_run_id: Optional[str] = None
    
    # Model save location
    model_path: Optional[str] = None

    # Evaluation metrics (if test data provided)
    evaluation_metrics: Optional[Dict[str, float]] = None
    predictions_plot_path: Optional[str] = None
    residuals_plot_path: Optional[str] = None
    
    @property
    def final_train_loss(self) -> float:
        """Get the final training loss."""
        return self.train_losses[-1] if self.train_losses else float('inf')
    
    @property
    def final_val_loss(self) -> float:
        """Get the final validation loss."""
        return self.val_losses[-1] if self.val_losses else float('inf')
    
    @property
    def improvement_over_epochs(self) -> float:
        """
        Calculate improvement in validation loss from first to best epoch.
        
        Returns:
            Percentage improvement (positive means better)
        """
        if not self.val_losses or len(self.val_losses) == 0:
            return 0.0
        
        first_loss = self.val_losses[0]
        if first_loss == 0:
            return 0.0
        
        return ((first_loss - self.best_val_loss) / first_loss) * 100
    
    def __str__(self) -> str:
        """Return human-readable summary of training."""
        status = "Early stopped" if self.early_stopped else "Completed"
        return (
            f"Training {status}: "
            f"{self.total_epochs_run} epochs, "
            f"best epoch: {self.best_epoch + 1}, "
            f"best val loss: {self.best_val_loss:.6f}, "
            f"improvement: {self.improvement_over_epochs:.2f}%"
        )

