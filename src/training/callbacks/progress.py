"""
Progress Bar Callback

This module implements a progress bar for training visualization.
"""

from typing import Dict, Optional

from tqdm import tqdm

from .base import BaseCallback


class ProgressBarCallback(BaseCallback):
    """
    Display a progress bar during training.
    
    Uses tqdm to show training progress with real-time metrics.
    """
    
    def __init__(self, total_epochs: int):
        """
        Initialize progress bar callback.
        
        Args:
            total_epochs: Total number of epochs for the progress bar
        """
        self.total_epochs = total_epochs
        self.progress_bar: Optional[tqdm] = None
    
    def on_train_begin(self, trainer, **kwargs) -> None:
        """Create progress bar at training start."""
        self.progress_bar = tqdm(
            range(self.total_epochs),
            desc="Training",
            unit="epoch"
        )
    
    def on_epoch_end(self, epoch: int, metrics: Dict[str, float], **kwargs) -> bool:
        """Update progress bar with current metrics."""
        if self.progress_bar is not None:
            # Format metrics for display
            postfix = {
                k: f"{v:.6f}" if isinstance(v, float) else v
                for k, v in metrics.items()
            }
            self.progress_bar.set_postfix(postfix)
            self.progress_bar.update(1)
        
        return False  # Never stop training
    
    def on_train_end(self, trainer, **kwargs) -> None:
        """Close progress bar at training end."""
        if self.progress_bar is not None:
            self.progress_bar.close()

