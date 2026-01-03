"""
No-Op Experiment Tracker

This module implements a no-op tracker for testing.
"""

from typing import Any, Dict, Optional

from .base import BaseExperimentTracker


class NoOpTracker(BaseExperimentTracker):
    """
    No-op implementation of experiment tracker.
    
    Does nothing - useful for testing without MLflow dependencies.
    """
    
    def start_run(self, experiment_name: str) -> Any:
        """Start run (no-op)."""
        return None
    
    def log_params(self, params: Dict[str, Any]) -> None:
        """Log params (no-op)."""
        pass
    
    def log_metrics(
        self,
        metrics: Dict[str, float],
        step: Optional[int] = None
    ) -> None:
        """Log metrics (no-op)."""
        pass
    
    def log_artifact(self, path: str) -> None:
        """Log artifact (no-op)."""
        pass
    
    def end_run(self) -> None:
        """End run (no-op)."""
        pass
    
    def get_run_id(self) -> Optional[str]:
        """Get run ID (always None for no-op)."""
        return None

