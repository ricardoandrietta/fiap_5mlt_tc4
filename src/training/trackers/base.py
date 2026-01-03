"""
Base Experiment Tracker Interface

This module defines the abstract interface for experiment tracking.
"""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, Optional, Union


class BaseExperimentTracker(ABC):
    """
    Abstract interface for experiment tracking systems.
    
    Allows swapping between different tracking backends (MLflow, Weights & Biases, etc.)
    without changing trainer code.
    """
    
    @abstractmethod
    def start_run(self, experiment_name: str) -> Any:
        """
        Start a new experiment run.
        
        Args:
            experiment_name: Name of the experiment
        
        Returns:
            Run object or identifier
        """
        pass
    
    @abstractmethod
    def log_params(self, params: Dict[str, Any]) -> None:
        """
        Log parameters for the current run.
        
        Args:
            params: Dictionary of parameters to log
        """
        pass
    
    @abstractmethod
    def log_metrics(
        self,
        metrics: Dict[str, float],
        step: Optional[int] = None
    ) -> None:
        """
        Log metrics for the current run.
        
        Args:
            metrics: Dictionary of metrics to log
            step: Optional step number (e.g., epoch number)
        """
        pass
    
    @abstractmethod
    def log_artifact(self, path: str) -> None:
        """
        Log an artifact file.
        
        Args:
            path: Path to the artifact file
        """
        pass
    
    @abstractmethod
    def end_run(self) -> None:
        """End the current run."""
        pass
    
    @abstractmethod
    def get_run_id(self) -> Optional[str]:
        """
        Get the current run ID.

        Returns:
            Run ID string, or None if no active run
        """
        pass

    def register_model(
        self,
        model_path: Union[str, Path],
        model_name: str,
        tags: Optional[Dict[str, Any]] = None
    ) -> Optional[str]:
        """
        Register a model in the model registry.

        Args:
            model_path: Path to the saved model
            model_name: Name for the registered model
            tags: Optional tags to add to the model version

        Returns:
            Model version URI if successful, None otherwise
        """
        # Default implementation - not all trackers support model registry
        return None

    def transition_model_stage(
        self,
        model_name: str,
        version: Union[str, int],
        stage: str,
        archive_existing_versions: bool = False
    ) -> bool:
        """
        Transition a model version to a different stage.

        Args:
            model_name: Name of the registered model
            version: Model version number or "latest"
            stage: Target stage ("Development", "Staging", "Production", "Archived")
            archive_existing_versions: Whether to archive existing versions in target stage

        Returns:
            True if successful, False otherwise
        """
        # Default implementation - not all trackers support model registry
        return False

    def get_model_uri(
        self,
        model_name: str,
        stage: str = "Production",
        version: Optional[Union[str, int]] = None
    ) -> Optional[str]:
        """
        Get the URI for a registered model.

        Args:
            model_name: Name of the registered model
            stage: Stage of the model ("Development", "Staging", "Production")
            version: Specific version number, or None to get latest in stage

        Returns:
            Model URI if found, None otherwise
        """
        # Default implementation - not all trackers support model registry
        return None

    def list_model_versions(self, model_name: str) -> list:
        """
        List all versions of a registered model.

        Args:
            model_name: Name of the registered model

        Returns:
            List of model version dictionaries
        """
        # Default implementation - not all trackers support model registry
        return []

