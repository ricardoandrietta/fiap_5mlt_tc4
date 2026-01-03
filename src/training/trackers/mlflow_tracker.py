"""
MLflow Experiment Tracker

This module implements experiment tracking and model registry using MLflow.
"""

from pathlib import Path
from typing import Any, Dict, Optional, Union

import mlflow
import mlflow.pytorch
from loguru import logger

from .base import BaseExperimentTracker


class MLflowTracker(BaseExperimentTracker):
    """
    MLflow implementation of experiment tracker.
    
    Attributes:
        tracking_uri: MLflow tracking server URI
    """
    
    def __init__(self, tracking_uri: Optional[str] = None):
        """
        Initialize MLflow tracker.
        
        Args:
            tracking_uri: Optional MLflow tracking server URI
        """
        self.tracking_uri = tracking_uri
        self._run = None
        
        if tracking_uri:
            mlflow.set_tracking_uri(tracking_uri)
            logger.info(f"MLflow tracking URI set to: {tracking_uri}")
    
    def start_run(self, experiment_name: str) -> Any:
        """
        Start a new MLflow run.
        
        Args:
            experiment_name: Name of the experiment
        
        Returns:
            MLflow run object
        """
        mlflow.set_experiment(experiment_name)
        self._run = mlflow.start_run()
        logger.info(f"Started MLflow run: {self._run.info.run_id}")
        return self._run
    
    def log_params(self, params: Dict[str, Any]) -> None:
        """
        Log parameters to MLflow.
        
        Args:
            params: Dictionary of parameters
        """
        try:
            mlflow.log_params(params)
        except Exception as e:
            logger.warning(f"Failed to log params to MLflow: {e}")
    
    def log_metrics(
        self,
        metrics: Dict[str, float],
        step: Optional[int] = None
    ) -> None:
        """
        Log metrics to MLflow.
        
        Args:
            metrics: Dictionary of metrics
            step: Optional step number
        """
        try:
            mlflow.log_metrics(metrics, step=step)
        except Exception as e:
            logger.warning(f"Failed to log metrics to MLflow: {e}")
    
    def log_artifact(self, path: str) -> None:
        """
        Log an artifact to MLflow.
        
        Args:
            path: Path to the artifact file
        """
        try:
            mlflow.log_artifact(path)
        except Exception as e:
            logger.warning(f"Failed to log artifact to MLflow: {e}")
    
    def end_run(self) -> None:
        """End the current MLflow run."""
        if self._run is not None:
            mlflow.end_run()
            logger.info(f"Ended MLflow run: {self._run.info.run_id}")
            self._run = None
    
    def get_run_id(self) -> Optional[str]:
        """
        Get the current run ID.

        Returns:
            Run ID string, or None if no active run
        """
        if self._run is not None:
            return self._run.info.run_id
        return None

    def register_model(
        self,
        model_path: Union[str, Path],
        model_name: str,
        tags: Optional[Dict[str, Any]] = None
    ) -> Optional[str]:
        """
        Register a model in MLflow Model Registry.

        Args:
            model_path: Path to the saved PyTorch model
            model_name: Name for the registered model
            tags: Optional tags to add to the model version

        Returns:
            Model version URI if successful, None otherwise
        """
        try:
            # Log the model as an artifact first if we have an active run
            if self._run is not None:
                mlflow.pytorch.log_model(
                    pytorch_model=mlflow.pytorch.load_model(str(model_path)),
                    artifact_path="model",
                    registered_model_name=model_name
                )

                # Get the registered model version
                client = mlflow.tracking.MlflowClient()
                versions = client.search_model_versions(f"name='{model_name}'")
                if versions:
                    latest_version = max(versions, key=lambda v: int(v.version))
                    version_uri = f"models:/{model_name}/{latest_version.version}"

                    # Add tags if provided
                    if tags:
                        for key, value in tags.items():
                            client.set_model_version_tag(
                                model_name, latest_version.version, key, str(value)
                            )

                    logger.info(f"Model registered as: {version_uri}")
                    return version_uri

            else:
                logger.warning("No active MLflow run. Cannot register model.")
                return None

        except Exception as e:
            logger.error(f"Failed to register model: {e}")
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
        try:
            client = mlflow.tracking.MlflowClient()

            # Handle "latest" version
            if version == "latest":
                versions = client.search_model_versions(f"name='{model_name}'")
                if not versions:
                    logger.error(f"No versions found for model '{model_name}'")
                    return False
                version = max(versions, key=lambda v: int(v.version)).version

            # Archive existing versions in target stage if requested
            if archive_existing_versions:
                existing_versions = client.search_model_versions(
                    f"name='{model_name}' and current_stage='{stage}'"
                )
                for existing_version in existing_versions:
                    client.transition_model_version_stage(
                        model_name, existing_version.version, "Archived"
                    )
                    logger.info(f"Archived version {existing_version.version} of {model_name}")

            # Transition the target version
            client.transition_model_version_stage(model_name, str(version), stage)
            logger.info(f"Transitioned {model_name} version {version} to {stage}")
            return True

        except Exception as e:
            logger.error(f"Failed to transition model stage: {e}")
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
        try:
            client = mlflow.tracking.MlflowClient()

            if version is not None:
                # Get specific version
                model_version = client.get_model_version(model_name, str(version))
                return f"models:/{model_name}/{model_version.version}"
            else:
                # Get latest version in specified stage
                versions = client.search_model_versions(
                    f"name='{model_name}' and current_stage='{stage}'"
                )
                if versions:
                    latest_version = max(versions, key=lambda v: int(v.version))
                    return f"models:/{model_name}/{latest_version.version}"

            logger.warning(f"No model found: {model_name} (stage: {stage}, version: {version})")
            return None

        except Exception as e:
            logger.error(f"Failed to get model URI: {e}")
            return None

    def list_model_versions(self, model_name: str) -> list:
        """
        List all versions of a registered model.

        Args:
            model_name: Name of the registered model

        Returns:
            List of model version dictionaries
        """
        try:
            client = mlflow.tracking.MlflowClient()
            versions = client.search_model_versions(f"name='{model_name}'")

            version_info = []
            for version in versions:
                version_info.append({
                    "version": version.version,
                    "stage": version.current_stage,
                    "creation_timestamp": version.creation_timestamp,
                    "run_id": version.run_id,
                    "description": getattr(version, 'description', None)
                })

            return version_info

        except Exception as e:
            logger.error(f"Failed to list model versions: {e}")
            return []

