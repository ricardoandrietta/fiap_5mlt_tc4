"""
Modular Training Module

This module provides a clean, modular trainer using callbacks and experiment trackers.
"""

from pathlib import Path
from typing import Dict, List, Optional, Type

import numpy as np
import torch
import torch.nn as nn
from loguru import logger
from torch.utils.data import DataLoader, TensorDataset

from ..models import LSTMStockPredictor
from .callbacks import BaseCallback, EarlyStoppingCallback, ModelCheckpointCallback, ProgressBarCallback
from .config import OptimizerConfig, SchedulerConfig, TrainingConfig
from .dto import TrainingResult
from .evaluate import evaluate_model, plot_training_history
from .trackers import BaseExperimentTracker, MLflowTracker


# ============================================================================
# Optimizer and Scheduler Registries
# ============================================================================

OPTIMIZER_REGISTRY: Dict[str, Type[torch.optim.Optimizer]] = {
    "adam": torch.optim.Adam,
    "adamw": torch.optim.AdamW,
    "sgd": torch.optim.SGD,
    "rmsprop": torch.optim.RMSprop,
}

SCHEDULER_REGISTRY: Dict[str, Type] = {
    "step": torch.optim.lr_scheduler.StepLR,
    "exponential": torch.optim.lr_scheduler.ExponentialLR,
    "cosine": torch.optim.lr_scheduler.CosineAnnealingLR,
    "plateau": torch.optim.lr_scheduler.ReduceLROnPlateau,
}


class StockModelTrainer:
    """
    Modular trainer for LSTM stock prediction model.
    
    Uses dependency injection for callbacks and experiment tracking,
    making it highly customizable and testable.
    """
    
    def __init__(
        self,
        model: LSTMStockPredictor,
        config: TrainingConfig,
        callbacks: Optional[List[BaseCallback]] = None,
        tracker: Optional[BaseExperimentTracker] = None,
    ):
        """
        Initialize the trainer.
        
        Args:
            model: LSTM model to train
            config: Training configuration
            callbacks: List of callbacks for training hooks
            tracker: Experiment tracker (defaults to MLflow)
        """
        self.model = model
        self.config = config
        self.callbacks = callbacks if callbacks is not None else []
        self.tracker = tracker if tracker is not None else MLflowTracker()
        
        # Setup device
        self.device = self._setup_device(config.device)
        self.model = self.model.to(self.device)
        
        # Setup optimizer
        self.optimizer = self._create_optimizer(config.optimizer)
        
        # Setup scheduler (optional)
        self.scheduler = self._create_scheduler(config.scheduler) if config.scheduler else None
        
        # Setup loss function
        self.criterion = nn.MSELoss()
        
        # Training state
        self.best_val_loss = float('inf')
        
        logger.info(
            f"Initialized modular trainer on device: {self.device}, "
            f"optimizer: {config.optimizer.name}, "
            f"callbacks: {len(self.callbacks)}"
        )
    
    def _setup_device(self, device_str: str) -> torch.device:
        """Setup compute device."""
        if device_str == "auto":
            if torch.cuda.is_available():
                return torch.device("cuda")
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                return torch.device("mps")
            else:
                return torch.device("cpu")
        return torch.device(device_str)
    
    def _create_optimizer(self, opt_config: OptimizerConfig) -> torch.optim.Optimizer:
        """
        Create optimizer from configuration using the registry.

        Args:
            opt_config: Optimizer configuration

        Returns:
            Configured optimizer instance

        Raises:
            ValueError: If optimizer name is not in registry
        """
        optimizer_cls = OPTIMIZER_REGISTRY.get(opt_config.name)
        if optimizer_cls is None:
            available = list(OPTIMIZER_REGISTRY.keys())
            raise ValueError(
                f"Unknown optimizer: '{opt_config.name}'. Available: {available}"
            )

        return optimizer_cls(
            self.model.parameters(),
            lr=opt_config.learning_rate,
            weight_decay=opt_config.weight_decay,
            **opt_config.params
        )

    def _create_scheduler(self, sched_config: Optional[SchedulerConfig]):
        """
        Create learning rate scheduler from configuration using the registry.

        Args:
            sched_config: Scheduler configuration (can be None)

        Returns:
            Configured scheduler instance or None

        Raises:
            ValueError: If scheduler name is not in registry
        """
        if not sched_config or not sched_config.enabled:
            return None

        scheduler_cls = SCHEDULER_REGISTRY.get(sched_config.name)
        if scheduler_cls is None:
            available = list(SCHEDULER_REGISTRY.keys())
            raise ValueError(
                f"Unknown scheduler: '{sched_config.name}'. Available: {available}"
            )

        return scheduler_cls(self.optimizer, **sched_config.params)
    
    def _create_dataloader(
        self,
        X: np.ndarray,
        y: np.ndarray,
        batch_size: int,
        shuffle: bool = True,
    ) -> DataLoader:
        """Create PyTorch DataLoader from numpy arrays."""
        X_tensor = torch.FloatTensor(X)
        y_tensor = torch.FloatTensor(y)
        dataset = TensorDataset(X_tensor, y_tensor)
        return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)
    
    def train_epoch(self, train_loader: DataLoader) -> float:
        """Train for one epoch."""
        self.model.train()
        total_loss = 0.0
        
        for batch_idx, (X_batch, y_batch) in enumerate(train_loader):
            X_batch = X_batch.to(self.device)
            y_batch = y_batch.to(self.device)
            
            # Forward pass
            self.optimizer.zero_grad()
            predictions = self.model(X_batch)
            loss = self.criterion(predictions, y_batch)
            
            # Backward pass
            loss.backward()
            
            # Gradient clipping
            if self.config.gradient_clip_norm > 0:
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    max_norm=self.config.gradient_clip_norm
                )
            
            self.optimizer.step()
            
            total_loss += loss.item()
            
            # Callback: on_batch_end
            for callback in self.callbacks:
                callback.on_batch_end(batch_idx, loss.item())
        
        return total_loss / len(train_loader)
    
    def validate(self, val_loader: DataLoader) -> float:
        """Validate the model."""
        self.model.eval()
        total_loss = 0.0
        
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch = X_batch.to(self.device)
                y_batch = y_batch.to(self.device)
                
                predictions = self.model(X_batch)
                loss = self.criterion(predictions, y_batch)
                total_loss += loss.item()
        
        return total_loss / len(val_loader)
    
    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        model_save_path: Optional[Path] = None,
        X_test: Optional[np.ndarray] = None,
        y_test: Optional[np.ndarray] = None,
        preprocessor=None,
        evaluation_output_dir: Optional[Path] = None,
        register_model: bool = False,
        model_name: Optional[str] = None,
    ) -> TrainingResult:
        """
        Full training loop using callbacks and experiment tracking.

        Args:
            X_train: Training features
            y_train: Training targets
            X_val: Validation features
            y_val: Validation targets
            model_save_path: Optional path to save final model
            X_test: Optional test features for model evaluation
            y_test: Optional test targets for model evaluation
            preprocessor: Optional preprocessor with inverse_transform_target method
            evaluation_output_dir: Optional directory to save evaluation plots
            register_model: Whether to register the trained model in MLflow Model Registry
            model_name: Name for the registered model (required if register_model=True)

        Returns:
            TrainingResult with training history, metadata, and evaluation results (if test data provided)
        """
        # Create data loaders
        train_loader = self._create_dataloader(
            X_train, y_train, self.config.batch_size, shuffle=True
        )
        val_loader = self._create_dataloader(
            X_val, y_val, self.config.batch_size, shuffle=False
        )
        
        # Training history
        history = {"train_loss": [], "val_loss": []}
        early_stopped = False
        
        # Start experiment tracking
        self.tracker.start_run(self.config.experiment_name)
        self.tracker.log_params(self._get_training_params())
        
        # Callback: on_train_begin
        for callback in self.callbacks:
            callback.on_train_begin(trainer=self)
        
        # Training loop
        for epoch in range(self.config.epochs):
            # Callback: on_epoch_begin
            for callback in self.callbacks:
                callback.on_epoch_begin(epoch)
            
            # Train and validate
            train_loss = self.train_epoch(train_loader)
            val_loss = self.validate(val_loader)
            
            # Update history
            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)
            
            # Track best model
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
            
            # Log metrics
            metrics = {
                "train_loss": train_loss,
                "val_loss": val_loss,
                "learning_rate": self.optimizer.param_groups[0]['lr'],
            }
            self.tracker.log_metrics(metrics, step=epoch)
            
            # Update scheduler
            if self.scheduler is not None:
                if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    self.scheduler.step(val_loss)
                else:
                    self.scheduler.step()
            
            # Callback: on_epoch_end (can stop training)
            stop_training = False
            for callback in self.callbacks:
                if callback.on_epoch_end(epoch, metrics, trainer=self):
                    stop_training = True
                    early_stopped = True
            
            if stop_training:
                break
        
        # Callback: on_train_end
        for callback in self.callbacks:
            callback.on_train_end(trainer=self)
        
        # Save final model if path provided
        if model_save_path:
            from ..models import save_model
            save_model(
                self.model,
                model_save_path,
                config={
                    "best_val_loss": self.best_val_loss,
                    "total_epochs": len(history["train_loss"]),
                }
            )
            self.tracker.log_artifact(str(model_save_path))

            # Register model in MLflow Model Registry if requested
            if register_model and model_name:
                if isinstance(self.tracker, MLflowTracker):
                    model_uri = self.tracker.register_model(
                        model_path=model_save_path,
                        model_name=model_name,
                        tags={
                            "best_val_loss": self.best_val_loss,
                            "total_epochs": len(history["train_loss"]),
                            "early_stopped": early_stopped,
                            "created_by": "StockModelTrainer"
                        }
                    )
                    if model_uri:
                        logger.info(f"Model registered successfully: {model_uri}")
                    else:
                        logger.warning("Model registration failed")
                else:
                    logger.warning("Model registration requires MLflowTracker")

        # End experiment tracking
        self.tracker.end_run()
        
        # Find best epoch
        best_epoch = int(np.argmin(history["val_loss"]))

        # Perform model evaluation if test data is provided
        evaluation_results = None
        if X_test is not None and y_test is not None and preprocessor is not None:
            logger.info("Starting model evaluation on test data...")
            try:
                evaluation_results = evaluate_model(
                    model=self.model,
                    X_test=X_test,
                    y_test=y_test,
                    preprocessor=preprocessor,
                    output_dir=evaluation_output_dir,
                )

                # Log evaluation metrics to tracker
                if evaluation_results and "metrics" in evaluation_results:
                    self.tracker.log_metrics(evaluation_results["metrics"], step=len(history["train_loss"]))
                    logger.info(f"Evaluation completed. Metrics: {evaluation_results['metrics']}")

            except Exception as e:
                logger.error(f"Model evaluation failed: {e}")
                evaluation_results = None

        # Generate training history plot
        if evaluation_output_dir:
            try:
                history_plot_path = evaluation_output_dir / "training_history.png"
                plot_training_history(
                    history={"train_loss": history["train_loss"], "val_loss": history["val_loss"], "best_epoch": best_epoch},
                    save_path=history_plot_path
                )
            except Exception as e:
                logger.warning(f"Failed to generate training history plot: {e}")

        # Return structured result
        return TrainingResult(
            train_losses=history["train_loss"],
            val_losses=history["val_loss"],
            best_epoch=best_epoch,
            best_val_loss=float(np.min(history["val_loss"])),
            total_epochs_run=len(history["train_loss"]),
            early_stopped=early_stopped,
            experiment_run_id=self.tracker.get_run_id(),
            model_path=str(model_save_path) if model_save_path else None,
            evaluation_metrics=evaluation_results.get("metrics") if evaluation_results else None,
            predictions_plot_path=evaluation_results.get("predictions_plot") if evaluation_results else None,
            residuals_plot_path=evaluation_results.get("residuals_plot") if evaluation_results else None,
        )
    
    def _get_training_params(self) -> dict:
        """Get parameters to log to experiment tracker."""
        return {
            "epochs": self.config.epochs,
            "batch_size": self.config.batch_size,
            "optimizer": self.config.optimizer.name,
            "learning_rate": self.config.optimizer.learning_rate,
            "weight_decay": self.config.optimizer.weight_decay,
            "gradient_clip_norm": self.config.gradient_clip_norm,
            "device": str(self.device),
            **self.model.get_config(),
        }
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Make predictions with the trained model."""
        self.model.eval()
        X_tensor = torch.FloatTensor(X).to(self.device)
        
        with torch.no_grad():
            predictions = self.model(X_tensor)
        
        return predictions.cpu().numpy()

