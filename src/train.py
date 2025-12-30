"""
Training Module

This module handles the training pipeline for the LSTM model with MLflow tracking.
"""

import os
from pathlib import Path
from typing import Optional, Union

import mlflow
import numpy as np
import torch
import torch.nn as nn
from loguru import logger
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from .model import LSTMStockPredictor, save_model


class StockModelTrainer:
    """
    Trainer class for the LSTM stock prediction model.
    
    Handles training loop, validation, early stopping, and MLflow tracking.
    """
    
    def __init__(
        self,
        model: LSTMStockPredictor,
        device: Optional[torch.device] = None,
        learning_rate: float = 0.001,
        mlflow_tracking_uri: Optional[str] = None,
        experiment_name: str = "lstm-stock-predictor",
    ):
        """
        Initialize the trainer.
        
        Args:
            model: LSTM model to train
            device: Device to train on (CPU/GPU)
            learning_rate: Learning rate for optimizer
            mlflow_tracking_uri: MLflow tracking server URI
            experiment_name: Name for MLflow experiment
        """
        self.device = device or torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.model = model.to(self.device)
        self.learning_rate = learning_rate
        
        # Loss and optimizer
        self.criterion = nn.MSELoss()
        self.optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
        
        # MLflow setup
        if mlflow_tracking_uri:
            mlflow.set_tracking_uri(mlflow_tracking_uri)
        mlflow.set_experiment(experiment_name)
        
        self.experiment_name = experiment_name
        self.best_val_loss = float("inf")
        
        logger.info(
            f"Initialized trainer on device: {self.device}, "
            f"learning_rate: {learning_rate}"
        )
    
    def _create_dataloader(
        self,
        X: np.ndarray,
        y: np.ndarray,
        batch_size: int,
        shuffle: bool = True,
    ) -> DataLoader:
        """
        Create a PyTorch DataLoader from numpy arrays.
        
        Args:
            X: Feature sequences
            y: Target values
            batch_size: Batch size
            shuffle: Whether to shuffle data
            
        Returns:
            DataLoader instance
        """
        X_tensor = torch.FloatTensor(X)
        y_tensor = torch.FloatTensor(y)
        
        dataset = TensorDataset(X_tensor, y_tensor)
        return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)
    
    def train_epoch(self, train_loader: DataLoader) -> float:
        """
        Train for one epoch.
        
        Args:
            train_loader: Training data loader
            
        Returns:
            Average training loss for the epoch
        """
        self.model.train()
        total_loss = 0.0
        
        for X_batch, y_batch in train_loader:
            X_batch = X_batch.to(self.device)
            y_batch = y_batch.to(self.device)
            
            # Forward pass
            self.optimizer.zero_grad()
            predictions = self.model(X_batch)
            loss = self.criterion(predictions, y_batch)
            
            # Backward pass
            loss.backward()
            
            # Gradient clipping to prevent exploding gradients
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            self.optimizer.step()
            
            total_loss += loss.item()
        
        return total_loss / len(train_loader)
    
    def validate(self, val_loader: DataLoader) -> float:
        """
        Validate the model.
        
        Args:
            val_loader: Validation data loader
            
        Returns:
            Average validation loss
        """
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
        epochs: int = 100,
        batch_size: int = 32,
        early_stopping_patience: int = 10,
        model_save_path: Optional[Union[str, Path]] = None,
    ) -> dict:
        """
        Full training loop with MLflow tracking.
        
        Args:
            X_train: Training features
            y_train: Training targets
            X_val: Validation features
            y_val: Validation targets
            epochs: Maximum number of epochs
            batch_size: Batch size
            early_stopping_patience: Epochs to wait before early stopping
            model_save_path: Path to save the best model
            
        Returns:
            Dictionary with training history
        """
        # Create data loaders
        train_loader = self._create_dataloader(X_train, y_train, batch_size, shuffle=True)
        val_loader = self._create_dataloader(X_val, y_val, batch_size, shuffle=False)
        
        # Training history
        history = {
            "train_loss": [],
            "val_loss": [],
            "best_epoch": 0,
        }
        
        # Early stopping variables
        patience_counter = 0
        best_model_state = None
        
        # Start MLflow run
        with mlflow.start_run() as run:
            # Log hyperparameters
            mlflow.log_params({
                "learning_rate": self.learning_rate,
                "epochs": epochs,
                "batch_size": batch_size,
                "early_stopping_patience": early_stopping_patience,
                **self.model.get_config(),
            })
            
            logger.info(f"Started MLflow run: {run.info.run_id}")
            
            # Training loop
            progress_bar = tqdm(range(epochs), desc="Training")
            
            for epoch in progress_bar:
                # Train
                train_loss = self.train_epoch(train_loader)
                
                # Validate
                val_loss = self.validate(val_loader)
                
                # Log metrics
                mlflow.log_metrics({
                    "train_loss": train_loss,
                    "val_loss": val_loss,
                }, step=epoch)
                
                history["train_loss"].append(train_loss)
                history["val_loss"].append(val_loss)
                
                # Update progress bar
                progress_bar.set_postfix({
                    "train_loss": f"{train_loss:.6f}",
                    "val_loss": f"{val_loss:.6f}",
                })
                
                # Check for improvement
                if val_loss < self.best_val_loss:
                    self.best_val_loss = val_loss
                    history["best_epoch"] = epoch
                    patience_counter = 0
                    best_model_state = self.model.state_dict().copy()
                    
                    logger.info(
                        f"Epoch {epoch + 1}: New best val_loss: {val_loss:.6f}"
                    )
                else:
                    patience_counter += 1
                
                # Early stopping check
                if patience_counter >= early_stopping_patience:
                    logger.info(
                        f"Early stopping triggered at epoch {epoch + 1}"
                    )
                    break
            
            # Restore best model
            if best_model_state is not None:
                self.model.load_state_dict(best_model_state)
            
            # Save model
            if model_save_path:
                model_save_path = Path(model_save_path)
                save_model(
                    self.model,
                    model_save_path,
                    config={
                        "learning_rate": self.learning_rate,
                        "epochs_trained": len(history["train_loss"]),
                        "best_epoch": history["best_epoch"],
                        "best_val_loss": self.best_val_loss,
                    },
                )
                
                # Log model artifact to MLflow
                mlflow.log_artifact(str(model_save_path))
            
            # Log final metrics
            mlflow.log_metrics({
                "best_val_loss": self.best_val_loss,
                "total_epochs": len(history["train_loss"]),
            })
            
            history["run_id"] = run.info.run_id
        
        return history
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Make predictions with the trained model.
        
        Args:
            X: Input features
            
        Returns:
            Predictions as numpy array
        """
        self.model.eval()
        
        X_tensor = torch.FloatTensor(X).to(self.device)
        
        with torch.no_grad():
            predictions = self.model(X_tensor)
        
        return predictions.cpu().numpy()


def train_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    model_config: Optional[dict] = None,
    training_config: Optional[dict] = None,
    model_save_path: Optional[Union[str, Path]] = None,
) -> tuple[LSTMStockPredictor, dict]:
    """
    Convenience function to train a model.
    
    Args:
        X_train: Training features
        y_train: Training targets
        X_val: Validation features
        y_val: Validation targets
        model_config: Model configuration
        training_config: Training configuration
        model_save_path: Path to save the model
        
    Returns:
        Tuple of (trained_model, training_history)
    """
    # Default configurations
    model_config = model_config or {
        "input_size": X_train.shape[2],
        "hidden_size": 64,
        "num_layers": 2,
        "dropout": 0.2,
    }
    
    training_config = training_config or {
        "learning_rate": 0.001,
        "epochs": 100,
        "batch_size": 32,
        "early_stopping_patience": 10,
    }
    
    # Create model
    model = LSTMStockPredictor(**model_config)
    
    # Create trainer
    trainer = StockModelTrainer(
        model=model,
        learning_rate=training_config["learning_rate"],
    )
    
    # Train
    history = trainer.train(
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        epochs=training_config["epochs"],
        batch_size=training_config["batch_size"],
        early_stopping_patience=training_config["early_stopping_patience"],
        model_save_path=model_save_path,
    )
    
    return trainer.model, history


if __name__ == "__main__":
    # Example usage
    from data_collection import collect_stock_data
    from preprocess import StockDataPreprocessor
    
    # Collect data
    df = collect_stock_data(
        symbol="DIS",
        start_date="2018-01-01",
        end_date="2024-12-31",
    )
    
    # Preprocess
    preprocessor = StockDataPreprocessor(
        feature_columns=["Close"],
        target_column="Close",
        window_size=60,
    )
    
    train_data, val_data, test_data, _ = preprocessor.prepare_data(df)
    X_train, y_train = train_data
    X_val, y_val = val_data
    
    # Train model
    model, history = train_model(
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        model_save_path="data/models/lstm_model.pth",
    )
    
    print(f"\nTraining completed!")
    print(f"Best epoch: {history['best_epoch']}")
    print(f"Best validation loss: {min(history['val_loss']):.6f}")
    
    # Save preprocessor
    preprocessor.save("data/models/preprocessor.pkl")

