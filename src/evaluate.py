"""
Model Evaluation Module

This module handles evaluation metrics and visualization for the LSTM model.
"""

from pathlib import Path
from typing import Optional, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from loguru import logger
from sklearn.metrics import mean_absolute_error, mean_squared_error


def calculate_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, float]:
    """
    Calculate evaluation metrics for the predictions.
    
    Args:
        y_true: True values
        y_pred: Predicted values
        
    Returns:
        Dictionary with MAE, RMSE, MAPE metrics
    """
    # Ensure proper shape
    y_true = y_true.flatten()
    y_pred = y_pred.flatten()
    
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    
    # MAPE (avoiding division by zero)
    mask = y_true != 0
    mape = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
    
    # R-squared
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    r2 = 1 - (ss_res / ss_tot)
    
    metrics = {
        "MAE": mae,
        "RMSE": rmse,
        "MAPE": mape,
        "R2": r2,
    }
    
    logger.info(
        f"Evaluation metrics - MAE: {mae:.4f}, RMSE: {rmse:.4f}, "
        f"MAPE: {mape:.2f}%, R²: {r2:.4f}"
    )
    
    return metrics


def plot_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    dates: Optional[pd.DatetimeIndex] = None,
    title: str = "Stock Price Prediction vs Actual",
    save_path: Optional[Union[str, Path]] = None,
) -> plt.Figure:
    """
    Plot predictions against actual values.
    
    Args:
        y_true: True values
        y_pred: Predicted values
        dates: Optional datetime index for x-axis
        title: Plot title
        save_path: Optional path to save the plot
        
    Returns:
        Matplotlib figure
    """
    y_true = y_true.flatten()
    y_pred = y_pred.flatten()
    
    fig, ax = plt.subplots(figsize=(14, 6))
    
    if dates is not None:
        x = dates[-len(y_true):]
    else:
        x = range(len(y_true))
    
    ax.plot(x, y_true, label="Actual", color="#2E86AB", linewidth=1.5)
    ax.plot(x, y_pred, label="Predicted", color="#E94F37", linewidth=1.5, alpha=0.8)
    
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_xlabel("Date" if dates is not None else "Time Step", fontsize=12)
    ax.set_ylabel("Price ($)", fontsize=12)
    ax.legend(loc="upper left", fontsize=10)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info(f"Plot saved to {save_path}")
    
    return fig


def plot_training_history(
    history: dict,
    save_path: Optional[Union[str, Path]] = None,
) -> plt.Figure:
    """
    Plot training and validation loss curves.
    
    Args:
        history: Training history dictionary with 'train_loss' and 'val_loss'
        save_path: Optional path to save the plot
        
    Returns:
        Matplotlib figure
    """
    fig, ax = plt.subplots(figsize=(10, 5))
    
    epochs = range(1, len(history["train_loss"]) + 1)
    
    ax.plot(epochs, history["train_loss"], label="Training Loss", color="#2E86AB", linewidth=2)
    ax.plot(epochs, history["val_loss"], label="Validation Loss", color="#E94F37", linewidth=2)
    
    # Mark best epoch
    if "best_epoch" in history:
        best_epoch = history["best_epoch"] + 1
        best_val_loss = history["val_loss"][history["best_epoch"]]
        ax.axvline(x=best_epoch, color="green", linestyle="--", alpha=0.7, label=f"Best Epoch ({best_epoch})")
        ax.scatter([best_epoch], [best_val_loss], color="green", s=100, zorder=5)
    
    ax.set_title("Training History", fontsize=14, fontweight="bold")
    ax.set_xlabel("Epoch", fontsize=12)
    ax.set_ylabel("Loss (MSE)", fontsize=12)
    ax.legend(loc="upper right", fontsize=10)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info(f"Plot saved to {save_path}")
    
    return fig


def plot_residuals(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    save_path: Optional[Union[str, Path]] = None,
) -> plt.Figure:
    """
    Plot residual analysis.
    
    Args:
        y_true: True values
        y_pred: Predicted values
        save_path: Optional path to save the plot
        
    Returns:
        Matplotlib figure
    """
    y_true = y_true.flatten()
    y_pred = y_pred.flatten()
    residuals = y_true - y_pred
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    
    # Residuals over time
    axes[0].plot(residuals, color="#2E86AB", alpha=0.7, linewidth=0.8)
    axes[0].axhline(y=0, color="red", linestyle="--", linewidth=1)
    axes[0].set_title("Residuals Over Time", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Time Step")
    axes[0].set_ylabel("Residual")
    axes[0].grid(True, alpha=0.3)
    
    # Residuals distribution
    sns.histplot(residuals, kde=True, ax=axes[1], color="#2E86AB")
    axes[1].axvline(x=0, color="red", linestyle="--", linewidth=1)
    axes[1].set_title("Residuals Distribution", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Residual")
    axes[1].set_ylabel("Frequency")
    
    # Predicted vs Actual scatter
    axes[2].scatter(y_true, y_pred, alpha=0.5, color="#2E86AB", s=10)
    min_val = min(y_true.min(), y_pred.min())
    max_val = max(y_true.max(), y_pred.max())
    axes[2].plot([min_val, max_val], [min_val, max_val], "r--", linewidth=1, label="Perfect Prediction")
    axes[2].set_title("Predicted vs Actual", fontsize=12, fontweight="bold")
    axes[2].set_xlabel("Actual Price")
    axes[2].set_ylabel("Predicted Price")
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info(f"Plot saved to {save_path}")
    
    return fig


def evaluate_model(
    model,
    X_test: np.ndarray,
    y_test: np.ndarray,
    preprocessor,
    dates: Optional[pd.DatetimeIndex] = None,
    output_dir: Optional[Union[str, Path]] = None,
) -> dict:
    """
    Complete model evaluation with metrics and visualizations.
    
    Args:
        model: Trained model with predict method
        X_test: Test features
        y_test: Test targets (scaled)
        preprocessor: Preprocessor with inverse_transform_target method
        dates: Optional dates for plotting
        output_dir: Optional directory to save outputs
        
    Returns:
        Dictionary with metrics and figure paths
    """
    import torch
    
    # Make predictions
    if hasattr(model, 'predict'):
        y_pred_scaled = model.predict(torch.FloatTensor(X_test))
        if isinstance(y_pred_scaled, torch.Tensor):
            y_pred_scaled = y_pred_scaled.numpy()
    else:
        y_pred_scaled = model(torch.FloatTensor(X_test)).detach().numpy()
    
    # Inverse transform to original scale
    y_true_original = preprocessor.inverse_transform_target(y_test)
    y_pred_original = preprocessor.inverse_transform_target(y_pred_scaled)
    
    # Calculate metrics
    metrics = calculate_metrics(y_true_original, y_pred_original)
    
    results = {"metrics": metrics}
    
    # Generate plots if output directory specified
    if output_dir:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Predictions plot
        pred_path = output_dir / "predictions.png"
        plot_predictions(
            y_true_original, y_pred_original,
            dates=dates,
            save_path=pred_path,
        )
        results["predictions_plot"] = str(pred_path)
        
        # Residuals plot
        residuals_path = output_dir / "residuals.png"
        plot_residuals(
            y_true_original, y_pred_original,
            save_path=residuals_path,
        )
        results["residuals_plot"] = str(residuals_path)
        
        plt.close("all")
    
    return results


if __name__ == "__main__":
    # Example usage with synthetic data
    np.random.seed(42)
    
    # Generate synthetic data
    n_samples = 200
    y_true = np.sin(np.linspace(0, 4 * np.pi, n_samples)) * 50 + 100
    y_pred = y_true + np.random.normal(0, 5, n_samples)
    
    # Calculate metrics
    metrics = calculate_metrics(y_true, y_pred)
    print("\nMetrics:")
    for name, value in metrics.items():
        print(f"  {name}: {value:.4f}")
    
    # Generate plots
    plot_predictions(y_true, y_pred, save_path="data/processed/test_predictions.png")
    plot_residuals(y_true, y_pred, save_path="data/processed/test_residuals.png")
    
    # Synthetic training history
    history = {
        "train_loss": [0.1 * np.exp(-0.1 * i) + 0.01 for i in range(50)],
        "val_loss": [0.12 * np.exp(-0.08 * i) + 0.015 for i in range(50)],
        "best_epoch": 35,
    }
    plot_training_history(history, save_path="data/processed/test_training_history.png")
    
    print("\nPlots saved to data/processed/")

