"""
Model Evaluation Module

This module handles evaluation metrics and visualization for PyTorch models,
including LSTMs, CNNs, and other neural network architectures.
"""

from pathlib import Path
from typing import Optional, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from loguru import logger
from sklearn.metrics import mean_absolute_error, mean_squared_error

# Plotting constants
PRIMARY_COLOR = "#2E86AB"
SECONDARY_COLOR = "#E94F37"
ACCENT_COLOR = "green"
GRID_ALPHA = 0.3
DPI = 150

# Default figure sizes
PREDICTIONS_FIG_SIZE = (14, 6)
TRAINING_HISTORY_FIG_SIZE = (10, 5)
RESIDUALS_FIG_SIZE = (15, 4)

# Default plot labels
DEFAULT_TITLE = "Stock Price Prediction vs Actual"
DEFAULT_Y_LABEL = "Price ($)"
DEFAULT_LOSS_LABEL = "Loss (MSE)"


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
        Dictionary with MAE, RMSE, MAPE, R2 metrics

    Raises:
        ValueError: If input arrays have incompatible shapes or contain invalid values
    """
    # Input validation
    if not isinstance(y_true, np.ndarray) or not isinstance(y_pred, np.ndarray):
        raise ValueError("Both y_true and y_pred must be numpy arrays")

    if y_true.shape != y_pred.shape:
        raise ValueError(f"Shape mismatch: y_true {y_true.shape} vs y_pred {y_pred.shape}")

    if len(y_true) == 0:
        raise ValueError("Input arrays cannot be empty")

    # Ensure proper shape
    y_true = y_true.flatten()
    y_pred = y_pred.flatten()

    # Check for NaN or infinite values
    if not np.isfinite(y_true).all() or not np.isfinite(y_pred).all():
        raise ValueError("Input arrays contain NaN or infinite values")

    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))

    # MAPE (avoiding division by zero)
    mask = y_true != 0
    mape = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100

    # R-squared (handle division by zero)
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    r2 = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0.0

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
    title: str = DEFAULT_TITLE,
    y_label: str = DEFAULT_Y_LABEL,
    save_path: Optional[Union[str, Path]] = None,
) -> plt.Figure:
    """
    Plot predictions against actual values.

    Args:
        y_true: True values
        y_pred: Predicted values
        dates: Optional datetime index for x-axis
        title: Plot title
        y_label: Y-axis label
        save_path: Optional path to save the plot

    Returns:
        Matplotlib figure

    Raises:
        ValueError: If input arrays are invalid
    """
    # Input validation
    if not isinstance(y_true, np.ndarray) or not isinstance(y_pred, np.ndarray):
        raise ValueError("Both y_true and y_pred must be numpy arrays")

    if len(y_true) == 0 or len(y_pred) == 0:
        raise ValueError("Input arrays cannot be empty")

    y_true = y_true.flatten()
    y_pred = y_pred.flatten()

    if len(y_true) != len(y_pred):
        raise ValueError(f"Length mismatch: y_true ({len(y_true)}) vs y_pred ({len(y_pred)})")

    fig, ax = plt.subplots(figsize=PREDICTIONS_FIG_SIZE)

    if dates is not None:
        x = dates[-len(y_true):]
    else:
        x = range(len(y_true))

    ax.plot(x, y_true, label="Actual", color=PRIMARY_COLOR, linewidth=1.5)
    ax.plot(x, y_pred, label="Predicted", color=SECONDARY_COLOR, linewidth=1.5, alpha=0.8)

    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_xlabel("Date" if dates is not None else "Time Step", fontsize=12)
    ax.set_ylabel(y_label, fontsize=12)
    ax.legend(loc="upper left", fontsize=10)
    ax.grid(True, alpha=GRID_ALPHA)

    plt.tight_layout()

    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=DPI, bbox_inches="tight")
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

    Raises:
        ValueError: If required keys are missing from history dictionary
    """
    # Validate required keys
    required_keys = ["train_loss", "val_loss"]
    missing_keys = [key for key in required_keys if key not in history]
    if missing_keys:
        raise ValueError(f"Missing required keys in history dictionary: {missing_keys}")

    train_loss = history["train_loss"]
    val_loss = history["val_loss"]

    if len(train_loss) == 0 or len(val_loss) == 0:
        raise ValueError("Training history arrays cannot be empty")

    if len(train_loss) != len(val_loss):
        raise ValueError(f"Length mismatch: train_loss ({len(train_loss)}) vs val_loss ({len(val_loss)})")

    fig, ax = plt.subplots(figsize=TRAINING_HISTORY_FIG_SIZE)

    epochs = range(1, len(train_loss) + 1)

    ax.plot(epochs, train_loss, label="Training Loss", color=PRIMARY_COLOR, linewidth=2)
    ax.plot(epochs, val_loss, label="Validation Loss", color=SECONDARY_COLOR, linewidth=2)

    # Mark best epoch
    if "best_epoch" in history:
        best_epoch_idx = history["best_epoch"]
        if 0 <= best_epoch_idx < len(val_loss):
            best_epoch = best_epoch_idx + 1
            best_val_loss = val_loss[best_epoch_idx]
            ax.axvline(x=best_epoch, color=ACCENT_COLOR, linestyle="--", alpha=0.7, label=f"Best Epoch ({best_epoch})")
            ax.scatter([best_epoch], [best_val_loss], color=ACCENT_COLOR, s=100, zorder=5)

    ax.set_title("Training History", fontsize=14, fontweight="bold")
    ax.set_xlabel("Epoch", fontsize=12)
    ax.set_ylabel(DEFAULT_LOSS_LABEL, fontsize=12)
    ax.legend(loc="upper right", fontsize=10)
    ax.grid(True, alpha=GRID_ALPHA)

    plt.tight_layout()

    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=DPI, bbox_inches="tight")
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

    Raises:
        ValueError: If input arrays are invalid
    """
    # Input validation
    if not isinstance(y_true, np.ndarray) or not isinstance(y_pred, np.ndarray):
        raise ValueError("Both y_true and y_pred must be numpy arrays")

    if len(y_true) == 0 or len(y_pred) == 0:
        raise ValueError("Input arrays cannot be empty")

    y_true = y_true.flatten()
    y_pred = y_pred.flatten()

    if len(y_true) != len(y_pred):
        raise ValueError(f"Length mismatch: y_true ({len(y_true)}) vs y_pred ({len(y_pred)})")

    residuals = y_true - y_pred

    fig, axes = plt.subplots(1, 3, figsize=RESIDUALS_FIG_SIZE)

    # Residuals over time
    axes[0].plot(residuals, color=PRIMARY_COLOR, alpha=0.7, linewidth=0.8)
    axes[0].axhline(y=0, color=SECONDARY_COLOR, linestyle="--", linewidth=1)
    axes[0].set_title("Residuals Over Time", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Time Step")
    axes[0].set_ylabel("Residual")
    axes[0].grid(True, alpha=GRID_ALPHA)

    # Residuals distribution
    sns.histplot(residuals, kde=True, ax=axes[1], color=PRIMARY_COLOR)
    axes[1].axvline(x=0, color=SECONDARY_COLOR, linestyle="--", linewidth=1)
    axes[1].set_title("Residuals Distribution", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Residual")
    axes[1].set_ylabel("Frequency")

    # Predicted vs Actual scatter
    axes[2].scatter(y_true, y_pred, alpha=0.5, color=PRIMARY_COLOR, s=10)
    min_val = min(y_true.min(), y_pred.min())
    max_val = max(y_true.max(), y_pred.max())
    axes[2].plot([min_val, max_val], [min_val, max_val], f"{SECONDARY_COLOR}--", linewidth=1, label="Perfect Prediction")
    axes[2].set_title("Predicted vs Actual", fontsize=12, fontweight="bold")
    axes[2].set_xlabel(f"Actual {DEFAULT_Y_LABEL.lower()}")
    axes[2].set_ylabel(f"Predicted {DEFAULT_Y_LABEL.lower()}")
    axes[2].legend()
    axes[2].grid(True, alpha=GRID_ALPHA)

    plt.tight_layout()

    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=DPI, bbox_inches="tight")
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
    Complete model evaluation with metrics and visualizations for PyTorch models.

    Supports any PyTorch model that either has a predict() method or can be
    called directly (e.g., LSTMs, CNNs, Transformers, etc.).

    Args:
        model: Trained PyTorch model with predict method or callable interface
        X_test: Test features (numpy array)
        y_test: Test targets (scaled, numpy array)
        preprocessor: Preprocessor with inverse_transform_target method
        dates: Optional dates for plotting
        output_dir: Optional directory to save outputs

    Returns:
        Dictionary with metrics and figure paths

    Raises:
        ValueError: If inputs are invalid or preprocessor lacks required method
        RuntimeError: If model prediction fails
    """
    # Input validation
    if not isinstance(X_test, np.ndarray) or not isinstance(y_test, np.ndarray):
        raise ValueError("X_test and y_test must be numpy arrays")

    if len(X_test) == 0 or len(y_test) == 0:
        raise ValueError("Test data cannot be empty")

    if not hasattr(preprocessor, 'inverse_transform_target'):
        raise ValueError("Preprocessor must have inverse_transform_target method")

    if X_test.shape[0] != y_test.shape[0]:
        raise ValueError(f"Sample count mismatch: X_test ({X_test.shape[0]}) vs y_test ({y_test.shape[0]})")

    # Make predictions
    try:
        if hasattr(model, 'predict'):
            y_pred_scaled = model.predict(torch.FloatTensor(X_test))
            if isinstance(y_pred_scaled, torch.Tensor):
                y_pred_scaled = y_pred_scaled.numpy()
        else:
            y_pred_scaled = model(torch.FloatTensor(X_test)).detach().numpy()
    except Exception as e:
        raise RuntimeError(f"Model prediction failed: {e}") from e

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
