"""
Stock Prediction Models

This package provides neural network architectures for stock price prediction.

All models implement the BaseStockPredictor interface, making it easy to
experiment with different architectures without changing training code.

Available Models:
    - LSTMStockPredictor: LSTM-based model (default)

Usage:
    from src.models import LSTMStockPredictor, save_model, load_model
    
    # Create model
    model = LSTMStockPredictor(input_size=1, hidden_size=64, num_layers=2)
    
    # Train model...
    
    # Save model
    save_model(model, "my_model.pth")
    
    # Load model
    loaded_model, config = load_model("my_model.pth")
"""

from .base import BaseStockPredictor
from .lstm import LSTMStockPredictor
from .utils import (
    export_to_torchscript,
    load_model,
    register_model,
    save_model,
)

# For backward compatibility, export LSTMStockPredictor as default
StockPredictor = LSTMStockPredictor

__all__ = [
    # Base class
    "BaseStockPredictor",
    # Models
    "LSTMStockPredictor",
    "StockPredictor",  # Default model (currently LSTM)
    # Utilities
    "save_model",
    "load_model",
    "export_to_torchscript",
    "register_model",
]

