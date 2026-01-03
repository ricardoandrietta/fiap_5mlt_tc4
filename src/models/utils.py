"""
Model Utilities

This module provides utility functions for saving, loading, and exporting models.
"""

from pathlib import Path
from typing import Optional, Union

import torch
from loguru import logger

from .base import BaseStockPredictor
from .lstm import LSTMStockPredictor


# Registry of available model classes
MODEL_REGISTRY = {
    "LSTMStockPredictor": LSTMStockPredictor,
}


def save_model(
    model: BaseStockPredictor,
    path: Union[str, Path],
    config: Optional[dict] = None,
) -> Path:
    """
    Save a model to disk.
    
    Args:
        model: Model to save (must inherit from BaseStockPredictor)
        path: Path to save the model
        config: Optional additional configuration to save
        
    Returns:
        Path to the saved model
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    
    checkpoint = {
        "model_class": model.__class__.__name__,
        "model_state_dict": model.state_dict(),
        "model_config": model.get_config(),
        "additional_config": config or {},
    }
    
    torch.save(checkpoint, path)
    logger.info(f"Model saved to {path}")
    
    return path


def load_model(
    path: Union[str, Path],
    device: Optional[torch.device] = None,
) -> tuple[BaseStockPredictor, dict]:
    """
    Load a model from disk.
    
    Args:
        path: Path to the saved model
        device: Device to load the model on
        
    Returns:
        Tuple of (model, additional_config)
        
    Raises:
        ValueError: If the model class is not found in the registry
    """
    device = device or torch.device("cpu")
    
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    
    # Get model class from registry
    model_class_name = checkpoint.get("model_class", "LSTMStockPredictor")
    
    if model_class_name not in MODEL_REGISTRY:
        raise ValueError(
            f"Unknown model class: {model_class_name}. "
            f"Available models: {list(MODEL_REGISTRY.keys())}"
        )
    
    model_class = MODEL_REGISTRY[model_class_name]
    model_config = checkpoint["model_config"]
    
    # Create and load model
    model = model_class(**model_config)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    
    logger.info(f"Model loaded from {path} ({model_class_name})")
    
    return model, checkpoint.get("additional_config", {})


def export_to_torchscript(
    model: BaseStockPredictor,
    path: Union[str, Path],
    example_input: Optional[torch.Tensor] = None,
) -> Path:
    """
    Export model to TorchScript format for production deployment.
    
    Args:
        model: Model to export
        path: Path to save the TorchScript model
        example_input: Example input for tracing (optional)
        
    Returns:
        Path to the exported model
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    
    model.eval()
    
    if example_input is None:
        # Create dummy input with proper shape
        # Assuming sequence length of 60 (standard for stock prediction)
        example_input = torch.randn(1, 60, model.input_size)
    
    # Use tracing to export
    traced_model = torch.jit.trace(model, example_input)
    traced_model.save(str(path))
    
    logger.info(f"Model exported to TorchScript: {path}")
    
    return path


def register_model(name: str, model_class: type):
    """
    Register a new model class in the registry.
    
    This allows custom models to be saved and loaded using the
    standard utilities.
    
    Args:
        name: Name to register the model under
        model_class: Model class (must inherit from BaseStockPredictor)
        
    Raises:
        TypeError: If model_class doesn't inherit from BaseStockPredictor
    """
    if not issubclass(model_class, BaseStockPredictor):
        raise TypeError(
            f"{model_class.__name__} must inherit from BaseStockPredictor"
        )
    
    MODEL_REGISTRY[name] = model_class
    logger.info(f"Registered model: {name}")

