"""
LSTM Model Module

This module defines the LSTM neural network architecture for stock price prediction.
"""

from pathlib import Path
from typing import Optional, Union

import torch
import torch.nn as nn
from loguru import logger


class LSTMStockPredictor(nn.Module):
    """
    LSTM-based neural network for stock price prediction.
    
    Architecture:
        - Multiple LSTM layers with dropout
        - Fully connected output layer
        
    Attributes:
        input_size: Number of input features
        hidden_size: Number of LSTM hidden units
        num_layers: Number of stacked LSTM layers
        dropout: Dropout rate between LSTM layers
    """
    
    def __init__(
        self,
        input_size: int = 1,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.2,
        output_size: int = 1,
    ):
        """
        Initialize the LSTM model.
        
        Args:
            input_size: Number of input features per time step
            hidden_size: Number of LSTM hidden units
            num_layers: Number of stacked LSTM layers
            dropout: Dropout probability (applied between LSTM layers)
            output_size: Number of output features (default: 1 for single price prediction)
        """
        super().__init__()
        
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.dropout = dropout
        self.output_size = output_size
        
        # LSTM layers
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            batch_first=True,
        )
        
        # Fully connected output layer
        self.fc = nn.Linear(hidden_size, output_size)
        
        logger.info(
            f"Initialized LSTMStockPredictor: input_size={input_size}, "
            f"hidden_size={hidden_size}, num_layers={num_layers}, dropout={dropout}"
        )
    
    def forward(
        self,
        x: torch.Tensor,
        hidden: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> torch.Tensor:
        """
        Forward pass through the network.
        
        Args:
            x: Input tensor of shape (batch_size, sequence_length, input_size)
            hidden: Optional initial hidden state
            
        Returns:
            Output predictions of shape (batch_size, output_size)
        """
        # LSTM forward pass
        lstm_out, _ = self.lstm(x, hidden)
        
        # Take the output from the last time step
        last_output = lstm_out[:, -1, :]
        
        # Pass through fully connected layer
        predictions = self.fc(last_output)
        
        return predictions
    
    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """
        Make predictions in evaluation mode.
        
        Args:
            x: Input tensor
            
        Returns:
            Predictions tensor
        """
        self.eval()
        with torch.no_grad():
            return self.forward(x)
    
    def get_config(self) -> dict:
        """
        Get model configuration.
        
        Returns:
            Dictionary with model configuration
        """
        return {
            "input_size": self.input_size,
            "hidden_size": self.hidden_size,
            "num_layers": self.num_layers,
            "dropout": self.dropout,
            "output_size": self.output_size,
        }
    
    def count_parameters(self) -> int:
        """
        Count the total number of trainable parameters.
        
        Returns:
            Number of trainable parameters
        """
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def save_model(
    model: LSTMStockPredictor,
    path: Union[str, Path],
    config: Optional[dict] = None,
) -> Path:
    """
    Save the model to disk.
    
    Args:
        model: Model to save
        path: Path to save the model
        config: Optional additional configuration to save
        
    Returns:
        Path to the saved model
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    
    checkpoint = {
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
) -> tuple[LSTMStockPredictor, dict]:
    """
    Load a model from disk.
    
    Args:
        path: Path to the saved model
        device: Device to load the model on
        
    Returns:
        Tuple of (model, additional_config)
    """
    device = device or torch.device("cpu")
    
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    
    model_config = checkpoint["model_config"]
    model = LSTMStockPredictor(**model_config)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    
    logger.info(f"Model loaded from {path}")
    
    return model, checkpoint.get("additional_config", {})


def export_to_torchscript(
    model: LSTMStockPredictor,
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
        example_input = torch.randn(1, 60, model.input_size)
    
    # Use tracing to export
    traced_model = torch.jit.trace(model, example_input)
    traced_model.save(str(path))
    
    logger.info(f"Model exported to TorchScript: {path}")
    
    return path


if __name__ == "__main__":
    # Example usage
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Create model
    model = LSTMStockPredictor(
        input_size=1,
        hidden_size=64,
        num_layers=2,
        dropout=0.2,
    )
    model.to(device)
    
    print(f"\nModel architecture:")
    print(model)
    print(f"\nTotal parameters: {model.count_parameters():,}")
    
    # Test forward pass
    batch_size = 32
    sequence_length = 60
    x = torch.randn(batch_size, sequence_length, 1).to(device)
    
    output = model(x)
    print(f"\nInput shape: {x.shape}")
    print(f"Output shape: {output.shape}")
    
    # Save and load test
    save_model(model, "data/models/test_model.pth")
    loaded_model, _ = load_model("data/models/test_model.pth", device)
    
    # Verify loaded model produces same output
    output_loaded = loaded_model(x)
    print(f"\nOutputs match: {torch.allclose(output, output_loaded)}")

