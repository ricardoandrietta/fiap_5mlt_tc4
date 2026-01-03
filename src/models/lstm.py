"""
LSTM Stock Predictor

This module implements an LSTM-based model for stock price prediction.
"""

from typing import Optional, Union

import torch
import torch.nn as nn
from loguru import logger

from .base import BaseStockPredictor


class LSTMStockPredictor(BaseStockPredictor):
    """
    LSTM-based neural network for stock price prediction.

    Architecture:
        - Multiple LSTM layers with dropout
        - Fully connected output layer
        - Optional activation function

    Attributes:
        input_size: Number of input features
        hidden_size: Number of LSTM hidden units
        num_layers: Number of stacked LSTM layers
        dropout: Dropout rate between LSTM layers
        activation: Optional activation function applied to output
    """
    
    def __init__(
        self,
        input_size: int = 1,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.2,
        output_size: int = 1,
        activation: Optional[Union[str, nn.Module]] = None,
    ):
        """
        Initialize the LSTM model.

        Args:
            input_size: Number of input features per time step
            hidden_size: Number of LSTM hidden units
            num_layers: Number of stacked LSTM layers
            dropout: Dropout probability (applied between LSTM layers)
            output_size: Number of output features (default: 1 for single price prediction)
            activation: Optional activation function. Can be:
                - None (linear output, default)
                - String: 'sigmoid', 'relu', 'tanh', 'leaky_relu', 'elu'
                - nn.Module: Custom activation function instance
        """
        super().__init__()

        self._input_size = input_size
        self._hidden_size = hidden_size
        self._num_layers = num_layers
        self._dropout = dropout
        self._output_size = output_size
        self._activation = activation

        # Setup activation function
        self.activation_fn = self._create_activation_function(activation)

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
            f"hidden_size={hidden_size}, num_layers={num_layers}, dropout={dropout}, "
            f"activation={activation}"
        )

    def _create_activation_function(self, activation: Optional[Union[str, nn.Module]]) -> Optional[nn.Module]:
        """
        Create activation function from string or return the module if already provided.

        Args:
            activation: Activation function specification

        Returns:
            PyTorch activation module or None
        """
        if activation is None:
            return None
        elif isinstance(activation, nn.Module):
            return activation
        elif isinstance(activation, str):
            activation_map = {
                'sigmoid': nn.Sigmoid(),
                'relu': nn.ReLU(),
                'tanh': nn.Tanh(),
                'leaky_relu': nn.LeakyReLU(negative_slope=0.01),
                'elu': nn.ELU(alpha=1.0),
                'selu': nn.SELU(),
                'gelu': nn.GELU(),
                'softplus': nn.Softplus(),
            }

            if activation.lower() not in activation_map:
                available = list(activation_map.keys())
                raise ValueError(f"Unknown activation '{activation}'. Available: {available}")

            return activation_map[activation.lower()]
        else:
            raise TypeError(f"Activation must be None, str, or nn.Module, got {type(activation)}")

    @property
    def input_size(self) -> int:
        """Number of input features per time step."""
        return self._input_size
    
    @property
    def output_size(self) -> int:
        """Number of output features."""
        return self._output_size
    
    @property
    def hidden_size(self) -> int:
        """Number of LSTM hidden units."""
        return self._hidden_size
    
    @property
    def num_layers(self) -> int:
        """Number of stacked LSTM layers."""
        return self._num_layers
    
    @property
    def dropout(self) -> float:
        """Dropout rate between LSTM layers."""
        return self._dropout
    
    def forward(
        self,
        x: torch.Tensor,
        hidden: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> torch.Tensor:
        """
        Forward pass through the network.
        
        Args:
            x: Input tensor of shape (batch_size, sequence_length, input_size)
            hidden: Optional initial hidden state (h_0, c_0)
            
        Returns:
            Output predictions of shape (batch_size, output_size)
        """
        # LSTM forward pass
        lstm_out, _ = self.lstm(x, hidden)
        
        # Take the output from the last time step
        last_output = lstm_out[:, -1, :]
        
        # Pass through fully connected layer
        predictions = self.fc(last_output)

        # Apply activation function if specified
        if self.activation_fn is not None:
            predictions = self.activation_fn(predictions)

        return predictions
    
    def get_config(self) -> dict:
        """
        Get model configuration.
        
        Returns:
            Dictionary with model configuration
        """
        return {
            "input_size": self._input_size,
            "hidden_size": self._hidden_size,
            "num_layers": self._num_layers,
            "dropout": self._dropout,
            "output_size": self._output_size,
            "activation": self._activation,
        }

