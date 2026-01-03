"""
Base Stock Predictor Interface

This module defines the abstract base class for all stock prediction models.
"""

from abc import ABC, abstractmethod
from typing import Optional

import torch
import torch.nn as nn


class BaseStockPredictor(nn.Module, ABC):
    """
    Abstract base class for stock prediction models.
    
    All prediction models should inherit from this class and implement
    the required methods to ensure a consistent interface.
    
    This allows easy experimentation with different architectures (LSTM, GRU,
    Transformer, CNN-LSTM, etc.) without changing training or inference code.
    """
    
    @abstractmethod
    def forward(
        self,
        x: torch.Tensor,
        hidden: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Forward pass through the network.
        
        Args:
            x: Input tensor of shape (batch_size, sequence_length, input_size)
            hidden: Optional initial hidden state (architecture-dependent)
            
        Returns:
            Output predictions of shape (batch_size, output_size)
        """
        pass
    
    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """
        Make predictions in evaluation mode.
        
        This is a convenience method that sets the model to eval mode,
        disables gradients, and runs the forward pass.
        
        Args:
            x: Input tensor
            
        Returns:
            Predictions tensor
        """
        self.eval()
        with torch.no_grad():
            return self.forward(x)
    
    @abstractmethod
    def get_config(self) -> dict:
        """
        Get model configuration.
        
        Returns a dictionary with all hyperparameters needed to recreate
        the model. This is used for model saving/loading.
        
        Returns:
            Dictionary with model configuration
        """
        pass
    
    def count_parameters(self) -> int:
        """
        Count the total number of trainable parameters.
        
        Returns:
            Number of trainable parameters
        """
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
    
    @property
    @abstractmethod
    def input_size(self) -> int:
        """Number of input features per time step."""
        pass
    
    @property
    @abstractmethod
    def output_size(self) -> int:
        """Number of output features."""
        pass
    
    @property
    def model_name(self) -> str:
        """
        Get a human-readable name for the model architecture.
        
        Returns:
            Model name (e.g., "LSTM", "GRU", "Transformer")
        """
        return self.__class__.__name__
    
    def summary(self) -> str:
        """
        Get a summary of the model architecture.
        
        Returns:
            String with model summary
        """
        config = self.get_config()
        params = self.count_parameters()
        
        summary_lines = [
            f"\n{'='*60}",
            f"Model: {self.model_name}",
            f"{'='*60}",
            "Configuration:",
        ]
        
        for key, value in config.items():
            summary_lines.append(f"  {key}: {value}")
        
        summary_lines.extend([
            f"\nTotal Parameters: {params:,}",
            f"{'='*60}\n",
        ])
        
        return "\n".join(summary_lines)

