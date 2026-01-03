#!/usr/bin/env python3
"""
Simple test script to verify the activation function functionality in LSTMStockPredictor.
"""

import torch
from src.models.lstm import LSTMStockPredictor

def test_activation_functions():
    """Test different activation function configurations."""
    print("Testing LSTMStockPredictor with different activation functions...")

    # Test data
    batch_size, seq_len, input_size = 2, 10, 1
    x = torch.randn(batch_size, seq_len, input_size)

    # Test cases
    test_cases = [
        (None, "Linear (default)"),
        ("sigmoid", "Sigmoid"),
        ("relu", "ReLU"),
        ("tanh", "Tanh"),
        (torch.nn.LeakyReLU(), "Custom LeakyReLU"),
    ]

    for activation, description in test_cases:
        try:
            # Create model
            model = LSTMStockPredictor(
                input_size=input_size,
                hidden_size=8,
                num_layers=1,
                dropout=0.0,
                activation=activation
            )

            # Test forward pass
            with torch.no_grad():
                output = model(x)

            # Check output shape
            expected_shape = (batch_size, 1)
            assert output.shape == expected_shape, f"Expected {expected_shape}, got {output.shape}"

            # Check output range for sigmoid
            if activation == "sigmoid":
                assert 0 <= output.min() <= output.max() <= 1, f"Sigmoid output out of range: [{output.min():.3f}, {output.max():.3f}]"

            # Check config
            config = model.get_config()
            assert "activation" in config, "activation not in config"

            print(f"✓ {description}: OK")

        except Exception as e:
            print(f"✗ {description}: FAILED - {e}")
            raise

    print("\nAll tests passed! 🎉")

if __name__ == "__main__":
    test_activation_functions()
