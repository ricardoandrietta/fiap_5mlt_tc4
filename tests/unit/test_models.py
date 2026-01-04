"""
Tests for the Models Module

Comprehensive unit tests for model classes, utilities, and registry functionality.
"""

import tempfile
import warnings
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn

from src.models import (
    BaseStockPredictor,
    LSTMStockPredictor,
    export_to_torchscript,
    load_model,
    register_model,
    save_model,
)
from src.models.utils import MODEL_REGISTRY


class TestLSTMStockPredictor:
    """Test LSTMStockPredictor functionality."""

    def test_initialization_default_params(self):
        """Test model initialization with default parameters."""
        model = LSTMStockPredictor()

        assert model.input_size == 1
        assert model.hidden_size == 64
        assert model.num_layers == 2
        assert model.dropout == 0.2
        assert model.output_size == 1
        assert model.activation_fn is None

    def test_initialization_custom_params(self):
        """Test model initialization with custom parameters."""
        model = LSTMStockPredictor(
            input_size=3,
            hidden_size=128,
            num_layers=3,
            dropout=0.5,
            output_size=2,
            activation="relu"
        )

        assert model.input_size == 3
        assert model.hidden_size == 128
        assert model.num_layers == 3
        assert model.dropout == 0.5
        assert model.output_size == 2
        assert isinstance(model.activation_fn, nn.ReLU)

    def test_forward_pass_basic(self):
        """Test basic forward pass."""
        model = LSTMStockPredictor(input_size=1, hidden_size=8, num_layers=1, dropout=0.0)
        batch_size, seq_len = 2, 10

        x = torch.randn(batch_size, seq_len, 1)
        output = model(x)

        assert output.shape == (batch_size, 1)
        assert torch.isfinite(output).all()

    def test_forward_pass_with_hidden_state(self):
        """Test forward pass with initial hidden state."""
        model = LSTMStockPredictor(input_size=1, hidden_size=8, num_layers=2)
        batch_size, seq_len = 2, 10

        x = torch.randn(batch_size, seq_len, 1)
        h0 = torch.randn(2, batch_size, 8)  # (num_layers, batch_size, hidden_size)
        c0 = torch.randn(2, batch_size, 8)
        hidden = (h0, c0)

        output = model(x, hidden)

        assert output.shape == (batch_size, 1)
        assert torch.isfinite(output).all()

    def test_forward_pass_multi_output(self):
        """Test forward pass with multiple outputs."""
        model = LSTMStockPredictor(input_size=2, output_size=3, hidden_size=8, num_layers=1)
        batch_size, seq_len = 2, 5

        x = torch.randn(batch_size, seq_len, 2)
        output = model(x)

        assert output.shape == (batch_size, 3)

    def test_activation_functions(self):
        """Test different activation function configurations."""
        test_cases = [
            (None, None),
            ("sigmoid", nn.Sigmoid),
            ("relu", nn.ReLU),
            ("tanh", nn.Tanh),
            ("leaky_relu", nn.LeakyReLU),
            ("elu", nn.ELU),
            (nn.ReLU(), nn.ReLU),
        ]

        for activation, expected_type in test_cases:
            model = LSTMStockPredictor(activation=activation)
            if expected_type is None:
                assert model.activation_fn is None
            else:
                assert isinstance(model.activation_fn, expected_type)

    def test_invalid_activation_raises_error(self):
        """Test that invalid activation function raises error."""
        with pytest.raises(ValueError, match="Unknown activation 'invalid'"):
            LSTMStockPredictor(activation="invalid")

    def test_predict_method(self):
        """Test the predict convenience method."""
        model = LSTMStockPredictor(input_size=1, hidden_size=8, num_layers=1, dropout=0.0)
        x = torch.randn(2, 10, 1)

        # Should set eval mode internally
        model.train()
        assert model.training

        output = model.predict(x)

        assert not model.training  # Should be back in eval mode
        assert output.shape == (2, 1)

    def test_get_config(self):
        """Test configuration retrieval."""
        model = LSTMStockPredictor(
            input_size=2,
            hidden_size=16,
            num_layers=3,
            dropout=0.3,
            output_size=2,
            activation="relu"
        )

        config = model.get_config()

        expected_config = {
            "input_size": 2,
            "hidden_size": 16,
            "num_layers": 3,
            "dropout": 0.3,
            "output_size": 2,
            "activation": "relu"
        }

        assert config == expected_config

    def test_count_parameters(self):
        """Test parameter counting."""
        model = LSTMStockPredictor(input_size=1, hidden_size=8, num_layers=1, dropout=0.0)

        param_count = model.count_parameters()

        # LSTM params: 4 * ((input_size + hidden_size) * hidden_size + hidden_size)
        # FC params: hidden_size * output_size + output_size
        # Total: 4 * ((1 + 8) * 8 + 8) + 8 * 1 + 1 = 4*(9*8 + 8) + 8 + 1 = 4*80 + 9 = 329
        expected_min = 300  # Approximate check
        assert param_count > expected_min

    def test_summary(self):
        """Test model summary generation."""
        model = LSTMStockPredictor(input_size=2, hidden_size=16, num_layers=2)

        summary = model.summary()

        assert "LSTMStockPredictor" in summary
        assert "input_size: 2" in summary
        assert "hidden_size: 16" in summary
        assert "num_layers: 2" in summary
        assert "Total Parameters:" in summary


class TestBaseStockPredictor:
    """Test BaseStockPredictor abstract functionality."""

    def test_abstract_methods(self):
        """Test that BaseStockPredictor cannot be instantiated directly."""
        with pytest.raises(TypeError):
            BaseStockPredictor()

    def test_count_parameters_no_grad_only(self):
        """Test that parameter count only includes trainable parameters."""
        model = LSTMStockPredictor(input_size=1, hidden_size=8, num_layers=1)

        # Freeze some parameters
        for param in model.lstm.parameters():
            param.requires_grad = False
            break

        param_count = model.count_parameters()
        total_params = sum(p.numel() for p in model.parameters())

        assert param_count < total_params

    def test_model_name_property(self):
        """Test model name property."""
        model = LSTMStockPredictor()
        assert model.model_name == "LSTMStockPredictor"


class TestModelUtils:
    """Test model utility functions."""

    def test_save_and_load_model(self, tmp_path):
        """Test saving and loading a model."""
        # Set seed for deterministic behavior
        torch.manual_seed(42)

        # Create and fit a model
        model = LSTMStockPredictor(input_size=2, hidden_size=16, num_layers=2, activation="relu")
        model_path = tmp_path / "test_model.pth"

        # Save model
        saved_path = save_model(model, model_path)
        assert saved_path.exists()

        # Load model
        loaded_model, config = load_model(model_path)

        assert isinstance(loaded_model, LSTMStockPredictor)
        assert loaded_model.input_size == model.input_size
        assert loaded_model.hidden_size == model.hidden_size
        assert loaded_model.num_layers == model.num_layers
        assert isinstance(loaded_model.activation_fn, nn.ReLU)

        # Test that loaded model produces same outputs
        # Set both models to eval mode for consistent behavior
        model.eval()
        loaded_model.eval()

        x = torch.randn(1, 5, 2)
        original_output = model(x)
        loaded_output = loaded_model(x)

        torch.testing.assert_close(original_output, loaded_output, rtol=1e-4, atol=1e-4)

    def test_save_load_with_custom_config(self, tmp_path):
        """Test saving and loading with additional configuration."""
        model = LSTMStockPredictor()
        model_path = tmp_path / "test_model_config.pth"

        custom_config = {"training_epochs": 100, "learning_rate": 0.001}

        # Save with custom config
        save_model(model, model_path, config=custom_config)

        # Load and check config
        loaded_model, loaded_config = load_model(model_path)
        assert loaded_config == custom_config

    def test_load_unknown_model_class(self, tmp_path):
        """Test loading a model with unknown class raises error."""
        model_path = tmp_path / "unknown_model.pth"

        # Create fake checkpoint with unknown model class
        checkpoint = {
            "model_class": "UnknownModel",
            "model_state_dict": {},
            "model_config": {},
            "additional_config": {}
        }

        torch.save(checkpoint, model_path)

        with pytest.raises(ValueError, match="Unknown model class: UnknownModel"):
            load_model(model_path)

    def test_save_load_device_handling(self, tmp_path):
        """Test saving and loading with different devices."""
        model = LSTMStockPredictor()
        model_path = tmp_path / "device_test.pth"

        # Save model
        save_model(model, model_path)

        # Load on CPU (default)
        loaded_model, _ = load_model(model_path, device=torch.device("cpu"))
        assert next(loaded_model.parameters()).device.type == "cpu"

        # Test with CUDA if available
        if torch.cuda.is_available():
            loaded_model_cuda, _ = load_model(model_path, device=torch.device("cuda"))
            assert next(loaded_model_cuda.parameters()).device.type == "cuda"


class TestTorchScriptExport:
    """Test TorchScript export functionality."""

    def test_export_to_torchscript_default_input(self, tmp_path):
        """Test exporting model with default input generation."""
        model = LSTMStockPredictor(input_size=3, hidden_size=8, num_layers=1)
        export_path = tmp_path / "model.pt"

        # Suppress TorchScript tracer warnings during export
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*TracerWarning.*")
            warnings.filterwarnings("ignore", message=".*Converting a tensor to a Python boolean.*")
            exported_path = export_to_torchscript(model, export_path)

        assert exported_path.exists()

        # Load and test exported model
        loaded_model = torch.jit.load(str(export_path))

        # Test with same input shape as default
        x = torch.randn(1, 60, 3)  # Default sequence length
        original_output = model(x)
        exported_output = loaded_model(x)

        torch.testing.assert_close(original_output, exported_output)

    def test_export_to_torchscript_custom_input(self, tmp_path):
        """Test exporting model with custom example input."""
        model = LSTMStockPredictor(input_size=2, hidden_size=16, num_layers=2)
        export_path = tmp_path / "custom_input.pt"

        # Custom input with specific shape
        example_input = torch.randn(2, 30, 2)  # batch_size=2, seq_len=30, features=2

        # Suppress TorchScript tracer warnings during export
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*TracerWarning.*")
            warnings.filterwarnings("ignore", message=".*Converting a tensor to a Python boolean.*")
            exported_path = export_to_torchscript(model, export_path, example_input)

        assert exported_path.exists()

        # Load and test
        loaded_model = torch.jit.load(str(export_path))

        # Test with same shape as example input
        x = torch.randn(2, 30, 2)
        original_output = model(x)
        exported_output = loaded_model(x)

        torch.testing.assert_close(original_output, exported_output)

    def test_export_sets_eval_mode(self, tmp_path):
        """Test that export sets model to eval mode."""
        model = LSTMStockPredictor()
        model.train()  # Set to train mode
        assert model.training

        export_path = tmp_path / "eval_test.pt"

        # Suppress TorchScript tracer warnings during export
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*TracerWarning.*")
            warnings.filterwarnings("ignore", message=".*Converting a tensor to a Python boolean.*")
            export_to_torchscript(model, export_path)

        # Model should be back in eval mode after export
        assert not model.training


class TestModelRegistry:
    """Test model registry functionality."""

    def test_default_registry_contents(self):
        """Test that registry contains expected default models."""
        assert "LSTMStockPredictor" in MODEL_REGISTRY
        assert MODEL_REGISTRY["LSTMStockPredictor"] == LSTMStockPredictor

    def test_register_new_model(self):
        """Test registering a new model class."""
        # Create a simple test model class
        class TestModel(BaseStockPredictor):
            def __init__(self):
                super().__init__()
                self._input_size = 1
                self._output_size = 1

            @property
            def input_size(self):
                return self._input_size

            @property
            def output_size(self):
                return self._output_size

            def forward(self, x, hidden=None):
                return torch.zeros(x.shape[0], 1)

            def get_config(self):
                return {"test": True}

        # Register the model
        register_model("TestModel", TestModel)

        # Check it's in registry
        assert "TestModel" in MODEL_REGISTRY
        assert MODEL_REGISTRY["TestModel"] == TestModel

        # Clean up
        del MODEL_REGISTRY["TestModel"]

    def test_register_invalid_model_raises_error(self):
        """Test that registering a non-BaseStockPredictor raises error."""
        class InvalidModel(nn.Module):
            pass

        with pytest.raises(TypeError, match="must inherit from BaseStockPredictor"):
            register_model("InvalidModel", InvalidModel)

    def test_registry_isolation(self):
        """Test that registry modifications don't affect imports."""
        original_count = len(MODEL_REGISTRY)

        # Temporarily add something
        MODEL_REGISTRY["TempModel"] = LSTMStockPredictor

        # Import should still work normally
        from src.models import LSTMStockPredictor as ImportedModel
        assert ImportedModel == LSTMStockPredictor

        # Clean up
        del MODEL_REGISTRY["TempModel"]

        assert len(MODEL_REGISTRY) == original_count


if __name__ == "__main__":
    pytest.main([__file__])
