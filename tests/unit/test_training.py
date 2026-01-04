import copy

import numpy as np
import pytest
import torch

from src.models import LSTMStockPredictor
from src.training import (
    StockModelTrainer,
    TrainingConfig,
    OptimizerConfig,
    EarlyStoppingCallback,
    MLflowTracker,
    NoOpTracker,
)


def _flatten_params(model: torch.nn.Module) -> torch.Tensor:
    return torch.cat([p.detach().flatten().cpu() for p in model.parameters() if p.requires_grad])


def test_create_dataloader_shapes_and_types(tiny_timeseries_arrays):
    X_train, y_train, _, _ = tiny_timeseries_arrays
    model = LSTMStockPredictor(input_size=X_train.shape[2], hidden_size=8, num_layers=1, dropout=0.0)
    
    config = TrainingConfig(
        batch_size=4,
        device="cpu",
        enable_progress_bar=False,
    )
    trainer = StockModelTrainer(model=model, config=config, tracker=NoOpTracker())

    loader = trainer._create_dataloader(X_train, y_train, batch_size=4, shuffle=False)
    X_batch, y_batch = next(iter(loader))

    assert X_batch.dtype == torch.float32
    assert y_batch.dtype == torch.float32
    assert X_batch.shape[1:] == (X_train.shape[1], X_train.shape[2])
    assert y_batch.shape[1:] == (1,)


def test_train_epoch_updates_weights(tiny_timeseries_arrays):
    X_train, y_train, _, _ = tiny_timeseries_arrays
    model = LSTMStockPredictor(input_size=X_train.shape[2], hidden_size=8, num_layers=1, dropout=0.0)
    
    config = TrainingConfig(
        device="cpu",
        optimizer=OptimizerConfig(learning_rate=0.01),
        enable_progress_bar=False,
    )
    trainer = StockModelTrainer(model=model, config=config, tracker=NoOpTracker())

    loader = trainer._create_dataloader(X_train, y_train, batch_size=len(X_train), shuffle=False)

    before = _flatten_params(trainer.model).clone()
    loss = trainer.train_epoch(loader)
    after = _flatten_params(trainer.model)

    assert np.isfinite(loss)
    assert not torch.allclose(before, after)


def test_train_returns_history_contract(tiny_timeseries_arrays, mlflow_tmp_tracking_uri):
    X_train, y_train, X_val, y_val = tiny_timeseries_arrays
    model = LSTMStockPredictor(input_size=X_train.shape[2], hidden_size=8, num_layers=1, dropout=0.0)
    
    config = TrainingConfig(
        epochs=3,
        batch_size=8,
        device="cpu",
        optimizer=OptimizerConfig(learning_rate=0.01),
        experiment_name="pytest-train",
        enable_progress_bar=False,
        enable_early_stopping=True,
        early_stopping_patience=10,
    )
    
    tracker = MLflowTracker(tracking_uri=mlflow_tmp_tracking_uri)
    trainer = StockModelTrainer(model=model, config=config, tracker=tracker)

    result = trainer.train(
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
    )

    # Check TrainingResult structure
    assert hasattr(result, "train_losses")
    assert hasattr(result, "val_losses")
    assert hasattr(result, "best_epoch")
    assert hasattr(result, "experiment_run_id")
    assert len(result.train_losses) == len(result.val_losses)
    assert 1 <= len(result.train_losses) <= 3


def test_early_stopping_triggers(monkeypatch, tiny_timeseries_arrays, mlflow_tmp_tracking_uri):
    X_train, y_train, X_val, y_val = tiny_timeseries_arrays
    model = LSTMStockPredictor(input_size=X_train.shape[2], hidden_size=8, num_layers=1, dropout=0.0)
    
    config = TrainingConfig(
        epochs=10,
        batch_size=8,
        device="cpu",
        optimizer=OptimizerConfig(learning_rate=0.01),
        experiment_name="pytest-early-stop",
        enable_progress_bar=False,
    )
    
    # Create early stopping callback
    early_stopping = EarlyStoppingCallback(patience=2, min_delta=0.0)
    
    tracker = MLflowTracker(tracking_uri=mlflow_tmp_tracking_uri)
    trainer = StockModelTrainer(
        model=model,
        config=config,
        callbacks=[early_stopping],
        tracker=tracker,
    )

    # Always return the same loss after the first improvement.
    monkeypatch.setattr(trainer, "validate", lambda _loader: 1.0)

    result = trainer.train(
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
    )

    # Expected: epoch0 improves, epoch1 patience=1, epoch2 patience=2 -> break => 3 epochs total
    assert len(result.train_losses) == 3
    assert len(result.val_losses) == 3
    assert result.early_stopped is True


def test_best_checkpoint_is_restored(monkeypatch, tiny_timeseries_arrays, mlflow_tmp_tracking_uri):
    """
    Regression test: best_model_state must be deep-copied, otherwise later training
    mutates the saved tensors and restore does not actually restore best weights.
    """
    import tempfile
    from pathlib import Path
    from src.training import ModelCheckpointCallback
    
    X_train, y_train, X_val, y_val = tiny_timeseries_arrays
    model = LSTMStockPredictor(input_size=X_train.shape[2], hidden_size=8, num_layers=1, dropout=0.0)
    
    config = TrainingConfig(
        epochs=4,
        batch_size=8,
        device="cpu",
        optimizer=OptimizerConfig(learning_rate=0.01),
        experiment_name="pytest-best-restore",
        enable_progress_bar=False,
    )
    
    # Create checkpoint callback to save and restore best model
    checkpoint_callback = ModelCheckpointCallback(
        save_dir=Path(tempfile.mkdtemp()),
        save_best_only=True,
    )
    
    tracker = MLflowTracker(tracking_uri=mlflow_tmp_tracking_uri)
    trainer = StockModelTrainer(
        model=model,
        config=config,
        callbacks=[checkpoint_callback],
        tracker=tracker,
    )

    # Make validation best at epoch 0 then worse afterwards.
    losses = iter([0.5, 1.0, 1.0, 1.0])
    monkeypatch.setattr(trainer, "validate", lambda _loader: next(losses))

    snap = {"state": None}
    original_train_epoch = trainer.train_epoch

    def wrapped_train_epoch(loader):
        loss = original_train_epoch(loader)
        # Snapshot weights after epoch 0 training (when validation will be best).
        if snap["state"] is None:
            snap["state"] = {k: v.detach().cpu().clone() for k, v in trainer.model.state_dict().items()}
        return loss

    monkeypatch.setattr(trainer, "train_epoch", wrapped_train_epoch)

    trainer.train(
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
    )

    assert snap["state"] is not None
    final_state = trainer.model.state_dict()
    for k, v in snap["state"].items():
        assert torch.allclose(final_state[k].detach().cpu(), v, atol=0.0, rtol=0.0), f"Mismatch in {k}"


def test_stock_model_trainer_rejects_invalid_kwargs():
    """
    Regression test: StockModelTrainer should reject invalid keyword arguments.

    This test ensures that API code cannot accidentally pass parameters like
    'learning_rate' directly to StockModelTrainer.__init__(), which would cause
    a TypeError. The trainer expects a TrainingConfig object, not individual
    parameters.
    """
    model = LSTMStockPredictor(input_size=1, hidden_size=8, num_layers=1, dropout=0.0)
    config = TrainingConfig(
        epochs=1,
        batch_size=8,
        device="cpu",
        enable_progress_bar=False,
    )

    # Valid instantiation should work
    trainer = StockModelTrainer(model=model, config=config, tracker=NoOpTracker())
    assert trainer is not None

    # Invalid kwargs should raise TypeError
    with pytest.raises(TypeError, match="unexpected keyword argument"):
        StockModelTrainer(
            model=model,
            config=config,
            tracker=NoOpTracker(),
            learning_rate=0.001,  # This should fail
        )

    with pytest.raises(TypeError, match="unexpected keyword argument"):
        StockModelTrainer(
            model=model,
            config=config,
            tracker=NoOpTracker(),
            epochs=10,  # This should also fail
        )

    with pytest.raises(TypeError, match="unexpected keyword argument"):
        StockModelTrainer(
            model=model,
            config=config,
            tracker=NoOpTracker(),
            batch_size=32,  # This should also fail
        )
