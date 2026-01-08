"""
Training Routes

Endpoints for model training and status monitoring.
"""

import time
from datetime import datetime
from pathlib import Path

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, status
from loguru import logger
from opentelemetry import trace

from ..core.config import settings

# Get tracer for training operations
tracer = trace.get_tracer("training", "1.0.0")
from ..core.dependencies import get_current_active_user
from ..core.metrics import (
    MODEL_LOADED,
    MODEL_MAE,
    MODEL_MAPE,
    MODEL_RMSE,
    TRAINING_COUNT,
    TRAINING_DURATION,
    TRAINING_FAILURE_COUNT,
    TRAINING_SUCCESS_COUNT,
)
from ..core.state import (
    get_preprocessor,
    set_model,
    set_preprocessor,
    training_manager,
)
from ..schemas.auth import User
from ..schemas.training import (
    TrainingRequest,
    TrainingStartResponse,
    TrainingStatusResponse,
)

router = APIRouter(prefix="/training", tags=["Training"])


def _generate_training_id(symbol: str) -> str:
    """Generate a unique training ID."""
    return f"{symbol}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"


def run_training_background(request: TrainingRequest, training_id: str):
    """Run training in background and update status."""
    from src.data_collection import StockDataCollector
    from src.models import LSTMStockPredictor, save_model
    from src.preprocessing import ModularStockDataPreprocessor, PreprocessingConfig
    from src.training import StockModelTrainer
    from src.training.config import OptimizerConfig, TrainingConfig
    from src.training.evaluate import evaluate_model

    # Create parent span for entire training process
    with tracer.start_as_current_span(
        "training.pipeline",
        attributes={
            "training.id": training_id,
            "training.symbol": request.symbol,
            "training.epochs": request.epochs,
            "training.batch_size": request.batch_size,
            "training.learning_rate": request.learning_rate,
            "training.window_size": request.window_size,
        },
    ) as training_span:
        try:
            # Initialize training state
            training_manager.start_training(total_epochs=request.epochs, training_id=training_id)

            TRAINING_COUNT.inc()
            start_time = time.perf_counter()

            logger.info(f"Starting background training for symbol {request.symbol} (ID: {training_id})")

            # Step 1: Collect data
            with tracer.start_as_current_span(
                "training.data_collection",
                attributes={
                    "data.symbol": request.symbol,
                    "data.start_date": request.start_date,
                    "data.end_date": request.end_date,
                    "data.provider": request.provider,
                },
            ) as data_span:
                training_manager.update(progress=10.0)
                collector = StockDataCollector(
                    symbol=request.symbol,
                    start_date=request.start_date,
                    end_date=request.end_date,
                    provider=request.provider,
                )

                try:
                    df = collector.fetch_or_load_data(
                        save_path=request.save_path, overwrite=request.overwrite
                    )
                    data_span.set_attribute("data.rows_collected", len(df))
                except Exception as e:
                    data_span.set_status(trace.StatusCode.ERROR, str(e))
                    data_span.record_exception(e)
                    training_span.set_status(trace.StatusCode.ERROR, str(e))
                    training_manager.fail(f"Data collection failed: {str(e)}")
                    TRAINING_FAILURE_COUNT.inc()
                    return

            logger.info(f"Collected {len(df)} data points for {request.symbol}")

            # Step 2: Preprocess data
            with tracer.start_as_current_span(
                "training.preprocessing",
                attributes={
                    "preprocessing.window_size": request.window_size,
                    "preprocessing.feature_columns": "Close",
                },
            ) as preprocess_span:
                training_manager.update(progress=30.0)
                preprocessor_config = PreprocessingConfig(
                    feature_columns=["Close"],
                    target_column="Close",
                )
                preprocessor_config.sequence.window_size = request.window_size
                preprocessor_temp = ModularStockDataPreprocessor(preprocessor_config)

                try:
                    train_data, val_data, test_data, df_clean, preprocessing_stats = (
                        preprocessor_temp.prepare_data(df)
                    )
                    X_train, y_train = train_data
                    X_val, y_val = val_data
                    X_test, y_test = test_data

                    preprocess_span.set_attribute("preprocessing.train_samples", len(X_train))
                    preprocess_span.set_attribute("preprocessing.val_samples", len(X_val))
                    preprocess_span.set_attribute("preprocessing.test_samples", len(X_test))
                except Exception as e:
                    preprocess_span.set_status(trace.StatusCode.ERROR, str(e))
                    preprocess_span.record_exception(e)
                    training_span.set_status(trace.StatusCode.ERROR, str(e))
                    training_manager.fail(f"Data preprocessing failed: {str(e)}")
                    TRAINING_FAILURE_COUNT.inc()
                    return

            logger.info(
                f"Data prepared: train={len(X_train)}, val={len(X_val)}, test={len(X_test)}"
            )

            # Step 3: Model initialization
            with tracer.start_as_current_span(
                "training.model_initialization",
                attributes={
                    "model.input_size": int(X_train.shape[2]),
                    "model.hidden_size": request.hidden_size,
                    "model.num_layers": request.num_layers,
                    "model.dropout": request.dropout,
                },
            ) as init_span:
                training_manager.update(progress=40.0)

                model_config = {
                    "input_size": X_train.shape[2],
                    "hidden_size": request.hidden_size,
                    "num_layers": request.num_layers,
                    "dropout": request.dropout,
                    "activation": request.activation,
                }

                training_config = TrainingConfig(
                    epochs=request.epochs,
                    batch_size=request.batch_size,
                    optimizer=OptimizerConfig(
                        name="adam",
                        learning_rate=request.learning_rate,
                    ),
                    early_stopping_patience=request.early_stopping_patience,
                )

                trained_model = LSTMStockPredictor(**model_config)
                trainer = StockModelTrainer(
                    model=trained_model,
                    config=training_config,
                )

                train_loader = trainer._create_dataloader(
                    X_train, y_train, request.batch_size, shuffle=True
                )
                val_loader = trainer._create_dataloader(
                    X_val, y_val, request.batch_size, shuffle=False
                )

                init_span.set_attribute("model.parameters_count", trained_model.count_parameters())

            # Step 4: Training loop
            with tracer.start_as_current_span(
                "training.training_loop",
                attributes={
                    "training.total_epochs": request.epochs,
                    "training.early_stopping_patience": request.early_stopping_patience,
                },
            ) as loop_span:
                training_history = {
                    "train_loss": [],
                    "val_loss": [],
                    "best_epoch": 0,
                }

                patience_counter = 0
                best_val_loss = float("inf")
                best_model_state = None
                actual_epochs = 0

                for epoch in range(request.epochs):
                    # Create span for each epoch
                    with tracer.start_as_current_span(
                        "training.epoch",
                        attributes={"epoch.number": epoch + 1},
                    ) as epoch_span:
                        # Training step
                        with tracer.start_as_current_span("training.epoch.train") as train_step_span:
                            train_loss = trainer.train_epoch(train_loader)
                            train_step_span.set_attribute("loss", float(train_loss))

                        # Validation step
                        with tracer.start_as_current_span("training.epoch.validate") as val_step_span:
                            val_loss = trainer.validate(val_loader)
                            val_step_span.set_attribute("loss", float(val_loss))

                        training_history["train_loss"].append(train_loss)
                        training_history["val_loss"].append(val_loss)

                        epoch_span.set_attribute("epoch.train_loss", float(train_loss))
                        epoch_span.set_attribute("epoch.val_loss", float(val_loss))

                        status_updates = {
                            "current_epoch": epoch + 1,
                            "train_loss": float(train_loss),
                            "val_loss": float(val_loss),
                            "progress": 40.0 + (epoch / request.epochs) * 50.0,
                        }

                        if val_loss < best_val_loss:
                            best_val_loss = val_loss
                            status_updates["best_val_loss"] = float(best_val_loss)
                            patience_counter = 0
                            best_model_state = {
                                k: v.detach().clone()
                                for k, v in trainer.model.state_dict().items()
                            }
                            training_history["best_epoch"] = epoch
                            epoch_span.set_attribute("epoch.is_best", True)
                        else:
                            patience_counter += 1
                            epoch_span.set_attribute("epoch.is_best", False)

                        training_manager.update(**status_updates)
                        actual_epochs = epoch + 1

                        if patience_counter >= request.early_stopping_patience:
                            epoch_span.add_event("early_stopping_triggered")
                            logger.info(f"Early stopping triggered at epoch {epoch + 1}")
                            break

                loop_span.set_attribute("training.actual_epochs", actual_epochs)
                loop_span.set_attribute("training.best_val_loss", float(best_val_loss))
                loop_span.set_attribute("training.best_epoch", training_history["best_epoch"] + 1)

                if best_model_state is not None:
                    trainer.model.load_state_dict(best_model_state)

            # Step 5: Evaluate model
            with tracer.start_as_current_span("training.evaluation") as eval_span:
                training_manager.update(progress=92.0)
                try:
                    logger.info("Evaluating model on test data...")
                    evaluation_results = evaluate_model(
                        model=trainer.model,
                        X_test=X_test,
                        y_test=y_test,
                        preprocessor=preprocessor_temp,
                        output_dir=Path("data/models") if request.save_path else None,
                    )

                    if evaluation_results and "metrics" in evaluation_results:
                        for metric_name, metric_value in evaluation_results["metrics"].items():
                            eval_span.set_attribute(f"metrics.{metric_name.lower()}", float(metric_value))

                        training_manager.update(
                            evaluation_metrics={
                                k: float(v) for k, v in evaluation_results["metrics"].items()
                            }
                        )
                        logger.info(
                            f"Model evaluation completed. Metrics: {training_manager.get()['evaluation_metrics']}"
                        )

                        if "MAE" in evaluation_results["metrics"]:
                            MODEL_MAE.set(evaluation_results["metrics"]["MAE"])
                        if "RMSE" in evaluation_results["metrics"]:
                            MODEL_RMSE.set(evaluation_results["metrics"]["RMSE"])
                        if "MAPE" in evaluation_results["metrics"]:
                            MODEL_MAPE.set(evaluation_results["metrics"]["MAPE"])

                except Exception as e:
                    eval_span.set_status(trace.StatusCode.ERROR, str(e))
                    eval_span.record_exception(e)
                    logger.warning(f"Model evaluation failed: {e}")

            # Step 6: Save model and preprocessor
            with tracer.start_as_current_span(
                "training.save_model",
                attributes={"save.model_path": str(settings.model_path)},
            ) as save_span:
                training_manager.update(progress=95.0)

                try:
                    model_save_path = Path(settings.model_path)
                    model_save_path.parent.mkdir(parents=True, exist_ok=True)

                    save_model(
                        trainer.model,
                        model_save_path,
                        config={
                            "learning_rate": request.learning_rate,
                            "epochs_trained": len(training_history["train_loss"]),
                            "best_epoch": training_history["best_epoch"],
                            "best_val_loss": best_val_loss,
                            "training_id": training_id,
                        },
                    )

                    preprocessor_path = Path(settings.preprocessor_path)
                    preprocessor_temp.save(preprocessor_path)
                    save_span.set_attribute("save.preprocessor_path", str(preprocessor_path))

                    # Update global state
                    model_info = {
                        **trainer.model.get_config(),
                        "window_size": preprocessor_temp.config.sequence.window_size,
                        "parameters_count": trainer.model.count_parameters(),
                        "training_id": training_id,
                    }
                    set_model(trainer.model, model_info)
                    set_preprocessor(preprocessor_temp)

                    MODEL_LOADED.set(1)
                    save_span.set_attribute("save.success", True)

                except Exception as e:
                    save_span.set_status(trace.StatusCode.ERROR, str(e))
                    save_span.record_exception(e)
                    training_span.set_status(trace.StatusCode.ERROR, str(e))
                    training_manager.fail(f"Failed to save model: {str(e)}")
                    TRAINING_FAILURE_COUNT.inc()
                    return

            training_duration = time.perf_counter() - start_time

            training_manager.complete()

            # Set final attributes on training span
            training_span.set_attribute("training.duration_seconds", training_duration)
            training_span.set_attribute("training.final_best_val_loss", float(best_val_loss))
            training_span.set_attribute("training.success", True)

            TRAINING_SUCCESS_COUNT.inc()
            TRAINING_DURATION.observe(training_duration)

            logger.info(
                f"Background training completed for {request.symbol} in {training_duration:.2f}s. "
                f"Best val loss: {best_val_loss:.6f}"
            )

        except Exception as e:
            training_span.set_status(trace.StatusCode.ERROR, str(e))
            training_span.record_exception(e)
            logger.error(f"Background training failed: {e}")
            training_manager.fail(str(e))
            TRAINING_FAILURE_COUNT.inc()


@router.get("/status", response_model=TrainingStatusResponse)
async def get_training_status(current_user: User = Depends(get_current_active_user)):
    """
    Get the current training status.

    Returns the status of any ongoing or recently completed training job.
    """
    current_status = training_manager.get()

    return TrainingStatusResponse(
        status=current_status["status"],
        progress=current_status["progress"],
        current_epoch=current_status["current_epoch"],
        total_epochs=current_status["total_epochs"],
        best_val_loss=current_status["best_val_loss"],
        train_loss=current_status["train_loss"],
        val_loss=current_status["val_loss"],
        evaluation_metrics=current_status.get("evaluation_metrics"),
        training_id=current_status.get("training_id"),
        timestamp=datetime.now().isoformat(),
    )


@router.post("/start", response_model=TrainingStartResponse)
async def start_training(
    request: TrainingRequest,
    background_tasks: BackgroundTasks,
    current_user: User = Depends(get_current_active_user),
):
    """
    Start training a new LSTM model for stock price prediction asynchronously.

    This endpoint will start training in the background and return immediately.
    Use GET /training/status to monitor progress.
    """
    if training_manager.is_training():
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Training is already in progress. Please wait for completion or check status.",
        )

    training_id = _generate_training_id(request.symbol)
    background_tasks.add_task(run_training_background, request, training_id)

    return TrainingStartResponse(
        success=True,
        message=f"Training started for symbol {request.symbol}. Monitor progress with GET /training/status.",
        training_id=training_id,
    )
