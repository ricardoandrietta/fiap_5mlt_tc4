"""
Training Schemas

Pydantic models for model training.
"""

from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator


class TrainingRequest(BaseModel):
    """Request model for training a new model."""

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "symbol": "DIS",
                    "start_date": "2018-01-01",
                    "end_date": "2024-12-31",
                    "provider": "auto",
                    "window_size": 60,
                    "hidden_size": 64,
                    "num_layers": 2,
                    "dropout": 0.2,
                    "activation": None,
                    "learning_rate": 0.001,
                    "epochs": 100,
                    "batch_size": 32,
                    "early_stopping_patience": 10,
                    "save_path": None,
                    "overwrite": False,
                }
            ]
        }
    )

    provider: Literal["auto", "yahoo", "stooq"] = Field(
        "auto",
        description="Data provider to use for fetching historical prices.",
    )
    symbol: str = Field(
        ...,
        description="Stock ticker symbol (e.g., 'AAPL', 'GOOGL', 'DIS')",
        min_length=1,
        max_length=10,
    )
    start_date: str = Field(
        ...,
        description="Start date for data collection in 'YYYY-MM-DD' format",
        pattern=r"^\d{4}-\d{2}-\d{2}$",
    )
    end_date: str = Field(
        ...,
        description="End date for data collection in 'YYYY-MM-DD' format",
        pattern=r"^\d{4}-\d{2}-\d{2}$",
    )
    window_size: int = Field(60, description="Number of past days to use for prediction", ge=10, le=365)
    hidden_size: int = Field(64, description="Number of hidden units in LSTM layers", ge=32, le=512)
    num_layers: int = Field(2, description="Number of LSTM layers", ge=1, le=4)
    dropout: float = Field(0.2, description="Dropout rate for regularization", ge=0.0, le=0.5)
    activation: Optional[str] = Field(None, description="Activation function for output layer")
    learning_rate: float = Field(0.001, description="Learning rate for optimizer", gt=0.0, le=0.1)
    epochs: int = Field(100, description="Maximum number of training epochs", ge=10, le=1000)
    batch_size: int = Field(32, description="Batch size for training", ge=8, le=256)
    early_stopping_patience: int = Field(10, description="Epochs to wait before early stopping", ge=5, le=50)
    save_path: Optional[str] = Field(None, description="Optional custom path to save CSV data")
    overwrite: bool = Field(False, description="Whether to overwrite existing CSV file")

    @model_validator(mode="after")
    def validate_dates(self) -> "TrainingRequest":
        """Validate that end_date is after start_date."""
        if self.end_date <= self.start_date:
            raise ValueError("end_date must be after start_date")
        return self


class TrainingStatusResponse(BaseModel):
    """Response model for training status."""

    status: str = Field(..., description="Training status")
    progress: Optional[float] = Field(None, description="Training progress (0-100)")
    current_epoch: Optional[int] = Field(None, description="Current training epoch")
    total_epochs: Optional[int] = Field(None, description="Total number of epochs")
    best_val_loss: Optional[float] = Field(None, description="Best validation loss achieved")
    train_loss: Optional[float] = Field(None, description="Current training loss")
    val_loss: Optional[float] = Field(None, description="Current validation loss")
    evaluation_metrics: Optional[dict] = Field(None, description="Model evaluation metrics")
    training_id: Optional[str] = Field(None, description="Unique identifier for this training run")
    timestamp: str = Field(..., description="Status timestamp")


class TrainingStartResponse(BaseModel):
    """Response model for starting training."""

    success: bool = Field(..., description="Whether training was started successfully")
    message: str = Field(..., description="Status message")
    training_id: str = Field(..., description="Unique identifier for this training run")


class TrainingResultResponse(BaseModel):
    """Response model for completed training."""

    model_config = {"protected_namespaces": ()}

    success: bool = Field(..., description="Whether training was successful")
    message: str = Field(..., description="Result message")
    model_saved: bool = Field(..., description="Whether model was saved")
    preprocessor_saved: bool = Field(..., description="Whether preprocessor was saved")
    data_stats: dict = Field(..., description="Statistics about the training data")
    training_history: dict = Field(..., description="Training history and metrics")
    evaluation_metrics: Optional[dict] = Field(None, description="Model evaluation metrics")
    model_configuration: dict = Field(..., description="Final model configuration")
    training_duration: float = Field(..., description="Training duration in seconds")
    timestamp: str = Field(..., description="Completion timestamp")
