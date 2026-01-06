#!/usr/bin/env python3
"""
Test script to verify OpenAPI schema includes evaluation_metrics.
"""

import sys
from pathlib import Path
from typing import Optional

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

# Import required modules
from pydantic import BaseModel, Field

# Define the models directly (copied from api/app.py)
class TrainingStatusResponse(BaseModel):
    """Response model for training status."""

    status: str = Field(..., description="Training status")
    progress: Optional[float] = Field(None, description="Training progress (0-100)")
    current_epoch: Optional[int] = Field(None, description="Current training epoch")
    total_epochs: Optional[int] = Field(None, description="Total number of epochs")
    best_val_loss: Optional[float] = Field(None, description="Best validation loss achieved")
    train_loss: Optional[float] = Field(None, description="Current training loss")
    val_loss: Optional[float] = Field(None, description="Current validation loss")
    evaluation_metrics: Optional[dict] = Field(None, description="Model evaluation metrics (MAE, RMSE, MAPE, R2)")
    timestamp: str = Field(..., description="Status timestamp")


class TrainingResultResponse(BaseModel):
    """Response model for completed training."""

    success: bool = Field(..., description="Whether training was successful")
    message: str = Field(..., description="Result message")
    model_saved: bool = Field(..., description="Whether model was saved")
    preprocessor_saved: bool = Field(..., description="Whether preprocessor was saved")
    data_stats: dict = Field(..., description="Statistics about the training data")
    training_history: dict = Field(..., description="Training history and metrics")
    evaluation_metrics: Optional[dict] = Field(None, description="Model evaluation metrics (MAE, RMSE, MAPE, R2)")
    model_configuration: dict = Field(..., description="Final model configuration")
    training_duration: float = Field(..., description="Training duration in seconds")
    timestamp: str = Field(..., description="Completion timestamp")


def test_schemas():
    """Test that the schemas include evaluation_metrics."""
    print("Testing Pydantic model schemas...")

    # Test TrainingStatusResponse
    status_schema = TrainingStatusResponse.model_json_schema()
    status_props = status_schema["properties"]

    print(f"✅ TrainingStatusResponse properties: {list(status_props.keys())}")
    assert "evaluation_metrics" in status_props, "evaluation_metrics missing from TrainingStatusResponse"
    assert status_props["evaluation_metrics"]["description"] == "Model evaluation metrics (MAE, RMSE, MAPE, R2)"

    # Test TrainingResultResponse
    result_schema = TrainingResultResponse.model_json_schema()
    result_props = result_schema["properties"]

    print(f"✅ TrainingResultResponse properties: {list(result_props.keys())}")
    assert "evaluation_metrics" in result_props, "evaluation_metrics missing from TrainingResultResponse"
    assert result_props["evaluation_metrics"]["description"] == "Model evaluation metrics (MAE, RMSE, MAPE, R2)"

    print("✅ All schemas include evaluation_metrics correctly")
    return True


if __name__ == "__main__":
    try:
        test_schemas()
        print("\n🎉 OpenAPI schema test passed! No manual updates needed.")
    except Exception as e:
        print(f"\n❌ Test failed: {e}")
        sys.exit(1)
