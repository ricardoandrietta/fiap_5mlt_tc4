"""
Prediction Schemas

Pydantic models for stock price prediction.
"""

from typing import Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator


class PredictionRequest(BaseModel):
    """Request model for stock price prediction."""

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "prices": [
                        85.5, 86.2, 84.8, 87.1, 88.3, 86.9, 89.2, 90.1, 88.7, 91.3,
                        92.4, 90.8, 93.1, 94.2, 92.6, 95.3, 96.1, 94.8, 97.2, 98.3,
                        96.9, 99.1, 100.2, 98.7, 101.3, 102.1, 100.6, 103.2, 104.3, 102.8,
                        105.1, 106.2, 104.7, 107.3, 108.1, 106.8, 109.2, 110.3, 108.9, 111.1,
                        112.2, 110.7, 113.3, 114.1, 112.6, 115.2, 116.3, 114.8, 117.1, 118.2,
                        116.7, 119.3, 120.1, 118.6, 121.2, 122.3, 120.8, 123.1, 124.2, 122.7
                    ]
                }
            ]
        }
    )

    prices: list[float] = Field(
        ...,
        description="Historical closing prices for prediction (minimum 60 required)",
        min_length=1,
    )

    @field_validator("prices")
    @classmethod
    def validate_prices(cls, v: list[float]) -> list[float]:
        if any(p < 0 for p in v):
            raise ValueError("Prices cannot be negative")
        if any(p == 0 for p in v):
            raise ValueError("Prices cannot be zero")
        return v


class PredictionResponse(BaseModel):
    """Response model for stock price prediction."""

    predicted_price: float = Field(..., description="Predicted stock price")
    input_prices_count: int = Field(..., description="Number of input prices")
    window_size: int = Field(..., description="Model window size used")
    training_id: Optional[str] = Field(None, description="ID of the model used for prediction")
    timestamp: str = Field(..., description="Prediction timestamp")
