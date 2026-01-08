"""
Data Collection Schemas

Pydantic models for data collection operations.
"""

from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator


class DataCollectionRequest(BaseModel):
    """Request model for data collection."""

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "provider": "auto",
                    "symbol": "DIS",
                    "start_date": "2018-01-01",
                    "end_date": "2024-12-31",
                    "save_path": None,
                    "overwrite": False,
                },
                {
                    "provider": "stooq",
                    "symbol": "AAPL",
                    "start_date": "2020-01-01",
                    "end_date": "2024-12-31",
                    "save_path": "data/raw/apple_custom.csv",
                    "overwrite": True,
                },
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
    save_path: Optional[str] = Field(
        None,
        description="Optional custom path to save CSV.",
    )
    overwrite: bool = Field(
        False,
        description="Whether to overwrite existing file if it exists",
    )

    @model_validator(mode="after")
    def validate_dates(self) -> "DataCollectionRequest":
        """Validate that end_date is after start_date."""
        if self.end_date <= self.start_date:
            raise ValueError("end_date must be after start_date")
        return self


class DataCollectionResponse(BaseModel):
    """Response model for data collection."""

    success: bool = Field(..., description="Whether collection was successful")
    symbol: str = Field(..., description="Stock ticker symbol")
    start_date: str = Field(..., description="Start date of collected data")
    end_date: str = Field(..., description="End date of collected data")
    data_points: int = Field(..., description="Number of data points collected")
    file_path: str = Field(..., description="Path where CSV file was saved")
    file_existed: bool = Field(..., description="Whether the file already existed")
    overwritten: bool = Field(..., description="Whether an existing file was overwritten")
    date_range: dict = Field(..., description="Actual date range in the data")
    columns: list[str] = Field(..., description="Columns in the collected data")
    timestamp: str = Field(..., description="Collection timestamp")


class StockInfoResponse(BaseModel):
    """Response model for stock information."""

    symbol: str = Field(..., description="Stock ticker symbol")
    name: str = Field(..., description="Company name")
    sector: str = Field(..., description="Company sector")
    industry: str = Field(..., description="Company industry")
    currency: str = Field(..., description="Trading currency")
    exchange: str = Field(..., description="Stock exchange")
    data_available: bool = Field(..., description="Whether data is available")
    data_points: Optional[int] = Field(None, description="Number of data points available")
