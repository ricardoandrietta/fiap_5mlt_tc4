"""
Health and Info Schemas

Pydantic models for health checks and system information.
"""

from typing import Optional

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    """Response model for health check."""

    model_config = {"protected_namespaces": ()}

    status: str
    service: str
    model_loaded: bool
    timestamp: str


class ModelInfoResponse(BaseModel):
    """Response model for model information."""

    model_config = {"protected_namespaces": ()}

    model_type: str
    framework: str
    status: str
    input_size: Optional[int] = None
    hidden_size: Optional[int] = None
    num_layers: Optional[int] = None
    window_size: Optional[int] = None
    device: str
    parameters_count: Optional[int] = None


class ErrorResponse(BaseModel):
    """Response model for errors."""

    error: str
    detail: str
    timestamp: str
