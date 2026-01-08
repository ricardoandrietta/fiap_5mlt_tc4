"""
Health and Info Routes

Endpoints for health checks, model info, and metrics.
"""

from datetime import datetime

from fastapi import APIRouter
from fastapi.responses import Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from ..core.config import settings
from ..core.state import get_model, get_model_info
from ..schemas.health import HealthResponse, ModelInfoResponse

router = APIRouter(tags=["Health"])


@router.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    model = get_model()
    return HealthResponse(
        status="healthy",
        service="lstm-stock-predictor",
        model_loaded=model is not None,
        timestamp=datetime.now().isoformat(),
    )


@router.get("/model/info", response_model=ModelInfoResponse)
async def get_model_info_endpoint():
    """Get model information."""
    model = get_model()
    model_info = get_model_info()

    if model is None:
        return ModelInfoResponse(
            model_type="LSTM",
            framework="PyTorch",
            status="not_loaded",
            device=str(settings.device),
        )

    return ModelInfoResponse(
        model_type="LSTM",
        framework="PyTorch",
        status="loaded",
        input_size=model_info.get("input_size"),
        hidden_size=model_info.get("hidden_size"),
        num_layers=model_info.get("num_layers"),
        window_size=model_info.get("window_size"),
        device=str(settings.device),
        parameters_count=model_info.get("parameters_count"),
    )


@router.get("/metrics")
async def metrics():
    """Prometheus metrics endpoint."""
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
