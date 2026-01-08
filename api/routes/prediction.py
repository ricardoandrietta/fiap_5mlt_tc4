"""
Prediction Routes

Endpoints for stock price prediction.
"""

import time
from datetime import datetime

import numpy as np
import torch
from fastapi import APIRouter, Depends, HTTPException, status
from loguru import logger

from ..core.config import settings
from ..core.dependencies import get_current_active_user
from ..core.metrics import PREDICTION_COUNT, PREDICTION_LATENCY
from ..core.state import get_model, get_model_info, get_preprocessor
from ..schemas.auth import User
from ..schemas.prediction import PredictionRequest, PredictionResponse

router = APIRouter(tags=["Prediction"])


@router.post("/predict", response_model=PredictionResponse)
async def predict(
    request: PredictionRequest,
    current_user: User = Depends(get_current_active_user),
):
    """
    Predict the next stock price based on historical prices.

    The model expects a sequence of historical closing prices and returns
    the predicted next closing price.
    """
    model = get_model()
    preprocessor = get_preprocessor()
    model_info = get_model_info()

    if model is None or preprocessor is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model not loaded. Please train and save a model first.",
        )

    start_time = time.perf_counter()

    try:
        window_size = preprocessor.config.sequence.window_size
        prices = request.prices

        # Validate input length
        if len(prices) < window_size:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Need at least {window_size} prices for prediction. Got {len(prices)}.",
            )

        # Use the last window_size prices
        input_prices = np.array(prices[-window_size:]).reshape(-1, 1)

        # Scale the input using the same scaler used during training
        scaled_prices, _ = preprocessor.scaler.transform(input_prices, target=None)

        # Reshape for LSTM: (batch_size, sequence_length, features)
        X = scaled_prices.reshape(1, window_size, -1)
        X_tensor = torch.FloatTensor(X).to(settings.device)

        # Make prediction
        model.eval()
        with torch.no_grad():
            prediction_scaled = model(X_tensor).cpu().numpy()

        # Inverse transform to get actual price
        prediction = preprocessor.inverse_transform_target(prediction_scaled)
        predicted_price = float(prediction[0, 0])

        # Update metrics
        PREDICTION_COUNT.inc()
        PREDICTION_LATENCY.observe(time.perf_counter() - start_time)

        logger.info(f"Prediction made: {predicted_price:.2f}")

        return PredictionResponse(
            predicted_price=round(predicted_price, 2),
            input_prices_count=len(prices),
            window_size=window_size,
            training_id=model_info.get("training_id"),
            timestamp=datetime.now().isoformat(),
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Prediction failed: {str(e)}",
        )
