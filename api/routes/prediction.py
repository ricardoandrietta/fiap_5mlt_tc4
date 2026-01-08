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
from opentelemetry import trace

from ..core.config import settings
from ..core.dependencies import get_current_active_user
from ..core.metrics import PREDICTION_COUNT, PREDICTION_LATENCY
from ..core.state import get_model, get_model_info, get_preprocessor
from ..schemas.auth import User
from ..schemas.prediction import PredictionRequest, PredictionResponse

# Get tracer for prediction operations
tracer = trace.get_tracer("prediction", "1.0.0")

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
    # Create parent span for entire prediction process
    with tracer.start_as_current_span(
        "prediction.pipeline",
        attributes={
            "prediction.input_prices_count": len(request.prices),
            "prediction.user": current_user.username,
        },
    ) as prediction_span:
        # Step 1: Load model and preprocessor
        with tracer.start_as_current_span("prediction.load_resources") as load_span:
            model = get_model()
            preprocessor = get_preprocessor()
            model_info = get_model_info()

            if model is None or preprocessor is None:
                load_span.set_status(trace.StatusCode.ERROR, "Model not loaded")
                prediction_span.set_status(trace.StatusCode.ERROR, "Model not loaded")
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail="Model not loaded. Please train and save a model first.",
                )

            load_span.set_attribute("model.loaded", True)
            if model_info:
                load_span.set_attribute("model.training_id", model_info.get("training_id", "unknown"))

        start_time = time.perf_counter()

        try:
            window_size = preprocessor.config.sequence.window_size
            prices = request.prices

            prediction_span.set_attribute("prediction.window_size", window_size)

            # Step 2: Validate input
            with tracer.start_as_current_span(
                "prediction.validate_input",
                attributes={
                    "input.prices_count": len(prices),
                    "input.required_window_size": window_size,
                },
            ) as validate_span:
                if len(prices) < window_size:
                    validate_span.set_status(trace.StatusCode.ERROR, "Insufficient prices")
                    prediction_span.set_status(trace.StatusCode.ERROR, "Insufficient prices")
                    raise HTTPException(
                        status_code=status.HTTP_400_BAD_REQUEST,
                        detail=f"Need at least {window_size} prices for prediction. Got {len(prices)}.",
                    )
                validate_span.set_attribute("validation.passed", True)

            # Step 3: Prepare input data
            with tracer.start_as_current_span("prediction.prepare_input") as prep_span:
                # Use the last window_size prices
                input_prices = np.array(prices[-window_size:]).reshape(-1, 1)
                prep_span.set_attribute("input.price_min", float(np.min(input_prices)))
                prep_span.set_attribute("input.price_max", float(np.max(input_prices)))
                prep_span.set_attribute("input.price_mean", float(np.mean(input_prices)))

            # Step 4: Scale input
            with tracer.start_as_current_span("prediction.scale_input") as scale_span:
                scaled_prices, _ = preprocessor.scaler.transform(input_prices, target=None)
                scale_span.set_attribute("scaled.min", float(np.min(scaled_prices)))
                scale_span.set_attribute("scaled.max", float(np.max(scaled_prices)))

            # Step 5: Reshape for LSTM
            with tracer.start_as_current_span("prediction.reshape_tensor") as reshape_span:
                X = scaled_prices.reshape(1, window_size, -1)
                X_tensor = torch.FloatTensor(X).to(settings.device)
                reshape_span.set_attribute("tensor.shape", str(list(X_tensor.shape)))
                reshape_span.set_attribute("tensor.device", str(settings.device))

            # Step 6: Model inference
            with tracer.start_as_current_span("prediction.model_inference") as inference_span:
                model.eval()
                with torch.no_grad():
                    prediction_scaled = model(X_tensor).cpu().numpy()
                inference_span.set_attribute("output.scaled_value", float(prediction_scaled[0, 0]))

            # Step 7: Inverse transform
            with tracer.start_as_current_span("prediction.inverse_transform") as inverse_span:
                prediction = preprocessor.inverse_transform_target(prediction_scaled)
                predicted_price = float(prediction[0, 0])
                inverse_span.set_attribute("output.predicted_price", predicted_price)

            # Calculate latency
            latency = time.perf_counter() - start_time

            # Update metrics
            PREDICTION_COUNT.inc()
            PREDICTION_LATENCY.observe(latency)

            # Set final attributes on prediction span
            prediction_span.set_attribute("prediction.predicted_price", predicted_price)
            prediction_span.set_attribute("prediction.latency_ms", latency * 1000)
            prediction_span.set_attribute("prediction.success", True)
            if model_info:
                prediction_span.set_attribute("prediction.model_training_id", model_info.get("training_id", "unknown"))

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
            prediction_span.set_status(trace.StatusCode.ERROR, str(e))
            prediction_span.record_exception(e)
            logger.error(f"Prediction error: {e}")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Prediction failed: {str(e)}",
            )
