"""
Data Collection Routes

Endpoints for collecting and managing stock data.
"""

import time
from datetime import datetime
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, status
from loguru import logger

from ..core.dependencies import get_current_active_user
from ..core.metrics import (
    DATA_COLLECTION_COUNT,
    DATA_COLLECTION_DURATION,
    DATA_COLLECTION_FAILURE_COUNT,
    DATA_COLLECTION_SUCCESS_COUNT,
)
from ..schemas.auth import User
from ..schemas.data import (
    DataCollectionRequest,
    DataCollectionResponse,
    StockInfoResponse,
)

router = APIRouter(tags=["Data"])


@router.get("/stock/{symbol}/info", response_model=StockInfoResponse)
async def get_stock_info(
    symbol: str,
    current_user: User = Depends(get_current_active_user),
):
    """
    Get information about a stock symbol.

    Returns basic information about the stock and whether data is available.
    """
    from src.data_collection import StockDataCollector

    try:
        collector = StockDataCollector(symbol=symbol.upper())

        stock_info = collector.get_stock_info()

        try:
            df = collector.fetch_data()
            data_available = True
            data_points = len(df)
        except Exception:
            data_available = False
            data_points = None

        return StockInfoResponse(
            symbol=stock_info["symbol"],
            name=stock_info["name"],
            sector=stock_info["sector"],
            industry=stock_info["industry"],
            currency=stock_info["currency"],
            exchange=stock_info["exchange"],
            data_available=data_available,
            data_points=data_points,
        )

    except Exception as e:
        logger.error(f"Failed to get stock info for {symbol}: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to get stock information: {str(e)}",
        )


@router.post("/data/collect", response_model=DataCollectionResponse)
async def collect_data(
    request: DataCollectionRequest,
    current_user: User = Depends(get_current_active_user),
):
    """
    Collect historical stock data and save it to a CSV file.

    This endpoint fetches historical stock price data from Yahoo Finance
    and saves it to the data/raw directory (or custom path if provided).

    If the file already exists and overwrite is False, the request will fail.
    Set overwrite=True to replace an existing file.
    """
    from src.data_collection import StockDataCollector

    symbol_upper = request.symbol.upper()
    DATA_COLLECTION_COUNT.labels(symbol=symbol_upper).inc()
    start_time = time.perf_counter()

    try:
        if request.save_path:
            save_path = Path(request.save_path)
        else:
            save_path = Path(f"data/raw/{request.symbol}_stock_data.csv")

        save_path.parent.mkdir(parents=True, exist_ok=True)

        file_existed = save_path.exists()
        overwritten = False

        if file_existed and not request.overwrite:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=(
                    f"File already exists at {save_path}. "
                    "Set 'overwrite': true to replace it, or use a different save_path."
                ),
            )

        if file_existed and request.overwrite:
            overwritten = True
            logger.info(f"File {save_path} exists and will be overwritten")

        collector = StockDataCollector(
            symbol=request.symbol,
            start_date=request.start_date,
            end_date=request.end_date,
            provider=request.provider,
        )

        df = collector.fetch_data()

        saved_path = collector.save_data(df, save_path)

        date_range = {
            "first_date": str(df["Date"].min()),
            "last_date": str(df["Date"].max()),
        }

        duration = time.perf_counter() - start_time
        DATA_COLLECTION_DURATION.observe(duration)
        DATA_COLLECTION_SUCCESS_COUNT.labels(symbol=symbol_upper).inc()

        logger.info(
            f"Data collected successfully for {request.symbol}: "
            f"{len(df)} records saved to {saved_path} "
            f"(existed: {file_existed}, overwritten: {overwritten})"
        )

        return DataCollectionResponse(
            success=True,
            symbol=symbol_upper,
            start_date=request.start_date,
            end_date=request.end_date,
            data_points=len(df),
            file_path=str(saved_path),
            file_existed=file_existed,
            overwritten=overwritten,
            date_range=date_range,
            columns=list(df.columns),
            timestamp=datetime.now().isoformat(),
        )

    except HTTPException:
        DATA_COLLECTION_FAILURE_COUNT.labels(symbol=symbol_upper).inc()
        raise
    except ValueError as e:
        DATA_COLLECTION_FAILURE_COUNT.labels(symbol=symbol_upper).inc()
        detail = str(e)
        logger.error(f"Data collection validation error: {detail}")

        if "HTTP 429" in detail or "Too Many Requests" in detail or "rate-limiting" in detail:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail=detail,
            )

        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=detail,
        )
    except Exception as e:
        DATA_COLLECTION_FAILURE_COUNT.labels(symbol=symbol_upper).inc()
        logger.error(f"Data collection failed: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to collect data: {str(e)}",
        )
