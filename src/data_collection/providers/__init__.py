"""
Stock Data Providers

This package contains adapters for different stock data providers.
"""

from .base import BaseStockDataProvider
from .stooq_adapter import StooqAdapter
from .yahoo_adapter import YahooAdapter

__all__ = [
    "BaseStockDataProvider",
    "YahooAdapter",
    "StooqAdapter",
]

