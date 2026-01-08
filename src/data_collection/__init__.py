"""
Data Collection Module

This module handles fetching historical stock price data from external providers.

Public API:
    - StockDataCollector: Main class for collecting stock data
    - collect_stock_data: Convenience function for simple data collection
    - StockDataDTO: Data Transfer Object for stock data
    - DataQualityReport: Report of data quality issues
    - BaseStockDataProvider: Abstract base class for providers
    - YahooAdapter: Yahoo Finance provider
    - StooqAdapter: Stooq provider
    - CollectorConfig: Configuration for data collection
    - DataCache: Caching layer for data collection

Exceptions:
    - DataCollectionError: Base exception for data collection errors
    - ProviderError: Base exception for provider-related errors
    - ProviderUnavailableError: Provider is unavailable or unreachable
    - RateLimitError: Provider rate limit exceeded
    - InvalidSymbolError: Stock symbol is invalid or not found
    - NoDataError: No data available for requested period
    - DataQualityError: Data fails quality validation
"""

from .cache import DataCache
from .collector import StockDataCollector, collect_stock_data
from .config import CollectorConfig, get_config, set_config
from .dto import DataQualityReport, StockDataDTO
from .exceptions import (
    DataCollectionError,
    DataQualityError,
    InvalidSymbolError,
    NoDataError,
    ProviderError,
    ProviderUnavailableError,
    RateLimitError,
)
from .providers import BaseStockDataProvider, StooqAdapter, YahooAdapter

__all__ = [
    # Main classes
    "StockDataCollector",
    "collect_stock_data",
    "StockDataDTO",
    "DataQualityReport",
    # Providers
    "BaseStockDataProvider",
    "YahooAdapter",
    "StooqAdapter",
    # Configuration
    "CollectorConfig",
    "get_config",
    "set_config",
    "DataCache",
    # Exceptions
    "DataCollectionError",
    "ProviderError",
    "ProviderUnavailableError",
    "RateLimitError",
    "InvalidSymbolError",
    "NoDataError",
    "DataQualityError",
]

