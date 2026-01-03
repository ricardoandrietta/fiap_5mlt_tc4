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
"""

from .cache import DataCache
from .collector import StockDataCollector, collect_stock_data
from .config import CollectorConfig, get_config, set_config
from .dto import DataQualityReport, StockDataDTO
from .providers import BaseStockDataProvider, StooqAdapter, YahooAdapter

__all__ = [
    "StockDataCollector",
    "collect_stock_data",
    "StockDataDTO",
    "DataQualityReport",
    "BaseStockDataProvider",
    "YahooAdapter",
    "StooqAdapter",
    "CollectorConfig",
    "get_config",
    "set_config",
    "DataCache",
]

