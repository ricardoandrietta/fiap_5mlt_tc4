"""
Stock Data Collector

This module provides the main orchestrator for collecting stock data
using different providers with automatic fallback support.
"""

from pathlib import Path
from typing import Literal, Optional, Union

import pandas as pd
from loguru import logger

from .cache import DataCache
from .config import CollectorConfig, get_config
from .dto import StockDataDTO
from .providers import YahooAdapter, StooqAdapter, BaseStockDataProvider


class StockDataCollector:
    """
    Orchestrator for collecting historical stock data from multiple providers.
    
    Supports Yahoo Finance and Stooq with automatic fallback when using "auto" mode.
    Includes caching and data quality validation.
    
    Attributes:
        symbol: Stock ticker symbol (e.g., 'AAPL', 'GOOGL', 'DIS')
        start_date: Start date for data collection
        end_date: End date for data collection
        provider: Data source provider ("auto", "yahoo", "stooq")
        config: Configuration settings
    """
    
    def __init__(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        provider: Literal["auto", "yahoo", "stooq"] = "auto",
        stooq_symbol: Optional[str] = None,
        config: Optional[CollectorConfig] = None,
    ):
        """
        Initialize the data collector.
        
        Args:
            symbol: Stock ticker symbol
            start_date: Start date in 'YYYY-MM-DD' format (default: 5 years ago)
            end_date: End date in 'YYYY-MM-DD' format (default: today)
            provider: Data provider ("auto" tries Yahoo then falls back to Stooq)
            stooq_symbol: Optional Stooq-specific symbol override (e.g., "aapl.us")
            config: Optional configuration (uses global config if not provided)
        """
        from datetime import datetime, timedelta
        
        self.symbol = symbol.upper()
        self.provider = provider
        self.stooq_symbol = stooq_symbol
        self.end_date = end_date or datetime.now().strftime("%Y-%m-%d")
        self.start_date = start_date or (
            datetime.now() - timedelta(days=5 * 365)
        ).strftime("%Y-%m-%d")
        
        # Configuration
        self.config = config or get_config()
        
        # Initialize cache
        self._cache = DataCache(
            cache_dir=Path(self.config.cache_dir),
            ttl_hours=self.config.cache_ttl_hours
        ) if self.config.enable_cache else None
        
        # Initialize adapters
        self._yahoo_adapter = YahooAdapter()
        self._stooq_adapter = StooqAdapter()
        
        logger.info(
            f"Initialized StockDataCollector for {self.symbol} "
            f"from {self.start_date} to {self.end_date} (provider={self.provider}, cache={'enabled' if self._cache else 'disabled'})"
        )
    
    def _get_provider(self, provider_name: str) -> BaseStockDataProvider:
        """Get the adapter for the specified provider."""
        if provider_name == "yahoo":
            return self._yahoo_adapter
        elif provider_name == "stooq":
            return self._stooq_adapter
        else:
            raise ValueError(f"Unknown provider: {provider_name}")
    
    def fetch_data(self, validate_quality: bool = True) -> pd.DataFrame:
        """
        Fetch historical stock data from a provider.
        
        Uses caching if enabled. Optionally validates data quality.
        
        Args:
            validate_quality: Whether to validate data quality and log warnings
        
        Returns:
            DataFrame with columns: Date, Open, High, Low, Close, Adj Close, Volume
            
        Raises:
            ValueError: If no data is returned for the symbol or symbol is invalid
        """
        logger.info(
            f"Fetching data for {self.symbol} from {self.start_date} to {self.end_date} (provider={self.provider})..."
        )
        
        # Check cache first
        if self._cache:
            cached_df = self._cache.get(
                self.symbol,
                self.start_date,
                self.end_date,
                provider=self.provider
            )
            if cached_df is not None:
                logger.info(f"Using cached data for {self.symbol}")
                return cached_df
        
        # Fetch from provider
        result_dto: Optional[StockDataDTO] = None
        
        # Direct provider selection
        if self.provider == "stooq":
            result_dto = self._stooq_adapter.fetch(
                self.symbol,
                self.start_date,
                self.end_date,
                stooq_symbol=self.stooq_symbol,
            )
        elif self.provider == "yahoo":
            result_dto = self._yahoo_adapter.fetch(
                self.symbol,
                self.start_date,
                self.end_date,
            )
        elif self.provider == "auto":
            # Auto mode: try Yahoo first, fall back to Stooq on specific errors
            try:
                result_dto = self._yahoo_adapter.fetch(
                    self.symbol,
                    self.start_date,
                    self.end_date,
                )
            except ValueError as e:
                error_msg = str(e)
                # Fall back to Stooq if Yahoo is rate-limited, blocked, or unreachable
                should_fallback = any([
                    "HTTP 429" in error_msg,
                    "rate-limiting" in error_msg.lower(),
                    "401" in error_msg or "403" in error_msg,
                    "Unauthorized" in error_msg or "Forbidden" in error_msg,
                    "Could not reach Yahoo Finance" in error_msg,
                    "no historical data" in error_msg.lower(),
                ])
                
                if should_fallback:
                    logger.warning(
                        f"Yahoo Finance failed ({error_msg}). Falling back to Stooq (provider=auto)."
                    )
                    result_dto = self._stooq_adapter.fetch(
                        self.symbol,
                        self.start_date,
                        self.end_date,
                        stooq_symbol=self.stooq_symbol,
                    )
                else:
                    # Re-raise if it's a different error (e.g., invalid symbol, bad date range)
                    raise
        else:
            raise ValueError(f"Invalid provider: {self.provider}")
        
        # Validate quality if requested
        if validate_quality and result_dto:
            quality_report = result_dto.validate_quality(
                max_gap_days=self.config.max_gap_days,
                max_change_pct=self.config.max_price_change_pct
            )
            if not quality_report.is_clean:
                logger.warning(f"Data quality issues detected: {quality_report}")
        
        df = result_dto.data
        
        # Cache the result
        if self._cache:
            self._cache.set(
                self.symbol,
                self.start_date,
                self.end_date,
                df,
                provider=self.provider
            )
        
        return df
    
    def save_data(self, df: pd.DataFrame, output_path: Union[str, Path]) -> Path:
        """
        Save the collected data to a CSV file.
        
        Args:
            df: DataFrame to save
            output_path: Path to save the CSV file
            
        Returns:
            Path to the saved file
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        df.to_csv(output_path, index=False)
        logger.info(f"Data saved to {output_path}")
        
        return output_path
    
    def get_stock_info(self) -> dict:
        """
        Get basic information about the stock.
        
        Returns:
            Dictionary with stock information
        """
        import yfinance as yf
        
        ticker = yf.Ticker(self.symbol)
        info = ticker.info
        
        return {
            "symbol": self.symbol,
            "name": info.get("longName", "N/A"),
            "sector": info.get("sector", "N/A"),
            "industry": info.get("industry", "N/A"),
            "currency": info.get("currency", "N/A"),
            "exchange": info.get("exchange", "N/A"),
        }


def collect_stock_data(
    symbol: str,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    save_path: Optional[Union[str, Path]] = None,
) -> pd.DataFrame:
    """
    Convenience function to collect stock data.
    
    Args:
        symbol: Stock ticker symbol
        start_date: Start date in 'YYYY-MM-DD' format
        end_date: End date in 'YYYY-MM-DD' format
        save_path: Optional path to save the data
        
    Returns:
        DataFrame with historical stock data
    """
    collector = StockDataCollector(symbol, start_date, end_date)
    df = collector.fetch_data()
    
    if save_path:
        collector.save_data(df, save_path)
    
    return df

