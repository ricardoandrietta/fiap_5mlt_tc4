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

    def fetch_or_load_data(self, save_path: Optional[str] = None, overwrite: bool = False, validate_quality: bool = True) -> pd.DataFrame:
        """
        Fetch data from CSV if available and covers the date range, otherwise from providers.

        This method first checks for an existing CSV file at the specified or default path.
        If the file exists and contains data covering the requested date range, it loads from the CSV.
        Otherwise, it fetches fresh data from providers and optionally saves it to CSV.

        Args:
            save_path: Optional custom path for CSV file. Defaults to data/raw/{symbol}_stock_data.csv
            overwrite: Whether to overwrite existing CSV file when saving newly fetched data
            validate_quality: Whether to validate data quality and log warnings

        Returns:
            DataFrame with historical stock data

        Raises:
            ValueError: If no data is returned for the symbol or symbol is invalid
        """
        # Determine the path to check/save
        csv_path = Path(save_path) if save_path else Path(f"data/raw/{self.symbol}_stock_data.csv")

        if csv_path.exists():
            try:
                # Load existing CSV data
                df_csv = pd.read_csv(csv_path)
                df_csv['Date'] = pd.to_datetime(df_csv['Date'])

                # Check if CSV covers our requested date range
                csv_start = df_csv['Date'].min().strftime('%Y-%m-%d')
                csv_end = df_csv['Date'].max().strftime('%Y-%m-%d')

                # Check if CSV data covers the requested range
                if csv_start <= self.start_date and csv_end >= self.end_date:
                    logger.info(f"Using existing CSV data for {self.symbol} "
                              f"(covers {csv_start} to {csv_end}, requested {self.start_date} to {self.end_date})")

                    # Filter to requested date range to ensure exact match
                    mask = (df_csv['Date'] >= self.start_date) & (df_csv['Date'] <= self.end_date)
                    df_filtered = df_csv[mask].copy()

                    if len(df_filtered) > 0:
                        # Validate quality if requested
                        if validate_quality and hasattr(self, '_validate_csv_quality'):
                            self._validate_csv_quality(df_filtered)

                        return df_filtered
                    else:
                        logger.warning(f"CSV file exists but contains no data for requested range "
                                     f"{self.start_date} to {self.end_date}. Fetching fresh data.")

            except Exception as e:
                logger.warning(f"Failed to load existing CSV file {csv_path}: {e}. Fetching fresh data.")

        # CSV doesn't exist, doesn't cover range, or failed to load - fetch from providers
        logger.info(f"Fetching fresh data for {self.symbol} from {self.start_date} to {self.end_date}")
        df = self.fetch_data(validate_quality=validate_quality)

        # Save newly fetched data to CSV if path specified or overwrite is True
        should_save = save_path is not None or overwrite or not csv_path.exists()
        if should_save:
            try:
                csv_path.parent.mkdir(parents=True, exist_ok=True)
                # If file exists and overwrite is False, skip saving
                if csv_path.exists() and not overwrite and save_path is None:
                    logger.info(f"CSV file {csv_path} already exists and overwrite=False, skipping save")
                else:
                    self.save_data(df, csv_path)
                    logger.info(f"Saved fetched data to {csv_path} for future use")
            except Exception as e:
                logger.warning(f"Failed to save fetched data to CSV: {e}")

        return df

    def _validate_csv_quality(self, df: pd.DataFrame) -> None:
        """
        Validate the quality of CSV-loaded data.

        Args:
            df: DataFrame loaded from CSV
        """
        # Basic validation - check for required columns
        required_columns = ['Date', 'Open', 'High', 'Low', 'Close', 'Volume']
        missing_columns = [col for col in required_columns if col not in df.columns]

        if missing_columns:
            logger.warning(f"CSV data missing required columns: {missing_columns}")

        # Check for missing values
        missing_count = df.isnull().sum().sum()
        if missing_count > 0:
            logger.warning(f"CSV data contains {missing_count} missing values")

        # Check date continuity (basic gap detection)
        df_sorted = df.sort_values('Date')
        date_diffs = df_sorted['Date'].diff().dt.days
        gaps = date_diffs[date_diffs > 1]  # More than 1 day gap

        if len(gaps) > 0:
            logger.warning(f"CSV data contains {len(gaps)} date gaps")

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

