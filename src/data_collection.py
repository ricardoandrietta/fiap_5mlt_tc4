"""
Data Collection Module

This module handles fetching historical stock price data from Yahoo Finance.
"""

from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import pandas as pd
import yfinance as yf
from loguru import logger


class StockDataCollector:
    """
    Collects historical stock data from Yahoo Finance.
    
    Attributes:
        symbol: Stock ticker symbol (e.g., 'AAPL', 'GOOGL', 'DIS')
        start_date: Start date for data collection
        end_date: End date for data collection
    """
    
    def __init__(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ):
        """
        Initialize the data collector.
        
        Args:
            symbol: Stock ticker symbol
            start_date: Start date in 'YYYY-MM-DD' format (default: 5 years ago)
            end_date: End date in 'YYYY-MM-DD' format (default: today)
        """
        self.symbol = symbol.upper()
        self.end_date = end_date or datetime.now().strftime("%Y-%m-%d")
        self.start_date = start_date or (
            datetime.now() - timedelta(days=5 * 365)
        ).strftime("%Y-%m-%d")
        
        logger.info(
            f"Initialized StockDataCollector for {self.symbol} "
            f"from {self.start_date} to {self.end_date}"
        )
    
    def fetch_data(self) -> pd.DataFrame:
        """
        Fetch historical stock data from Yahoo Finance.
        
        Returns:
            DataFrame with columns: Date, Open, High, Low, Close, Adj Close, Volume
            
        Raises:
            ValueError: If no data is returned for the symbol
        """
        logger.info(f"Fetching data for {self.symbol}...")
        
        try:
            df = yf.download(
                self.symbol,
                start=self.start_date,
                end=self.end_date,
                progress=False,
            )
            
            if df.empty:
                raise ValueError(
                    f"No data returned for symbol '{self.symbol}'. "
                    "Please verify the ticker symbol is correct."
                )
            
            # Reset index to make Date a column
            df = df.reset_index()
            
            # Handle multi-level columns from yfinance
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = [col[0] if col[1] == '' else col[0] for col in df.columns]
            
            logger.info(
                f"Successfully fetched {len(df)} records for {self.symbol} "
                f"from {df['Date'].min()} to {df['Date'].max()}"
            )
            
            return df
            
        except Exception as e:
            logger.error(f"Error fetching data for {self.symbol}: {e}")
            raise
    
    def save_data(self, df: pd.DataFrame, output_path: str | Path) -> Path:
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
    save_path: Optional[str | Path] = None,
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


if __name__ == "__main__":
    # Example usage
    symbol = "DIS"  # Disney
    df = collect_stock_data(
        symbol=symbol,
        start_date="2018-01-01",
        end_date="2024-12-31",
        save_path=f"data/raw/{symbol}_stock_data.csv",
    )
    print(f"\nDataset shape: {df.shape}")
    print(f"\nDataset info:")
    print(df.info())
    print(f"\nFirst few rows:")
    print(df.head())

