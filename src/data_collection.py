"""
Data Collection Module

This module handles fetching historical stock price data from external providers.

Note: Yahoo Finance has become increasingly unreliable for unauthenticated access
(rate limits / unauthorized). To keep the project working end-to-end, this module
supports a fallback provider (Stooq).
"""

from datetime import datetime, timedelta
from io import StringIO
from pathlib import Path
from typing import Literal, Optional, Union

import pandas as pd
import requests
import yfinance as yf
from loguru import logger
from requests.exceptions import RequestException


class StockDataCollector:
    """
    Collects historical stock data from providers.
    
    Attributes:
        symbol: Stock ticker symbol (e.g., 'AAPL', 'GOOGL', 'DIS')
        start_date: Start date for data collection
        end_date: End date for data collection
        provider: Data source provider ("auto", "yahoo", "stooq")
    """
    
    def __init__(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        provider: Literal["auto", "yahoo", "stooq"] = "auto",
        stooq_symbol: Optional[str] = None,
    ):
        """
        Initialize the data collector.
        
        Args:
            symbol: Stock ticker symbol
            start_date: Start date in 'YYYY-MM-DD' format (default: 5 years ago)
            end_date: End date in 'YYYY-MM-DD' format (default: today)
            provider: Data provider ("auto" tries Yahoo then falls back to Stooq)
            stooq_symbol: Optional Stooq-specific symbol override (e.g., "aapl.us")
        """
        self.symbol = symbol.upper()
        self.provider = provider
        self.stooq_symbol = stooq_symbol
        self.end_date = end_date or datetime.now().strftime("%Y-%m-%d")
        self.start_date = start_date or (
            datetime.now() - timedelta(days=5 * 365)
        ).strftime("%Y-%m-%d")
        
        logger.info(
            f"Initialized StockDataCollector for {self.symbol} "
            f"from {self.start_date} to {self.end_date} (provider={self.provider})"
        )

    @staticmethod
    def _probe_yahoo_quote_endpoint(symbol: str, timeout_seconds: float = 10.0) -> dict:
        """
        Probe Yahoo Finance quote endpoint to differentiate:
        - invalid ticker vs
        - networking/SSL/proxy issues.

        Returns:
            dict with keys:
              - reachable (bool)
              - http_status (int|None)
              - symbol_found (bool|None)
              - retry_after_seconds (int|None)
              - error (str|None)
        """
        url = "https://query1.finance.yahoo.com/v7/finance/quote"
        params = {"symbols": symbol}
        headers = {
            # A basic UA helps avoid being blocked by some proxies/WAFs.
            "User-Agent": "Mozilla/5.0 (compatible; fiap_5mlt_tc4/1.0)",
            "Accept": "application/json",
        }

        try:
            resp = requests.get(url, params=params, headers=headers, timeout=timeout_seconds)
            http_status = resp.status_code
            if http_status != 200:
                retry_after = resp.headers.get("Retry-After")
                return {
                    "reachable": True,
                    "http_status": http_status,
                    "symbol_found": None,
                    "retry_after_seconds": int(retry_after) if retry_after and retry_after.isdigit() else None,
                    "error": f"Unexpected HTTP status {http_status} from Yahoo quote endpoint",
                }

            data = resp.json()
            results = (
                data.get("quoteResponse", {}).get("result", [])
                if isinstance(data, dict)
                else []
            )
            symbol_found = len(results) > 0
            return {
                "reachable": True,
                "http_status": http_status,
                "symbol_found": symbol_found,
                "retry_after_seconds": None,
                "error": None,
            }
        except RequestException as e:
            return {
                "reachable": False,
                "http_status": None,
                "symbol_found": None,
                "retry_after_seconds": None,
                "error": f"{type(e).__name__}: {e}",
            }
        except ValueError as e:
            # JSON decode errors land here.
            return {
                "reachable": True,
                "http_status": getattr(resp, "status_code", None),
                "symbol_found": None,
                "retry_after_seconds": None,
                "error": f"Invalid JSON from Yahoo quote endpoint: {e}",
            }

    @staticmethod
    def _stooq_url_for_symbol(symbol: str) -> str:
        """
        Stooq symbols are typically lowercase and often include exchange suffixes
        like ".us" (e.g., aapl.us, dis.us).
        """
        s = symbol.strip().lower()
        # If user already provided suffix, keep it.
        if "." not in s:
            s = f"{s}.us"
        return f"https://stooq.com/q/d/l/?s={s}&i=d"

    def _fetch_from_stooq(self) -> pd.DataFrame:
        """
        Fetch OHLCV daily data from Stooq (CSV).
        Returns a dataframe with a 'Date' column and standard OHLCV columns.
        """
        symbol_for_stooq = (self.stooq_symbol or self.symbol).strip()
        url = self._stooq_url_for_symbol(symbol_for_stooq)
        logger.info(f"Fetching data from Stooq: {url}")

        try:
            resp = requests.get(
                url,
                headers={"User-Agent": "Mozilla/5.0 (compatible; fiap_5mlt_tc4/1.0)"},
                timeout=20.0,
            )
            if resp.status_code != 200:
                raise ValueError(f"Stooq returned HTTP {resp.status_code}")

            csv_text = resp.text
            df = pd.read_csv(StringIO(csv_text))

            if df.empty or "Date" not in df.columns:
                raise ValueError("Stooq returned no data (empty CSV) for this symbol")

            # Normalize date and filter by requested range
            df["Date"] = pd.to_datetime(df["Date"])
            start_dt = datetime.strptime(self.start_date, "%Y-%m-%d")
            end_dt = datetime.strptime(self.end_date, "%Y-%m-%d")

            df = df[(df["Date"] >= start_dt) & (df["Date"] <= end_dt)]

            if df.empty:
                raise ValueError(
                    f"Stooq has no data for symbol '{symbol_for_stooq}' in range {self.start_date} to {self.end_date}"
                )

            # Standardize column names (Stooq: Open, High, Low, Close, Volume)
            expected_cols = {"Open", "High", "Low", "Close"}
            if not expected_cols.issubset(set(df.columns)):
                raise ValueError(f"Unexpected Stooq columns: {list(df.columns)}")

            # Ensure sorted ascending
            df = df.sort_values("Date").reset_index(drop=True)

            logger.info(
                f"Successfully fetched {len(df)} records for {symbol_for_stooq} from Stooq "
                f"from {df['Date'].min()} to {df['Date'].max()}"
            )
            return df
        except RequestException as e:
            raise ValueError(f"Failed to reach Stooq: {type(e).__name__}: {e}")
    
    def fetch_data(self) -> pd.DataFrame:
        """
        Fetch historical stock data from a provider.
        
        Returns:
            DataFrame with columns: Date, Open, High, Low, Close, Adj Close, Volume
            
        Raises:
            ValueError: If no data is returned for the symbol or symbol is invalid
        """
        logger.info(f"Fetching data for {self.symbol} from {self.start_date} to {self.end_date} (provider={self.provider})...")

        if self.provider == "stooq":
            return self._fetch_from_stooq()
        
        # First, verify the symbol exists and get basic info
        try:
            ticker = yf.Ticker(self.symbol)
            info = ticker.info
            
            # Check if symbol is valid - yfinance returns empty dict or dict with error for invalid symbols
            if not info or len(info) == 0:
                raise ValueError(
                    f"Symbol '{self.symbol}' not found on Yahoo Finance. "
                    "Please verify the ticker symbol is correct."
                )
            
            # Check for common error indicators in info
            if 'error' in str(info).lower() or info.get('quoteType') is None:
                # Try to get history as a more reliable check
                test_history = ticker.history(period="5d")
                if test_history.empty:
                    raise ValueError(
                        f"Symbol '{self.symbol}' appears to be invalid or has no trading data. "
                        "Please verify the ticker symbol is correct."
                    )
            
            symbol_name = info.get('longName') or info.get('shortName') or self.symbol
            logger.info(f"Symbol verified: {symbol_name}")
        except ValueError:
            raise
        except Exception as e:
            logger.warning(f"Could not verify symbol info for {self.symbol}: {e}. Proceeding with data fetch...")
        
        # Validate date range
        try:
            start_dt = datetime.strptime(self.start_date, "%Y-%m-%d")
            end_dt = datetime.strptime(self.end_date, "%Y-%m-%d")
            today = datetime.now()
            
            if end_dt > today:
                logger.warning(
                    f"End date {self.end_date} is in the future. "
                    f"Adjusting to today ({today.strftime('%Y-%m-%d')})"
                )
                self.end_date = today.strftime("%Y-%m-%d")
                end_dt = today
            
            if start_dt >= end_dt:
                raise ValueError(
                    f"Invalid date range: start_date ({self.start_date}) must be before "
                    f"end_date ({self.end_date})"
                )
        except ValueError as e:
            if "Invalid date range" in str(e):
                raise
            raise ValueError(f"Invalid date format. Use 'YYYY-MM-DD' format. Error: {e}")
        
        # Try to fetch data (Yahoo / yfinance)
        ticker = yf.Ticker(self.symbol)
        df = None
        
        # Method 1: Try download() first
        try:
            logger.info("Attempting to fetch data using download()...")
            df = yf.download(
                self.symbol,
                start=self.start_date,
                end=self.end_date,
                progress=False,
                show_errors=False,
                threads=False,
            )
            
            # Check if we got valid data
            if df is not None and not df.empty and len(df) > 0:
                logger.info(f"Successfully fetched {len(df)} records using download()")
        except Exception as e:
            logger.warning(f"download() method failed: {e}")
            df = None
        
        # Method 2: Try history() with start/end dates
        if df is None or df.empty or len(df) == 0:
            try:
                logger.info("Attempting to fetch data using history() with date range...")
                df = ticker.history(
                    start=self.start_date,
                    end=self.end_date,
                )
                
                if df is not None and not df.empty and len(df) > 0:
                    logger.info(f"Successfully fetched {len(df)} records using history() with dates")
            except Exception as e:
                logger.warning(f"history() with dates failed: {e}")
                df = None
        
        # Method 3: Try history() with period (more reliable for recent data)
        if df is None or df.empty or len(df) == 0:
            try:
                # Calculate period based on date range
                start_dt = datetime.strptime(self.start_date, "%Y-%m-%d")
                end_dt = datetime.strptime(self.end_date, "%Y-%m-%d")
                days_diff = (end_dt - start_dt).days
                
                # Map to yfinance period format
                if days_diff <= 5:
                    period = "5d"
                elif days_diff <= 30:
                    period = "1mo"
                elif days_diff <= 90:
                    period = "3mo"
                elif days_diff <= 180:
                    period = "6mo"
                elif days_diff <= 365:
                    period = "1y"
                elif days_diff <= 730:
                    period = "2y"
                elif days_diff <= 1825:
                    period = "5y"
                else:
                    period = "max"
                
                logger.info(f"Attempting to fetch data using history() with period '{period}'...")
                df = ticker.history(period=period)
                
                if df is not None and not df.empty and len(df) > 0:
                    # Filter to requested date range (before resetting index)
                    if isinstance(df.index, pd.DatetimeIndex):
                        df = df[(df.index >= start_dt) & (df.index <= end_dt)]
                    else:
                        df.index = pd.to_datetime(df.index)
                        df = df[(df.index >= start_dt) & (df.index <= end_dt)]
                    
                    if not df.empty and len(df) > 0:
                        logger.info(f"Successfully fetched {len(df)} records using history() with period")
                    else:
                        logger.warning("Period fetch returned data but none in requested date range")
                        df = None
            except Exception as e:
                logger.warning(f"history() with period failed: {e}")
                df = None
        
        # Final check - verify symbol has any data at all
        if df is None or df.empty or len(df) == 0:
            logger.warning("All fetch methods returned empty. Verifying symbol availability...")
            
            # Try multiple verification methods
            test_df = None
            verification_methods = [
                ("5d period", lambda: ticker.history(period="5d")),
                ("1mo period", lambda: ticker.history(period="1mo")),
                ("max period", lambda: ticker.history(period="max")),
            ]
            
            for method_name, method_func in verification_methods:
                try:
                    logger.info(f"Trying verification with {method_name}...")
                    test_df = method_func()
                    
                    # Check if we got valid data
                    if test_df is not None and not test_df.empty and len(test_df) > 0:
                        # Check if it has actual price data (not all NaN)
                        if test_df['Close'].notna().any():
                            logger.info(f"Symbol verified with {method_name}: {len(test_df)} records")
                            break
                        else:
                            test_df = None
                except Exception as e:
                    logger.warning(f"Verification method {method_name} failed: {e}")
                    test_df = None
                    continue
            
            if test_df is None or test_df.empty or len(test_df) == 0:
                # If yfinance couldn't fetch anything, probe a simple Yahoo endpoint to tell
                # whether this is (a) invalid ticker or (b) networking/SSL/proxy blockage.
                probe = self._probe_yahoo_quote_endpoint(self.symbol)
                logger.info(f"Yahoo quote probe result: {probe}")

                if not probe["reachable"]:
                    raise ValueError(
                        "Could not reach Yahoo Finance from this environment. "
                        "This is usually caused by no internet access, a proxy/firewall blocking the request, "
                        "or SSL/TLS interception. "
                        f"Probe error: {probe['error']}"
                    )

                if probe["http_status"] == 429:
                    # If we're in auto mode, try Stooq instead of failing hard.
                    if self.provider == "auto":
                        logger.warning(
                            "Yahoo Finance is rate-limiting requests (HTTP 429). Falling back to Stooq (provider=auto)."
                        )
                        return self._fetch_from_stooq()

                    retry_after = probe.get("retry_after_seconds")
                    retry_hint = f" Retry-After: {retry_after}s." if retry_after is not None else ""
                    raise ValueError(
                        "Yahoo Finance is rate-limiting requests from your IP/network (HTTP 429 Too Many Requests)."
                        + retry_hint
                        + " Wait a bit (often 10–60 minutes), avoid repeated Swagger retries, or change IP/network (e.g., disable VPN/proxy)."
                    )

                if probe["http_status"] in (401, 403):
                    # If we're in auto mode, try Stooq instead of failing hard.
                    if self.provider == "auto":
                        logger.warning(
                            "Yahoo Finance denied access (HTTP 401/403). Falling back to Stooq (provider=auto)."
                        )
                        return self._fetch_from_stooq()

                    raise ValueError(
                        "Yahoo Finance denied access (Unauthorized/Forbidden). "
                        "This typically happens because Yahoo blocks unauthenticated API usage. "
                        "Use provider='stooq' or provider='auto' to fall back."
                    )

                if probe["http_status"] != 200:
                    raise ValueError(
                        f"Yahoo Finance quote endpoint returned HTTP {probe['http_status']}. "
                        "This suggests a network/proxy restriction or temporary Yahoo issue. "
                        f"Details: {probe.get('error')}"
                    )

                if probe["symbol_found"] is False:
                    raise ValueError(
                        f"Symbol '{self.symbol}' not found on Yahoo Finance. "
                        "Please verify the ticker symbol is correct."
                    )

                # Quote endpoint works and recognizes the symbol, but yfinance history/download returned empty.
                # This can happen if Yahoo blocks the historical endpoint, rate-limits, or if a proxy strips cookies.
                if self.provider == "auto":
                    logger.warning(
                        "Yahoo returned no historical data; falling back to Stooq (provider=auto)."
                    )
                    return self._fetch_from_stooq()

                raise ValueError(
                    f"Symbol '{self.symbol}' exists on Yahoo Finance, but historical price data could not be retrieved. "
                    "This is usually caused by rate limiting or network/proxy restrictions affecting the historical endpoint. "
                    "Try again later, try from a different network, or run without a proxy/VPN that intercepts HTTPS."
                )
            else:
                # Symbol is valid but no data in requested range
                available_start = test_df.index.min().strftime("%Y-%m-%d") if hasattr(test_df.index.min(), 'strftime') else str(test_df.index.min())
                available_end = test_df.index.max().strftime("%Y-%m-%d") if hasattr(test_df.index.max(), 'strftime') else str(test_df.index.max())
                
                raise ValueError(
                    f"No data available for symbol '{self.symbol}' in the date range "
                    f"{self.start_date} to {self.end_date}. "
                    f"The symbol is valid and has data, but not in the requested range. "
                    f"Available data spans approximately: {available_start} to {available_end}. "
                    f"Try adjusting your date range to match the available data."
                )
        
        # Process the dataframe
        try:
            # Reset index to make Date a column
            if df.index.name is not None or isinstance(df.index, pd.DatetimeIndex):
                df = df.reset_index()
            
            # Handle multi-level columns from yfinance
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = [col[0] if col[1] == '' else col[0] for col in df.columns]
            
            # Ensure Date column exists
            if 'Date' not in df.columns:
                # Look for datetime index or date-like columns
                date_cols = [col for col in df.columns if 'date' in col.lower() or 'time' in col.lower()]
                if date_cols:
                    df = df.rename(columns={date_cols[0]: 'Date'})
                elif isinstance(df.index, pd.DatetimeIndex):
                    df = df.reset_index()
                    if df.index.name:
                        df = df.rename(columns={df.index.name: 'Date'})
                    else:
                        df.insert(0, 'Date', df.index)
                        df = df.reset_index(drop=True)
                else:
                    raise ValueError("Could not find Date column in downloaded data")
            
            # Convert Date to datetime if it's not already
            if not pd.api.types.is_datetime64_any_dtype(df['Date']):
                df['Date'] = pd.to_datetime(df['Date'])
            
            # Sort by date
            df = df.sort_values('Date').reset_index(drop=True)
            
            logger.info(
                f"Successfully processed {len(df)} records for {self.symbol} "
                f"from {df['Date'].min()} to {df['Date'].max()}"
            )
            
            return df
            
        except Exception as e:
            logger.error(f"Error processing fetched data: {e}")
            raise ValueError(
                f"Failed to process data for symbol '{self.symbol}': {str(e)}"
            )
    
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

