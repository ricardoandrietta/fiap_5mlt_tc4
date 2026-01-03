"""
Yahoo Finance Data Provider Adapter

This module implements the Yahoo Finance data provider for stock price data.
"""

from datetime import datetime
from typing import Optional

import pandas as pd
import requests
import yfinance as yf
from loguru import logger
from requests.exceptions import RequestException

from ..dto import StockDataDTO
from .base import BaseStockDataProvider


class YahooAdapter(BaseStockDataProvider):
    """
    Adapter for fetching stock data from Yahoo Finance.
    
    Note: Yahoo Finance has become increasingly unreliable for unauthenticated access
    (rate limits / unauthorized). This adapter includes multiple fallback methods.
    """
    
    @property
    def provider_name(self) -> str:
        return "yahoo"
    
    def is_available(self) -> bool:
        """
        Check if Yahoo Finance is reachable.
        
        Returns:
            True if Yahoo can be reached, False otherwise
        """
        probe = self._probe_yahoo_quote_endpoint("AAPL", timeout_seconds=5.0)
        return probe["reachable"] and probe["http_status"] == 200
    
    @staticmethod
    def _probe_yahoo_quote_endpoint(symbol: str, timeout_seconds: float = 10.0) -> dict:
        """
        Probe Yahoo Finance quote endpoint to differentiate:
        - invalid ticker vs
        - networking/SSL/proxy issues.
        
        Args:
            symbol: Stock ticker symbol
            timeout_seconds: Request timeout
            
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
    
    def _verify_symbol(self, symbol: str) -> Optional[str]:
        """
        Verify that the symbol exists on Yahoo Finance.
        
        Args:
            symbol: Stock ticker symbol
            
        Returns:
            Symbol name if found, None otherwise
            
        Raises:
            ValueError: If symbol is definitively invalid
        """
        try:
            ticker = yf.Ticker(symbol)
            info = ticker.info
            
            # Check if symbol is valid - yfinance returns empty dict or dict with error for invalid symbols
            if not info or len(info) == 0:
                raise ValueError(
                    f"Symbol '{symbol}' not found on Yahoo Finance. "
                    "Please verify the ticker symbol is correct."
                )
            
            # Check for common error indicators in info
            if 'error' in str(info).lower() or info.get('quoteType') is None:
                # Try to get history as a more reliable check
                test_history = ticker.history(period="5d")
                if test_history.empty:
                    raise ValueError(
                        f"Symbol '{symbol}' appears to be invalid or has no trading data. "
                        "Please verify the ticker symbol is correct."
                    )
            
            symbol_name = info.get('longName') or info.get('shortName') or symbol
            logger.info(f"Symbol verified: {symbol_name}")
            return symbol_name
            
        except ValueError:
            raise
        except Exception as e:
            logger.warning(f"Could not verify symbol info for {symbol}: {e}. Proceeding with data fetch...")
            return None
    
    def _validate_date_range(self, start_date: str, end_date: str) -> tuple[str, str]:
        """
        Validate and adjust date range if needed.
        
        Args:
            start_date: Start date in 'YYYY-MM-DD' format
            end_date: End date in 'YYYY-MM-DD' format
            
        Returns:
            Tuple of (validated_start_date, validated_end_date)
            
        Raises:
            ValueError: If date range is invalid
        """
        try:
            start_dt = datetime.strptime(start_date, "%Y-%m-%d")
            end_dt = datetime.strptime(end_date, "%Y-%m-%d")
            today = datetime.now()
            
            if end_dt > today:
                logger.warning(
                    f"End date {end_date} is in the future. "
                    f"Adjusting to today ({today.strftime('%Y-%m-%d')})"
                )
                end_date = today.strftime("%Y-%m-%d")
                end_dt = today
            
            if start_dt >= end_dt:
                raise ValueError(
                    f"Invalid date range: start_date ({start_date}) must be before "
                    f"end_date ({end_date})"
                )
            
            return start_date, end_date
            
        except ValueError as e:
            if "Invalid date range" in str(e):
                raise
            raise ValueError(f"Invalid date format. Use 'YYYY-MM-DD' format. Error: {e}")
    
    def _fetch_with_multiple_methods(
        self,
        symbol: str,
        start_date: str,
        end_date: str
    ) -> Optional[pd.DataFrame]:
        """
        Try multiple yfinance methods to fetch data.
        
        Args:
            symbol: Stock ticker symbol
            start_date: Start date in 'YYYY-MM-DD' format
            end_date: End date in 'YYYY-MM-DD' format
            
        Returns:
            DataFrame if successful, None otherwise
        """
        ticker = yf.Ticker(symbol)
        df = None
        
        # Method 1: Try download() first
        try:
            logger.info("Attempting to fetch data using download()...")
            df = yf.download(
                symbol,
                start=start_date,
                end=end_date,
                progress=False,
                show_errors=False,
                threads=False,
            )
            
            if df is not None and not df.empty and len(df) > 0:
                logger.info(f"Successfully fetched {len(df)} records using download()")
                return df
        except Exception as e:
            logger.warning(f"download() method failed: {e}")
        
        # Method 2: Try history() with start/end dates
        try:
            logger.info("Attempting to fetch data using history() with date range...")
            df = ticker.history(start=start_date, end=end_date)
            
            if df is not None and not df.empty and len(df) > 0:
                logger.info(f"Successfully fetched {len(df)} records using history() with dates")
                return df
        except Exception as e:
            logger.warning(f"history() with dates failed: {e}")
        
        # Method 3: Try history() with period (more reliable for recent data)
        try:
            start_dt = datetime.strptime(start_date, "%Y-%m-%d")
            end_dt = datetime.strptime(end_date, "%Y-%m-%d")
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
                # Filter to requested date range
                if isinstance(df.index, pd.DatetimeIndex):
                    df = df[(df.index >= start_dt) & (df.index <= end_dt)]
                else:
                    df.index = pd.to_datetime(df.index)
                    df = df[(df.index >= start_dt) & (df.index <= end_dt)]
                
                if not df.empty and len(df) > 0:
                    logger.info(f"Successfully fetched {len(df)} records using history() with period")
                    return df
                else:
                    logger.warning("Period fetch returned data but none in requested date range")
        except Exception as e:
            logger.warning(f"history() with period failed: {e}")
        
        return None
    
    def _process_dataframe(self, df: pd.DataFrame, symbol: str) -> pd.DataFrame:
        """
        Process and normalize the fetched DataFrame.
        
        Args:
            df: Raw DataFrame from yfinance
            symbol: Stock ticker symbol (for error messages)
            
        Returns:
            Processed DataFrame with Date column
            
        Raises:
            ValueError: If DataFrame cannot be processed
        """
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
                f"Successfully processed {len(df)} records for {symbol} "
                f"from {df['Date'].min()} to {df['Date'].max()}"
            )
            
            return df
            
        except Exception as e:
            logger.error(f"Error processing fetched data: {e}")
            raise ValueError(f"Failed to process data for symbol '{symbol}': {str(e)}")
    
    def fetch(
        self,
        symbol: str,
        start_date: str,
        end_date: str,
        **kwargs
    ) -> StockDataDTO:
        """
        Fetch historical stock data from Yahoo Finance.
        
        Args:
            symbol: Stock ticker symbol
            start_date: Start date in 'YYYY-MM-DD' format
            end_date: End date in 'YYYY-MM-DD' format
            **kwargs: Optional parameters (currently unused)
            
        Returns:
            StockDataDTO with the fetched data
            
        Raises:
            ValueError: If data cannot be fetched or symbol is invalid
        """
        logger.info(f"Fetching data for {symbol} from {start_date} to {end_date} (provider=yahoo)...")
        
        # Verify symbol
        self._verify_symbol(symbol)
        
        # Validate date range
        start_date, end_date = self._validate_date_range(start_date, end_date)
        
        # Try to fetch data using multiple methods
        df = self._fetch_with_multiple_methods(symbol, start_date, end_date)
        
        # Final check - verify symbol has any data at all
        if df is None or df.empty or len(df) == 0:
            logger.warning("All fetch methods returned empty. Verifying symbol availability...")
            
            ticker = yf.Ticker(symbol)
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
                    
                    if test_df is not None and not test_df.empty and len(test_df) > 0:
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
                # Probe Yahoo endpoint to diagnose issue
                probe = self._probe_yahoo_quote_endpoint(symbol)
                logger.info(f"Yahoo quote probe result: {probe}")
                
                if not probe["reachable"]:
                    raise ValueError(
                        "Could not reach Yahoo Finance from this environment. "
                        "This is usually caused by no internet access, a proxy/firewall blocking the request, "
                        "or SSL/TLS interception. "
                        f"Probe error: {probe['error']}"
                    )
                
                if probe["http_status"] == 429:
                    retry_after = probe.get("retry_after_seconds")
                    retry_hint = f" Retry-After: {retry_after}s." if retry_after is not None else ""
                    raise ValueError(
                        "Yahoo Finance is rate-limiting requests from your IP/network (HTTP 429 Too Many Requests)."
                        + retry_hint
                        + " Wait a bit (often 10–60 minutes), avoid repeated Swagger retries, or change IP/network (e.g., disable VPN/proxy)."
                    )
                
                if probe["http_status"] in (401, 403):
                    raise ValueError(
                        "Yahoo Finance denied access (Unauthorized/Forbidden). "
                        "This typically happens because Yahoo blocks unauthenticated API usage."
                    )
                
                if probe["http_status"] != 200:
                    raise ValueError(
                        f"Yahoo Finance quote endpoint returned HTTP {probe['http_status']}. "
                        "This suggests a network/proxy restriction or temporary Yahoo issue. "
                        f"Details: {probe.get('error')}"
                    )
                
                if probe["symbol_found"] is False:
                    raise ValueError(
                        f"Symbol '{symbol}' not found on Yahoo Finance. "
                        "Please verify the ticker symbol is correct."
                    )
                
                # Symbol exists but no historical data available
                raise ValueError(
                    f"Symbol '{symbol}' exists on Yahoo Finance, but historical price data could not be retrieved. "
                    "This is usually caused by rate limiting or network/proxy restrictions affecting the historical endpoint. "
                    "Try again later, try from a different network, or run without a proxy/VPN that intercepts HTTPS."
                )
            else:
                # Symbol is valid but no data in requested range
                available_start = test_df.index.min().strftime("%Y-%m-%d") if hasattr(test_df.index.min(), 'strftime') else str(test_df.index.min())
                available_end = test_df.index.max().strftime("%Y-%m-%d") if hasattr(test_df.index.max(), 'strftime') else str(test_df.index.max())
                
                raise ValueError(
                    f"No data available for symbol '{symbol}' in the date range "
                    f"{start_date} to {end_date}. "
                    f"The symbol is valid and has data, but not in the requested range. "
                    f"Available data spans approximately: {available_start} to {available_end}. "
                    f"Try adjusting your date range to match the available data."
                )
        
        # Process the dataframe
        df = self._process_dataframe(df, symbol)
        
        return StockDataDTO(
            symbol=symbol.upper(),
            data=df,
            start_date=start_date,
            end_date=end_date,
            actual_start_date=df["Date"].min(),
            actual_end_date=df["Date"].max(),
            provider=self.provider_name,
            records_count=len(df),
            fetched_at=datetime.now(),
        )

