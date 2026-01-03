"""
Stooq Data Provider Adapter

This module implements the Stooq data provider for stock price data.
"""

from datetime import datetime
from io import StringIO
from typing import Optional

import pandas as pd
import requests
from loguru import logger
from requests.exceptions import RequestException

from ..dto import StockDataDTO
from .base import BaseStockDataProvider


class StooqAdapter(BaseStockDataProvider):
    """
    Adapter for fetching stock data from Stooq.
    
    Stooq provides free historical stock data via CSV downloads.
    """
    
    @property
    def provider_name(self) -> str:
        return "stooq"
    
    def is_available(self) -> bool:
        """
        Check if Stooq is reachable.
        
        Returns:
            True if Stooq can be reached, False otherwise
        """
        try:
            resp = requests.get(
                "https://stooq.com",
                headers={"User-Agent": "Mozilla/5.0 (compatible; fiap_5mlt_tc4/1.0)"},
                timeout=5.0,
            )
            return resp.status_code == 200
        except RequestException:
            return False
    
    @staticmethod
    def _stooq_url_for_symbol(symbol: str) -> str:
        """
        Build Stooq URL for the given symbol.
        
        Stooq symbols are typically lowercase and often include exchange suffixes
        like ".us" (e.g., aapl.us, dis.us).
        
        Args:
            symbol: Stock ticker symbol
            
        Returns:
            Full Stooq URL for downloading CSV data
        """
        s = symbol.strip().lower()
        # If user already provided suffix, keep it.
        if "." not in s:
            s = f"{s}.us"
        return f"https://stooq.com/q/d/l/?s={s}&i=d"
    
    def fetch(
        self,
        symbol: str,
        start_date: str,
        end_date: str,
        **kwargs
    ) -> StockDataDTO:
        """
        Fetch historical stock data from Stooq.
        
        Args:
            symbol: Stock ticker symbol
            start_date: Start date in 'YYYY-MM-DD' format
            end_date: End date in 'YYYY-MM-DD' format
            **kwargs: Optional parameters:
                - stooq_symbol: Override symbol for Stooq (e.g., "aapl.us")
                
        Returns:
            StockDataDTO with the fetched data
            
        Raises:
            ValueError: If data cannot be fetched or is invalid
        """
        stooq_symbol = kwargs.get("stooq_symbol")
        symbol_for_stooq = (stooq_symbol or symbol).strip()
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
            start_dt = datetime.strptime(start_date, "%Y-%m-%d")
            end_dt = datetime.strptime(end_date, "%Y-%m-%d")
            
            df = df[(df["Date"] >= start_dt) & (df["Date"] <= end_dt)]
            
            if df.empty:
                raise ValueError(
                    f"Stooq has no data for symbol '{symbol_for_stooq}' in range {start_date} to {end_date}"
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
            
        except RequestException as e:
            raise ValueError(f"Failed to reach Stooq: {type(e).__name__}: {e}")

