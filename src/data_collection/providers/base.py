"""
Base Provider Interface for Stock Data Collection

This module defines the abstract interface that all data providers must implement.
"""

from abc import ABC, abstractmethod
from typing import Optional

from ..dto import StockDataDTO


class BaseStockDataProvider(ABC):
    """
    Abstract base class for stock data providers.
    
    All providers (Yahoo, Stooq, etc.) must implement this interface.
    """
    
    @property
    @abstractmethod
    def provider_name(self) -> str:
        """Return the name of this provider."""
        pass
    
    @abstractmethod
    def fetch(
        self,
        symbol: str,
        start_date: str,
        end_date: str,
        **kwargs
    ) -> StockDataDTO:
        """
        Fetch historical stock data for the given symbol and date range.
        
        Args:
            symbol: Stock ticker symbol (e.g., 'AAPL', 'GOOGL')
            start_date: Start date in 'YYYY-MM-DD' format
            end_date: End date in 'YYYY-MM-DD' format
            **kwargs: Provider-specific optional parameters
            
        Returns:
            StockDataDTO with the fetched data
            
        Raises:
            ValueError: If the data cannot be fetched or symbol is invalid
        """
        pass
    
    @abstractmethod
    def is_available(self) -> bool:
        """
        Check if this provider is currently available/reachable.
        
        Returns:
            True if provider can be used, False otherwise
        """
        pass

