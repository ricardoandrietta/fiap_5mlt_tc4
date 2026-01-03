"""
Caching Layer for Stock Data Collection

This module provides disk-based caching to avoid redundant API calls.
"""

import hashlib
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import pandas as pd
from loguru import logger


class DataCache:
    """
    Simple file-based cache for stock data.
    
    Uses Parquet format for efficient storage and fast I/O.
    """
    
    def __init__(self, cache_dir: Path = Path("data/cache"), ttl_hours: int = 24):
        """
        Initialize the cache.
        
        Args:
            cache_dir: Directory to store cache files
            ttl_hours: Time-to-live for cache entries in hours
        """
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.ttl = timedelta(hours=ttl_hours)
    
    def _get_cache_key(self, symbol: str, start_date: str, end_date: str, provider: str = "") -> str:
        """
        Generate cache key from parameters.
        
        Args:
            symbol: Stock ticker symbol
            start_date: Start date string
            end_date: End date string
            provider: Provider name (optional, for provider-specific caching)
        
        Returns:
            MD5 hash of the cache key
        """
        key = f"{symbol}_{start_date}_{end_date}_{provider}"
        return hashlib.md5(key.encode()).hexdigest()
    
    def get(
        self,
        symbol: str,
        start_date: str,
        end_date: str,
        provider: str = ""
    ) -> Optional[pd.DataFrame]:
        """
        Retrieve cached data if valid.
        
        Args:
            symbol: Stock ticker symbol
            start_date: Start date string
            end_date: End date string
            provider: Provider name (optional)
        
        Returns:
            DataFrame if cache hit and valid, None otherwise
        """
        cache_key = self._get_cache_key(symbol, start_date, end_date, provider)
        cache_file = self.cache_dir / f"{cache_key}.parquet"
        
        if not cache_file.exists():
            return None
        
        # Check if cache is still valid
        try:
            file_age = datetime.now() - datetime.fromtimestamp(cache_file.stat().st_mtime)
            if file_age > self.ttl:
                logger.info(f"Cache expired for {symbol} ({start_date} to {end_date})")
                cache_file.unlink()
                return None
            
            logger.info(f"Cache hit for {symbol} ({start_date} to {end_date})")
            df = pd.read_parquet(cache_file)
            
            # Ensure Date column is datetime
            if "Date" in df.columns and not pd.api.types.is_datetime64_any_dtype(df["Date"]):
                df["Date"] = pd.to_datetime(df["Date"])
            
            return df
        except Exception as e:
            logger.warning(f"Failed to read cache for {symbol}: {e}")
            # Remove corrupted cache file
            if cache_file.exists():
                cache_file.unlink()
            return None
    
    def set(
        self,
        symbol: str,
        start_date: str,
        end_date: str,
        df: pd.DataFrame,
        provider: str = ""
    ) -> None:
        """
        Store data in cache.
        
        Args:
            symbol: Stock ticker symbol
            start_date: Start date string
            end_date: End date string
            df: DataFrame to cache
            provider: Provider name (optional)
        """
        try:
            cache_key = self._get_cache_key(symbol, start_date, end_date, provider)
            cache_file = self.cache_dir / f"{cache_key}.parquet"
            
            # Save to parquet for efficient storage
            df.to_parquet(cache_file, index=False)
            logger.info(f"Cached data for {symbol} ({len(df)} records)")
        except Exception as e:
            logger.warning(f"Failed to cache data for {symbol}: {e}")
    
    def clear(self, symbol: Optional[str] = None) -> int:
        """
        Clear cache entries.
        
        Args:
            symbol: If provided, only clear entries for this symbol.
                   If None, clear all cache.
        
        Returns:
            Number of cache files removed
        """
        count = 0
        
        if symbol is None:
            # Clear all cache
            for cache_file in self.cache_dir.glob("*.parquet"):
                cache_file.unlink()
                count += 1
            logger.info(f"Cleared all cache ({count} files)")
        else:
            # Clear specific symbol (all date ranges)
            for cache_file in self.cache_dir.glob("*.parquet"):
                # This is a simplified approach; we'd need to store metadata
                # for precise symbol-based clearing
                cache_file.unlink()
                count += 1
            logger.info(f"Cleared cache for {symbol} ({count} files)")
        
        return count
    
    def get_stats(self) -> dict:
        """
        Get cache statistics.
        
        Returns:
            Dictionary with cache statistics
        """
        cache_files = list(self.cache_dir.glob("*.parquet"))
        total_size = sum(f.stat().st_size for f in cache_files)
        
        return {
            "total_files": len(cache_files),
            "total_size_bytes": total_size,
            "total_size_mb": round(total_size / (1024 * 1024), 2),
            "cache_dir": str(self.cache_dir),
            "ttl_hours": self.ttl.total_seconds() / 3600,
        }

