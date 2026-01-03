"""
Configuration for Stock Data Collection

This module provides configurable settings for data collection.
"""

import os
from dataclasses import dataclass, field


@dataclass
class CollectorConfig:
    """
    Configuration for data collection.
    
    Attributes:
        request_timeout: Timeout for HTTP requests in seconds
        probe_timeout: Timeout for availability probes in seconds
        max_retries: Maximum number of retry attempts
        initial_retry_delay: Initial delay before first retry in seconds
        retry_backoff_factor: Multiplier for delay after each retry
        enable_cache: Whether to enable disk-based caching
        cache_dir: Directory for cache files
        cache_ttl_hours: Time-to-live for cache entries in hours
        user_agent: User agent string for HTTP requests
        max_gap_days: Maximum acceptable gap between trading days
        max_price_change_pct: Maximum acceptable daily price change percentage
    """
    
    # Timeouts
    request_timeout: float = 20.0
    probe_timeout: float = 10.0
    
    # Retry settings
    max_retries: int = 3
    initial_retry_delay: float = 1.0
    retry_backoff_factor: float = 2.0
    
    # Cache settings
    enable_cache: bool = True
    cache_dir: str = "data/cache"
    cache_ttl_hours: int = 24
    
    # User agent
    user_agent: str = "Mozilla/5.0 (compatible; fiap_5mlt_tc4/1.0)"
    
    # Data quality thresholds
    max_gap_days: int = 7
    max_price_change_pct: float = 50.0
    
    @classmethod
    def from_env(cls) -> "CollectorConfig":
        """
        Load configuration from environment variables.
        
        Environment variables:
            STOCK_REQUEST_TIMEOUT: Request timeout in seconds
            STOCK_ENABLE_CACHE: "true" or "false"
            STOCK_CACHE_DIR: Path to cache directory
            STOCK_CACHE_TTL_HOURS: Cache TTL in hours
            STOCK_MAX_GAP_DAYS: Maximum gap between dates
            STOCK_MAX_PRICE_CHANGE_PCT: Maximum price change percentage
        
        Returns:
            CollectorConfig instance with values from environment
        """
        return cls(
            request_timeout=float(os.getenv("STOCK_REQUEST_TIMEOUT", "20.0")),
            probe_timeout=float(os.getenv("STOCK_PROBE_TIMEOUT", "10.0")),
            enable_cache=os.getenv("STOCK_ENABLE_CACHE", "true").lower() == "true",
            cache_dir=os.getenv("STOCK_CACHE_DIR", "data/cache"),
            cache_ttl_hours=int(os.getenv("STOCK_CACHE_TTL_HOURS", "24")),
            max_gap_days=int(os.getenv("STOCK_MAX_GAP_DAYS", "7")),
            max_price_change_pct=float(os.getenv("STOCK_MAX_PRICE_CHANGE_PCT", "50.0")),
        )
    
    @classmethod
    def for_testing(cls) -> "CollectorConfig":
        """
        Create configuration optimized for testing.
        
        Returns:
            CollectorConfig with settings suitable for unit tests
        """
        return cls(
            request_timeout=5.0,
            probe_timeout=2.0,
            enable_cache=False,  # Disable cache in tests
            max_retries=1,
        )


# Global default configuration
_default_config: CollectorConfig = CollectorConfig()


def get_config() -> CollectorConfig:
    """Get the current global configuration."""
    return _default_config


def set_config(config: CollectorConfig) -> None:
    """Set the global configuration."""
    global _default_config
    _default_config = config

