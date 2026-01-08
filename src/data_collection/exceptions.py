"""
Custom Exceptions for Data Collection

This module defines custom exceptions for the data collection pipeline.
"""


class DataCollectionError(Exception):
    """Base exception for data collection errors."""

    pass


class ProviderError(DataCollectionError):
    """Base exception for provider-related errors."""

    def __init__(self, provider: str, message: str):
        self.provider = provider
        self.message = message
        super().__init__(f"[{provider}] {message}")


class ProviderUnavailableError(ProviderError):
    """Raised when a data provider is unavailable or unreachable."""

    pass


class RateLimitError(ProviderError):
    """Raised when a provider rate limits the request."""

    def __init__(self, provider: str, retry_after: int = None):
        self.retry_after = retry_after
        message = "Rate limit exceeded"
        if retry_after:
            message += f". Retry after {retry_after} seconds"
        super().__init__(provider, message)


class InvalidSymbolError(DataCollectionError):
    """Raised when a stock symbol is invalid or not found."""

    def __init__(self, symbol: str):
        self.symbol = symbol
        super().__init__(f"Invalid or unknown stock symbol: {symbol}")


class NoDataError(DataCollectionError):
    """Raised when no data is returned for the requested period."""

    def __init__(self, symbol: str, start_date: str, end_date: str):
        self.symbol = symbol
        self.start_date = start_date
        self.end_date = end_date
        super().__init__(
            f"No data available for {symbol} between {start_date} and {end_date}"
        )


class DataQualityError(DataCollectionError):
    """Raised when data fails quality validation."""

    def __init__(self, symbol: str, issues: list):
        self.symbol = symbol
        self.issues = issues
        issues_str = ", ".join(issues)
        super().__init__(f"Data quality issues for {symbol}: {issues_str}")
