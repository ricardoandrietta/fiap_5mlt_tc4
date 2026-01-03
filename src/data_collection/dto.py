"""
Data Transfer Objects for Stock Data Collection

This module defines DTOs used across data collection providers.
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

import pandas as pd


@dataclass
class DataQualityReport:
    """
    Report of data quality issues detected in stock data.
    
    Attributes:
        has_missing_dates: Whether there are missing trading dates
        missing_date_count: Approximate number of missing business days
        has_duplicates: Whether there are duplicate date entries
        duplicate_count: Number of duplicate rows
        has_zero_prices: Whether there are zero or negative prices
        zero_price_count: Number of rows with invalid prices
        suspicious_gaps: List of (date1, date2) pairs with gaps > threshold
        extreme_changes: List of (date, pct_change) for extreme price changes
    """
    has_missing_dates: bool
    missing_date_count: int
    has_duplicates: bool
    duplicate_count: int
    has_zero_prices: bool
    zero_price_count: int
    suspicious_gaps: list[tuple[str, str]]
    extreme_changes: list[tuple[str, float]]
    
    @property
    def is_clean(self) -> bool:
        """
        Check if data passes all quality checks.
        
        Returns:
            True if no issues detected, False otherwise
        """
        return not any([
            self.has_missing_dates,
            self.has_duplicates,
            self.has_zero_prices,
            len(self.suspicious_gaps) > 0,
            len(self.extreme_changes) > 0,
        ])
    
    def __str__(self) -> str:
        """Return human-readable summary of quality issues."""
        if self.is_clean:
            return "Data quality: CLEAN ✓"
        
        issues = []
        if self.has_missing_dates:
            issues.append(f"{self.missing_date_count} missing dates")
        if self.has_duplicates:
            issues.append(f"{self.duplicate_count} duplicates")
        if self.has_zero_prices:
            issues.append(f"{self.zero_price_count} invalid prices")
        if self.suspicious_gaps:
            issues.append(f"{len(self.suspicious_gaps)} large gaps")
        if self.extreme_changes:
            issues.append(f"{len(self.extreme_changes)} extreme changes")
        
        return f"Data quality: ISSUES FOUND - {', '.join(issues)}"


@dataclass
class StockDataDTO:
    """
    Data Transfer Object for stock price data.
    
    Attributes:
        symbol: Stock ticker symbol
        data: DataFrame with OHLCV data and Date column
        start_date: Requested start date
        end_date: Requested end date
        actual_start_date: Actual first date in the dataset
        actual_end_date: Actual last date in the dataset
        provider: Name of the provider that fetched the data
        records_count: Number of records in the dataset
        fetched_at: Timestamp when data was fetched
        quality_report: Optional data quality report
    """
    symbol: str
    data: pd.DataFrame
    start_date: str
    end_date: str
    actual_start_date: datetime
    actual_end_date: datetime
    provider: str
    records_count: int
    fetched_at: datetime
    quality_report: Optional[DataQualityReport] = None
    
    def __post_init__(self):
        """Validate the DTO after initialization."""
        if self.data.empty:
            raise ValueError("StockDataDTO cannot contain empty DataFrame")
        if "Date" not in self.data.columns:
            raise ValueError("StockDataDTO data must have a 'Date' column")
    
    def validate_quality(
        self,
        max_gap_days: int = 7,
        max_change_pct: float = 50.0
    ) -> DataQualityReport:
        """
        Validate data quality and detect anomalies.
        
        Args:
            max_gap_days: Maximum acceptable gap between trading days
            max_change_pct: Maximum acceptable daily price change percentage
        
        Returns:
            DataQualityReport with detected issues
        """
        df = self.data.copy()
        
        # Check for duplicates
        duplicates = df.duplicated(subset=['Date'])
        has_duplicates = duplicates.any()
        duplicate_count = int(duplicates.sum())
        
        # Check for zero/negative prices
        zero_prices = (df['Close'] <= 0) if 'Close' in df.columns else pd.Series([False] * len(df))
        has_zero_prices = zero_prices.any()
        zero_price_count = int(zero_prices.sum())
        
        # Check for date gaps
        df = df.sort_values('Date')
        date_diffs = df['Date'].diff().dt.days
        suspicious_gaps = []
        for idx, gap in enumerate(date_diffs):
            if pd.notna(gap) and gap > max_gap_days:
                date1 = df.iloc[idx - 1]['Date'].strftime('%Y-%m-%d')
                date2 = df.iloc[idx]['Date'].strftime('%Y-%m-%d')
                suspicious_gaps.append((date1, date2))
        
        # Check for extreme price changes
        if 'Close' in df.columns:
            df['pct_change'] = df['Close'].pct_change() * 100
            extreme_changes = []
            for idx, row in df.iterrows():
                if pd.notna(row['pct_change']) and abs(row['pct_change']) > max_change_pct:
                    date = row['Date'].strftime('%Y-%m-%d')
                    extreme_changes.append((date, float(row['pct_change'])))
        else:
            extreme_changes = []
        
        # Missing dates (expected trading days vs actual)
        # Use business days as a rough estimate of expected trading days
        business_days = pd.bdate_range(start=df['Date'].min(), end=df['Date'].max())
        expected_count = len(business_days)
        actual_count = len(df)
        missing_date_count = max(0, expected_count - actual_count)
        has_missing_dates = missing_date_count > expected_count * 0.1  # > 10% missing
        
        report = DataQualityReport(
            has_missing_dates=has_missing_dates,
            missing_date_count=missing_date_count,
            has_duplicates=has_duplicates,
            duplicate_count=duplicate_count,
            has_zero_prices=has_zero_prices,
            zero_price_count=zero_price_count,
            suspicious_gaps=suspicious_gaps,
            extreme_changes=extreme_changes,
        )
        
        # Store in the DTO
        self.quality_report = report
        
        return report

