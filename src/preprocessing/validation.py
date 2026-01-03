"""
Data Validation Module

Validates data quality and statistical properties before preprocessing.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from loguru import logger

# Optional imports for statistical tests
try:
    from statsmodels.tsa.stattools import adfuller, acf
    HAS_STATSMODELS = True
except ImportError:
    HAS_STATSMODELS = False
    logger.warning("statsmodels not available. Statistical tests will be skipped.")

from .config import ValidationConfig


@dataclass
class DataQualityReport:
    """Report containing data quality metrics and validation results."""

    total_samples: int
    missing_values: Dict[str, int]
    missing_percentage: Dict[str, float]
    duplicate_rows: int
    date_range: Tuple[str, str]
    price_columns: List[str]

    # Statistical tests
    is_stationary: Optional[bool] = None
    autocorrelation_lags: Optional[List[float]] = None

    # Validation results
    is_valid: bool = True
    warnings: List[str] = None
    errors: List[str] = None

    def __post_init__(self):
        if self.warnings is None:
            self.warnings = []
        if self.errors is None:
            self.errors = []


class DataValidator:
    """
    Validates data quality and statistical properties.

    Performs comprehensive checks on the input data before preprocessing.
    """

    def __init__(self, config: ValidationConfig):
        """
        Initialize the data validator.

        Args:
            config: Validation configuration
        """
        self.config = config

    def validate(self, df: pd.DataFrame) -> DataQualityReport:
        """
        Perform comprehensive data validation.

        Args:
            df: DataFrame to validate

        Returns:
            DataQualityReport with validation results
        """
        logger.info("Starting data validation...")

        # Basic quality checks
        missing_values = df.isnull().sum().to_dict()
        missing_percentage = (df.isnull().sum() / len(df) * 100).round(2).to_dict()

        # Check for duplicates
        duplicate_rows = df.duplicated().sum()

        # Date range
        if "Date" in df.columns:
            date_range = (str(df["Date"].min()), str(df["Date"].max()))
        else:
            date_range = ("N/A", "N/A")

        # Identify price columns
        potential_price_cols = ["Open", "High", "Low", "Close", "Adj Close", "Volume"]
        price_columns = [col for col in potential_price_cols if col in df.columns]

        # Create initial report
        report = DataQualityReport(
            total_samples=len(df),
            missing_values=missing_values,
            missing_percentage=missing_percentage,
            duplicate_rows=duplicate_rows,
            date_range=date_range,
            price_columns=price_columns,
        )

        # Statistical validations
        if self.config.check_stationarity and len(price_columns) > 0 and HAS_STATSMODELS:
            report.is_stationary = self._check_stationarity(df[price_columns[0]])
        elif self.config.check_stationarity and not HAS_STATSMODELS:
            logger.warning("Skipping stationarity check - statsmodels not available")

        if self.config.check_autocorrelation and len(price_columns) > 0 and HAS_STATSMODELS:
            report.autocorrelation_lags = self._check_autocorrelation(df[price_columns[0]])
        elif self.config.check_autocorrelation and not HAS_STATSMODELS:
            logger.warning("Skipping autocorrelation check - statsmodels not available")

        # Quality validations
        self._validate_data_quality(df, report)

        # Log results
        self._log_validation_results(report)

        return report

    def _check_stationarity(self, series: pd.Series) -> bool:
        """
        Check if time series is stationary using Augmented Dickey-Fuller test.

        Args:
            series: Time series data

        Returns:
            True if stationary, False otherwise
        """
        try:
            # Drop NaN values for the test
            clean_series = series.dropna()

            if len(clean_series) < 100:
                logger.warning("Series too short for stationarity test")
                return None

            result = adfuller(clean_series.values)
            p_value = result[1]

            # p_value < 0.05 indicates stationarity
            return p_value < 0.05

        except Exception as e:
            logger.warning(f"Stationarity test failed: {e}")
            return None

    def _check_autocorrelation(self, series: pd.Series, nlags: int = 20) -> List[float]:
        """
        Calculate autocorrelation for specified lags.

        Args:
            series: Time series data
            nlags: Number of lags to check

        Returns:
            List of autocorrelation values
        """
        try:
            clean_series = series.dropna()

            if len(clean_series) < nlags * 2:
                return []

            autocorr = acf(clean_series.values, nlags=nlags, fft=True)
            return autocorr.tolist()

        except Exception as e:
            logger.warning(f"Autocorrelation calculation failed: {e}")
            return []

    def _validate_data_quality(self, df: pd.DataFrame, report: DataQualityReport) -> None:
        """
        Perform quality validations and update report.

        Args:
            report: Report to update with validation results
        """
        # Check minimum samples
        if len(df) < self.config.min_samples_required:
            report.errors.append(
                f"Insufficient data: {len(df)} samples, minimum required: {self.config.min_samples_required}"
            )
            report.is_valid = False

        # Check missing values
        for col, percentage in report.missing_percentage.items():
            if percentage > self.config.max_missing_percentage * 100:
                report.errors.append(
                    f"Too many missing values in {col}: {percentage:.1f}% (max allowed: {self.config.max_missing_percentage * 100:.1f}%)"
                )
                report.is_valid = False
            elif percentage > 0:
                report.warnings.append(
                    f"Missing values in {col}: {percentage:.1f}%"
                )

        # Check duplicates
        if report.duplicate_rows > 0:
            duplicate_percentage = report.duplicate_rows / len(df) * 100
            if duplicate_percentage > 5:  # More than 5% duplicates
                report.errors.append(
                    f"Too many duplicate rows: {report.duplicate_rows} ({duplicate_percentage:.1f}%)"
                )
                report.is_valid = False
            else:
                report.warnings.append(
                    f"Duplicate rows found: {report.duplicate_rows} ({duplicate_percentage:.1f}%)"
                )

        # Check price columns
        if len(report.price_columns) == 0:
            report.errors.append("No price columns found in data")
            report.is_valid = False

        # Check date column
        if "Date" not in df.columns:
            report.warnings.append("No Date column found - temporal ordering may be incorrect")

        # Check for negative prices
        for col in report.price_columns:
            if col != "Volume":  # Volume can be 0 but not negative
                negative_count = (df[col] < 0).sum()
                if negative_count > 0:
                    report.errors.append(
                        f"Negative values found in {col}: {negative_count} rows"
                    )
                    report.is_valid = False

    def _log_validation_results(self, report: DataQualityReport) -> None:
        """
        Log validation results.

        Args:
            report: Validation report to log
        """
        logger.info(f"Data validation completed. Valid: {report.is_valid}")
        logger.info(f"Total samples: {report.total_samples}")
        logger.info(f"Price columns: {report.price_columns}")
        logger.info(f"Date range: {report.date_range[0]} to {report.date_range[1]}")

        if report.is_stationary is not None:
            stationarity_status = "stationary" if report.is_stationary else "non-stationary"
            logger.info(f"Time series appears to be {stationarity_status}")

        if report.errors:
            logger.error(f"Validation errors: {len(report.errors)}")
            for error in report.errors:
                logger.error(f"  - {error}")

        if report.warnings:
            logger.warning(f"Validation warnings: {len(report.warnings)}")
            for warning in report.warnings:
                logger.warning(f"  - {warning}")
