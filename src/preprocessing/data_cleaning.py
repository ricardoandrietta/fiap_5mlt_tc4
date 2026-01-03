"""
Data Cleaning Module

Handles missing values, outliers, and basic data cleaning operations.
"""

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from loguru import logger
from sklearn.ensemble import IsolationForest

from .config import DataCleaningConfig


class DataCleaner:
    """
    Handles data cleaning operations including missing values and outliers.

    Provides multiple strategies for handling different data quality issues.
    """

    def __init__(self, config: DataCleaningConfig):
        """
        Initialize the data cleaner.

        Args:
            config: Data cleaning configuration
        """
        self.config = config

    def clean(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict]:
        """
        Perform complete data cleaning pipeline.

        Args:
            df: Raw DataFrame to clean

        Returns:
            Tuple of (cleaned_df, cleaning_stats)
        """
        logger.info("Starting data cleaning pipeline...")
        df_clean = df.copy()
        stats = {}

        # Step 1: Handle dates
        df_clean = self._handle_dates(df_clean)

        # Step 2: Handle missing values
        df_clean, missing_stats = self._handle_missing_values(df_clean)
        stats.update(missing_stats)

        # Step 3: Handle outliers
        df_clean, outlier_stats = self._handle_outliers(df_clean)
        stats.update(outlier_stats)

        # Step 4: Final cleanup
        df_clean = self._final_cleanup(df_clean)

        logger.info(f"Data cleaning completed. Shape: {df_clean.shape}")
        return df_clean, stats

    def _handle_dates(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Handle date column processing.

        Args:
            df: DataFrame with potential date column

        Returns:
            DataFrame with processed dates
        """
        if self.config.date_column in df.columns:
            try:
                df[self.config.date_column] = pd.to_datetime(df[self.config.date_column])

                if self.config.sort_by_date:
                    df = df.sort_values(self.config.date_column).reset_index(drop=True)
                    logger.info(f"Data sorted by {self.config.date_column}")

            except Exception as e:
                logger.warning(f"Date conversion failed: {e}")

        return df

    def _handle_missing_values(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict]:
        """
        Handle missing values using configured strategy.

        Args:
            df: DataFrame to process

        Returns:
            Tuple of (processed_df, stats_dict)
        """
        initial_count = len(df)
        stats = {"initial_samples": initial_count}

        # Apply fill method
        if self.config.fill_method == self.config.fill_method.FORWARD_FILL:
            df = df.fillna(method='ffill')
        elif self.config.fill_method == self.config.fill_method.BACKWARD_FILL:
            df = df.fillna(method='bfill')
        elif self.config.fill_method == self.config.fill_method.LINEAR_INTERPOLATE:
            df = df.interpolate(method='linear')
        elif self.config.fill_method == self.config.fill_method.CUBIC_INTERPOLATE:
            df = df.interpolate(method='cubic')

        # Drop remaining NaN values if configured
        if self.config.drop_remaining_na:
            df = df.dropna()

        final_count = len(df)
        removed_count = initial_count - final_count

        stats.update({
            "samples_after_fill": len(df),
            "removed_for_na": removed_count
        })

        if removed_count > 0:
            logger.info(f"Removed {removed_count} rows with missing values")

        return df, stats

    def _handle_outliers(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict]:
        """
        Detect and handle outliers using configured method.

        Args:
            df: DataFrame to process

        Returns:
            Tuple of (processed_df, stats_dict)
        """
        # Determine which columns to check for outliers
        if self.config.price_columns:
            columns_to_check = self.config.price_columns
        else:
            # Auto-detect price columns
            potential_cols = ["Open", "High", "Low", "Close", "Adj Close"]
            columns_to_check = [col for col in potential_cols if col in df.columns]

        stats = {"outlier_method": self.config.outlier_method.value}
        total_outliers = 0

        for col in columns_to_check:
            if col not in df.columns:
                continue

            if self.config.outlier_method == self.config.outlier_method.IQR:
                df, outliers = self._detect_outliers_iqr(df, col)
            elif self.config.outlier_method == self.config.outlier_method.ZSCORE:
                df, outliers = self._detect_outliers_zscore(df, col)
            elif self.config.outlier_method == self.config.outlier_method.ISOLATION_FOREST:
                df, outliers = self._detect_outliers_isolation_forest(df, col)

            total_outliers += outliers
            stats[f"outliers_{col}"] = outliers

        stats["total_outliers"] = total_outliers

        if total_outliers > 0:
            logger.info(f"Handled {total_outliers} outliers across all columns")

        return df, stats

    def _detect_outliers_iqr(self, df: pd.DataFrame, column: str) -> Tuple[pd.DataFrame, int]:
        """
        Detect outliers using IQR method.

        Args:
            df: DataFrame to process
            column: Column name to check

        Returns:
            Tuple of (processed_df, outlier_count)
        """
        Q1 = df[column].quantile(0.25)
        Q3 = df[column].quantile(0.75)
        IQR = Q3 - Q1

        lower_bound = Q1 - self.config.outlier_threshold * IQR
        upper_bound = Q3 + self.config.outlier_threshold * IQR

        outliers = ((df[column] < lower_bound) | (df[column] > upper_bound))

        if outliers.sum() > 0:
            if self.config.cap_outliers:
                # Cap outliers
                df.loc[df[column] < lower_bound, column] = lower_bound
                df.loc[df[column] > upper_bound, column] = upper_bound
            else:
                # Remove outliers
                df = df[~outliers]

        return df, outliers.sum()

    def _detect_outliers_zscore(self, df: pd.DataFrame, column: str) -> Tuple[pd.DataFrame, int]:
        """
        Detect outliers using Z-score method.

        Args:
            df: DataFrame to process
            column: Column name to check

        Returns:
            Tuple of (processed_df, outlier_count)
        """
        mean_val = df[column].mean()
        std_val = df[column].std()

        z_scores = np.abs((df[column] - mean_val) / std_val)
        outliers = z_scores > self.config.outlier_threshold

        if outliers.sum() > 0:
            if self.config.cap_outliers:
                # Cap outliers to threshold values
                max_val = mean_val + self.config.outlier_threshold * std_val
                min_val = mean_val - self.config.outlier_threshold * std_val
                df[column] = np.clip(df[column], min_val, max_val)
            else:
                # Remove outliers
                df = df[~outliers]

        return df, outliers.sum()

    def _detect_outliers_isolation_forest(self, df: pd.DataFrame, column: str) -> Tuple[pd.DataFrame, int]:
        """
        Detect outliers using Isolation Forest.

        Args:
            df: DataFrame to process
            column: Column name to check

        Returns:
            Tuple of (processed_df, outlier_count)
        """
        try:
            # Prepare data for isolation forest (need at least 2 features)
            data = df[[column]].copy()

            # Add time-based feature if date column exists
            if self.config.date_column in df.columns:
                data['day_of_year'] = pd.to_datetime(df[self.config.date_column]).dt.dayofyear
            else:
                # Add index as proxy for time
                data['time_index'] = np.arange(len(data))

            # Fit isolation forest
            iso_forest = IsolationForest(
                contamination=self.config.outlier_threshold/10,  # Rough conversion
                random_state=42
            )
            outliers = iso_forest.fit_predict(data) == -1

            if outliers.sum() > 0:
                if self.config.cap_outliers:
                    # For capping, use median of non-outliers
                    median_val = df.loc[~outliers, column].median()
                    df.loc[outliers, column] = median_val
                else:
                    # Remove outliers
                    df = df[~outliers]

        except Exception as e:
            logger.warning(f"Isolation Forest failed for {column}: {e}")
            return df, 0

        return df, outliers.sum()

    def _final_cleanup(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Perform final cleanup operations.

        Args:
            df: DataFrame to clean

        Returns:
            Cleaned DataFrame
        """
        # Reset index after potential removals
        df = df.reset_index(drop=True)

        # Ensure numeric columns are properly typed
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            df[col] = pd.to_numeric(df[col], errors='coerce')

        return df
