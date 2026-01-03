"""
Data Preprocessing Module

This module provides backward compatibility while using the new modular preprocessing system.
"""

import warnings
from pathlib import Path
from typing import Optional, Tuple, Union

import numpy as np
import pandas as pd
from loguru import logger

# Import the new modular system
from .preprocessor import StockDataPreprocessor as ModularPreprocessor
from .config import PreprocessingConfig


class StockDataPreprocessor(ModularPreprocessor):
    """
    Preprocesses stock data for LSTM model training.

    This is a backward-compatible wrapper around the new modular preprocessing system.
    Handles missing values, outliers, normalization, and sequence creation.
    """

    def __init__(
        self,
        feature_columns: Optional[list[str]] = None,
        target_column: str = "Close",
        window_size: int = 60,
        train_ratio: float = 0.7,
        val_ratio: float = 0.15,
    ):
        """
        Initialize the preprocessor.

        Args:
            feature_columns: List of columns to use as features (default: ['Close'])
            target_column: Column to predict
            window_size: Number of past days to use for prediction
            train_ratio: Ratio of data for training
            val_ratio: Ratio of data for validation (rest is test)
        """
        # Create configuration from legacy parameters
        config = PreprocessingConfig(
            feature_columns=feature_columns,
            target_column=target_column,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
        )
        config.sequence.window_size = window_size

        # Initialize the modular preprocessor
        super().__init__(config)

        # Keep legacy attributes for backward compatibility
        self.feature_columns = self.config.feature_columns
        self.target_column = self.config.target_column
        self.window_size = self.config.sequence.window_size
        self.train_ratio = self.config.train_ratio
        self.val_ratio = self.config.val_ratio

        # Legacy scaler attributes
        self.feature_scaler = self.scaler.feature_scaler
        self.target_scaler = self.scaler.target_scaler

        logger.info(
            f"Initialized StockDataPreprocessor (legacy interface) with window_size={window_size}, "
            f"features={self.feature_columns}, target={target_column}"
        )

        # Issue deprecation warning
        warnings.warn(
            "This StockDataPreprocessor class uses the legacy interface. "
            "Consider migrating to the new modular system in src.preprocessing.",
            DeprecationWarning,
            stacklevel=2
        )

    def clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Clean the raw data by handling missing values and outliers.

        This method is provided for backward compatibility.
        Consider using the cleaner component directly for more control.

        Args:
            df: Raw DataFrame

        Returns:
            Cleaned DataFrame
        """
        df_clean, _ = self.cleaner.clean(df)
        return df_clean

    def fit(self, df: pd.DataFrame) -> "StockDataPreprocessor":
        """
        Fit the scalers on the training data.

        Args:
            df: DataFrame to fit on

        Returns:
            self
        """
        features = df[self.feature_columns].values
        target = df[[self.target_column]].values
        self.scaler.fit(features, target)
        return self

    def transform(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """
        Transform the data using fitted scalers.

        Args:
            df: DataFrame to transform

        Returns:
            Tuple of (scaled_features, scaled_target)
        """
        scaled_features, scaled_target = self.scaler.transform(
            df[self.feature_columns].values,
            df[[self.target_column]].values
        )
        return scaled_features, scaled_target

    def fit_transform(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """
        Fit the scalers and transform the data.

        Args:
            df: DataFrame to fit and transform

        Returns:
            Tuple of (scaled_features, scaled_target)
        """
        return self.scaler.fit_transform(
            df[self.feature_columns].values,
            df[[self.target_column]].values
        )

    def create_sequences(
        self,
        features: np.ndarray,
        target: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Create sequences for LSTM training.

        Args:
            features: Scaled features array
            target: Scaled target array

        Returns:
            Tuple of (X, y) where X has shape (samples, window_size, features)
            and y has shape (samples, 1)
        """
        return self.sequence_creator.create_sequences(features, target)

    def split_data(
        self,
        X: np.ndarray,
        y: np.ndarray,
    ) -> Tuple[
        Tuple[np.ndarray, np.ndarray],
        Tuple[np.ndarray, np.ndarray],
        Tuple[np.ndarray, np.ndarray],
    ]:
        """
        Split data into train, validation, and test sets.

        Uses temporal splitting to maintain time series order.

        Args:
            X: Feature sequences
            y: Target values

        Returns:
            ((X_train, y_train), (X_val, y_val), (X_test, y_test))
        """
        return self.sequence_creator.split_temporal(X, y, self.train_ratio, self.val_ratio)

    def prepare_data(
        self,
        df: pd.DataFrame,
    ) -> Tuple[
        Tuple[np.ndarray, np.ndarray],
        Tuple[np.ndarray, np.ndarray],
        Tuple[np.ndarray, np.ndarray],
        pd.DataFrame,
    ]:
        """
        Complete data preparation pipeline.

        Args:
            df: Raw DataFrame

        Returns:
            ((X_train, y_train), (X_val, y_val), (X_test, y_test), cleaned_df)
        """
        train_data, val_data, test_data, df_clean, _ = super().prepare_data(df)
        return train_data, val_data, test_data, df_clean


# Legacy save/load methods for backward compatibility
def save(self, path: Union[str, Path]) -> Path:
    """
    Save the preprocessor state to disk.

    Args:
        path: Path to save the preprocessor

    Returns:
        Path to the saved file
    """
    return super().save(path)

@classmethod
def load(cls, path: Union[str, Path]) -> "StockDataPreprocessor":
    """
    Load a preprocessor from disk.

    Args:
        path: Path to the saved preprocessor

    Returns:
        Loaded StockDataPreprocessor instance
    """
    return super().load(path)


if __name__ == "__main__":
    # Example usage
    from src.data_collection import collect_stock_data

    # Collect data
    df = collect_stock_data(
        symbol="DIS",
        start_date="2018-01-01",
        end_date="2024-12-31",
    )

    # Preprocess using legacy interface (backward compatible)
    preprocessor = StockDataPreprocessor(
        feature_columns=["Close"],
        target_column="Close",
        window_size=60,
    )

    train_data, val_data, test_data, df_clean = preprocessor.prepare_data(df)

    X_train, y_train = train_data
    X_val, y_val = val_data
    X_test, y_test = test_data

    print(f"\nTrain set: X={X_train.shape}, y={y_train.shape}")
    print(f"Val set: X={X_val.shape}, y={y_val.shape}")
    print(f"Test set: X={X_test.shape}, y={y_test.shape}")

    # Save preprocessor
    preprocessor.save("data/models/preprocessor.pkl")

    print("\n--- Example with new modular interface ---")

    # Example with new modular interface
    from src.preprocessing import StockDataPreprocessor as NewPreprocessor, PreprocessingConfig

    config = PreprocessingConfig(
        feature_columns=["Close"],
        target_column="Close",
    )
    config.sequence.window_size = 60

    new_preprocessor = NewPreprocessor(config)
    train_data, val_data, test_data, df_clean, stats = new_preprocessor.prepare_data(df)

    print(f"New interface - Train set: X={train_data[0].shape}, y={train_data[1].shape}")
    print(f"Preprocessing completed with {len(stats)} statistics collected")

