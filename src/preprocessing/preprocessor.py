"""
Main Preprocessor Module

Orchestrates the complete preprocessing pipeline using modular components.
"""

import pickle
from pathlib import Path
from typing import Dict, Optional, Tuple, Union

import numpy as np
import pandas as pd
from loguru import logger

from .config import PreprocessingConfig
from .data_cleaning import DataCleaner
from .scaling import DataScaler
from .sequence_creation import SequenceCreator
from .validation import DataValidator


class StockDataPreprocessor:
    """
    Complete preprocessing pipeline for LSTM stock prediction.

    Orchestrates data validation, cleaning, scaling, and sequence creation.
    """

    def __init__(self, config: Optional[PreprocessingConfig] = None):
        """
        Initialize the preprocessor.

        Args:
            config: Preprocessing configuration (uses defaults if None)
        """
        self.config = config or PreprocessingConfig()

        # Initialize components
        self.validator = DataValidator(self.config.validation)
        self.cleaner = DataCleaner(self.config.cleaning)
        self.scaler = DataScaler(self.config.scaling)
        self.sequence_creator = SequenceCreator(self.config.sequence)

        # State tracking
        self._is_fitted = False
        self.preprocessing_stats = {}

        logger.info("Initialized modular StockDataPreprocessor")

    def prepare_data(
        self,
        df: pd.DataFrame,
    ) -> Tuple[
        Tuple[np.ndarray, np.ndarray],  # (X_train, y_train)
        Tuple[np.ndarray, np.ndarray],  # (X_val, y_val)
        Tuple[np.ndarray, np.ndarray],  # (X_test, y_test)
        pd.DataFrame,  # cleaned_df
        Dict,  # preprocessing_stats
    ]:
        """
        Complete preprocessing pipeline.

        Args:
            df: Raw DataFrame

        Returns:
            ((X_train, y_train), (X_val, y_val), (X_test, y_test), cleaned_df, stats)
        """
        logger.info("Starting complete preprocessing pipeline...")

        # Step 1: Validate data
        validation_report = self.validator.validate(df)
        if not validation_report.is_valid:
            error_msg = f"Data validation failed: {validation_report.errors}"
            logger.error(error_msg)
            raise ValueError(error_msg)

        # Step 2: Clean data
        df_clean, cleaning_stats = self.cleaner.clean(df)

        # Step 3: Prepare features and target
        features = df_clean[self.config.feature_columns].values
        target = df_clean[[self.config.target_column]].values

        # Step 4: Scale data
        scaled_features, scaled_target = self.scaler.fit_transform(features, target)

        # Step 5: Create sequences
        X, y = self.sequence_creator.create_sequences(scaled_features, scaled_target)

        # Step 6: Split data
        train_data, val_data, test_data = self.sequence_creator.split_temporal(
            X, y, self.config.train_ratio, self.config.val_ratio
        )

        # Collect statistics
        stats = {
            "validation_report": validation_report.__dict__,
            "cleaning_stats": cleaning_stats,
            "scaler_info": self.scaler.get_scaler_info(),
            "sequence_info": self.sequence_creator.get_sequence_info(),
            "final_shapes": {
                "train": (len(train_data[0]), len(train_data[1])),
                "val": (len(val_data[0]), len(val_data[1])),
                "test": (len(test_data[0]), len(test_data[1])),
            }
        }

        self.preprocessing_stats = stats
        self._is_fitted = True

        logger.info("Preprocessing pipeline completed successfully")
        return train_data, val_data, test_data, df_clean, stats

    def transform(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """
        Transform new data using fitted preprocessor.

        Args:
            df: DataFrame to transform

        Returns:
            Tuple of (scaled_features, scaled_target)
        """
        if not self._is_fitted:
            raise ValueError("Preprocessor must be fitted before transform")

        # Clean data
        df_clean, _ = self.cleaner.clean(df)

        # Extract features and target
        features = df_clean[self.config.feature_columns].values
        target = df_clean[[self.config.target_column]].values

        # Scale
        scaled_features, scaled_target = self.scaler.transform(features, target)

        return scaled_features, scaled_target

    def create_sequences_for_prediction(
        self,
        scaled_features: np.ndarray,
    ) -> np.ndarray:
        """
        Create sequences for prediction (no target needed).

        Args:
            scaled_features: Scaled feature array

        Returns:
            Sequences ready for model prediction
        """
        if not self._is_fitted:
            raise ValueError("Preprocessor must be fitted before creating prediction sequences")

        X, _ = self.sequence_creator.create_sequences(scaled_features, target=None)
        return X

    def inverse_transform_target(self, scaled_values: np.ndarray) -> np.ndarray:
        """
        Inverse transform scaled target values.

        Args:
            scaled_values: Scaled values to inverse transform

        Returns:
            Values in original scale
        """
        return self.scaler.inverse_transform_target(scaled_values)

    def save(self, path: Union[str, Path]) -> Path:
        """
        Save the preprocessor state to disk.

        Args:
            path: Path to save the preprocessor

        Returns:
            Path to the saved file
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        # Save component states
        state = {
            "config": self.config.__dict__,
            "scaler_state": self.scaler.save_state(),
            "preprocessing_stats": self.preprocessing_stats,
            "_is_fitted": self._is_fitted,
        }

        with open(path, "wb") as f:
            pickle.dump(state, f)

        logger.info(f"Preprocessor saved to {path}")
        return path

    @classmethod
    def load(cls, path: Union[str, Path]) -> "StockDataPreprocessor":
        """
        Load a preprocessor from disk.

        Args:
            path: Path to the saved preprocessor

        Returns:
            Loaded StockDataPreprocessor instance
        """
        with open(path, "rb") as f:
            state = pickle.load(f)

        # Recreate configuration
        config = PreprocessingConfig(**state["config"])

        # Create instance
        preprocessor = cls(config)

        # Restore scaler state
        preprocessor.scaler.load_state(state["scaler_state"])

        # Restore other state
        preprocessor.preprocessing_stats = state["preprocessing_stats"]
        preprocessor._is_fitted = state["_is_fitted"]

        logger.info(f"Preprocessor loaded from {path}")
        return preprocessor

    def get_config(self) -> dict:
        """
        Get preprocessor configuration.

        Returns:
            Dictionary with configuration details
        """
        return {
            "feature_columns": self.config.feature_columns,
            "target_column": self.config.target_column,
            "window_size": self.config.sequence.window_size,
            "scaler_type": self.config.scaling.scaler_type.value,
            "outlier_method": self.config.cleaning.outlier_method.value,
        }

    def get_stats(self) -> Dict:
        """
        Get preprocessing statistics.

        Returns:
            Dictionary with preprocessing statistics
        """
        return self.preprocessing_stats.copy()


# Backward compatibility - keep original interface
def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Legacy function for backward compatibility.

    Args:
        df: DataFrame to clean

    Returns:
        Cleaned DataFrame
    """
    logger.warning("Using legacy clean_data function. Consider using StockDataPreprocessor directly.")
    config = PreprocessingConfig()
    cleaner = DataCleaner(config.cleaning)
    df_clean, _ = cleaner.clean(df)
    return df_clean
