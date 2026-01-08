"""
Main Preprocessor Module

Orchestrates the complete preprocessing pipeline using modular components.
"""

import json
import pickle
from dataclasses import asdict
from pathlib import Path
from typing import Dict, Optional, Tuple, Union

import numpy as np
import pandas as pd
from loguru import logger

from .config import (
    DataCleaningConfig,
    FillMethod,
    OutlierMethod,
    PreprocessingConfig,
    ScalerType,
    ScalingConfig,
    SequenceConfig,
    ValidationConfig,
)
from .data_cleaning import DataCleaner
from .scaling import DataScaler
from .sequence_creation import SequenceCreator
from .validation import DataValidator


class ModularStockDataPreprocessor:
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

    def _config_to_dict(self) -> dict:
        """
        Convert config to JSON-serializable dictionary.

        Handles nested dataclasses and enums properly.

        Returns:
            JSON-serializable dictionary
        """

        def _serialize_value(value):
            """Recursively serialize values."""
            if hasattr(value, "value"):  # Enum
                return value.value
            elif hasattr(value, "__dict__"):  # Dataclass
                return {k: _serialize_value(v) for k, v in value.__dict__.items()}
            elif isinstance(value, (list, tuple)):
                return [_serialize_value(v) for v in value]
            else:
                return value

        return _serialize_value(self.config)

    def _dict_to_config(self, data: dict) -> PreprocessingConfig:
        """
        Reconstruct config from dictionary.

        Args:
            data: Dictionary with config data

        Returns:
            PreprocessingConfig instance
        """
        # Reconstruct nested configs with proper enum handling
        cleaning_data = data.get("cleaning", {})
        cleaning_config = DataCleaningConfig(
            fill_method=FillMethod(cleaning_data.get("fill_method", "ffill")),
            drop_remaining_na=cleaning_data.get("drop_remaining_na", True),
            outlier_method=OutlierMethod(cleaning_data.get("outlier_method", "iqr")),
            outlier_threshold=cleaning_data.get("outlier_threshold", 3.0),
            cap_outliers=cleaning_data.get("cap_outliers", True),
            date_column=cleaning_data.get("date_column", "Date"),
            sort_by_date=cleaning_data.get("sort_by_date", True),
            price_columns=cleaning_data.get("price_columns"),
        )

        scaling_data = data.get("scaling", {})
        scaling_config = ScalingConfig(
            scaler_type=ScalerType(scaling_data.get("scaler_type", "minmax")),
            feature_range=tuple(scaling_data.get("feature_range", [0, 1])),
        )

        sequence_data = data.get("sequence", {})
        sequence_config = SequenceConfig(
            window_size=sequence_data.get("window_size", 60),
            step_size=sequence_data.get("step_size", 1),
        )

        validation_data = data.get("validation", {})
        validation_config = ValidationConfig(
            min_samples_required=validation_data.get("min_samples_required", 100),
            check_stationarity=validation_data.get("check_stationarity", True),
            check_autocorrelation=validation_data.get("check_autocorrelation", True),
            max_missing_percentage=validation_data.get("max_missing_percentage", 0.1),
        )

        return PreprocessingConfig(
            feature_columns=data.get("feature_columns"),
            target_column=data.get("target_column", "Close"),
            train_ratio=data.get("train_ratio", 0.7),
            val_ratio=data.get("val_ratio", 0.15),
            cleaning=cleaning_config,
            scaling=scaling_config,
            sequence=sequence_config,
            validation=validation_config,
        )

    def save(self, path: Union[str, Path]) -> Path:
        """
        Save the preprocessor state to disk using JSON format.

        Uses JSON for security - avoids pickle deserialization vulnerabilities.
        Maintains backward compatibility by checking file extension.

        Args:
            path: Path to save the preprocessor (.json recommended, .pkl supported for legacy)

        Returns:
            Path to the saved file
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        # Prepare state with JSON-serializable data
        state = {
            "version": "2.0",  # Version for future compatibility
            "config": self._config_to_dict(),
            "scaler_state": self.scaler.save_state(),
            "preprocessing_stats": self.preprocessing_stats,
            "_is_fitted": self._is_fitted,
        }

        # Save based on extension (prefer JSON, support legacy pickle)
        if path.suffix == ".pkl":
            logger.warning(
                "Saving with pickle format (.pkl) is deprecated. "
                "Consider using .json extension for better security."
            )
            with open(path, "wb") as f:
                pickle.dump(state, f)
        else:
            # Default to JSON (more secure)
            json_path = path.with_suffix(".json") if path.suffix == ".pkl" else path
            with open(json_path, "w") as f:
                json.dump(state, f, indent=2)
            path = json_path

        logger.info(f"Preprocessor saved to {path}")
        return path

    @classmethod
    def load(cls, path: Union[str, Path]) -> "ModularStockDataPreprocessor":
        """
        Load a preprocessor from disk.

        Supports both JSON (preferred) and legacy pickle formats.

        Args:
            path: Path to the saved preprocessor

        Returns:
            Loaded StockDataPreprocessor instance
        """
        path = Path(path)

        # Try JSON first, then pickle for backward compatibility
        json_path = path.with_suffix(".json")
        pkl_path = path.with_suffix(".pkl")

        if json_path.exists():
            with open(json_path, "r") as f:
                state = json.load(f)
        elif pkl_path.exists():
            logger.warning(
                f"Loading from pickle format ({pkl_path}). "
                "Consider re-saving in JSON format for better security."
            )
            with open(pkl_path, "rb") as f:
                state = pickle.load(f)
        elif path.exists():
            # Try to detect format from content
            with open(path, "rb") as f:
                first_byte = f.read(1)
            if first_byte == b"{":
                with open(path, "r") as f:
                    state = json.load(f)
            else:
                with open(path, "rb") as f:
                    state = pickle.load(f)
        else:
            raise FileNotFoundError(f"Preprocessor file not found: {path}")

        # Create instance with reconstructed config
        instance = cls.__new__(cls)

        # Handle both old and new format
        if "version" in state and state["version"] >= "2.0":
            instance.config = instance._dict_to_config(state["config"])
        else:
            # Legacy format - direct dataclass reconstruction
            instance.config = PreprocessingConfig(**state["config"])

        # Initialize components
        instance.validator = DataValidator(instance.config.validation)
        instance.cleaner = DataCleaner(instance.config.cleaning)
        instance.scaler = DataScaler(instance.config.scaling)
        instance.sequence_creator = SequenceCreator(instance.config.sequence)

        # Restore scaler state
        instance.scaler.load_state(state["scaler_state"])

        # Restore other state
        instance.preprocessing_stats = state["preprocessing_stats"]
        instance._is_fitted = state["_is_fitted"]

        logger.info(f"Preprocessor loaded from {path}")
        return instance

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


