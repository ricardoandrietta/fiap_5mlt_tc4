"""
Data Scaling Module

Handles feature scaling and normalization for machine learning models.
"""

from typing import Optional, Tuple

import numpy as np
import pandas as pd
from loguru import logger
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler

from .config import ScalerType, ScalingConfig


class DataScaler:
    """
    Handles feature and target scaling for ML models.

    Supports multiple scaling strategies and provides inverse transformation.
    """

    def __init__(self, config: ScalingConfig):
        """
        Initialize the data scaler.

        Args:
            config: Scaling configuration
        """
        self.config = config
        self.feature_scaler = None
        self.target_scaler = None
        self._is_fitted = False

    def fit(self, features: np.ndarray, target: np.ndarray) -> "DataScaler":
        """
        Fit the scalers on the training data.

        Args:
            features: Feature array to fit on
            target: Target array to fit on

        Returns:
            self
        """
        self.feature_scaler = self._create_scaler()
        self.target_scaler = self._create_scaler()

        self.feature_scaler.fit(features)
        self.target_scaler.fit(target)

        self._is_fitted = True
        logger.info(f"Scalers fitted using {self.config.scaler_type.value}")
        return self

    def transform(self, features: np.ndarray, target: Optional[np.ndarray] = None) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """
        Transform data using fitted scalers.

        Args:
            features: Features to transform
            target: Target to transform (optional)

        Returns:
            Tuple of (scaled_features, scaled_target)
        """
        if not self._is_fitted:
            raise ValueError("Scaler must be fitted before transform")

        scaled_features = self.feature_scaler.transform(features)

        scaled_target = None
        if target is not None:
            scaled_target = self.target_scaler.transform(target)

        return scaled_features, scaled_target

    def fit_transform(self, features: np.ndarray, target: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Fit scalers and transform data in one step.

        Args:
            features: Features to fit and transform
            target: Target to fit and transform

        Returns:
            Tuple of (scaled_features, scaled_target)
        """
        self.fit(features, target)
        return self.transform(features, target)

    def inverse_transform_target(self, scaled_values: np.ndarray) -> np.ndarray:
        """
        Inverse transform scaled target values back to original scale.

        Args:
            scaled_values: Scaled values to inverse transform

        Returns:
            Values in original scale
        """
        if not self._is_fitted:
            raise ValueError("Scaler must be fitted before inverse transform")

        # Ensure proper shape for scaler
        if scaled_values.ndim == 1:
            scaled_values = scaled_values.reshape(-1, 1)

        return self.target_scaler.inverse_transform(scaled_values)

    def inverse_transform_features(self, scaled_values: np.ndarray) -> np.ndarray:
        """
        Inverse transform scaled feature values back to original scale.

        Args:
            scaled_values: Scaled feature values to inverse transform

        Returns:
            Features in original scale
        """
        if not self._is_fitted:
            raise ValueError("Scaler must be fitted before inverse transform")

        return self.feature_scaler.inverse_transform(scaled_values)

    def _create_scaler(self):
        """
        Create scaler instance based on configuration.

        Returns:
            Configured scaler instance
        """
        if self.config.scaler_type == ScalerType.MINMAX:
            return MinMaxScaler(feature_range=self.config.feature_range)
        elif self.config.scaler_type == ScalerType.STANDARD:
            return StandardScaler()
        elif self.config.scaler_type == ScalerType.ROBUST:
            return RobustScaler()
        else:
            raise ValueError(f"Unknown scaler type: {self.config.scaler_type}")

    def get_scaler_info(self) -> dict:
        """
        Get information about the configured scalers.

        Returns:
            Dictionary with scaler information
        """
        info = {
            "scaler_type": self.config.scaler_type.value,
            "is_fitted": self._is_fitted,
        }

        if self._is_fitted:
            # Add scaler-specific parameters
            if isinstance(self.feature_scaler, MinMaxScaler):
                info.update({
                    "feature_range": self.feature_scaler.feature_range,
                    "feature_min": self.feature_scaler.min_,
                    "feature_scale": self.feature_scaler.scale_,
                })
            elif isinstance(self.feature_scaler, StandardScaler):
                info.update({
                    "feature_mean": self.feature_scaler.mean_,
                    "feature_std": self.feature_scaler.scale_,
                })
            elif isinstance(self.feature_scaler, RobustScaler):
                info.update({
                    "feature_center": self.feature_scaler.center_,
                    "feature_scale": self.feature_scaler.scale_,
                })

        return info

    def save_state(self) -> dict:
        """
        Save scaler state for persistence.

        Returns a JSON-serializable dictionary with scaler parameters.
        This avoids using pickle for better security.

        Returns:
            Dictionary containing scaler state (JSON-serializable)
        """
        if not self._is_fitted:
            raise ValueError("Cannot save state of unfitted scaler")

        def _extract_scaler_params(scaler) -> dict:
            """Extract parameters from a fitted sklearn scaler."""
            params = {"n_features_in_": int(scaler.n_features_in_)}

            if isinstance(scaler, MinMaxScaler):
                params.update({
                    "type": "minmax",
                    "min_": scaler.min_.tolist(),
                    "scale_": scaler.scale_.tolist(),
                    "data_min_": scaler.data_min_.tolist(),
                    "data_max_": scaler.data_max_.tolist(),
                    "data_range_": scaler.data_range_.tolist(),
                    "feature_range": list(scaler.feature_range),
                })
            elif isinstance(scaler, StandardScaler):
                params.update({
                    "type": "standard",
                    "mean_": scaler.mean_.tolist(),
                    "var_": scaler.var_.tolist(),
                    "scale_": scaler.scale_.tolist(),
                    "n_samples_seen_": int(scaler.n_samples_seen_),
                })
            elif isinstance(scaler, RobustScaler):
                params.update({
                    "type": "robust",
                    "center_": scaler.center_.tolist() if scaler.center_ is not None else None,
                    "scale_": scaler.scale_.tolist() if scaler.scale_ is not None else None,
                })
            else:
                raise ValueError(f"Unknown scaler type: {type(scaler)}")

            return params

        return {
            "config": {
                "scaler_type": self.config.scaler_type.value,
                "feature_range": list(self.config.feature_range),
            },
            "feature_scaler": _extract_scaler_params(self.feature_scaler),
            "target_scaler": _extract_scaler_params(self.target_scaler),
            "_is_fitted": self._is_fitted,
        }

    def load_state(self, state: dict) -> "DataScaler":
        """
        Load scaler state from saved dictionary.

        Reconstructs sklearn scalers from saved parameters.

        Args:
            state: Dictionary containing saved scaler state

        Returns:
            self
        """

        def _restore_scaler(params: dict):
            """Restore a sklearn scaler from saved parameters."""
            scaler_type = params["type"]

            if scaler_type == "minmax":
                scaler = MinMaxScaler(feature_range=tuple(params["feature_range"]))
                scaler.min_ = np.array(params["min_"])
                scaler.scale_ = np.array(params["scale_"])
                scaler.data_min_ = np.array(params["data_min_"])
                scaler.data_max_ = np.array(params["data_max_"])
                scaler.data_range_ = np.array(params["data_range_"])
            elif scaler_type == "standard":
                scaler = StandardScaler()
                scaler.mean_ = np.array(params["mean_"])
                scaler.var_ = np.array(params["var_"])
                scaler.scale_ = np.array(params["scale_"])
                scaler.n_samples_seen_ = params["n_samples_seen_"]
            elif scaler_type == "robust":
                scaler = RobustScaler()
                scaler.center_ = np.array(params["center_"]) if params["center_"] is not None else None
                scaler.scale_ = np.array(params["scale_"]) if params["scale_"] is not None else None
            else:
                raise ValueError(f"Unknown scaler type: {scaler_type}")

            scaler.n_features_in_ = params["n_features_in_"]
            return scaler

        # Restore configuration
        config_dict = state["config"]
        self.config = ScalingConfig(
            scaler_type=ScalerType(config_dict["scaler_type"]),
            feature_range=tuple(config_dict["feature_range"]),
        )

        # Restore scalers from parameters
        self.feature_scaler = _restore_scaler(state["feature_scaler"])
        self.target_scaler = _restore_scaler(state["target_scaler"])
        self._is_fitted = state["_is_fitted"]

        logger.info("Scaler state loaded successfully")
        return self
