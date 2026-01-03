"""
Sequence Creation Module

Creates sequences for time series prediction models like LSTM.
"""

from typing import Optional, Tuple

import numpy as np
from loguru import logger

from .config import SequenceConfig


class SequenceCreator:
    """
    Creates sequences for time series models.

    Handles sliding window creation with configurable window and step sizes.
    """

    def __init__(self, config: SequenceConfig):
        """
        Initialize the sequence creator.

        Args:
            config: Sequence creation configuration
        """
        self.config = config

    def create_sequences(
        self,
        features: np.ndarray,
        target: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """
        Create sequences from feature and target arrays.

        Args:
            features: Feature array of shape (samples, features)
            target: Target array of shape (samples, 1) - optional

        Returns:
            Tuple of (X_sequences, y_targets) where:
            - X_sequences: shape (samples, window_size, features)
            - y_targets: shape (samples, 1) or None
        """
        if len(features) < self.config.window_size:
            raise ValueError(
                f"Insufficient data: {len(features)} samples, "
                f"minimum required: {self.config.window_size}"
            )

        X_sequences = []
        y_targets = [] if target is not None else None

        # Create sequences with specified step size
        for i in range(0, len(features) - self.config.window_size + 1, self.config.step_size):
            # Extract window
            window_end = i + self.config.window_size
            sequence = features[i:window_end]
            X_sequences.append(sequence)

            # Extract corresponding target (next value after window)
            if target is not None:
                target_value = target[window_end - 1]  # Target is at end of window
                y_targets.append(target_value)

        X_sequences = np.array(X_sequences)

        if y_targets is not None:
            y_targets = np.array(y_targets)

        logger.info(
            f"Created sequences: X shape={X_sequences.shape}, "
            f"y shape={y_targets.shape if y_targets is not None else 'None'}"
        )

        return X_sequences, y_targets

    def create_sequences_with_overlap(
        self,
        features: np.ndarray,
        target: Optional[np.ndarray] = None,
        overlap: int = 1,
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """
        Create overlapping sequences.

        Args:
            features: Feature array
            target: Target array (optional)
            overlap: Number of overlapping steps between windows

        Returns:
            Tuple of sequences and targets
        """
        if overlap >= self.config.window_size:
            raise ValueError(f"Overlap ({overlap}) must be less than window size ({self.config.window_size})")

        step_size = self.config.window_size - overlap
        original_step = self.config.step_size
        self.config.step_size = step_size

        try:
            result = self.create_sequences(features, target)
        finally:
            self.config.step_size = original_step

        return result

    def split_temporal(
        self,
        X: np.ndarray,
        y: Optional[np.ndarray] = None,
        train_ratio: float = 0.7,
        val_ratio: float = 0.15,
    ) -> Tuple[
        Tuple[np.ndarray, Optional[np.ndarray]],
        Tuple[np.ndarray, Optional[np.ndarray]],
        Tuple[np.ndarray, Optional[np.ndarray]],
    ]:
        """
        Split sequences into train/validation/test sets temporally.

        Maintains time series order to prevent data leakage.

        Args:
            X: Feature sequences
            y: Target values (optional)
            train_ratio: Ratio of data for training
            val_ratio: Ratio of data for validation

        Returns:
            ((X_train, y_train), (X_val, y_val), (X_test, y_test))
        """
        n_samples = len(X)

        train_size = int(n_samples * train_ratio)
        val_size = int(n_samples * val_ratio)

        # Temporal split
        X_train = X[:train_size]
        X_val = X[train_size:train_size + val_size]
        X_test = X[train_size + val_size:]

        y_train, y_val, y_test = None, None, None
        if y is not None:
            y_train = y[:train_size]
            y_val = y[train_size:train_size + val_size]
            y_test = y[train_size + val_size:]

        logger.info(
            f"Temporal split: train={len(X_train)}, val={len(X_val)}, test={len(X_test)}"
        )

        return (X_train, y_train), (X_val, y_val), (X_test, y_test)

    def get_sequence_info(self) -> dict:
        """
        Get information about sequence creation configuration.

        Returns:
            Dictionary with sequence parameters
        """
        return {
            "window_size": self.config.window_size,
            "step_size": self.config.step_size,
            "overlap": self.config.window_size - self.config.step_size,
        }

    def calculate_max_sequences(self, n_samples: int) -> int:
        """
        Calculate maximum number of sequences that can be created.

        Args:
            n_samples: Total number of input samples

        Returns:
            Maximum number of sequences
        """
        if n_samples < self.config.window_size:
            return 0

        return (n_samples - self.config.window_size) // self.config.step_size + 1

    def validate_sequence_parameters(self, n_samples: int) -> bool:
        """
        Validate that sequence parameters are compatible with data size.

        Args:
            n_samples: Number of samples in dataset

        Returns:
            True if parameters are valid
        """
        min_required = self.config.window_size
        max_sequences = self.calculate_max_sequences(n_samples)

        if n_samples < min_required:
            logger.error(
                f"Insufficient samples: {n_samples}, minimum required: {min_required}"
            )
            return False

        if max_sequences < 10:  # Arbitrary minimum
            logger.warning(
                f"Very few sequences possible: {max_sequences}. "
                "Consider reducing window_size or increasing data size."
            )

        return True
