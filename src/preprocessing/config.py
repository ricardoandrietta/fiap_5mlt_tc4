"""
Preprocessing Configuration

Configuration classes and enums for data preprocessing pipeline.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional


class OutlierMethod(Enum):
    """Outlier detection methods."""
    IQR = "iqr"
    ZSCORE = "zscore"
    ISOLATION_FOREST = "isolation_forest"


class ScalerType(Enum):
    """Feature scaling methods."""
    MINMAX = "minmax"
    STANDARD = "standard"
    ROBUST = "robust"


class FillMethod(Enum):
    """Missing value imputation methods."""
    FORWARD_FILL = "ffill"
    BACKWARD_FILL = "bfill"
    LINEAR_INTERPOLATE = "linear"
    CUBIC_INTERPOLATE = "cubic"


@dataclass
class DataCleaningConfig:
    """Configuration for data cleaning operations."""

    # Missing values
    fill_method: FillMethod = FillMethod.FORWARD_FILL
    drop_remaining_na: bool = True

    # Outliers
    outlier_method: OutlierMethod = OutlierMethod.IQR
    outlier_threshold: float = 3.0  # For IQR: multiplier, for Z-score: std deviations
    cap_outliers: bool = True  # True = cap, False = remove

    # Date handling
    date_column: str = "Date"
    sort_by_date: bool = True

    # Price columns to clean (auto-detected if None)
    price_columns: Optional[List[str]] = None


@dataclass
class ScalingConfig:
    """Configuration for feature scaling."""

    scaler_type: ScalerType = ScalerType.MINMAX
    feature_range: tuple = (0, 1)  # Only used for MinMaxScaler


@dataclass
class SequenceConfig:
    """Configuration for sequence creation."""

    window_size: int = 60
    step_size: int = 1  # For overlapping/non-overlapping windows

    def __post_init__(self):
        """Validate sequence configuration."""
        if self.window_size < 1:
            raise ValueError(f"window_size must be >= 1, got {self.window_size}")
        if self.step_size < 1:
            raise ValueError(f"step_size must be >= 1, got {self.step_size}")


@dataclass
class ValidationConfig:
    """Configuration for data validation."""

    min_samples_required: int = 100
    check_stationarity: bool = True
    check_autocorrelation: bool = True
    max_missing_percentage: float = 0.1  # Max allowed missing values


@dataclass
class PreprocessingConfig:
    """
    Main configuration class for the entire preprocessing pipeline.

    This brings together all preprocessing sub-configurations.
    """

    # Core settings
    feature_columns: Optional[List[str]] = None
    target_column: str = "Close"
    train_ratio: float = 0.7
    val_ratio: float = 0.15

    # Sub-configurations
    cleaning: DataCleaningConfig = field(default_factory=DataCleaningConfig)
    scaling: ScalingConfig = field(default_factory=ScalingConfig)
    sequence: SequenceConfig = field(default_factory=SequenceConfig)
    validation: ValidationConfig = field(default_factory=ValidationConfig)

    def __post_init__(self):
        """Validate configuration and set defaults."""
        # Set default feature columns if not specified
        if self.feature_columns is None:
            self.feature_columns = ["Close"]

        # Validate ratios
        if not 0 < self.train_ratio < 1:
            raise ValueError(f"train_ratio must be between 0 and 1, got {self.train_ratio}")
        if not 0 < self.val_ratio < 1:
            raise ValueError(f"val_ratio must be between 0 and 1, got {self.val_ratio}")
        if self.train_ratio + self.val_ratio >= 1:
            raise ValueError(
                f"train_ratio + val_ratio must be < 1, got {self.train_ratio + self.val_ratio}"
            )
