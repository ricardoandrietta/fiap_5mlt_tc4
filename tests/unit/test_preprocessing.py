"""
Tests for the refactored preprocessing system.

Tests cover all modular components: validation, cleaning, scaling, sequences, and integration.
"""

import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import MinMaxScaler, StandardScaler, RobustScaler

from src.preprocessing import (
    DataCleaner,
    DataScaler,
    DataValidator,
    ModularStockDataPreprocessor,
    PreprocessingConfig,
    ScalerType,
    SequenceCreator,
    StockDataPreprocessor,  # Legacy
)


@pytest.fixture
def sample_stock_data():
    """Create sample stock data for testing."""
    dates = pd.date_range("2020-01-01", periods=100, freq="D")
    np.random.seed(42)

    # Create realistic stock-like data with some noise and trends
    base_price = 100
    trend = np.linspace(0, 20, 100)
    noise = np.random.normal(0, 2, 100)
    prices = base_price + trend + noise

    # Add some outliers
    prices[10] = 150  # High outlier
    prices[50] = 80   # Low outlier

    # Add missing values
    prices[25] = np.nan
    prices[75] = np.nan

    df = pd.DataFrame({
        "Date": dates,
        "Close": prices,
        "Open": prices * 0.99,  # Slightly different
        "High": prices * 1.02,
        "Low": prices * 0.98,
        "Volume": np.random.randint(1000, 10000, 100),
    })

    return df


@pytest.fixture
def clean_stock_data():
    """Create clean stock data without outliers or missing values."""
    dates = pd.date_range("2020-01-01", periods=100, freq="D")
    np.random.seed(42)

    base_price = 100
    trend = np.linspace(0, 10, 100)
    noise = np.random.normal(0, 1, 100)
    prices = base_price + trend + noise

    df = pd.DataFrame({
        "Date": dates,
        "Close": prices,
        "Open": prices * 0.99,
        "High": prices * 1.02,
        "Low": prices * 0.98,
        "Volume": np.random.randint(1000, 10000, 100),
    })

    return df


class TestDataValidator:
    """Test data validation functionality."""

    def test_validate_clean_data(self, clean_stock_data):
        """Test validation of clean data."""
        from src.preprocessing.config import ValidationConfig

        config = ValidationConfig()
        validator = DataValidator(config)

        report = validator.validate(clean_stock_data)

        assert report.is_valid
        assert report.total_samples == 100
        assert len(report.errors) == 0
        assert report.price_columns == ["Open", "High", "Low", "Close", "Volume"]

    def test_validate_data_with_issues(self, sample_stock_data):
        """Test validation of data with missing values and outliers."""
        from src.preprocessing.config import ValidationConfig

        config = ValidationConfig()
        validator = DataValidator(config)

        report = validator.validate(sample_stock_data)

        # Should detect issues but still be valid
        assert report.is_valid  # Data is still usable
        assert len(report.warnings) > 0  # Should have warnings
        assert report.missing_values["Close"] > 0

    def test_validate_insufficient_data(self):
        """Test validation with insufficient data."""
        from src.preprocessing.config import ValidationConfig

        df = pd.DataFrame({"Close": [100, 101, 102]})  # Too few samples

        config = ValidationConfig(min_samples_required=100)
        validator = DataValidator(config)

        report = validator.validate(df)

        assert not report.is_valid
        assert len(report.errors) > 0


class TestDataCleaner:
    """Test data cleaning functionality."""

    def test_clean_data_removes_missing_values(self, sample_stock_data):
        """Test that missing values are handled."""
        from src.preprocessing.config import DataCleaningConfig

        config = DataCleaningConfig()
        cleaner = DataCleaner(config)

        df_clean, stats = cleaner.clean(sample_stock_data)

        # Check that missing values were handled
        assert df_clean.isnull().sum().sum() == 0
        assert stats["removed_for_na"] >= 0  # May remove or fill

    def test_clean_data_handles_outliers_iqr(self, sample_stock_data):
        """Test IQR outlier detection."""
        from src.preprocessing.config import DataCleaningConfig, OutlierMethod

        config = DataCleaningConfig(
            outlier_method=OutlierMethod.IQR,
            cap_outliers=True
        )
        cleaner = DataCleaner(config)

        df_clean, stats = cleaner.clean(sample_stock_data)

        # Check that outliers were detected
        assert stats["total_outliers"] > 0

        # Prices should be within reasonable bounds
        assert df_clean["Close"].max() < 200  # Capped high outlier
        assert df_clean["Close"].min() > 70   # Capped low outlier

    def test_clean_data_handles_outliers_zscore(self, sample_stock_data):
        """Test Z-score outlier detection."""
        from src.preprocessing.config import DataCleaningConfig, OutlierMethod

        config = DataCleaningConfig(
            outlier_method=OutlierMethod.ZSCORE,
            cap_outliers=True
        )
        cleaner = DataCleaner(config)

        df_clean, stats = cleaner.clean(sample_stock_data)

        assert stats["total_outliers"] > 0

    def test_clean_data_sorts_by_date(self, sample_stock_data):
        """Test that data is sorted by date."""
        from src.preprocessing.config import DataCleaningConfig

        # Shuffle the data to test sorting
        df_shuffled = sample_stock_data.sample(frac=1, random_state=42).reset_index(drop=True)

        config = DataCleaningConfig(sort_by_date=True)
        cleaner = DataCleaner(config)

        df_clean, _ = cleaner.clean(df_shuffled)

        # Check that dates are sorted
        assert df_clean["Date"].is_monotonic_increasing


class TestDataScaler:
    """Test data scaling functionality."""

    def test_minmax_scaler(self, clean_stock_data):
        """Test MinMax scaling."""
        from src.preprocessing.config import ScalingConfig

        config = ScalingConfig(scaler_type=ScalerType.MINMAX)
        scaler = DataScaler(config)

        features = clean_stock_data[["Close"]].values
        target = clean_stock_data[["Close"]].values

        scaled_features, scaled_target = scaler.fit_transform(features, target)

        # Check scaling range
        assert scaled_features.min() >= 0
        assert scaled_features.max() <= 1
        assert scaled_target.min() >= 0
        assert scaled_target.max() <= 1

    def test_standard_scaler(self, clean_stock_data):
        """Test Standard scaling."""
        from src.preprocessing.config import ScalingConfig

        config = ScalingConfig(scaler_type=ScalerType.STANDARD)
        scaler = DataScaler(config)

        features = clean_stock_data[["Close"]].values
        target = clean_stock_data[["Close"]].values

        scaled_features, scaled_target = scaler.fit_transform(features, target)

        # Check that data is standardized (mean ≈ 0, std ≈ 1)
        assert abs(scaled_features.mean()) < 0.1
        assert abs(scaled_features.std() - 1.0) < 0.1

    def test_robust_scaler(self, clean_stock_data):
        """Test Robust scaling."""
        from src.preprocessing.config import ScalingConfig

        config = ScalingConfig(scaler_type=ScalerType.ROBUST)
        scaler = DataScaler(config)

        features = clean_stock_data[["Close"]].values
        target = clean_stock_data[["Close"]].values

        scaled_features, scaled_target = scaler.fit_transform(features, target)

        # Robust scaler uses median and IQR
        assert isinstance(scaler.feature_scaler, RobustScaler)
        assert isinstance(scaler.target_scaler, RobustScaler)

    def test_inverse_transform(self, clean_stock_data):
        """Test inverse transformation."""
        from src.preprocessing.config import ScalingConfig

        config = ScalingConfig(scaler_type=ScalerType.MINMAX)
        scaler = DataScaler(config)

        original_features = clean_stock_data[["Close"]].values
        original_target = clean_stock_data[["Close"]].values

        scaled_features, scaled_target = scaler.fit_transform(original_features, original_target)

        # Inverse transform
        recovered_target = scaler.inverse_transform_target(scaled_target)

        # Should recover original values (approximately)
        np.testing.assert_array_almost_equal(original_target, recovered_target, decimal=5)


class TestSequenceCreator:
    """Test sequence creation functionality."""

    def test_create_sequences_basic(self, clean_stock_data):
        """Test basic sequence creation."""
        from src.preprocessing.config import SequenceConfig

        config = SequenceConfig(window_size=10)
        creator = SequenceCreator(config)

        features = clean_stock_data[["Close"]].values
        target = clean_stock_data[["Close"]].values

        X, y = creator.create_sequences(features, target)

        # With step_size=1, number of sequences = len(features) - window_size + 1
        expected_samples = len(features) - config.window_size + 1
        assert X.shape[0] == expected_samples
        assert X.shape[1] == config.window_size
        assert X.shape[2] == 1  # One feature
        assert y.shape[0] == expected_samples
        assert y.shape[1] == 1  # One target value

    def test_create_sequences_with_overlap(self, clean_stock_data):
        """Test sequence creation with overlap."""
        from src.preprocessing.config import SequenceConfig

        config = SequenceConfig(window_size=10, step_size=5)  # 50% overlap
        creator = SequenceCreator(config)

        features = clean_stock_data[["Close"]].values
        target = clean_stock_data[["Close"]].values

        X, y = creator.create_sequences(features, target)

        # With step_size=5 and window_size=10, we get more sequences
        expected_samples = ((len(features) - config.window_size) // config.step_size) + 1
        assert X.shape[0] == expected_samples

    def test_temporal_split(self, clean_stock_data):
        """Test temporal data splitting."""
        from src.preprocessing.config import SequenceConfig

        config = SequenceConfig(window_size=10)
        creator = SequenceCreator(config)

        features = clean_stock_data[["Close"]].values
        target = clean_stock_data[["Close"]].values

        X, y = creator.create_sequences(features, target)
        train_data, val_data, test_data = creator.split_temporal(X, y, train_ratio=0.6, val_ratio=0.2)

        X_train, y_train = train_data
        X_val, y_val = val_data
        X_test, y_test = test_data

        # Check ratios
        total_samples = len(X)
        assert len(X_train) == int(total_samples * 0.6)
        assert len(X_val) == int(total_samples * 0.2)
        assert len(X_test) == total_samples - len(X_train) - len(X_val)

        # Check that all splits have the expected shapes
        assert X_train.shape[1:] == X.shape[1:]  # Same sequence dimensions
        assert X_val.shape[1:] == X.shape[1:]
        assert X_test.shape[1:] == X.shape[1:]

        # Check that targets have correct shapes if provided
        if y is not None:
            assert len(y_train) == len(X_train)
            assert len(y_val) == len(X_val)
            assert len(y_test) == len(X_test)


class TestPreprocessingConfig:
    """Test configuration system."""

    def test_default_config(self):
        """Test default configuration."""
        config = PreprocessingConfig()

        assert config.feature_columns == ["Close"]
        assert config.target_column == "Close"
        assert config.train_ratio == 0.7
        assert config.val_ratio == 0.15

    def test_custom_config(self):
        """Test custom configuration."""
        from src.preprocessing.config import (
            DataCleaningConfig,
            ScalingConfig,
            SequenceConfig,
            ValidationConfig,
        )

        config = PreprocessingConfig(
            feature_columns=["Close", "Volume"],
            target_column="Close",
            train_ratio=0.8,
            val_ratio=0.1,
            cleaning=DataCleaningConfig(cap_outliers=False),
            scaling=ScalingConfig(scaler_type=ScalerType.STANDARD),
            sequence=SequenceConfig(window_size=20),
            validation=ValidationConfig(min_samples_required=50),
        )

        assert config.feature_columns == ["Close", "Volume"]
        assert config.cleaning.cap_outliers is False
        assert config.scaling.scaler_type == ScalerType.STANDARD
        assert config.sequence.window_size == 20
        assert config.validation.min_samples_required == 50


class TestModularStockDataPreprocessor:
    """Test the main modular preprocessor."""

    def test_prepare_data_pipeline(self, sample_stock_data):
        """Test the complete preprocessing pipeline."""
        config = PreprocessingConfig(
            feature_columns=["Close"],
            target_column="Close",
            sequence=PreprocessingConfig().sequence.__class__(window_size=10),
        )
        preprocessor = ModularStockDataPreprocessor(config)

        train_data, val_data, test_data, df_clean, stats = preprocessor.prepare_data(sample_stock_data)

        X_train, y_train = train_data
        X_val, y_val = val_data
        X_test, y_test = test_data

        # Check shapes
        assert X_train.shape[1] == 10  # window_size
        assert X_train.shape[2] == 1   # features
        assert y_train.shape[1] == 1   # target

        # Check data is clean
        assert not df_clean.isnull().any().any()

        # Check statistics are collected
        assert "validation_report" in stats
        assert "cleaning_stats" in stats
        assert "scaler_info" in stats

    def test_save_load_state(self, sample_stock_data, tmp_path):
        """Test saving and loading preprocessor state."""
        config = PreprocessingConfig(
            feature_columns=["Close"],
            target_column="Close",
            sequence=PreprocessingConfig().sequence.__class__(window_size=10),
        )
        preprocessor = ModularStockDataPreprocessor(config)

        # Prepare data to fit the preprocessor
        preprocessor.prepare_data(sample_stock_data)

        # Save state
        save_path = tmp_path / "preprocessor.pkl"
        preprocessor.save(save_path)

        # Load state
        loaded_preprocessor = ModularStockDataPreprocessor.load(save_path)

        # Check that state is preserved
        assert loaded_preprocessor.config.feature_columns == config.feature_columns
        assert loaded_preprocessor._is_fitted

    def test_inverse_transform_target(self, sample_stock_data):
        """Test inverse transformation of predictions."""
        config = PreprocessingConfig(feature_columns=["Close"], target_column="Close")
        preprocessor = ModularStockDataPreprocessor(config)

        preprocessor.prepare_data(sample_stock_data)

        # Create some scaled predictions
        scaled_predictions = np.array([[0.5], [0.6], [0.7]])

        # Inverse transform
        original_scale = preprocessor.inverse_transform_target(scaled_predictions)

        # Should be in original price scale
        assert original_scale.shape == scaled_predictions.shape
        assert original_scale.min() > 0  # Prices should be positive


class TestBackwardCompatibility:
    """Test backward compatibility with legacy interface."""

    def test_legacy_interface_works(self, sample_stock_data):
        """Test that the legacy interface still works."""
        # This should work without warnings in tests
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)

            preprocessor = StockDataPreprocessor(
                feature_columns=["Close"],
                target_column="Close",
                window_size=10,
            )

            train_data, val_data, test_data, df_clean = preprocessor.prepare_data(sample_stock_data)

            X_train, y_train = train_data

            assert X_train.shape[1] == 10  # window_size
            assert X_train.shape[2] == 1   # features

    def test_legacy_methods_delegated(self, sample_stock_data):
        """Test that legacy methods delegate to new system."""
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)

            preprocessor = StockDataPreprocessor(window_size=10)
            preprocessor.fit(sample_stock_data)

            # Should have access to legacy scaler attributes
            assert hasattr(preprocessor, 'feature_scaler')
            assert hasattr(preprocessor, 'target_scaler')

            # Should be able to transform
            scaled_features, scaled_target = preprocessor.transform(sample_stock_data)
            assert scaled_features.shape[0] == len(sample_stock_data)

    # Note: Old redirect removed - all imports now use src.preprocessing directly


if __name__ == "__main__":
    pytest.main([__file__])
