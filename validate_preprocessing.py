#!/usr/bin/env python3
"""
Validation script for the refactored preprocessing system.

Run this to verify that the refactoring is working correctly.
"""

import warnings
import sys
import os

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

def test_imports():
    """Test that all imports work correctly."""
    print("🔍 Testing imports...")

    try:
        from src.preprocessing import ModularStockDataPreprocessor, PreprocessingConfig
        print("✅ Modular preprocessor imports successfully")
    except Exception as e:
        print(f"❌ Modular preprocessor import failed: {e}")
        return False

    try:
        from src.preprocessing import StockDataPreprocessor as Legacy
        print("✅ Legacy preprocessor imports successfully")
    except Exception as e:
        print(f"❌ Legacy preprocessor import failed: {e}")
        return False

    # Note: Old redirect removed - all imports now use src.preprocessing directly

    return True

def test_basic_functionality():
    """Test basic preprocessing functionality."""
    print("\n🔍 Testing basic functionality...")

    try:
        import pandas as pd
        import numpy as np
        from src.preprocessing import ModularStockDataPreprocessor, PreprocessingConfig

        # Create sample data
        dates = pd.date_range("2020-01-01", periods=50, freq="D")
        np.random.seed(42)
        prices = 100 + np.random.normal(0, 1, 50)

        df = pd.DataFrame({
            "Date": dates,
            "Close": prices,
        })

        # Test modular preprocessor
        config = PreprocessingConfig(
            feature_columns=["Close"],
            target_column="Close",
            sequence=type('obj', (object,), {'window_size': 10})(),
        )
        config.sequence.window_size = 10

        preprocessor = ModularStockDataPreprocessor(config)
        train_data, val_data, test_data, df_clean, stats = preprocessor.prepare_data(df)

        X_train, y_train = train_data

        # Validate results
        assert X_train.shape[1] == 10, f"Expected window_size 10, got {X_train.shape[1]}"
        assert X_train.shape[2] == 1, f"Expected 1 feature, got {X_train.shape[2]}"
        assert len(stats) > 0, "Expected preprocessing statistics"

        print("✅ Modular preprocessor pipeline works")

        # Test legacy interface
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            from src.preprocessing import StockDataPreprocessor as Legacy

            legacy_preprocessor = Legacy(window_size=10)
            legacy_train, legacy_val, legacy_test, legacy_clean = legacy_preprocessor.prepare_data(df)

            legacy_X, legacy_y = legacy_train

            assert legacy_X.shape[1] == 10, f"Legacy: Expected window_size 10, got {legacy_X.shape[1]}"
            print("✅ Legacy preprocessor interface works")

        return True

    except Exception as e:
        print(f"❌ Basic functionality test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """Run all validation tests."""
    print("🚀 Validating Refactored Preprocessing System")
    print("=" * 50)

    success = True

    success &= test_imports()
    success &= test_basic_functionality()

    print("\n" + "=" * 50)
    if success:
        print("🎉 All validation tests passed! The refactoring is working correctly.")
        print("\n📋 Next steps:")
        print("   • Run the full test suite: pytest tests/unit/test_preprocessing.py")
        print("   • Run all tests: pytest tests/")
        print("   • Check test coverage: pytest --cov=src.preprocessing tests/unit/test_preprocessing.py")
    else:
        print("❌ Some validation tests failed. Please check the errors above.")

    return 0 if success else 1

if __name__ == "__main__":
    sys.exit(main())
