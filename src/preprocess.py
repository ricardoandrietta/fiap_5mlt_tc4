"""
Data Preprocessing Module

This module handles data cleaning, normalization, and preparation for LSTM training.
"""

import pickle
from pathlib import Path
from typing import Optional, Tuple, Union

import numpy as np
import pandas as pd
from loguru import logger
from sklearn.preprocessing import MinMaxScaler


class StockDataPreprocessor:
    """
    Preprocesses stock data for LSTM model training.
    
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
        self.feature_columns = feature_columns or ["Close"]
        self.target_column = target_column
        self.window_size = window_size
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        
        self.feature_scaler = MinMaxScaler(feature_range=(0, 1))
        self.target_scaler = MinMaxScaler(feature_range=(0, 1))
        self._is_fitted = False
        
        logger.info(
            f"Initialized StockDataPreprocessor with window_size={window_size}, "
            f"features={self.feature_columns}, target={target_column}"
        )
    
    def clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Clean the raw data by handling missing values and outliers.
        
        Args:
            df: Raw DataFrame
            
        Returns:
            Cleaned DataFrame
        """
        df = df.copy()
        
        # Sort by date
        if "Date" in df.columns:
            df["Date"] = pd.to_datetime(df["Date"])
            df = df.sort_values("Date").reset_index(drop=True)
        
        # Handle missing values
        initial_count = len(df)
        
        # Forward fill for small gaps (weekends, holidays)
        df = df.ffill()
        
        # Drop any remaining NaN rows
        df = df.dropna()
        
        final_count = len(df)
        if initial_count != final_count:
            logger.warning(
                f"Removed {initial_count - final_count} rows with missing values"
            )
        
        # Detect and handle outliers using IQR method for price columns
        price_columns = ["Open", "High", "Low", "Close", "Adj Close"]
        available_price_cols = [col for col in price_columns if col in df.columns]
        
        for col in available_price_cols:
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 3 * IQR  # Using 3*IQR for less aggressive filtering
            upper_bound = Q3 + 3 * IQR
            
            outliers = (df[col] < lower_bound) | (df[col] > upper_bound)
            if outliers.sum() > 0:
                logger.info(f"Found {outliers.sum()} outliers in {col}")
                # Cap outliers instead of removing
                df.loc[df[col] < lower_bound, col] = lower_bound
                df.loc[df[col] > upper_bound, col] = upper_bound
        
        logger.info(f"Cleaned data shape: {df.shape}")
        return df
    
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
        
        self.feature_scaler.fit(features)
        self.target_scaler.fit(target)
        self._is_fitted = True
        
        logger.info("Scalers fitted successfully")
        return self
    
    def transform(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """
        Transform the data using fitted scalers.
        
        Args:
            df: DataFrame to transform
            
        Returns:
            Tuple of (scaled_features, scaled_target)
        """
        if not self._is_fitted:
            raise ValueError("Preprocessor must be fitted before transform")
        
        features = df[self.feature_columns].values
        target = df[[self.target_column]].values
        
        scaled_features = self.feature_scaler.transform(features)
        scaled_target = self.target_scaler.transform(target)
        
        return scaled_features, scaled_target
    
    def fit_transform(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """
        Fit the scalers and transform the data.
        
        Args:
            df: DataFrame to fit and transform
            
        Returns:
            Tuple of (scaled_features, scaled_target)
        """
        self.fit(df)
        return self.transform(df)
    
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
        X, y = [], []
        
        for i in range(self.window_size, len(features)):
            X.append(features[i - self.window_size:i])
            y.append(target[i])
        
        X = np.array(X)
        y = np.array(y)
        
        logger.info(f"Created sequences: X shape={X.shape}, y shape={y.shape}")
        return X, y
    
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
        n_samples = len(X)
        train_size = int(n_samples * self.train_ratio)
        val_size = int(n_samples * self.val_ratio)
        
        X_train = X[:train_size]
        y_train = y[:train_size]
        
        X_val = X[train_size:train_size + val_size]
        y_val = y[train_size:train_size + val_size]
        
        X_test = X[train_size + val_size:]
        y_test = y[train_size + val_size:]
        
        logger.info(
            f"Data split: train={len(X_train)}, val={len(X_val)}, test={len(X_test)}"
        )
        
        return (X_train, y_train), (X_val, y_val), (X_test, y_test)
    
    def inverse_transform_target(self, scaled_values: np.ndarray) -> np.ndarray:
        """
        Inverse transform scaled target values back to original scale.
        
        Args:
            scaled_values: Scaled values to inverse transform
            
        Returns:
            Values in original scale
        """
        if not self._is_fitted:
            raise ValueError("Preprocessor must be fitted before inverse transform")
        
        # Ensure proper shape for scaler
        if scaled_values.ndim == 1:
            scaled_values = scaled_values.reshape(-1, 1)
        
        return self.target_scaler.inverse_transform(scaled_values)
    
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
        # Clean data
        df_clean = self.clean_data(df)
        
        # Fit and transform
        scaled_features, scaled_target = self.fit_transform(df_clean)
        
        # Create sequences
        X, y = self.create_sequences(scaled_features, scaled_target)
        
        # Split data
        train_data, val_data, test_data = self.split_data(X, y)
        
        return train_data, val_data, test_data, df_clean
    
    def save(self, path: Union[str, Path]) -> Path:
        """
        Save the preprocessor state (scalers) to disk.
        
        Args:
            path: Path to save the preprocessor
            
        Returns:
            Path to the saved file
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        state = {
            "feature_columns": self.feature_columns,
            "target_column": self.target_column,
            "window_size": self.window_size,
            "train_ratio": self.train_ratio,
            "val_ratio": self.val_ratio,
            "feature_scaler": self.feature_scaler,
            "target_scaler": self.target_scaler,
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
        
        preprocessor = cls(
            feature_columns=state["feature_columns"],
            target_column=state["target_column"],
            window_size=state["window_size"],
            train_ratio=state["train_ratio"],
            val_ratio=state["val_ratio"],
        )
        preprocessor.feature_scaler = state["feature_scaler"]
        preprocessor.target_scaler = state["target_scaler"]
        preprocessor._is_fitted = state["_is_fitted"]
        
        logger.info(f"Preprocessor loaded from {path}")
        return preprocessor


if __name__ == "__main__":
    # Example usage
    from data_collection import collect_stock_data
    
    # Collect data
    df = collect_stock_data(
        symbol="DIS",
        start_date="2018-01-01",
        end_date="2024-12-31",
    )
    
    # Preprocess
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

