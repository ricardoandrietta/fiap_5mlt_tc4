"""
Preprocessing Module

This module provides modular data preprocessing components for LSTM stock prediction.
"""

from .config import PreprocessingConfig, ScalerType
from .data_cleaning import DataCleaner
from .scaling import DataScaler
from .sequence_creation import SequenceCreator
from .validation import DataValidator
from .preprocessor import StockDataPreprocessor as ModularStockDataPreprocessor
from .legacy import StockDataPreprocessor

__all__ = [
    "PreprocessingConfig",
    "ScalerType",
    "DataCleaner",
    "DataScaler",
    "SequenceCreator",
    "DataValidator",
    "StockDataPreprocessor",  # Legacy interface
    "ModularStockDataPreprocessor",  # New modular interface
]
