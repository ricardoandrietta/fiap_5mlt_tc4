#!/usr/bin/env python3
"""
Test script for MLflow Model Registry functionality.

This script demonstrates how to:
1. Register a trained model
2. List model versions
3. Transition models between stages
4. Get model URIs for deployment

Run this after training a model with register_model=True.
"""

import sys
from pathlib import Path

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent / "src"))

from src.training import MLflowTracker, list_model_versions, transition_model_stage, get_model_uri


def test_model_registry():
    """Test model registry functionality."""

    # Initialize tracker
    tracker = MLflowTracker()

    print("=== Testing Model Registry ===\n")

    # Example model name (change this to match your trained model)
    model_name = "lstm-stock-predictor"

    try:
        # 1. List all versions of the model
        print("1. Listing model versions:")
        list_model_versions(model_name)
        print()

        # 2. Get URI for production model
        print("2. Getting production model URI:")
        uri = tracker.get_model_uri(model_name, stage="Production")
        if uri:
            print(f"Production model URI: {uri}")
        else:
            print("No production model found")
        print()

        # 3. Transition latest model to production (if it exists)
        print("3. Transitioning latest model to Production:")
        success = tracker.transition_model_stage(
            model_name=model_name,
            version="latest",
            stage="Production",
            archive_existing_versions=True
        )
        if success:
            print("Model transitioned to Production successfully")
        else:
            print("Failed to transition model")
        print()

        # 4. List versions again to see the change
        print("4. Listing model versions after transition:")
        list_model_versions(model_name)
        print()

        # 5. Get updated production URI
        print("5. Getting updated production model URI:")
        uri = tracker.get_model_uri(model_name, stage="Production")
        if uri:
            print(f"Production model URI: {uri}")
            print("Use this URI in your deployment configuration!")
        else:
            print("No production model found")

    except Exception as e:
        print(f"Error during testing: {e}")
        print("\nNote: Make sure you have trained and registered a model first.")
        print("Example training code:")
        print("""
from src.training import StockModelTrainer
trainer = StockModelTrainer(model, config)
trainer.train(
    X_train, y_train, X_val, y_val,
    model_save_path=Path("data/models/my_model.pth"),
    register_model=True,
    model_name="lstm-stock-predictor"
)
        """)


if __name__ == "__main__":
    test_model_registry()
