import os
import random
import warnings

import numpy as np
import pytest
import torch


@pytest.fixture(autouse=True)
def set_seeds():
    """
    Keep tests deterministic. We keep this lightweight (no CUDA-specific flags)
    because CI/dev often runs CPU-only.
    """
    seed = 1234
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@pytest.fixture(autouse=True, scope="session")
def suppress_third_party_warnings():
    """
    Suppress warnings from third-party libraries that we can't control.
    These warnings are not related to our code quality.
    """
    # Suppress all deprecation warnings from third-party libraries
    warnings.filterwarnings("ignore", category=DeprecationWarning)

    # Suppress specific Pydantic warnings
    warnings.filterwarnings("ignore", message=".*Pydantic.*deprecated.*")
    warnings.filterwarnings("ignore", message=".*Support for class-based.*config.*deprecated.*")

    # Suppress TorchScript tracer warnings during model export tests
    warnings.filterwarnings("ignore", category=UserWarning, message=".*Converting a tensor to a Python boolean.*")
    try:
        # Try to suppress TracerWarning if it exists
        import torch
        warnings.filterwarnings("ignore", message=".*TracerWarning.*")
    except ImportError:
        pass

    # Suppress urllib3 SSL warnings
    warnings.filterwarnings("ignore", message=".*urllib3 v2 only supports OpenSSL.*")

    # Suppress pkg_resources warnings
    warnings.filterwarnings("ignore", message=".*pkg_resources is deprecated.*")

    # Suppress mpl_toolkits namespace warnings
    warnings.filterwarnings("ignore", message=".*Deprecated call to.*pkg_resources.*declare_namespace.*")


@pytest.fixture(autouse=True)
def mlflow_tmp_tracking_uri(tmp_path, monkeypatch):
    """
    Ensure MLflow never writes to the repo or a shared global location.
    Use a per-test local file store under tmp_path.
    """
    tracking_dir = tmp_path / "mlruns"
    tracking_dir.mkdir(parents=True, exist_ok=True)
    uri = f"file://{tracking_dir}"

    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    # Avoid MLflow trying to infer git metadata in some environments.
    monkeypatch.setenv("GIT_PYTHON_REFRESH", "quiet")

    # Keep it isolated even if code calls mlflow APIs directly.
    import mlflow

    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment("pytest")

    yield uri


@pytest.fixture(autouse=True)
def disable_data_collection_cache():
    """
    Disable data collection caching for tests.
    
    This ensures tests don't use cached data and are properly isolated.
    """
    from src.data_collection import CollectorConfig, set_config
    
    # Set test configuration with cache disabled
    test_config = CollectorConfig.for_testing()
    set_config(test_config)
    
    yield
    
    # Restore default configuration
    set_config(CollectorConfig())


@pytest.fixture
def tiny_timeseries_arrays():
    """
    Generate tiny arrays that match the expected shapes:
      - X: (samples, window_size, features)
      - y: (samples, 1)
    """
    window_size = 5
    n_features = 1

    # Create an easy-to-learn synthetic sequence
    n_total = 60
    t = np.linspace(0, 2 * np.pi, n_total)
    series = (np.sin(t) * 0.5 + 0.5).astype(np.float32).reshape(-1, 1)

    # Build windows
    X, y = [], []
    for i in range(window_size, len(series)):
        X.append(series[i - window_size : i])
        y.append(series[i])

    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.float32)

    # Split: train/val
    split = int(len(X) * 0.8)
    X_train, y_train = X[:split], y[:split]
    X_val, y_val = X[split:], y[split:]

    return X_train, y_train, X_val, y_val


