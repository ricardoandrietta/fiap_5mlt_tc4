"""
API Configuration

Centralized configuration management using environment variables.
"""

import os
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Settings:
    """
    Application settings loaded from environment variables.

    All settings are immutable after initialization.
    """

    # Model paths
    model_path: str = os.getenv("MODEL_PATH", "data/models/lstm_model.pth")
    preprocessor_path: str = os.getenv("PREPROCESSOR_PATH", "data/models/preprocessor.pkl")

    # Device configuration
    device: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Authentication
    secret_key: str = os.getenv("SECRET_KEY", "dev-secret-key-change-in-production")
    algorithm: str = "HS256"
    access_token_expire_minutes: int = int(os.getenv("ACCESS_TOKEN_EXPIRE_MINUTES", "30"))

    # Admin credentials (loaded from environment)
    admin_username: str = os.getenv("API_ADMIN_USERNAME", "admin")
    admin_password: str = os.getenv("API_ADMIN_PASSWORD", "changeme")
    admin_email: str = os.getenv("API_ADMIN_EMAIL", "admin@example.com")

    # OpenTelemetry
    otel_service_name: str = os.getenv("OTEL_SERVICE_NAME", "lstm-stock-predictor")
    otel_endpoint: str = os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://localhost:4318")


# Global settings instance
settings = Settings()
