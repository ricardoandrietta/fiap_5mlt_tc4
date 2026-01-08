"""
Authentication Service

Handles user authentication and token management.
"""

from datetime import datetime, timedelta, timezone
from typing import Optional

from jose import jwt
from loguru import logger
from passlib.context import CryptContext

from ..core.config import settings
from ..schemas.auth import User

# Password hashing context
pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")


def verify_password(plain_password: str, hashed_password: str) -> bool:
    """
    Verify a password against its hash.

    Args:
        plain_password: Plain text password
        hashed_password: Hashed password to verify against

    Returns:
        True if password matches, False otherwise
    """
    return pwd_context.verify(plain_password, hashed_password)


def get_password_hash(password: str) -> str:
    """
    Hash a password for storing.

    Args:
        password: Plain text password

    Returns:
        Hashed password
    """
    return pwd_context.hash(password)


def create_access_token(data: dict, expires_delta: Optional[timedelta] = None) -> str:
    """
    Create JWT access token.

    Args:
        data: Data to encode in the token
        expires_delta: Optional expiration time delta

    Returns:
        Encoded JWT token
    """
    to_encode = data.copy()
    if expires_delta:
        expire = datetime.now(timezone.utc) + expires_delta
    else:
        expire = datetime.now(timezone.utc) + timedelta(
            minutes=settings.access_token_expire_minutes
        )
    to_encode.update({"exp": expire})
    encoded_jwt = jwt.encode(
        to_encode, settings.secret_key, algorithm=settings.algorithm
    )
    return encoded_jwt


def authenticate_user(username: str, password: str) -> Optional[User]:
    """
    Authenticate a user.

    Credentials are loaded from environment variables:
    - API_ADMIN_USERNAME: Admin username (default: admin)
    - API_ADMIN_PASSWORD: Admin password (required in production)
    - API_ADMIN_EMAIL: Admin email (default: admin@example.com)

    In production, this should be replaced with a proper user database.

    Args:
        username: Username to authenticate
        password: Password to verify

    Returns:
        User instance if authenticated, None otherwise
    """
    admin_password = settings.admin_password

    if admin_password == "changeme":
        logger.warning(
            "API_ADMIN_PASSWORD not set. Using default password. "
            "This is insecure and should not be used in production."
        )

    if username == settings.admin_username and password == admin_password:
        return User(
            username=settings.admin_username,
            email=settings.admin_email,
            full_name="Administrator",
            disabled=False,
        )
    return None
