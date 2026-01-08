"""
Authentication Schemas

Pydantic models for authentication.
"""

from typing import Optional

from pydantic import BaseModel, ConfigDict, Field


class User(BaseModel):
    """User model for authentication."""

    username: str
    email: Optional[str] = None
    full_name: Optional[str] = None
    disabled: Optional[bool] = None


class UserInDB(User):
    """User model with hashed password."""

    hashed_password: str


class Token(BaseModel):
    """Token response model."""

    access_token: str
    token_type: str


class TokenData(BaseModel):
    """Token data model."""

    username: Optional[str] = None


class UserLogin(BaseModel):
    """User login request model."""

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {"username": "admin", "password": "your-password-here"}
            ]
        }
    )

    username: str = Field(..., description="Username for authentication")
    password: str = Field(..., description="Password for authentication")
