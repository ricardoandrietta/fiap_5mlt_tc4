"""
Authentication Routes

Endpoints for user authentication and token management.
"""

from fastapi import APIRouter, Depends, HTTPException, status

from ..core.dependencies import get_current_active_user
from ..schemas.auth import Token, User, UserLogin
from ..services.auth import authenticate_user, create_access_token

router = APIRouter(prefix="/auth", tags=["Authentication"])


@router.post("/login", response_model=Token)
async def login(form_data: UserLogin):
    """
    Authenticate user and return JWT token.

    Use this endpoint to get an access token for API authentication.
    Include the token in the Authorization header as: Bearer <token>
    """
    user = authenticate_user(form_data.username, form_data.password)
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect username or password",
            headers={"WWW-Authenticate": "Bearer"},
        )
    access_token = create_access_token(data={"sub": user.username})
    return Token(access_token=access_token, token_type="bearer")


@router.get("/me", response_model=User)
async def read_users_me(current_user: User = Depends(get_current_active_user)):
    """Get current user information."""
    return current_user
