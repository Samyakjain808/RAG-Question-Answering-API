"""
Rate limiting middleware using SlowAPI.
Enforces per-IP request limits to prevent abuse.
"""

from slowapi import Limiter
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded
from slowapi.middleware import SlowAPIMiddleware
from fastapi import Request
from fastapi.responses import JSONResponse

from app.core.config import get_settings

settings = get_settings()

# Initialize limiter with remote address as key function
limiter = Limiter(key_func=get_remote_address, default_limits=[settings.RATE_LIMIT])


async def rate_limit_exceeded_handler(request: Request, exc: RateLimitExceeded) -> JSONResponse:
    """
    Custom handler for rate limit exceeded errors.
    Returns a structured JSON response with retry information.
    """
    return JSONResponse(
        status_code=429,
        content={
            "error": "Rate limit exceeded",
            "detail": f"You have exceeded the rate limit of {settings.RATE_LIMIT}. Please try again later.",
            "retry_after": str(exc.detail),
        },
    )
