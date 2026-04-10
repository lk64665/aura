# app/middleware/security.py
# ============================================================
#  Aura — Security Middleware
#  API Key + optional JWT authentication for all endpoints
# ============================================================
from __future__ import annotations

import time
import uuid
import logging
from typing import Callable

from fastapi import Depends, HTTPException, Request, Security, status
from fastapi.security import APIKeyHeader, HTTPAuthorizationCredentials, HTTPBearer
from jose import JWTError, jwt
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import JSONResponse

from app.config import get_settings

logger = logging.getLogger(__name__)
settings = get_settings()

# ── API Key scheme ────────────────────────────────────────────

api_key_header = APIKeyHeader(name=settings.API_KEY_HEADER, auto_error=False)
bearer_scheme  = HTTPBearer(auto_error=False)


async def verify_api_key(api_key: str | None = Security(api_key_header)) -> str:
    """
    Dependency: validates X-Aura-API-Key header.
    In production, keys should be stored in a secrets manager (AWS Secrets Manager / K8s Secret).
    """
    if not api_key:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing API key. Provide X-Aura-API-Key header.",
            headers={"WWW-Authenticate": "ApiKey"},
        )
    if api_key not in settings.valid_api_keys_set:
        logger.warning("Invalid API key attempt", extra={"api_key_prefix": api_key[:8] + "..."})
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Invalid API key.",
        )
    return api_key


async def verify_jwt(
    credentials: HTTPAuthorizationCredentials | None = Security(bearer_scheme),
) -> dict:
    """
    Optional dependency: validates Bearer JWT token.
    Used on admin/model-management endpoints.
    """
    if not credentials:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Bearer token required.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    try:
        payload = jwt.decode(
            credentials.credentials,
            settings.SECRET_KEY,
            algorithms=[settings.ALGORITHM],
        )
        return payload
    except JWTError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=f"Invalid token: {exc}",
            headers={"WWW-Authenticate": "Bearer"},
        )


# ── Request ID + Timing Middleware ────────────────────────────

class RequestContextMiddleware(BaseHTTPMiddleware):
    """
    Attaches a unique request ID to every request and logs timing.
    Adds X-Request-ID and X-Response-Time headers to responses.
    """

    async def dispatch(self, request: Request, call_next: Callable):
        request_id = str(uuid.uuid4())
        request.state.request_id = request_id
        request.state.start_time = time.perf_counter()

        try:
            response = await call_next(request)
        except Exception as exc:
            logger.exception("Unhandled exception", extra={"request_id": request_id})
            return JSONResponse(
                status_code=500,
                content={"error": "Internal server error", "request_id": request_id},
            )

        elapsed_ms = (time.perf_counter() - request.state.start_time) * 1000
        response.headers["X-Request-ID"]    = request_id
        response.headers["X-Response-Time"] = f"{elapsed_ms:.2f}ms"

        logger.info(
            "Request completed",
            extra={
                "request_id": request_id,
                "method":     request.method,
                "path":       request.url.path,
                "status":     response.status_code,
                "elapsed_ms": round(elapsed_ms, 2),
            },
        )
        return response


# ── Rate limit (simple in-memory — use Redis in prod) ─────────

from collections import defaultdict
import asyncio

_rate_buckets: dict[str, list[float]] = defaultdict(list)
_rate_lock = asyncio.Lock()

RATE_LIMIT_REQUESTS = 60   # per window
RATE_LIMIT_WINDOW   = 60   # seconds


async def rate_limit(request: Request, api_key: str = Depends(verify_api_key)):
    """
    Simple sliding-window rate limiter: 60 req/min per API key.
    Replace with redis-py in production for distributed rate limiting.
    """
    now = time.time()
    async with _rate_lock:
        timestamps = _rate_buckets[api_key]
        # Remove timestamps outside window
        _rate_buckets[api_key] = [t for t in timestamps if now - t < RATE_LIMIT_WINDOW]
        if len(_rate_buckets[api_key]) >= RATE_LIMIT_REQUESTS:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail=f"Rate limit exceeded: {RATE_LIMIT_REQUESTS} requests per {RATE_LIMIT_WINDOW}s",
                headers={"Retry-After": str(RATE_LIMIT_WINDOW)},
            )
        _rate_buckets[api_key].append(now)
    return api_key
