# app/middleware/security.py
from __future__ import annotations

import time
import uuid
import logging
from typing import Callable

from fastapi import Depends, HTTPException, Request, Security, status
from fastapi.security import APIKeyHeader
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import JSONResponse

from app.config.settings import get_settings

logger   = logging.getLogger(__name__)
settings = get_settings()
api_key_header = APIKeyHeader(name=settings.API_KEY_HEADER, auto_error=False)


async def verify_api_key(api_key: str | None = Security(api_key_header)) -> str:
    if not api_key:
        raise HTTPException(status_code=401, detail="Missing API key. Provide X-Aura-API-Key header.")
    if api_key not in settings.valid_api_keys_set:
        raise HTTPException(status_code=403, detail="Invalid API key.")
    return api_key


# Simple in-memory rate limit
from collections import defaultdict
import asyncio

_buckets: dict[str, list[float]] = defaultdict(list)
_lock = asyncio.Lock()

async def rate_limit(request: Request, api_key: str = Depends(verify_api_key)):
    now = time.time()
    async with _lock:
        _buckets[api_key] = [t for t in _buckets[api_key] if now - t < 60]
        if len(_buckets[api_key]) >= 30:  # 30 req/min for AI endpoints (more expensive)
            raise HTTPException(status_code=429, detail="Rate limit exceeded: 30 requests/minute")
        _buckets[api_key].append(now)
    return api_key


class RequestContextMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next: Callable):
        request_id = str(uuid.uuid4())
        request.state.request_id = request_id
        start = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception:
            logger.exception("Unhandled error")
            return JSONResponse(status_code=500, content={"error": "Internal server error", "request_id": request_id})
        elapsed = (time.perf_counter() - start) * 1000
        response.headers["X-Request-ID"]    = request_id
        response.headers["X-Response-Time"] = f"{elapsed:.0f}ms"
        return response
