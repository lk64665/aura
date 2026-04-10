# app/main.py
# ============================================================
#  Aura — Credit Scoring & Price Oracle Service
#  FastAPI application entry point
# ============================================================
from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.config import get_settings
from app.middleware.security import RequestContextMiddleware
from app.routers import credit, price_oracle
from app.schemas.credit import HealthResponse
from app.services.model_registry import get_registry

# ── Logging config ────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)
logger   = logging.getLogger(__name__)
settings = get_settings()

# ── Lifespan (startup / shutdown) ─────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load ML models at startup, clean up at shutdown."""
    registry = get_registry()
    await registry.initialise()
    logger.info(f"🚀 {settings.APP_NAME} v{settings.APP_VERSION} ready")
    yield
    await registry.shutdown()
    logger.info("Service shut down cleanly")


# ── FastAPI app ────────────────────────────────────────────────

app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description="""
## Aura Credit Scoring & Commodity Price Oracle

**Production ML service for Indian MSME Fintech Platform**

### Endpoints
| Module | Description |
|--------|-------------|
| `/api/v1/credit/score` | Alternative credit score using RF + 3-axis feature engineering |
| `/api/v1/prices/forecast` | 7-day commodity price forecast via Prophet |
| `/api/v1/prices/upload-history` | Retrain Oracle with custom CSV data |

### Authentication
All endpoints require `X-Aura-API-Key` header.
""",
    openapi_url="/openapi.json",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

# ── Middleware ────────────────────────────────────────────────

# Request ID + timing
app.add_middleware(RequestContextMiddleware)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.allowed_origins_list,
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

# ── Routers ────────────────────────────────────────────────────
app.include_router(credit.router)
app.include_router(price_oracle.router)

# ── Health endpoints ───────────────────────────────────────────

@app.get("/health", response_model=HealthResponse, tags=["Ops"])
async def health_check() -> HealthResponse:
    registry = get_registry()
    all_loaded = all(registry.models_loaded.values())
    return HealthResponse(
        status="ok" if all_loaded else "degraded",
        service=settings.APP_NAME,
        version=settings.APP_VERSION,
        models_loaded=registry.models_loaded,
        uptime_seconds=round(registry.uptime_seconds, 1),
        environment=settings.ENVIRONMENT,
    )


@app.get("/ready", tags=["Ops"])
async def readiness_check() -> dict:
    """K8s readiness probe — only ready when models are loaded."""
    registry = get_registry()
    if not registry.credit_engine:
        return JSONResponse(
            status_code=503,
            content={"status": "not ready", "reason": "credit model not loaded"},
        )
    return {"status": "ready"}


@app.get("/", tags=["Ops"])
async def root() -> dict:
    return {
        "service":     settings.APP_NAME,
        "version":     settings.APP_VERSION,
        "docs":        "/docs",
        "health":      "/health",
    }
