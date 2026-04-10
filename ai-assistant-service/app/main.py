# app/main.py
from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config.settings import get_settings
from app.middleware.security import RequestContextMiddleware
from app.routers.assistant import rag_router, agent_router

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s — %(message)s")
logger   = logging.getLogger(__name__)
settings = get_settings()


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Initialising Aura AI Assistant Service...")
    # Warm up RAG pipeline (loads embeddings model)
    try:
        from app.rag.rag_pipeline import get_rag_pipeline
        get_rag_pipeline()
        logger.info("✓ RAG pipeline ready")
    except Exception as e:
        logger.warning(f"RAG pipeline init warning: {e}")

    # Warm up agent graph
    try:
        from app.agent.aura_agent import get_agent_runner
        get_agent_runner()
        logger.info("✓ Agent graph compiled and ready")
    except Exception as e:
        logger.warning(f"Agent init warning: {e}")

    logger.info(f"🚀 {settings.APP_NAME} v{settings.APP_VERSION} ready on port {settings.PORT}")
    yield
    logger.info("Service shutting down...")


app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description="Aura RAG + Agent Layer — Indian GST Laws & Financial Operations",
    lifespan=lifespan,
)

app.add_middleware(RequestContextMiddleware)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.allowed_origins_list,
    allow_credentials=True,
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["*"],
)

app.include_router(rag_router)
app.include_router(agent_router)


@app.get("/health", tags=["Ops"])
async def health():
    return {"status": "ok", "service": settings.APP_NAME, "version": settings.APP_VERSION}

@app.get("/ready", tags=["Ops"])
async def ready():
    return {"status": "ready"}

@app.get("/", tags=["Ops"])
async def root():
    return {"service": settings.APP_NAME, "docs": "/docs"}
