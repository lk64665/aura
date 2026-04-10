# app/services/model_registry.py
# ============================================================
#  Aura — Model Registry (Singleton)
#  Manages loading, caching, and health of all ML models.
#  Thread-safe via asyncio.Lock for concurrent requests.
# ============================================================
from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from typing import Optional

from app.models.credit_model import CreditScoringEngine
from app.models.price_oracle import PriceOracleEngine

logger = logging.getLogger(__name__)


@dataclass
class ModelRegistry:
    """
    Central registry for all Aura ML models.
    Initialised once at application startup via lifespan event.
    """
    credit_engine: Optional[CreditScoringEngine] = None
    price_oracle:  Optional[PriceOracleEngine]   = None
    _startup_time: float = field(default_factory=time.time)
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    @property
    def uptime_seconds(self) -> float:
        return time.time() - self._startup_time

    @property
    def models_loaded(self) -> dict[str, bool]:
        return {
            "credit_rf_model":  self.credit_engine is not None,
            "price_oracle":     self.price_oracle  is not None,
        }

    async def initialise(self) -> None:
        """Load all models at startup. Called from FastAPI lifespan."""
        async with self._lock:
            logger.info("Initialising Aura model registry...")

            # Credit scoring engine (blocking IO — run in thread pool)
            loop = asyncio.get_event_loop()
            try:
                self.credit_engine = await loop.run_in_executor(
                    None, CreditScoringEngine.load
                )
                logger.info("✓ Credit scoring engine ready")
            except Exception as e:
                logger.error(f"✗ Credit engine failed to load: {e}")

            # Price oracle (lazy loads per-commodity on first request)
            try:
                self.price_oracle = PriceOracleEngine()
                logger.info("✓ Price oracle engine initialised (lazy model loading)")
            except Exception as e:
                logger.error(f"✗ Price oracle failed to init: {e}")

            logger.info(f"Model registry ready | uptime: {self.uptime_seconds:.1f}s")

    async def shutdown(self) -> None:
        """Clean up resources on app shutdown."""
        logger.info("Model registry shutting down...")
        self.credit_engine = None
        self.price_oracle  = None


# ── Global singleton ──────────────────────────────────────────
_registry: Optional[ModelRegistry] = None


def get_registry() -> ModelRegistry:
    global _registry
    if _registry is None:
        _registry = ModelRegistry()
    return _registry
