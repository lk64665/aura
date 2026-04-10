# app/config/settings.py
# ============================================================
#  Aura AI Assistant — Configuration
# ============================================================
from functools import lru_cache
from typing import Literal
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
    )

    # ── App ──────────────────────────────────────────────────
    APP_NAME: str = "Aura AI Assistant"
    APP_VERSION: str = "1.0.0"
    ENVIRONMENT: Literal["development", "staging", "production"] = "development"
    DEBUG: bool = False
    PORT: int = 9000

    # ── Security ─────────────────────────────────────────────
    API_KEY_HEADER: str = "X-Aura-API-Key"
    VALID_API_KEYS: str = "aura-ai-dev-001"
    SECRET_KEY: str = "change-me-in-production-32-chars!!"

    # ── OpenAI ────────────────────────────────────────────────
    OPENAI_API_KEY: str = "sk-your-openai-key-here"
    OPENAI_MODEL: str = "gpt-4o"
    OPENAI_EMBEDDING_MODEL: str = "text-embedding-3-large"
    OPENAI_TEMPERATURE: float = 0.0          # deterministic — no hallucinations
    OPENAI_MAX_TOKENS: int = 2048
    OPENAI_REQUEST_TIMEOUT: int = 60

    # ── Pinecone ─────────────────────────────────────────────
    PINECONE_API_KEY: str = "your-pinecone-api-key"
    PINECONE_ENVIRONMENT: str = "us-east-1-aws"
    PINECONE_INDEX_NAME: str = "aura-gst-laws"
    PINECONE_NAMESPACE_GST: str = "gst-laws-india"
    PINECONE_NAMESPACE_MSME: str = "msme-schemes"
    PINECONE_DIMENSION: int = 3072           # text-embedding-3-large output dim
    PINECONE_METRIC: str = "cosine"
    PINECONE_TOP_K: int = 6                  # chunks retrieved per query

    # ── RAG config ────────────────────────────────────────────
    CHUNK_SIZE: int = 800                    # characters per chunk
    CHUNK_OVERLAP: int = 150                 # overlap to preserve context
    MIN_RELEVANCE_SCORE: float = 0.72        # below this = "not found in docs"
    MAX_CONTEXT_CHUNKS: int = 6

    # ── Agent config ──────────────────────────────────────────
    AGENT_MAX_ITERATIONS: int = 8
    AGENT_TIMEOUT_SECONDS: int = 90
    AGENT_VERBOSE: bool = False

    # ── Internal service URLs (call your existing microservices) ──
    PAYMENT_SERVICE_URL: str = "http://aura-upi-payment-service:8081"
    GST_SERVICE_URL: str = "http://aura-gst-reconciliation-service:3004"
    CREDIT_SERVICE_URL: str = "http://aura-credit-scoring-service:8000"
    USER_SERVICE_URL: str = "http://aura-user-service:3001"

    # ── Redis (conversation memory) ───────────────────────────
    REDIS_URL: str = "redis://localhost:6379"
    CONVERSATION_TTL_SECONDS: int = 3600     # 1 hour session memory

    # ── LangSmith tracing ─────────────────────────────────────
    LANGCHAIN_TRACING_V2: bool = False
    LANGCHAIN_PROJECT: str = "aura-ai-assistant"
    LANGCHAIN_API_KEY: str = "your-langsmith-key"

    # ── CORS ──────────────────────────────────────────────────
    ALLOWED_ORIGINS: str = "https://app.aura.in"

    @property
    def valid_api_keys_set(self) -> set[str]:
        return {k.strip() for k in self.VALID_API_KEYS.split(",") if k.strip()}

    @property
    def allowed_origins_list(self) -> list[str]:
        return [o.strip() for o in self.ALLOWED_ORIGINS.split(",") if o.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
