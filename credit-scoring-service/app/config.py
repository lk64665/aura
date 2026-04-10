# app/config.py
# ============================================================
#  Aura — Configuration (Pydantic Settings)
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
    APP_NAME: str = "Aura Credit Scoring & Price Oracle"
    APP_VERSION: str = "1.0.0"
    DEBUG: bool = False
    ENVIRONMENT: Literal["development", "staging", "production"] = "development"
    PORT: int = 8000
    WORKERS: int = 4

    # ── Security ─────────────────────────────────────────────
    SECRET_KEY: str = "change-me-in-production-min-32-chars!!"
    ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 60
    API_KEY_HEADER: str = "X-Aura-API-Key"
    # Comma-separated list of valid API keys (use Vault/K8s secrets in prod)
    VALID_API_KEYS: str = "aura-dev-key-001,aura-dev-key-002"

    # ── Model paths ───────────────────────────────────────────
    MODEL_DIR: str = "/app/models/artifacts"
    CREDIT_MODEL_PATH: str = "/app/models/artifacts/credit_rf_model.joblib"
    CREDIT_SCALER_PATH: str = "/app/models/artifacts/credit_scaler.joblib"
    CREDIT_FEATURE_NAMES_PATH: str = "/app/models/artifacts/feature_names.json"

    # ── Prophet / Price Oracle ────────────────────────────────
    PROPHET_MODELS_DIR: str = "/app/models/artifacts/prophet"
    PRICE_DATA_DIR: str = "/app/data/price_history"
    SUPPORTED_COMMODITIES: str = "wheat,rice,electronics,steel,cotton,pulses"
    FORECAST_HORIZON_DAYS: int = 7
    PROPHET_SEASONALITY_MODE: Literal["additive", "multiplicative"] = "multiplicative"

    # ── Monitoring ────────────────────────────────────────────
    ENABLE_METRICS: bool = False
    METRICS_PATH: str = "/metrics"

    # ── CORS ──────────────────────────────────────────────────
    ALLOWED_ORIGINS: str = "https://app.aura.in,https://api.aura.in"

    @property
    def valid_api_keys_set(self) -> set[str]:
        return set(k.strip() for k in self.VALID_API_KEYS.split(",") if k.strip())

    @property
    def supported_commodities_list(self) -> list[str]:
        return [c.strip() for c in self.SUPPORTED_COMMODITIES.split(",") if c.strip()]

    @property
    def allowed_origins_list(self) -> list[str]:
        return [o.strip() for o in self.ALLOWED_ORIGINS.split(",") if o.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
