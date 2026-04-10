# ============================================================
#  Aura — Credit Scoring & Price Oracle Service
#  Dockerfile (Python 3.11 | Single stage | Non-root)
# ============================================================

FROM python:3.11-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONFAULTHANDLER=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    ENVIRONMENT=production \
    PORT=8000

# System packages required by Prophet + scikit-learn
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        libpq-dev \
        libgomp1 \
        gcc \
        g++ \
        wget \
        ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Create non-root user
RUN groupadd -g 1001 aura && \
    useradd -u 1001 -g aura -s /bin/bash -m aura

WORKDIR /app

# Install Python dependencies
COPY requirements.txt .
RUN pip install --upgrade pip setuptools wheel && \
    pip install -r requirements.txt

# Copy application source (no scripts/ folder in this service)
COPY --chown=aura:aura app/ ./app/

# Create directories for model artifacts
RUN mkdir -p /app/models/artifacts/prophet /app/data/price_history && \
    chown -R aura:aura /app/models /app/data

USER aura

EXPOSE 8000

# Healthcheck: probe /health every 30s
HEALTHCHECK --interval=30s --timeout=10s --start-period=120s --retries=3 \
    CMD wget --quiet --tries=1 --spider http://localhost:8000/health || exit 1

# Use uvicorn directly — Gunicorn worker-class flags don't apply here
CMD ["uvicorn", "app.main:app", \
     "--host", "0.0.0.0", \
     "--port", "8000", \
     "--workers", "4", \
     "--log-level", "info"]
