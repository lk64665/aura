# ============================================================
#  Aura — AI Assistant Service Dockerfile
#  Python 3.11 | FastAPI | LangChain | Non-root | Single stage
# ============================================================

FROM python:3.11-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONFAULTHANDLER=1 \
    PIP_NO_CACHE_DIR=1 \
    ENVIRONMENT=production \
    PORT=9000

# System deps for LangChain / PyPDF
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        gcc \
        libgomp1 \
        wget \
        ca-certificates \
        poppler-utils \
    && rm -rf /var/lib/apt/lists/*

# Create non-root user
RUN groupadd -g 1001 aura && useradd -u 1001 -g aura -m aura

WORKDIR /app

# Install Python dependencies
COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

# Copy application source
COPY --chown=aura:aura app/ ./app/

# Create data directory
RUN mkdir -p /app/data/pdfs && chown -R aura:aura /app/data

USER aura

EXPOSE 9000

HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD wget --quiet --tries=1 --spider http://localhost:9000/health || exit 1

CMD ["uvicorn", "app.main:app", \
     "--host", "0.0.0.0", \
     "--port", "9000", \
     "--workers", "2", \
     "--log-level", "info"]
