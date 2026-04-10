# app/routers/price_oracle.py
# ============================================================
#  Aura — Price Oracle API Router
# ============================================================
from __future__ import annotations

import logging
from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile, status

from app.middleware.security import rate_limit
from app.schemas.credit import PriceOracleRequest, PriceOracleResponse, ErrorResponse
from app.services.model_registry import get_registry
from app.config import get_settings

logger   = logging.getLogger(__name__)
settings = get_settings()

router = APIRouter(
    prefix="/api/v1/prices",
    tags=["Commodity Price Oracle"],
    dependencies=[Depends(rate_limit)],
)


@router.post(
    "/forecast",
    response_model=PriceOracleResponse,
    status_code=status.HTTP_200_OK,
    summary="Predict commodity price for next N days",
    description="""
    Uses a trained **Facebook Prophet** model to forecast commodity prices
    for the next 1–30 days.

    Incorporates:
    - Indian harvest seasonality (kharif/rabi cycles)
    - Festival demand spikes (Diwali, Holi)
    - Fortnightly APMC mandi market patterns
    - Trend changepoints (supply chain shocks, policy changes)

    Returns per-day predicted price with 80% confidence intervals
    and trend direction classification.
    """,
)
async def forecast_price(
    request: Request,
    payload: PriceOracleRequest,
) -> PriceOracleResponse:
    registry = get_registry()

    if not registry.price_oracle:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Price oracle not available.",
        )

    try:
        result = registry.price_oracle.forecast(
            commodity=payload.commodity.lower().strip(),
            horizon_days=payload.horizon_days,
        )
        logger.info(
            "Price forecast generated",
            extra={
                "commodity":    payload.commodity,
                "horizon_days": payload.horizon_days,
                "request_id":   getattr(request.state, "request_id", ""),
            },
        )
        return result
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))
    except Exception as e:
        logger.exception(f"Price forecast failed for {payload.commodity}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post(
    "/upload-history",
    status_code=status.HTTP_200_OK,
    summary="Upload historical price CSV to retrain the Oracle",
    description="""
    Upload a CSV file with commodity price history to retrain the Prophet model.

    **CSV format:** Flexible — accepts common column names:
    - Date column: `date`, `ds`, `time`, `datetime`
    - Price column: `price`, `y`, `value`, `close`, `rate`

    Minimum 365 rows recommended for good seasonal decomposition.
    """,
)
async def upload_price_history(
    commodity: str = Form(..., description="Commodity name"),
    file: UploadFile = File(..., description="CSV file with date and price columns"),
) -> dict:
    registry = get_registry()

    if not registry.price_oracle:
        raise HTTPException(status_code=503, detail="Price oracle not available.")

    commodity = commodity.lower().strip()
    if commodity not in settings.supported_commodities_list:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported commodity. Supported: {settings.supported_commodities_list}",
        )

    if not file.filename.endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only CSV files accepted.")

    # Max 50MB
    content = await file.read()
    if len(content) > 50 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="File too large. Maximum 50MB.")

    try:
        _, metrics = registry.price_oracle.load_from_csv(commodity, content)
        return {
            "success":   True,
            "commodity": commodity,
            "message":   f"Prophet model retrained for {commodity}",
            "metrics":   metrics,
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.exception(f"CSV upload retraining failed for {commodity}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get(
    "/commodities",
    summary="List supported commodities",
)
async def list_commodities() -> dict:
    from app.models.price_oracle import COMMODITY_META
    return {
        "supported_commodities": [
            {
                "name":           c,
                "unit":           COMMODITY_META[c]["unit"],
                "typical_range":  COMMODITY_META[c]["typical_range"],
                "seasonality":    COMMODITY_META[c]["seasonality"],
            }
            for c in settings.supported_commodities_list
            if c in COMMODITY_META
        ]
    }
