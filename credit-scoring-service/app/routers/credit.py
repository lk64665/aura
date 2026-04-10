# app/routers/credit.py
# ============================================================
#  Aura — Credit Scoring API Router
# ============================================================
from __future__ import annotations

import logging
from fastapi import APIRouter, Depends, HTTPException, Request, status

from app.middleware.security import rate_limit
from app.schemas.credit import VendorCreditRequest, VendorCreditResponse, ErrorResponse
from app.services.model_registry import get_registry

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/api/v1/credit",
    tags=["Alternative Credit Scoring"],
    dependencies=[Depends(rate_limit)],
)


@router.post(
    "/score",
    response_model=VendorCreditResponse,
    status_code=status.HTTP_200_OK,
    summary="Compute alternative credit score for an MSME vendor",
    description="""
    Ingests transaction velocity, GST filing consistency, and inventory turnover
    metrics to predict the vendor's **Working Capital Limit** using a trained
    Random Forest Regressor.

    Returns:
    - Predicted WC Limit (INR) with 95% confidence interval
    - Aura Credit Score (300–900 scale)
    - Risk band (AAA → D) with applicable interest spread
    - Top 5 positive and negative factors (explainability)
    - Actionable credit improvement recommendation
    """,
    responses={
        422: {"model": ErrorResponse, "description": "Validation error"},
        429: {"description": "Rate limit exceeded"},
        503: {"description": "Model not available"},
    },
)
async def score_vendor(
    request: Request,
    payload: VendorCreditRequest,
) -> VendorCreditResponse:
    registry = get_registry()

    if not registry.credit_engine:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Credit scoring model is not available. Please retry shortly.",
        )

    try:
        result = registry.credit_engine.predict(payload)
        logger.info(
            "Credit score computed",
            extra={
                "vendor_id":  payload.vendor_id,
                "score":      result.credit_score,
                "band":       result.risk_band.band,
                "wc_limit":   result.predicted_working_capital_limit_inr,
                "request_id": getattr(request.state, "request_id", ""),
            },
        )
        return result
    except Exception as e:
        logger.exception(f"Credit scoring failed for vendor {payload.vendor_id}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Scoring error: {str(e)}",
        )


@router.get(
    "/model/info",
    summary="Get credit model metadata and performance metrics",
)
async def get_model_info() -> dict:
    registry = get_registry()
    if not registry.credit_engine:
        raise HTTPException(status_code=503, detail="Model not loaded")

    import json
    from pathlib import Path
    from app.config import get_settings
    settings = get_settings()

    metrics_path = Path(settings.MODEL_DIR) / "credit_model_metrics.json"
    metrics = {}
    if metrics_path.exists():
        metrics = json.loads(metrics_path.read_text())

    return {
        "model_version":  registry.credit_engine.__class__.__name__,
        "features":       registry.credit_engine.feature_names,
        "feature_count":  len(registry.credit_engine.feature_names),
        "performance":    metrics,
        "score_range":    {"min": 300, "max": 900},
        "risk_bands":     ["AAA", "AA", "A", "BBB", "BB", "B", "CCC", "D"],
    }
