# app/schemas/credit.py
# ============================================================
#  Aura — Request / Response Schemas
# ============================================================
from __future__ import annotations
from datetime import datetime
from typing import Literal, Optional
from pydantic import BaseModel, Field, field_validator, model_validator
import re


# ── Credit Score Schemas ──────────────────────────────────────

class TransactionVelocityFeatures(BaseModel):
    """Rolling transaction metrics for the vendor."""
    avg_monthly_txn_count: float = Field(
        ..., ge=0, description="Average number of transactions per month (last 12m)"
    )
    avg_monthly_txn_value_inr: float = Field(
        ..., ge=0, description="Average monthly transaction value in INR"
    )
    txn_count_growth_rate: float = Field(
        ..., ge=-1.0, le=10.0,
        description="YoY transaction count growth rate (-1=100% decline, 10=1000% growth)"
    )
    max_single_txn_inr: float = Field(
        ..., ge=0, description="Largest single transaction in last 12 months"
    )
    unique_buyers_count: int = Field(
        ..., ge=0, description="Number of unique buyers in last 12 months"
    )
    payment_default_rate: float = Field(
        ..., ge=0.0, le=1.0,
        description="Fraction of transactions with payment default (0=no defaults)"
    )
    avg_payment_delay_days: float = Field(
        ..., ge=0, description="Average payment delay in days"
    )


class GSTFilingFeatures(BaseModel):
    """GST compliance metrics derived from GSTN portal data."""
    filing_consistency_score: float = Field(
        ..., ge=0.0, le=1.0,
        description="Fraction of returns filed on time in last 24 months"
    )
    gstr1_filed_count: int = Field(
        ..., ge=0, le=24, description="GSTR-1 filings in last 24 months"
    )
    gstr3b_filed_count: int = Field(
        ..., ge=0, le=24, description="GSTR-3B filings in last 24 months"
    )
    avg_gst_liability_inr: float = Field(
        ..., ge=0, description="Average monthly GST liability in INR"
    )
    itc_utilisation_rate: float = Field(
        ..., ge=0.0, le=1.0,
        description="ITC utilised vs ITC available (0.8 = healthy)"
    )
    nil_return_rate: float = Field(
        ..., ge=0.0, le=1.0,
        description="Fraction of months with nil returns (high = risky)"
    )
    has_gst_demand_notice: bool = Field(
        False, description="Whether vendor has an active GST demand notice"
    )


class InventoryTurnoverFeatures(BaseModel):
    """Inventory and working capital efficiency metrics."""
    inventory_turnover_ratio: float = Field(
        ..., ge=0, description="COGS / Avg Inventory (higher = faster-moving goods)"
    )
    days_inventory_outstanding: float = Field(
        ..., ge=0, description="Average days inventory is held before sale"
    )
    days_sales_outstanding: float = Field(
        ..., ge=0, description="Average days to collect receivables"
    )
    days_payable_outstanding: float = Field(
        ..., ge=0, description="Average days to pay suppliers"
    )
    current_ratio: float = Field(
        ..., ge=0, description="Current assets / Current liabilities"
    )
    quick_ratio: float = Field(
        ..., ge=0, description="(Current assets - Inventory) / Current liabilities"
    )
    gross_margin: float = Field(
        ..., ge=-1.0, le=1.0, description="Gross profit margin"
    )


class VendorCreditRequest(BaseModel):
    """Full vendor credit scoring request."""
    vendor_id: str = Field(
        ..., min_length=1, max_length=64,
        description="Unique vendor / MSME identifier"
    )
    gstin: str = Field(
        ..., description="15-character GSTIN of the vendor"
    )
    business_vintage_years: float = Field(
        ..., ge=0, le=100,
        description="Years since business registration"
    )
    industry_sector: Literal[
        "agriculture", "manufacturing", "wholesale_trade", "retail_trade",
        "services", "construction", "textiles", "electronics", "pharma", "food_processing"
    ]
    transaction_features: TransactionVelocityFeatures
    gst_features: GSTFilingFeatures
    inventory_features: InventoryTurnoverFeatures

    @field_validator("gstin")
    @classmethod
    def validate_gstin(cls, v: str) -> str:
        pattern = r"^[0-9]{2}[A-Z]{5}[0-9]{4}[A-Z]{1}[1-9A-Z]{1}Z[0-9A-Z]{1}$"
        if not re.match(pattern, v.upper()):
            raise ValueError("Invalid GSTIN format")
        return v.upper()


class RiskBand(BaseModel):
    band: Literal["AAA", "AA", "A", "BBB", "BB", "B", "CCC", "D"]
    description: str
    interest_rate_bps: int  # basis points above base rate


class FeatureImportance(BaseModel):
    feature: str
    importance: float
    direction: Literal["positive", "negative", "neutral"]
    description: str


class VendorCreditResponse(BaseModel):
    """Credit score response — full explainability included."""
    vendor_id: str
    gstin: str
    predicted_working_capital_limit_inr: float
    credit_score: int = Field(..., ge=300, le=900, description="Aura credit score (300–900)")
    risk_band: RiskBand
    confidence_interval: dict[str, float] = Field(
        description="95% CI: {lower, upper} of predicted WC limit"
    )
    top_positive_factors: list[FeatureImportance]
    top_negative_factors: list[FeatureImportance]
    model_version: str
    scored_at: datetime
    recommendation: str


# ── Price Oracle Schemas ──────────────────────────────────────

class PriceForecastPoint(BaseModel):
    date: str
    predicted_price: float
    lower_bound: float  # 80% CI
    upper_bound: float  # 80% CI
    trend: Literal["up", "down", "stable"]
    change_pct: float


class PriceOracleResponse(BaseModel):
    commodity: str
    unit: str
    base_currency: str = "INR"
    last_known_price: float
    last_known_date: str
    forecast_horizon_days: int
    forecasts: list[PriceForecastPoint]
    model_mae: float = Field(description="Mean Absolute Error on validation set")
    model_mape: float = Field(description="Mean Absolute Percentage Error")
    seasonality_components: dict[str, str]
    generated_at: datetime
    data_coverage: dict[str, str] = Field(description="Training data date range")


class PriceOracleRequest(BaseModel):
    commodity: str = Field(..., description="Commodity name (e.g. wheat, electronics)")
    horizon_days: int = Field(7, ge=1, le=30, description="Forecast horizon (max 30 days)")
    include_components: bool = Field(False, description="Include trend/seasonality decomposition")


# ── Health / Common ───────────────────────────────────────────

class HealthResponse(BaseModel):
    status: Literal["ok", "degraded", "down"]
    service: str
    version: str
    models_loaded: dict[str, bool]
    uptime_seconds: float
    environment: str


class ErrorResponse(BaseModel):
    error: str
    detail: str | None = None
    request_id: str | None = None
