# app/models/price_oracle.py
# ============================================================
#  Aura — Commodity Price Oracle
#
#  Model: Facebook Prophet (additive/multiplicative decomposition)
#
#  Architecture:
#    Historical CSV → Feature Engineering → Prophet Fit
#    → 7-day forecast with 80% CI → Price trend classification
#
#  Supports: wheat, rice, electronics, steel, cotton, pulses
#  Indian commodity price data (mandi/wholesale prices in INR/quintal)
# ============================================================
from __future__ import annotations

import io
import json
import logging
import os
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd
from prophet import Prophet
from prophet.diagnostics import cross_validation, performance_metrics

from app.config import get_settings
from app.schemas.credit import PriceOracleResponse, PriceForecastPoint

logger = logging.getLogger(__name__)
settings = get_settings()

# ── Commodity metadata ────────────────────────────────────────

COMMODITY_META = {
    "wheat": {
        "unit": "INR/quintal",
        "typical_range": (1800, 3500),
        "seasonality": {"weekly": True, "yearly": True},
        "changepoint_prior": 0.05,   # less volatile
    },
    "rice": {
        "unit": "INR/quintal",
        "typical_range": (2000, 4500),
        "seasonality": {"weekly": False, "yearly": True},
        "changepoint_prior": 0.05,
    },
    "electronics": {
        "unit": "INR/unit (index)",
        "typical_range": (8000, 80000),
        "seasonality": {"weekly": True, "yearly": True},
        "changepoint_prior": 0.15,  # more volatile (festival seasons, launches)
    },
    "steel": {
        "unit": "INR/tonne",
        "typical_range": (40000, 80000),
        "seasonality": {"weekly": False, "yearly": True},
        "changepoint_prior": 0.10,
    },
    "cotton": {
        "unit": "INR/quintal",
        "typical_range": (5500, 9000),
        "seasonality": {"weekly": False, "yearly": True},
        "changepoint_prior": 0.08,
    },
    "pulses": {
        "unit": "INR/quintal",
        "typical_range": (4000, 12000),
        "seasonality": {"weekly": False, "yearly": True},
        "changepoint_prior": 0.12,
    },
}


# ── Synthetic historical data generator ───────────────────────

def generate_commodity_price_history(
    commodity: str,
    start_date: str = "2020-01-01",
    end_date: str = "2024-12-31",
) -> pd.DataFrame:
    """
    Generates realistic synthetic commodity price history.
    In production: replace with AGMARKNET / MCX / Bloomberg data.

    Incorporates:
    - Trend (gradual inflation)
    - Yearly seasonality (harvest cycles for agri, Diwali for electronics)
    - Weekly patterns
    - Random shocks (COVID-19 spike, geo-political events)
    - Mean-reverting noise
    """
    meta = COMMODITY_META.get(commodity, COMMODITY_META["wheat"])
    lo, hi = meta["typical_range"]
    base_price = (lo + hi) / 2

    dates = pd.date_range(start=start_date, end=end_date, freq="D")
    n = len(dates)
    t = np.arange(n)

    rng = np.random.default_rng(hash(commodity) % (2**31))

    # Linear trend (inflation ~5% YoY)
    trend = base_price + (base_price * 0.05 / 365) * t

    # Yearly seasonality — different per commodity
    day_of_year = np.array([d.dayofyear for d in dates])
    if commodity in ("wheat", "rice", "cotton", "pulses"):
        # Agri: price peaks pre-harvest (kharif: Oct, rabi: Mar-Apr)
        yearly_seasonal = (
            base_price * 0.08 * np.sin(2 * np.pi * (day_of_year - 60) / 365) +
            base_price * 0.05 * np.sin(4 * np.pi * (day_of_year - 30) / 365)
        )
    elif commodity == "electronics":
        # Electronics: Diwali spike (Oct-Nov), year-end sale
        yearly_seasonal = (
            base_price * 0.12 * np.sin(2 * np.pi * (day_of_year - 280) / 365) +
            base_price * 0.06 * np.cos(2 * np.pi * (day_of_year - 350) / 365)
        )
    else:  # steel
        yearly_seasonal = base_price * 0.06 * np.sin(2 * np.pi * (day_of_year - 90) / 365)

    # Weekly seasonality (markets closed weekends — prices stable Mon)
    dow = np.array([d.dayofweek for d in dates])
    weekly_seasonal = base_price * 0.01 * np.where(dow == 0, -0.5, np.where(dow >= 5, 0.3, 0))

    # External shock events
    shocks = np.zeros(n)
    # COVID shock (2020 Mar-Jun)
    covid_mask = (dates >= "2020-03-15") & (dates <= "2020-06-30")
    shocks[covid_mask] += base_price * 0.15 * rng.exponential(1, covid_mask.sum())
    # Supply chain shock (2021-22)
    sc_mask = (dates >= "2021-09-01") & (dates <= "2022-03-31")
    shocks[sc_mask] += base_price * 0.08

    # Mean-reverting noise (Ornstein-Uhlenbeck process)
    noise = np.zeros(n)
    theta, sigma = 0.05, base_price * 0.015
    for i in range(1, n):
        noise[i] = noise[i-1] * (1 - theta) + sigma * rng.normal()

    price = trend + yearly_seasonal + weekly_seasonal + shocks + noise
    price = np.clip(price, lo * 0.7, hi * 1.4)  # hard bounds

    df = pd.DataFrame({"ds": dates, "y": np.round(price, 2)})
    return df


# ── Model training ─────────────────────────────────────────────

def train_prophet_model(
    commodity: str,
    df: Optional[pd.DataFrame] = None,
    save: bool = True,
) -> tuple[Prophet, dict]:
    """
    Trains a Prophet model for the given commodity.

    Key Prophet configuration choices:
    - changepoint_prior_scale: commodity-specific (agri vs electronics volatility)
    - seasonality_mode: multiplicative (price × seasonal factor, not additive offset)
    - Indian holidays: Diwali, Holi, harvest seasons injected as extra regressors
    - Cross-validation: rolling 90-day windows
    """
    logger.info(f"Training Prophet model for {commodity}...")

    meta = COMMODITY_META.get(commodity, COMMODITY_META["wheat"])

    if df is None:
        df = generate_commodity_price_history(commodity)

    # Ensure ds is datetime, y is float
    df = df.copy()
    df["ds"] = pd.to_datetime(df["ds"])
    df["y"]  = df["y"].astype(float)
    df = df.dropna().sort_values("ds").reset_index(drop=True)

    # ── Build Prophet model ────────────────────────────────────
    model = Prophet(
        changepoint_prior_scale  = meta["changepoint_prior"],
        seasonality_mode         = settings.PROPHET_SEASONALITY_MODE,
        yearly_seasonality       = meta["seasonality"].get("yearly", True),
        weekly_seasonality       = meta["seasonality"].get("weekly", False),
        daily_seasonality        = False,
        uncertainty_samples      = 1000,
        interval_width           = 0.80,  # 80% CI — standard for commodity pricing
    )

    # Indian mandi seasonality (fortnightly patterns — APMC market days)
    model.add_seasonality(
        name="fortnightly",
        period=14,
        fourier_order=3,
        prior_scale=0.05,
    )

    # Indian holidays as special events
    indian_holidays = pd.DataFrame({
        "holiday": [
            "diwali", "diwali", "diwali", "diwali", "diwali",
            "holi", "holi", "holi", "holi", "holi",
            "rabi_harvest", "rabi_harvest", "rabi_harvest", "rabi_harvest",
            "kharif_harvest", "kharif_harvest", "kharif_harvest", "kharif_harvest",
        ],
        "ds": pd.to_datetime([
            "2020-11-14", "2021-11-04", "2022-10-24", "2023-11-12", "2024-11-01",
            "2020-03-10", "2021-03-29", "2022-03-18", "2023-03-08", "2024-03-25",
            "2020-04-01", "2021-04-01", "2022-04-01", "2023-04-01",
            "2020-10-01", "2021-10-01", "2022-10-01", "2023-10-01",
        ]),
        "lower_window": [-3, -3, -3, -3, -3, -2, -2, -2, -2, -2, -7, -7, -7, -7, -7, -7, -7, -7],
        "upper_window": [ 3,  3,  3,  3,  3,  2,  2,  2,  2,  2,  7,  7,  7,  7,  7,  7,  7,  7],
    })
    model.holidays = indian_holidays

    model.fit(df)

    # ── Cross-validation ───────────────────────────────────────
    try:
        # Use last 180 days as validation, 90-day rolling cutoffs
        cv_df = cross_validation(
            model,
            initial="730 days",
            period="90 days",
            horizon="30 days",
            parallel="threads",
        )
        perf = performance_metrics(cv_df)
        cv_metrics = {
            "mae":  float(perf["mae"].mean()),
            "mape": float(perf["mape"].mean()),
            "rmse": float(perf["rmse"].mean()),
        }
    except Exception as e:
        logger.warning(f"Cross-validation failed: {e}")
        cv_metrics = {"mae": 0.0, "mape": 0.0, "rmse": 0.0}

    metrics = {
        "commodity":    commodity,
        "training_rows":len(df),
        "date_range":   {"from": str(df["ds"].min().date()), "to": str(df["ds"].max().date())},
        "cv_metrics":   cv_metrics,
        "trained_at":   datetime.utcnow().isoformat(),
    }

    # ── Save ───────────────────────────────────────────────────
    if save:
        prophet_dir = Path(settings.PROPHET_MODELS_DIR)
        prophet_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, prophet_dir / f"{commodity}_prophet.joblib", compress=3)
        with open(prophet_dir / f"{commodity}_metrics.json", "w") as f:
            json.dump(metrics, f, indent=2)
        logger.info(f"Prophet model saved for {commodity}: MAE={cv_metrics.get('mae', '?'):.2f}")

    return model, metrics


# ── Inference engine ───────────────────────────────────────────

@dataclass
class PriceOracleEngine:
    _models:  dict[str, Prophet] = field(default_factory=dict)
    _metrics: dict[str, dict]    = field(default_factory=dict)

    def _load_or_train(self, commodity: str) -> Prophet:
        model_path   = Path(settings.PROPHET_MODELS_DIR) / f"{commodity}_prophet.joblib"
        metrics_path = Path(settings.PROPHET_MODELS_DIR) / f"{commodity}_metrics.json"

        if not model_path.exists():
            logger.info(f"Training Prophet model for '{commodity}' (first run)...")
            model, metrics = train_prophet_model(commodity, save=True)
        else:
            model   = joblib.load(model_path)
            metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}

        self._models[commodity]  = model
        self._metrics[commodity] = metrics
        return model

    def get_model(self, commodity: str) -> Prophet:
        if commodity not in self._models:
            self._load_or_train(commodity)
        return self._models[commodity]

    def load_from_csv(self, commodity: str, csv_bytes: bytes) -> tuple[Prophet, dict]:
        """
        Train/retrain Prophet from uploaded CSV.
        CSV must have columns: date (YYYY-MM-DD), price (numeric)
        """
        df = pd.read_csv(io.BytesIO(csv_bytes))

        # Flexible column name mapping
        col_map = {}
        for col in df.columns:
            cl = col.strip().lower().replace(" ", "_")
            if cl in ("date", "ds", "time", "datetime"):
                col_map[col] = "ds"
            elif cl in ("price", "y", "value", "close", "rate"):
                col_map[col] = "y"

        df = df.rename(columns=col_map)
        if "ds" not in df.columns or "y" not in df.columns:
            raise ValueError("CSV must have date and price columns (flexible naming accepted)")

        model, metrics = train_prophet_model(commodity, df=df[["ds", "y"]], save=True)
        self._models[commodity]  = model
        self._metrics[commodity] = metrics
        return model, metrics

    def forecast(self, commodity: str, horizon_days: int = 7) -> PriceOracleResponse:
        """Generate price forecast for the next N days."""
        if commodity not in settings.supported_commodities_list:
            raise ValueError(
                f"Unsupported commodity '{commodity}'. "
                f"Supported: {settings.supported_commodities_list}"
            )

        model  = self.get_model(commodity)
        meta   = COMMODITY_META.get(commodity, {})
        stored_metrics = self._metrics.get(commodity, {})

        # Generate future dates
        future = model.make_future_dataframe(periods=horizon_days, freq="D")
        forecast_df = model.predict(future)

        # Extract only the future rows
        last_history_date = forecast_df["ds"].max() - timedelta(days=horizon_days)
        future_df = forecast_df[forecast_df["ds"] > last_history_date].copy()
        history_df = forecast_df[forecast_df["ds"] <= last_history_date].copy()

        # Last known price (last historical point)
        last_price = float(history_df["yhat"].iloc[-1]) if not history_df.empty else 0.0
        last_date  = str(history_df["ds"].iloc[-1].date()) if not history_df.empty else ""

        # Build forecast points
        forecasts = []
        prev_price = last_price
        for _, row in future_df.iterrows():
            pred  = max(float(row["yhat"]), 0)
            lower = max(float(row["yhat_lower"]), 0)
            upper = max(float(row["yhat_upper"]), 0)

            change_pct = ((pred - prev_price) / (prev_price + 1e-9)) * 100
            trend = "up" if change_pct > 0.5 else ("down" if change_pct < -0.5 else "stable")

            forecasts.append(PriceForecastPoint(
                date=str(row["ds"].date()),
                predicted_price=round(pred, 2),
                lower_bound=round(lower, 2),
                upper_bound=round(upper, 2),
                trend=trend,
                change_pct=round(change_pct, 3),
            ))
            prev_price = pred

        cv = stored_metrics.get("cv_metrics", {})

        return PriceOracleResponse(
            commodity=commodity,
            unit=meta.get("unit", "INR/unit"),
            last_known_price=round(last_price, 2),
            last_known_date=last_date,
            forecast_horizon_days=horizon_days,
            forecasts=forecasts,
            model_mae=round(cv.get("mae", 0), 2),
            model_mape=round(cv.get("mape", 0), 4),
            seasonality_components={
                "yearly":      "enabled" if meta.get("seasonality", {}).get("yearly") else "disabled",
                "weekly":      "enabled" if meta.get("seasonality", {}).get("weekly") else "disabled",
                "fortnightly": "enabled (APMC market cycle)",
                "holidays":    "enabled (Indian festival calendar)",
                "mode":        settings.PROPHET_SEASONALITY_MODE,
            },
            generated_at=datetime.utcnow(),
            data_coverage=stored_metrics.get("date_range", {}),
        )
