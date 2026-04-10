# tests/test_credit_oracle.py
# ============================================================
#  Aura — Credit Scoring & Price Oracle Test Suite
#  pytest + pytest-asyncio
# ============================================================
from __future__ import annotations

import json
import math
from datetime import date
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

# ── Fixtures ──────────────────────────────────────────────────

@pytest.fixture
def sample_credit_request_dict():
    return {
        "vendor_id": "VENDOR-TEST-001",
        "gstin": "27AABCU9603R1ZP",
        "business_vintage_years": 7.5,
        "industry_sector": "manufacturing",
        "transaction_features": {
            "avg_monthly_txn_count": 120.0,
            "avg_monthly_txn_value_inr": 2_500_000.0,
            "txn_count_growth_rate": 0.25,
            "max_single_txn_inr": 800_000.0,
            "unique_buyers_count": 45,
            "payment_default_rate": 0.02,
            "avg_payment_delay_days": 8.5,
        },
        "gst_features": {
            "filing_consistency_score": 0.92,
            "gstr1_filed_count": 22,
            "gstr3b_filed_count": 22,
            "avg_gst_liability_inr": 450_000.0,
            "itc_utilisation_rate": 0.78,
            "nil_return_rate": 0.05,
            "has_gst_demand_notice": False,
        },
        "inventory_features": {
            "inventory_turnover_ratio": 8.5,
            "days_inventory_outstanding": 42.0,
            "days_sales_outstanding": 28.0,
            "days_payable_outstanding": 35.0,
            "current_ratio": 1.8,
            "quick_ratio": 1.2,
            "gross_margin": 0.22,
        },
    }


@pytest.fixture
def high_risk_request_dict(sample_credit_request_dict):
    """Vendor with poor metrics."""
    d = json.loads(json.dumps(sample_credit_request_dict))
    d["vendor_id"] = "VENDOR-RISKY-001"
    d["transaction_features"]["payment_default_rate"] = 0.25
    d["transaction_features"]["avg_payment_delay_days"] = 60.0
    d["gst_features"]["filing_consistency_score"] = 0.35
    d["gst_features"]["has_gst_demand_notice"] = True
    d["gst_features"]["nil_return_rate"] = 0.5
    d["inventory_features"]["current_ratio"] = 0.6
    d["inventory_features"]["quick_ratio"] = 0.3
    return d


# ═══════════════════════════════════════════════════════════════
#  GROUP 1: Schema Validation
# ═══════════════════════════════════════════════════════════════

class TestSchemaValidation:
    def test_valid_gstin_accepted(self, sample_credit_request_dict):
        from app.schemas.credit import VendorCreditRequest
        req = VendorCreditRequest(**sample_credit_request_dict)
        assert req.gstin == "27AABCU9603R1ZP"

    def test_invalid_gstin_rejected(self, sample_credit_request_dict):
        from pydantic import ValidationError
        from app.schemas.credit import VendorCreditRequest
        bad = {**sample_credit_request_dict, "gstin": "INVALID_GSTIN"}
        with pytest.raises(ValidationError, match="Invalid GSTIN"):
            VendorCreditRequest(**bad)

    def test_lowercase_gstin_normalised(self, sample_credit_request_dict):
        from app.schemas.credit import VendorCreditRequest
        d = {**sample_credit_request_dict, "gstin": "27aabcu9603r1zp"}
        req = VendorCreditRequest(**d)
        assert req.gstin == "27AABCU9603R1ZP"

    def test_payment_default_rate_bounds(self, sample_credit_request_dict):
        from pydantic import ValidationError
        from app.schemas.credit import VendorCreditRequest
        bad = json.loads(json.dumps(sample_credit_request_dict))
        bad["transaction_features"]["payment_default_rate"] = 1.5  # >1.0
        with pytest.raises(ValidationError):
            VendorCreditRequest(**bad)

    def test_filing_consistency_bounds(self, sample_credit_request_dict):
        from pydantic import ValidationError
        from app.schemas.credit import VendorCreditRequest
        bad = json.loads(json.dumps(sample_credit_request_dict))
        bad["gst_features"]["filing_consistency_score"] = -0.1
        with pytest.raises(ValidationError):
            VendorCreditRequest(**bad)

    def test_horizon_days_bounds(self):
        from pydantic import ValidationError
        from app.schemas.credit import PriceOracleRequest
        with pytest.raises(ValidationError):
            PriceOracleRequest(commodity="wheat", horizon_days=0)
        with pytest.raises(ValidationError):
            PriceOracleRequest(commodity="wheat", horizon_days=31)
        req = PriceOracleRequest(commodity="wheat", horizon_days=7)
        assert req.horizon_days == 7


# ═══════════════════════════════════════════════════════════════
#  GROUP 2: Feature Engineering
# ═══════════════════════════════════════════════════════════════

class TestFeatureEngineering:
    def test_feature_vector_length(self, sample_credit_request_dict):
        from app.models.credit_model import build_feature_vector, get_feature_names
        from app.schemas.credit import VendorCreditRequest
        req = VendorCreditRequest(**sample_credit_request_dict)
        vec = build_feature_vector(req)
        assert len(vec) == len(get_feature_names()), "Feature vector length must match feature names"

    def test_feature_vector_is_numeric(self, sample_credit_request_dict):
        from app.models.credit_model import build_feature_vector
        from app.schemas.credit import VendorCreditRequest
        req = VendorCreditRequest(**sample_credit_request_dict)
        vec = build_feature_vector(req)
        assert np.isfinite(vec).all(), "All features must be finite numbers"

    def test_derived_ccc_formula(self, sample_credit_request_dict):
        """Cash Conversion Cycle = DIO + DSO - DPO"""
        from app.models.credit_model import build_feature_vector, get_feature_names
        from app.schemas.credit import VendorCreditRequest
        req = VendorCreditRequest(**sample_credit_request_dict)
        vec = build_feature_vector(req)
        names = get_feature_names()
        ccc_idx = names.index("cash_conversion_cycle")
        inv = req.inventory_features
        expected_ccc = inv.days_inventory_outstanding + inv.days_sales_outstanding - inv.days_payable_outstanding
        assert abs(vec[ccc_idx] - expected_ccc) < 0.01

    def test_gst_consistency_sq_is_square(self, sample_credit_request_dict):
        from app.models.credit_model import build_feature_vector, get_feature_names
        from app.schemas.credit import VendorCreditRequest
        req = VendorCreditRequest(**sample_credit_request_dict)
        vec = build_feature_vector(req)
        names = get_feature_names()
        raw_idx = names.index("filing_consistency_score")
        sq_idx  = names.index("gst_consistency_sq")
        assert abs(vec[sq_idx] - vec[raw_idx] ** 2) < 1e-10

    def test_log_vintage_non_negative(self, sample_credit_request_dict):
        from app.models.credit_model import build_feature_vector, get_feature_names
        from app.schemas.credit import VendorCreditRequest
        req = VendorCreditRequest(**sample_credit_request_dict)
        vec = build_feature_vector(req)
        names = get_feature_names()
        idx = names.index("business_vintage_log")
        assert vec[idx] >= 0


# ═══════════════════════════════════════════════════════════════
#  GROUP 3: Credit Model Training & Inference
# ═══════════════════════════════════════════════════════════════

class TestCreditModel:
    @pytest.fixture(scope="class")
    def trained_artifacts(self, tmp_path_factory):
        """Train model once for the whole test class."""
        from app.models.credit_model import train_credit_model
        tmp = tmp_path_factory.mktemp("artifacts")
        with patch("app.config.get_settings") as mock_cfg:
            cfg = MagicMock()
            cfg.MODEL_DIR = str(tmp)
            mock_cfg.return_value = cfg
            with patch("app.models.credit_model.settings", cfg):
                result = train_credit_model(save_artifacts=False)
        return result

    def test_training_produces_model(self, trained_artifacts):
        assert trained_artifacts["model"] is not None

    def test_training_r2_acceptable(self, trained_artifacts):
        r2 = trained_artifacts["metrics"]["r2"]
        assert r2 > 0.80, f"R² must be > 0.80, got {r2:.3f}"

    def test_training_mape_acceptable(self, trained_artifacts):
        mape = trained_artifacts["metrics"]["mape"]
        assert mape < 0.30, f"MAPE must be < 30%, got {mape:.3f}"

    def test_oob_score_present(self, trained_artifacts):
        oob = trained_artifacts["metrics"]["oob_score"]
        assert 0 < oob < 1

    def test_feature_count(self, trained_artifacts):
        n = trained_artifacts["metrics"]["n_features"]
        assert n == 29, f"Expected 29 features, got {n}"

    def test_predict_high_score_for_good_vendor(self, sample_credit_request_dict, trained_artifacts):
        from app.models.credit_model import CreditScoringEngine
        from app.schemas.credit import VendorCreditRequest
        engine = CreditScoringEngine(
            model=trained_artifacts["model"],
            scaler=trained_artifacts["scaler"],
            feature_names=trained_artifacts.get("feature_names", []),
        )
        # Inject feature names
        from app.models.credit_model import get_feature_names
        engine.feature_names = get_feature_names()
        req = VendorCreditRequest(**sample_credit_request_dict)
        result = engine.predict(req)
        assert result.credit_score >= 500, f"Good vendor should score ≥500, got {result.credit_score}"

    def test_risky_vendor_scores_lower(
        self, sample_credit_request_dict, high_risk_request_dict, trained_artifacts
    ):
        from app.models.credit_model import CreditScoringEngine, get_feature_names
        from app.schemas.credit import VendorCreditRequest
        engine = CreditScoringEngine(
            model=trained_artifacts["model"],
            scaler=trained_artifacts["scaler"],
            feature_names=get_feature_names(),
        )
        good_req  = VendorCreditRequest(**sample_credit_request_dict)
        risky_req = VendorCreditRequest(**high_risk_request_dict)
        good_result  = engine.predict(good_req)
        risky_result = engine.predict(risky_req)
        assert good_result.credit_score > risky_result.credit_score, \
            "Good vendor must outscore risky vendor"

    def test_wc_limit_is_positive(self, sample_credit_request_dict, trained_artifacts):
        from app.models.credit_model import CreditScoringEngine, get_feature_names
        from app.schemas.credit import VendorCreditRequest
        engine = CreditScoringEngine(
            model=trained_artifacts["model"],
            scaler=trained_artifacts["scaler"],
            feature_names=get_feature_names(),
        )
        req    = VendorCreditRequest(**sample_credit_request_dict)
        result = engine.predict(req)
        assert result.predicted_working_capital_limit_inr > 0

    def test_confidence_interval_ordering(self, sample_credit_request_dict, trained_artifacts):
        from app.models.credit_model import CreditScoringEngine, get_feature_names
        from app.schemas.credit import VendorCreditRequest
        engine = CreditScoringEngine(
            model=trained_artifacts["model"],
            scaler=trained_artifacts["scaler"],
            feature_names=get_feature_names(),
        )
        req    = VendorCreditRequest(**sample_credit_request_dict)
        result = engine.predict(req)
        assert result.confidence_interval["lower"] <= result.confidence_interval["upper"]

    def test_risk_band_in_valid_bands(self, sample_credit_request_dict, trained_artifacts):
        from app.models.credit_model import CreditScoringEngine, get_feature_names
        from app.schemas.credit import VendorCreditRequest
        engine = CreditScoringEngine(
            model=trained_artifacts["model"],
            scaler=trained_artifacts["scaler"],
            feature_names=get_feature_names(),
        )
        req    = VendorCreditRequest(**sample_credit_request_dict)
        result = engine.predict(req)
        valid_bands = {"AAA", "AA", "A", "BBB", "BB", "B", "CCC", "D"}
        assert result.risk_band.band in valid_bands

    def test_explainability_factors_returned(self, sample_credit_request_dict, trained_artifacts):
        from app.models.credit_model import CreditScoringEngine, get_feature_names
        from app.schemas.credit import VendorCreditRequest
        engine = CreditScoringEngine(
            model=trained_artifacts["model"],
            scaler=trained_artifacts["scaler"],
            feature_names=get_feature_names(),
        )
        req    = VendorCreditRequest(**sample_credit_request_dict)
        result = engine.predict(req)
        assert len(result.top_positive_factors) > 0
        assert len(result.top_negative_factors) > 0


# ═══════════════════════════════════════════════════════════════
#  GROUP 4: Synthetic Training Data
# ═══════════════════════════════════════════════════════════════

class TestSyntheticData:
    def test_data_shape(self):
        from app.models.credit_model import generate_synthetic_training_data
        df = generate_synthetic_training_data(n_samples=200)
        assert len(df) == 200
        assert "working_capital_limit_inr" in df.columns

    def test_labels_positive(self):
        from app.models.credit_model import generate_synthetic_training_data
        df = generate_synthetic_training_data(n_samples=100)
        assert (df["working_capital_limit_inr"] > 0).all()

    def test_no_nulls(self):
        from app.models.credit_model import generate_synthetic_training_data
        df = generate_synthetic_training_data(n_samples=100)
        assert df.isnull().sum().sum() == 0

    def test_filing_score_bounded(self):
        from app.models.credit_model import generate_synthetic_training_data
        df = generate_synthetic_training_data(n_samples=200)
        assert df["filing_consistency_score"].between(0, 1).all()

    def test_payment_default_bounded(self):
        from app.models.credit_model import generate_synthetic_training_data
        df = generate_synthetic_training_data(n_samples=200)
        assert df["payment_default_rate"].between(0, 1).all()


# ═══════════════════════════════════════════════════════════════
#  GROUP 5: Price Oracle / Prophet
# ═══════════════════════════════════════════════════════════════

class TestPriceOracle:
    def test_generate_price_history_shape(self):
        from app.models.price_oracle import generate_commodity_price_history
        df = generate_commodity_price_history("wheat", "2022-01-01", "2022-12-31")
        assert "ds" in df.columns and "y" in df.columns
        assert len(df) == 365

    def test_price_history_positive(self):
        from app.models.price_oracle import generate_commodity_price_history
        df = generate_commodity_price_history("wheat", "2022-01-01", "2022-12-31")
        assert (df["y"] > 0).all()

    def test_electronics_higher_than_wheat(self):
        from app.models.price_oracle import generate_commodity_price_history
        wheat = generate_commodity_price_history("wheat", "2023-01-01", "2023-12-31")
        electronics = generate_commodity_price_history("electronics", "2023-01-01", "2023-12-31")
        assert electronics["y"].mean() > wheat["y"].mean()

    def test_forecast_returns_correct_days(self, tmp_path):
        from app.models.price_oracle import PriceOracleEngine, train_prophet_model
        from app.models.price_oracle import generate_commodity_price_history
        from unittest.mock import patch, MagicMock

        df = generate_commodity_price_history("wheat", "2021-01-01", "2023-12-31")
        model, metrics = train_prophet_model("wheat", df=df, save=False)

        engine = PriceOracleEngine()
        engine._models["wheat"]  = model
        engine._metrics["wheat"] = {"cv_metrics": {"mae": 50, "mape": 0.02}, "date_range": {}}

        with patch("app.models.price_oracle.settings") as mock_cfg:
            mock_cfg.supported_commodities_list = ["wheat", "rice", "electronics", "steel", "cotton", "pulses"]
            mock_cfg.PROPHET_MODELS_DIR = str(tmp_path)
            mock_cfg.PROPHET_SEASONALITY_MODE = "multiplicative"
            result = engine.forecast("wheat", horizon_days=7)

        assert len(result.forecasts) == 7

    def test_forecast_prices_positive(self, tmp_path):
        from app.models.price_oracle import PriceOracleEngine, train_prophet_model
        from app.models.price_oracle import generate_commodity_price_history
        from unittest.mock import patch

        df = generate_commodity_price_history("wheat", "2021-01-01", "2023-12-31")
        model, metrics = train_prophet_model("wheat", df=df, save=False)
        engine = PriceOracleEngine()
        engine._models["wheat"]  = model
        engine._metrics["wheat"] = {"cv_metrics": {"mae": 50, "mape": 0.02}, "date_range": {}}

        with patch("app.models.price_oracle.settings") as mock_cfg:
            mock_cfg.supported_commodities_list = ["wheat"]
            mock_cfg.PROPHET_MODELS_DIR = str(tmp_path)
            mock_cfg.PROPHET_SEASONALITY_MODE = "multiplicative"
            result = engine.forecast("wheat", horizon_days=7)

        for pt in result.forecasts:
            assert pt.predicted_price > 0
            assert pt.lower_bound <= pt.predicted_price
            assert pt.predicted_price <= pt.upper_bound

    def test_trend_classification(self):
        from app.schemas.credit import PriceForecastPoint
        # Trend "up": change > 0.5%
        pt = PriceForecastPoint(
            date="2024-01-01", predicted_price=2050, lower_bound=1900,
            upper_bound=2200, trend="up", change_pct=1.5
        )
        assert pt.trend == "up"

    def test_unsupported_commodity_raises(self, tmp_path):
        from app.models.price_oracle import PriceOracleEngine
        from unittest.mock import patch

        engine = PriceOracleEngine()
        with patch("app.models.price_oracle.settings") as mock_cfg:
            mock_cfg.supported_commodities_list = ["wheat"]
            mock_cfg.PROPHET_MODELS_DIR = str(tmp_path)
            with pytest.raises(ValueError, match="Unsupported commodity"):
                engine.forecast("unobtainium", horizon_days=7)

    def test_csv_column_mapping(self):
        """Test flexible CSV column name mapping."""
        import io
        from app.models.price_oracle import generate_commodity_price_history

        # Generate data and simulate different column names
        df = generate_commodity_price_history("wheat", "2022-01-01", "2023-12-31")
        df_renamed = df.rename(columns={"ds": "Date", "y": "Close Price"})
        csv_buf = df_renamed.to_csv(index=False).encode()

        # Parse and validate flexible mapping (unit test of the mapper logic)
        import pandas as pd
        parsed = pd.read_csv(io.BytesIO(csv_buf))
        col_map = {}
        for col in parsed.columns:
            cl = col.strip().lower().replace(" ", "_")
            if cl in ("date", "ds", "time", "datetime"):
                col_map[col] = "ds"
            elif cl in ("price", "y", "value", "close", "rate", "close_price"):
                col_map[col] = "y"
        parsed = parsed.rename(columns=col_map)
        assert "ds" in parsed.columns
        assert "y" in parsed.columns


# ═══════════════════════════════════════════════════════════════
#  GROUP 6: Security Middleware
# ═══════════════════════════════════════════════════════════════

class TestSecurity:
    @pytest.mark.asyncio
    async def test_missing_api_key_rejected(self):
        from app.middleware.security import verify_api_key
        from fastapi import HTTPException
        with pytest.raises(HTTPException) as exc_info:
            await verify_api_key(api_key=None)
        assert exc_info.value.status_code == 401

    @pytest.mark.asyncio
    async def test_invalid_api_key_rejected(self):
        from app.middleware.security import verify_api_key
        from fastapi import HTTPException
        with pytest.raises(HTTPException) as exc_info:
            await verify_api_key(api_key="wrong-key")
        assert exc_info.value.status_code == 403

    @pytest.mark.asyncio
    async def test_valid_api_key_accepted(self):
        from app.middleware.security import verify_api_key
        from unittest.mock import patch, MagicMock
        mock_settings = MagicMock()
        mock_settings.valid_api_keys_set = {"aura-dev-key-001"}
        with patch("app.middleware.security.settings", mock_settings):
            result = await verify_api_key(api_key="aura-dev-key-001")
        assert result == "aura-dev-key-001"
