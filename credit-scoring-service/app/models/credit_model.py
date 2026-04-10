# app/models/credit_model.py
# ============================================================
#  Aura — Alternative Credit Scoring Engine
#
#  Model: Random Forest Regressor
#  Target: Working Capital Limit (INR)
#
#  Feature Engineering Pipeline:
#    TransactionVelocity (7 features)
#    + GSTFilingConsistency (7 features)
#    + InventoryTurnover (7 features)
#    + Derived/Interaction (8 features)
#    = 29 total features → RF → WC Limit prediction
#
#  Explainability: Permutation importance + directional
#  impact mapping for each feature.
# ============================================================
from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    r2_score,
)

from app.config import get_settings
from app.schemas.credit import (
    VendorCreditRequest,
    VendorCreditResponse,
    RiskBand,
    FeatureImportance,
)

logger = logging.getLogger(__name__)
settings = get_settings()

# ── Constants ──────────────────────────────────────────────────

MODEL_VERSION = "rf-v1.2.0"

# Risk band thresholds (WC limit in INR, score 300-900)
RISK_BANDS = [
    ("AAA", 700, 900, "Prime — highest creditworthiness",    200),
    ("AA",  650, 700, "High grade — very low risk",          250),
    ("A",   600, 650, "Upper medium grade — low risk",       300),
    ("BBB", 550, 600, "Medium grade — moderate risk",        400),
    ("BB",  500, 550, "Non-investment — speculative",        550),
    ("B",   450, 500, "Highly speculative",                  700),
    ("CCC", 380, 450, "Substantial credit risk",            1000),
    ("D",   300, 380, "Default/near-default",               1500),
]

FEATURE_DESCRIPTIONS = {
    # Transaction
    "avg_monthly_txn_count":      ("Monthly transaction volume",      "positive"),
    "avg_monthly_txn_value_inr":  ("Average monthly revenue",        "positive"),
    "txn_count_growth_rate":      ("Transaction growth momentum",     "positive"),
    "max_single_txn_inr":         ("Largest deal capability",        "positive"),
    "unique_buyers_count":        ("Customer diversification",        "positive"),
    "payment_default_rate":       ("Payment default history",         "negative"),
    "avg_payment_delay_days":     ("Receivables collection speed",    "negative"),
    # GST
    "filing_consistency_score":   ("GST filing regularity",          "positive"),
    "gstr1_filed_count":          ("GSTR-1 compliance count",        "positive"),
    "gstr3b_filed_count":         ("GSTR-3B compliance count",       "positive"),
    "avg_gst_liability_inr":      ("Business tax footprint",         "positive"),
    "itc_utilisation_rate":       ("ITC efficiency",                 "positive"),
    "nil_return_rate":            ("Nil return frequency (risk)",     "negative"),
    "has_gst_demand_notice":      ("GST legal exposure",             "negative"),
    # Inventory
    "inventory_turnover_ratio":   ("Inventory velocity",             "positive"),
    "days_inventory_outstanding": ("Inventory holding period",       "negative"),
    "days_sales_outstanding":     ("Receivables collection speed",   "negative"),
    "days_payable_outstanding":   ("Supplier payment discipline",    "neutral"),
    "current_ratio":              ("Short-term liquidity",           "positive"),
    "quick_ratio":                ("Liquid asset coverage",          "positive"),
    "gross_margin":               ("Profitability buffer",           "positive"),
    # Derived
    "cash_conversion_cycle":      ("Working capital efficiency",     "positive"),
    "gst_revenue_ratio":          ("Revenue formalization ratio",    "positive"),
    "business_vintage_log":       ("Business maturity (log)",        "positive"),
    "txn_diversification_score":  ("Revenue concentration risk",     "positive"),
    "filing_x_turnover":          ("Compliance × Inventory synergy", "positive"),
    "default_x_delay":            ("Compounded payment risk",        "negative"),
    "liquidity_composite":        ("Composite liquidity score",      "positive"),
    "gst_consistency_sq":         ("GST consistency squared",        "positive"),
}


# ── Feature engineering ────────────────────────────────────────

def build_feature_vector(request: VendorCreditRequest) -> np.ndarray:
    """
    Converts a VendorCreditRequest into a flat feature vector.
    Includes raw features + engineered interaction terms.
    """
    tx  = request.transaction_features
    gst = request.gst_features
    inv = request.inventory_features

    # ── Raw features ──────────────────────────────────────────
    raw = [
        # Transaction (7)
        tx.avg_monthly_txn_count,
        tx.avg_monthly_txn_value_inr,
        tx.txn_count_growth_rate,
        tx.max_single_txn_inr,
        float(tx.unique_buyers_count),
        tx.payment_default_rate,
        tx.avg_payment_delay_days,
        # GST (7)
        gst.filing_consistency_score,
        float(gst.gstr1_filed_count),
        float(gst.gstr3b_filed_count),
        gst.avg_gst_liability_inr,
        gst.itc_utilisation_rate,
        gst.nil_return_rate,
        float(gst.has_gst_demand_notice),
        # Inventory (7)
        inv.inventory_turnover_ratio,
        inv.days_inventory_outstanding,
        inv.days_sales_outstanding,
        inv.days_payable_outstanding,
        inv.current_ratio,
        inv.quick_ratio,
        inv.gross_margin,
    ]

    # ── Derived / interaction features (8) ────────────────────
    # Cash Conversion Cycle = DIO + DSO - DPO (lower is better)
    ccc = inv.days_inventory_outstanding + inv.days_sales_outstanding - inv.days_payable_outstanding

    # GST liability as % of monthly revenue (revenue formalisation)
    gst_revenue_ratio = (
        gst.avg_gst_liability_inr / (tx.avg_monthly_txn_value_inr + 1e-9)
    )

    # Log of business vintage (dampens extreme values)
    business_vintage_log = np.log1p(request.business_vintage_years)

    # Buyer diversification (inverse HHI proxy)
    txn_diversification = min(tx.unique_buyers_count / (tx.avg_monthly_txn_count + 1e-9), 1.0)

    # Interaction: GST consistency × inventory turnover
    filing_x_turnover = gst.filing_consistency_score * inv.inventory_turnover_ratio

    # Compound risk: default rate × avg delay
    default_x_delay = tx.payment_default_rate * tx.avg_payment_delay_days

    # Composite liquidity = weighted avg of current + quick ratios
    liquidity_composite = 0.4 * inv.current_ratio + 0.6 * inv.quick_ratio

    # Squared GST consistency (reward near-perfect filers strongly)
    gst_consistency_sq = gst.filing_consistency_score ** 2

    derived = [
        ccc,
        gst_revenue_ratio,
        business_vintage_log,
        txn_diversification,
        filing_x_turnover,
        default_x_delay,
        liquidity_composite,
        gst_consistency_sq,
    ]

    return np.array(raw + derived, dtype=np.float64)


def get_feature_names() -> list[str]:
    return list(FEATURE_DESCRIPTIONS.keys())


# ── Model training (called once, artifacts saved to disk) ─────

def generate_synthetic_training_data(n_samples: int = 5000) -> pd.DataFrame:
    """
    Generates realistic synthetic training data for the RF model.
    In production, replace with historical data from Aura's DB.

    Label generation follows domain rules:
      WC_Limit = f(monthly_revenue, filing_score, inventory_efficiency,
                   liquidity, vintage) × risk_multiplier
    """
    np.random.seed(42)
    rng = np.random.default_rng(42)

    n = n_samples

    # Simulate diverse MSME population
    sector_multipliers = {
        "agriculture": 0.7, "manufacturing": 1.2, "wholesale_trade": 1.4,
        "retail_trade": 0.9, "services": 1.0, "construction": 1.1,
        "textiles": 1.0, "electronics": 1.3, "pharma": 1.5, "food_processing": 1.1,
    }
    sectors = rng.choice(list(sector_multipliers.keys()), n)
    sector_mults = np.array([sector_multipliers[s] for s in sectors])

    data = {
        # Transaction features
        "avg_monthly_txn_count":     np.clip(rng.lognormal(3.5, 1.2, n), 1, 5000),
        "avg_monthly_txn_value_inr": np.clip(rng.lognormal(13, 1.5, n), 50_000, 50_000_000),
        "txn_count_growth_rate":     np.clip(rng.normal(0.15, 0.4, n), -0.9, 5.0),
        "max_single_txn_inr":        np.clip(rng.lognormal(14, 1.2, n), 10_000, 20_000_000),
        "unique_buyers_count":       np.clip(rng.lognormal(2.5, 1.0, n), 1, 500).astype(int),
        "payment_default_rate":      np.clip(rng.beta(1.5, 15, n), 0, 1),
        "avg_payment_delay_days":    np.clip(rng.lognormal(2.5, 0.8, n), 0, 120),
        # GST features
        "filing_consistency_score":  np.clip(rng.beta(7, 2, n), 0, 1),
        "gstr1_filed_count":         np.clip(rng.binomial(24, 0.82, n), 0, 24),
        "gstr3b_filed_count":        np.clip(rng.binomial(24, 0.85, n), 0, 24),
        "avg_gst_liability_inr":     np.clip(rng.lognormal(11, 1.2, n), 1000, 5_000_000),
        "itc_utilisation_rate":      np.clip(rng.beta(5, 2, n), 0, 1),
        "nil_return_rate":           np.clip(rng.beta(1, 8, n), 0, 1),
        "has_gst_demand_notice":     rng.binomial(1, 0.08, n).astype(float),
        # Inventory features
        "inventory_turnover_ratio":  np.clip(rng.lognormal(2.0, 0.8, n), 0.5, 50),
        "days_inventory_outstanding":np.clip(rng.lognormal(3.5, 0.7, n), 5, 200),
        "days_sales_outstanding":    np.clip(rng.lognormal(3.2, 0.6, n), 5, 150),
        "days_payable_outstanding":  np.clip(rng.lognormal(3.3, 0.5, n), 10, 120),
        "current_ratio":             np.clip(rng.lognormal(0.7, 0.5, n), 0.3, 5.0),
        "quick_ratio":               np.clip(rng.lognormal(0.3, 0.5, n), 0.1, 4.0),
        "gross_margin":              np.clip(rng.normal(0.18, 0.12, n), -0.2, 0.6),
        # Business meta
        "business_vintage_years":    np.clip(rng.lognormal(1.5, 0.8, n), 0.5, 40),
    }

    df = pd.DataFrame(data)

    # ── Label generation (domain-informed formula) ─────────────
    # Working Capital Limit ≈ based on revenue capacity and risk profile
    base_limit = (
        df["avg_monthly_txn_value_inr"] * 1.5        # 1.5× monthly revenue
        * df["filing_consistency_score"] ** 2         # GST compliance squared
        * (1 - df["payment_default_rate"] * 5)        # penalise defaults
        * np.log1p(df["business_vintage_years"]) / 3  # vintage dampener
        * df["current_ratio"].clip(0.5, 3) / 1.5      # liquidity scaling
        * sector_mults                                  # sector adjustment
    )

    # Add noise (real-world variance)
    noise = rng.normal(1.0, 0.15, n)
    df["working_capital_limit_inr"] = np.clip(base_limit * noise, 50_000, 500_000_000)

    return df


def train_credit_model(save_artifacts: bool = True) -> dict:
    """
    Trains the Random Forest credit scoring model.
    Saves model, scaler, and feature names to disk.

    Returns training metrics.
    """
    logger.info("Starting credit model training...")
    t0 = time.perf_counter()

    df = generate_synthetic_training_data(n_samples=8000)

    feature_cols = get_feature_names()

    # Build feature matrix with engineered features
    X_list = []
    for _, row in df.iterrows():
        # Reconstruct a minimal request-like object
        feats = [
            row["avg_monthly_txn_count"], row["avg_monthly_txn_value_inr"],
            row["txn_count_growth_rate"], row["max_single_txn_inr"],
            row["unique_buyers_count"], row["payment_default_rate"],
            row["avg_payment_delay_days"],
            row["filing_consistency_score"], row["gstr1_filed_count"],
            row["gstr3b_filed_count"], row["avg_gst_liability_inr"],
            row["itc_utilisation_rate"], row["nil_return_rate"],
            row["has_gst_demand_notice"],
            row["inventory_turnover_ratio"], row["days_inventory_outstanding"],
            row["days_sales_outstanding"], row["days_payable_outstanding"],
            row["current_ratio"], row["quick_ratio"], row["gross_margin"],
            # Derived
            row["days_inventory_outstanding"] + row["days_sales_outstanding"] - row["days_payable_outstanding"],
            row["avg_gst_liability_inr"] / (row["avg_monthly_txn_value_inr"] + 1e-9),
            np.log1p(row["business_vintage_years"]),
            min(row["unique_buyers_count"] / (row["avg_monthly_txn_count"] + 1e-9), 1.0),
            row["filing_consistency_score"] * row["inventory_turnover_ratio"],
            row["payment_default_rate"] * row["avg_payment_delay_days"],
            0.4 * row["current_ratio"] + 0.6 * row["quick_ratio"],
            row["filing_consistency_score"] ** 2,
        ]
        X_list.append(feats)

    X = np.array(X_list)
    y = df["working_capital_limit_inr"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Robust scaler handles outliers better than StandardScaler for financial data
    scaler = RobustScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)

    # ── Random Forest with tuned hyperparameters ──────────────
    model = RandomForestRegressor(
        n_estimators=300,
        max_depth=None,           # fully grown trees
        min_samples_split=10,     # prevent overfitting on small nodes
        min_samples_leaf=5,
        max_features="sqrt",      # standard for RF regression
        n_jobs=-1,
        random_state=42,
        oob_score=True,           # out-of-bag score for free validation
    )

    model.fit(X_train_s, y_train)

    # ── Evaluation ────────────────────────────────────────────
    y_pred = model.predict(X_test_s)
    metrics = {
        "r2":          float(r2_score(y_test, y_pred)),
        "mae_inr":     float(mean_absolute_error(y_test, y_pred)),
        "mape":        float(mean_absolute_percentage_error(y_test, y_pred)),
        "oob_score":   float(model.oob_score_),
        "train_time_s":round(time.perf_counter() - t0, 2),
        "n_features":  X.shape[1],
        "n_train":     len(X_train),
        "model_version": MODEL_VERSION,
    }

    logger.info(f"Credit model trained: R²={metrics['r2']:.3f}, MAE=₹{metrics['mae_inr']:,.0f}")

    # ── Save artifacts ────────────────────────────────────────
    if save_artifacts:
        artifact_dir = Path(settings.MODEL_DIR)
        artifact_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(model,  artifact_dir / "credit_rf_model.joblib",  compress=3)
        joblib.dump(scaler, artifact_dir / "credit_scaler.joblib",    compress=3)
        with open(artifact_dir / "feature_names.json", "w") as f:
            json.dump(feature_cols, f)
        with open(artifact_dir / "credit_model_metrics.json", "w") as f:
            json.dump(metrics, f, indent=2)
        logger.info(f"Artifacts saved to {artifact_dir}")

    return {"model": model, "scaler": scaler, "metrics": metrics}


# ── Inference engine ──────────────────────────────────────────

@dataclass
class CreditScoringEngine:
    model: RandomForestRegressor
    scaler: RobustScaler
    feature_names: list[str]
    _loaded_at: float = 0.0

    @classmethod
    def load(cls) -> "CreditScoringEngine":
        """Load pre-trained artifacts from disk. Trains if missing."""
        model_path  = Path(settings.CREDIT_MODEL_PATH)
        scaler_path = Path(settings.CREDIT_SCALER_PATH)
        names_path  = Path(settings.CREDIT_FEATURE_NAMES_PATH)

        if not model_path.exists():
            logger.warning("Credit model artifact missing — training now...")
            train_credit_model(save_artifacts=True)

        model  = joblib.load(model_path)
        scaler = joblib.load(scaler_path)
        with open(names_path) as f:
            feature_names = json.load(f)

        logger.info(f"Credit scoring engine loaded ({MODEL_VERSION})")
        return cls(model=model, scaler=scaler, feature_names=feature_names,
                   _loaded_at=time.time())

    def _map_to_credit_score(self, wc_limit: float, request: VendorCreditRequest) -> int:
        """
        Maps WC Limit prediction to Aura's 300–900 credit score.
        Incorporates GST compliance and default rate directly into score.
        """
        # Normalise WC limit to 0–1 range (cap at 5Cr for scoring)
        wc_norm = min(wc_limit / 50_000_000, 1.0)

        # Composite score components
        wc_component      = wc_norm * 400                  # up to 400 pts
        gst_component     = request.gst_features.filing_consistency_score * 150  # up to 150
        default_penalty   = request.transaction_features.payment_default_rate * 200
        vintage_component = min(np.log1p(request.business_vintage_years) / np.log1p(20), 1.0) * 100

        raw_score = 300 + wc_component + gst_component + vintage_component - default_penalty
        return int(np.clip(round(raw_score), 300, 900))

    def _get_risk_band(self, credit_score: int) -> RiskBand:
        for band, lo, hi, desc, bps in RISK_BANDS:
            if lo <= credit_score < hi:
                return RiskBand(band=band, description=desc, interest_rate_bps=bps)
        return RiskBand(band="D", description="Default/near-default", interest_rate_bps=1500)

    def _compute_confidence_interval(
        self, request: VendorCreditRequest
    ) -> tuple[float, float]:
        """
        Uses RF tree-level predictions to estimate 95% CI.
        Each tree's prediction is one bootstrap sample estimate.
        """
        X = build_feature_vector(request).reshape(1, -1)
        X_scaled = self.scaler.transform(X)

        tree_preds = np.array([
            tree.predict(X_scaled)[0]
            for tree in self.model.estimators_
        ])
        lower = float(np.percentile(tree_preds, 2.5))
        upper = float(np.percentile(tree_preds, 97.5))
        return lower, upper

    def _compute_feature_importances(
        self, request: VendorCreditRequest, n_top: int = 5
    ) -> tuple[list[FeatureImportance], list[FeatureImportance]]:
        """
        Maps RF feature importances + directional metadata for explainability.
        """
        importances = self.model.feature_importances_
        named = sorted(
            zip(self.feature_names, importances),
            key=lambda x: x[1], reverse=True
        )

        positive_factors = []
        negative_factors = []

        for feat_name, importance in named:
            desc_text, direction = FEATURE_DESCRIPTIONS.get(feat_name, ("Unknown feature", "neutral"))
            fi = FeatureImportance(
                feature=feat_name,
                importance=round(float(importance), 4),
                direction=direction,
                description=desc_text,
            )
            if direction == "positive":
                positive_factors.append(fi)
            elif direction == "negative":
                negative_factors.append(fi)

        return positive_factors[:n_top], negative_factors[:n_top]

    def predict(self, request: VendorCreditRequest) -> VendorCreditResponse:
        """Full credit score prediction with explainability."""
        X = build_feature_vector(request).reshape(1, -1)
        X_scaled = self.scaler.transform(X)

        wc_limit     = float(self.model.predict(X_scaled)[0])
        wc_limit     = max(wc_limit, 0.0)
        credit_score = self._map_to_credit_score(wc_limit, request)
        risk_band    = self._get_risk_band(credit_score)
        ci_lower, ci_upper = self._compute_confidence_interval(request)
        pos_factors, neg_factors = self._compute_feature_importances(request)

        # Human-readable recommendation
        recommendation = self._generate_recommendation(credit_score, request, risk_band)

        return VendorCreditResponse(
            vendor_id=request.vendor_id,
            gstin=request.gstin,
            predicted_working_capital_limit_inr=round(wc_limit, 2),
            credit_score=credit_score,
            risk_band=risk_band,
            confidence_interval={"lower": round(ci_lower, 2), "upper": round(ci_upper, 2)},
            top_positive_factors=pos_factors,
            top_negative_factors=neg_factors,
            model_version=MODEL_VERSION,
            scored_at=__import__("datetime").datetime.utcnow(),
            recommendation=recommendation,
        )

    def _generate_recommendation(
        self,
        score: int,
        request: VendorCreditRequest,
        band: RiskBand,
    ) -> str:
        parts = [f"Credit Band {band.band} — {band.description}."]

        if request.gst_features.filing_consistency_score < 0.70:
            parts.append("Improve GST filing consistency to below-average (currently <70%).")
        if request.transaction_features.payment_default_rate > 0.05:
            parts.append("High payment default rate detected. Reducing defaults will significantly improve score.")
        if request.inventory_features.current_ratio < 1.0:
            parts.append("Current ratio below 1.0 indicates liquidity risk.")
        if request.gst_features.has_gst_demand_notice:
            parts.append("Resolve active GST demand notice to unlock higher credit tier.")

        if score >= 650:
            parts.append("Eligible for full working capital limit.")
        elif score >= 550:
            parts.append("Eligible for 70% of computed limit with monthly monitoring.")
        else:
            parts.append("Eligible for 40% of limit with quarterly review clause.")

        return " ".join(parts)
