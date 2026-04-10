# app/tools/aura_tools.py
# ============================================================
#  Aura — Agent Tool Definitions
#
#  Each tool wraps a real internal microservice API call.
#  Tools are designed with:
#   • Input validation (Pydantic)
#   • Timeout + retry logic (tenacity)
#   • Structured error responses (never raise raw exceptions to agent)
#   • Audit logging for every financial operation
# ============================================================
from __future__ import annotations

import logging
import json
from datetime import datetime
from typing import Any, Optional, Type

import httpx
from langchain_core.tools import BaseTool, tool
from pydantic import BaseModel, Field
from tenacity import (
    retry, stop_after_attempt, wait_exponential,
    retry_if_exception_type
)

from app.config.settings import get_settings

logger   = logging.getLogger(__name__)
settings = get_settings()

# ── HTTP client factory ────────────────────────────────────────

def get_http_client() -> httpx.AsyncClient:
    return httpx.AsyncClient(
        timeout=httpx.Timeout(30.0, connect=10.0),
        headers={
            "Content-Type":  "application/json",
            "X-Aura-API-Key": "internal-service-key",
            "X-Source":      "ai-assistant-agent",
        },
    )


# ── Tool Input Schemas ────────────────────────────────────────

class FetchPendingBillsInput(BaseModel):
    msme_id: str = Field(description="The MSME ID to fetch pending bills for")


class GetBillDetailsInput(BaseModel):
    msme_id: str  = Field(description="The MSME ID")
    bill_id: str  = Field(description="The specific bill ID to retrieve details for")


class InitiatePaymentInput(BaseModel):
    msme_id:         str   = Field(description="The payer MSME ID")
    payee_upi_id:    str   = Field(description="UPI ID of the payee/biller")
    amount_inr:      float = Field(description="Exact payment amount in INR", gt=0, le=200000)
    description:     str   = Field(description="Payment description/reference")
    idempotency_key: str   = Field(description="Unique key to prevent duplicate payments")


class GetPaymentStatusInput(BaseModel):
    transaction_id: str = Field(description="Transaction ID to check status for")


class GetAccountBalanceInput(BaseModel):
    msme_id: str = Field(description="The MSME ID to check balance for")


class FetchGSTSummaryInput(BaseModel):
    msme_id: str = Field(description="The MSME ID")
    tax_period: str = Field(description="Tax period in MM/YYYY format")


class GetCreditScoreInput(BaseModel):
    msme_id: str = Field(description="The MSME ID")


class SearchGSTLawsInput(BaseModel):
    query: str = Field(description="The GST law question to search for")
    session_id: str = Field(default="agent-rag-session", description="Session ID")


# ── Tool Implementations ──────────────────────────────────────

class FetchPendingBillsTool(BaseTool):
    """Fetches all pending bills for an MSME from the payment service."""
    name: str = "fetch_pending_bills"
    description: str = (
        "Fetches all pending/unpaid bills for the MSME. "
        "Use this FIRST when the user mentions any bill payment. "
        "Returns a list of pending bills with IDs, amounts, and due dates. "
        "Input: msme_id (string)."
    )
    args_schema: Type[BaseModel] = FetchPendingBillsInput

    async def _arun(self, msme_id: str) -> str:
        logger.info(f"[TOOL] fetch_pending_bills | msme_id={msme_id}")
        try:
            async with get_http_client() as client:
                response = await client.get(
                    f"{settings.PAYMENT_SERVICE_URL}/api/v1/bills/pending",
                    params={"msme_id": msme_id},
                )
                response.raise_for_status()
                data = response.json()
                return json.dumps({
                    "status":   "success",
                    "bills":    data.get("bills", []),
                    "total":    len(data.get("bills", [])),
                })
        except httpx.HTTPStatusError as e:
            return json.dumps({"status": "error", "error": f"Payment service error: {e.response.status_code}"})
        except Exception as e:
            logger.exception("fetch_pending_bills failed")
            return json.dumps({"status": "error", "error": "Unable to fetch bills. Service may be unavailable."})

    def _run(self, msme_id: str) -> str:
        raise NotImplementedError("Use async version")


class GetBillDetailsTool(BaseTool):
    """Gets detailed information about a specific bill."""
    name: str = "get_bill_details"
    description: str = (
        "Get complete details for a specific bill: payee name, account number, "
        "consumer ID, exact amount due, due date, and payment UPI ID. "
        "Required before initiating any payment. "
        "Input: msme_id (string), bill_id (string)."
    )
    args_schema: Type[BaseModel] = GetBillDetailsInput

    async def _arun(self, msme_id: str, bill_id: str) -> str:
        logger.info(f"[TOOL] get_bill_details | msme_id={msme_id}, bill_id={bill_id}")
        try:
            async with get_http_client() as client:
                response = await client.get(
                    f"{settings.PAYMENT_SERVICE_URL}/api/v1/bills/{bill_id}",
                    params={"msme_id": msme_id},
                )
                response.raise_for_status()
                return json.dumps({"status": "success", **response.json()})
        except httpx.HTTPStatusError as e:
            return json.dumps({"status": "error", "error": f"Bill not found or service error: {e.response.status_code}"})
        except Exception as e:
            return json.dumps({"status": "error", "error": "Unable to retrieve bill details."})

    def _run(self, **kwargs): raise NotImplementedError


class InitiateUPIPaymentTool(BaseTool):
    """
    Executes a UPI payment after user confirmation.
    This is the ONLY tool that moves money — critical safety design.
    """
    name: str = "initiate_upi_payment"
    description: str = (
        "Execute a UPI payment to pay a bill. "
        "CRITICAL: ONLY call this tool after the user has explicitly confirmed "
        "the payment by saying 'confirm', 'yes', or 'proceed'. "
        "NEVER call this tool without prior explicit user confirmation. "
        "The amount must come from get_bill_details — never invent amounts. "
        "Input: msme_id, payee_upi_id, amount_inr (from API only), "
        "description, idempotency_key."
    )
    args_schema: Type[BaseModel] = InitiatePaymentInput

    @retry(
        retry=retry_if_exception_type(httpx.TransportError),
        stop=stop_after_attempt(2),
        wait=wait_exponential(multiplier=1, min=1, max=5),
        reraise=True,
    )
    async def _arun(
        self,
        msme_id: str,
        payee_upi_id: str,
        amount_inr: float,
        description: str,
        idempotency_key: str,
    ) -> str:
        logger.info(
            f"[TOOL] initiate_upi_payment | msme_id={msme_id}, "
            f"payee={payee_upi_id}, amount=₹{amount_inr}, key={idempotency_key}"
        )

        # Hard safety limit
        if amount_inr > 200000:
            return json.dumps({
                "status": "error",
                "error":  f"Amount ₹{amount_inr:,.2f} exceeds UPI limit of ₹2,00,000. "
                          "Please use NEFT/RTGS for higher amounts.",
            })

        payload = {
            "msme_id":         msme_id,
            "payer_upi_id":    f"{msme_id}@aura",
            "payee_upi_id":    payee_upi_id,
            "amount":          amount_inr,
            "description":     description,
            "idempotency_key": idempotency_key,
        }

        try:
            async with get_http_client() as client:
                response = await client.post(
                    f"{settings.PAYMENT_SERVICE_URL}/api/v1/payments/initiate",
                    json=payload,
                )
                response.raise_for_status()
                data = response.json()
                logger.info(f"[TOOL] Payment initiated | txn_id={data.get('transaction_id')}")
                return json.dumps({
                    "status":         "success",
                    "transaction_id": data.get("transaction_id"),
                    "gateway_ref":    data.get("gateway_ref"),
                    "status_code":    data.get("status"),
                    "amount":         amount_inr,
                    "message":        "Payment initiated successfully. Check status in 30 seconds.",
                })
        except httpx.HTTPStatusError as e:
            error_body = {}
            try: error_body = e.response.json()
            except: pass
            return json.dumps({
                "status": "error",
                "error":  f"Payment failed: {error_body.get('error', e.response.status_code)}",
                "action": "Please verify your account balance and try again.",
            })
        except Exception as e:
            logger.exception("Payment initiation failed")
            return json.dumps({
                "status": "error",
                "error":  "Payment service unavailable. No money has been deducted.",
                "action": "Please try again or contact Aura support at 1800-XXX-XXXX.",
            })

    def _run(self, **kwargs): raise NotImplementedError


class GetPaymentStatusTool(BaseTool):
    """Checks the status of a recent payment transaction."""
    name: str = "get_payment_status"
    description: str = (
        "Check the current status of a payment transaction. "
        "Use this after initiating a payment or when user asks about a payment. "
        "Input: transaction_id (string)."
    )
    args_schema: Type[BaseModel] = GetPaymentStatusInput

    async def _arun(self, transaction_id: str) -> str:
        logger.info(f"[TOOL] get_payment_status | txn_id={transaction_id}")
        try:
            async with get_http_client() as client:
                response = await client.get(
                    f"{settings.PAYMENT_SERVICE_URL}/api/v1/payments/{transaction_id}/status",
                )
                response.raise_for_status()
                data = response.json()
                return json.dumps({"status": "success", **data})
        except Exception as e:
            return json.dumps({"status": "error", "error": f"Could not fetch payment status: {str(e)}"})

    def _run(self, **kwargs): raise NotImplementedError


class GetAccountBalanceTool(BaseTool):
    """Retrieves current account balance for the MSME."""
    name: str = "get_account_balance"
    description: str = (
        "Get the current account balance for the MSME. "
        "Use before confirming a payment to check sufficient funds. "
        "Input: msme_id (string)."
    )
    args_schema: Type[BaseModel] = GetAccountBalanceInput

    async def _arun(self, msme_id: str) -> str:
        logger.info(f"[TOOL] get_account_balance | msme_id={msme_id}")
        try:
            async with get_http_client() as client:
                response = await client.get(
                    f"{settings.USER_SERVICE_URL}/api/v1/users/{msme_id}/balance",
                )
                response.raise_for_status()
                return json.dumps({"status": "success", **response.json()})
        except Exception as e:
            return json.dumps({"status": "error", "error": f"Balance check failed: {str(e)}"})

    def _run(self, **kwargs): raise NotImplementedError


class FetchGSTSummaryTool(BaseTool):
    """Fetches GST filing status and pending liabilities."""
    name: str = "fetch_gst_summary"
    description: str = (
        "Fetch GST filing status and pending tax liabilities for the MSME. "
        "Shows which returns are filed, pending amounts, and ITC available. "
        "Input: msme_id (string), tax_period in MM/YYYY format."
    )
    args_schema: Type[BaseModel] = FetchGSTSummaryInput

    async def _arun(self, msme_id: str, tax_period: str) -> str:
        logger.info(f"[TOOL] fetch_gst_summary | msme_id={msme_id}, period={tax_period}")
        try:
            async with get_http_client() as client:
                response = await client.get(
                    f"{settings.GST_SERVICE_URL}/api/v1/gst/summary",
                    params={"msme_id": msme_id, "tax_period": tax_period},
                )
                response.raise_for_status()
                return json.dumps({"status": "success", **response.json()})
        except Exception as e:
            return json.dumps({"status": "error", "error": f"GST summary unavailable: {str(e)}"})

    def _run(self, **kwargs): raise NotImplementedError


class GetCreditScoreTool(BaseTool):
    """Retrieves the vendor's Aura alternative credit score."""
    name: str = "get_credit_score"
    description: str = (
        "Get the current Aura alternative credit score and working capital limit "
        "for the vendor. Returns score (300-900), risk band, and WC limit. "
        "Input: msme_id (string)."
    )
    args_schema: Type[BaseModel] = GetCreditScoreInput

    async def _arun(self, msme_id: str) -> str:
        logger.info(f"[TOOL] get_credit_score | msme_id={msme_id}")
        try:
            async with get_http_client() as client:
                response = await client.get(
                    f"{settings.CREDIT_SERVICE_URL}/api/v1/credit/score/{msme_id}",
                )
                response.raise_for_status()
                return json.dumps({"status": "success", **response.json()})
        except Exception as e:
            return json.dumps({"status": "error", "error": f"Credit score unavailable: {str(e)}"})

    def _run(self, **kwargs): raise NotImplementedError


class SearchGSTLawsTool(BaseTool):
    """Queries the GST RAG knowledge base for law-related questions."""
    name: str = "search_gst_laws"
    description: str = (
        "Search Indian GST laws and regulations to answer compliance questions. "
        "Use this when the user asks about GST rates, ITC eligibility, filing deadlines, "
        "penalties, exemptions, or any GST regulation. "
        "Input: query (string), session_id (string)."
    )
    args_schema: Type[BaseModel] = SearchGSTLawsInput

    async def _arun(self, query: str, session_id: str = "agent-rag-session") -> str:
        logger.info(f"[TOOL] search_gst_laws | query='{query[:60]}'")
        try:
            from app.rag.rag_pipeline import get_rag_pipeline
            pipeline = get_rag_pipeline()
            result = await pipeline.query(
                question=query,
                session_id=session_id,
                skip_hallucination_check=False,
            )
            return json.dumps({
                "status":  "success",
                "answer":  result["answer"],
                "sources": result["sources"][:3],  # top 3 sources
            })
        except Exception as e:
            return json.dumps({"status": "error", "error": f"GST search failed: {str(e)}"})

    def _run(self, **kwargs): raise NotImplementedError


# ── Tool registry ─────────────────────────────────────────────

def get_all_tools() -> list[BaseTool]:
    """Returns all registered Aura agent tools."""
    return [
        FetchPendingBillsTool(),
        GetBillDetailsTool(),
        InitiateUPIPaymentTool(),
        GetPaymentStatusTool(),
        GetAccountBalanceTool(),
        FetchGSTSummaryTool(),
        GetCreditScoreTool(),
        SearchGSTLawsTool(),
    ]
