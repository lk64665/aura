# tests/test_ai_assistant.py
# ============================================================
#  Aura — AI Assistant Service Test Suite
#  Tests: Prompts, RAG Pipeline, Agent Tools, Safety Guards
# ============================================================
from __future__ import annotations

import json
import re
from unittest.mock import AsyncMock, MagicMock, patch
import pytest


# ═══════════════════════════════════════════════════════════════
#  FIXTURES
# ═══════════════════════════════════════════════════════════════

@pytest.fixture
def mock_settings():
    with patch("app.config.settings.get_settings") as mock:
        s = MagicMock()
        s.OPENAI_API_KEY          = "test-key"
        s.OPENAI_MODEL            = "gpt-4o"
        s.OPENAI_EMBEDDING_MODEL  = "text-embedding-3-large"
        s.OPENAI_TEMPERATURE      = 0.0
        s.OPENAI_MAX_TOKENS       = 2048
        s.OPENAI_REQUEST_TIMEOUT  = 60
        s.PINECONE_API_KEY        = "test-pinecone-key"
        s.PINECONE_INDEX_NAME     = "test-index"
        s.PINECONE_NAMESPACE_GST  = "gst-laws-india"
        s.PINECONE_TOP_K          = 6
        s.PINECONE_DIMENSION      = 3072
        s.MIN_RELEVANCE_SCORE     = 0.72
        s.CHUNK_SIZE              = 800
        s.CHUNK_OVERLAP           = 150
        s.AGENT_MAX_ITERATIONS    = 8
        s.AGENT_TIMEOUT_SECONDS   = 90
        s.REDIS_URL               = "redis://localhost:6379"
        s.CONVERSATION_TTL_SECONDS = 3600
        s.PAYMENT_SERVICE_URL     = "http://payment:8081"
        s.GST_SERVICE_URL         = "http://gst:3004"
        s.CREDIT_SERVICE_URL      = "http://credit:8000"
        s.USER_SERVICE_URL        = "http://users:3001"
        s.valid_api_keys_set      = {"test-api-key"}
        mock.return_value = s
        yield s


@pytest.fixture
def sample_gst_chunks():
    """Mock retrieved Pinecone chunks."""
    from langchain_core.documents import Document
    return [
        Document(
            page_content=(
                "Section 17(5) of CGST Act, 2017 — Blocked Credits: "
                "Input tax credit shall not be available in respect of "
                "motor vehicles and other conveyances, except when they "
                "are used for making the following taxable supplies..."
            ),
            metadata={
                "source": "CGST_Act_2017",
                "page":   45,
                "section": "Section 17(5)",
                "act":    "CGST Act, 2017",
                "chunk_id": "cgst_act_p45_c0_abc123",
            },
        ),
        Document(
            page_content=(
                "Notification No. 12/2017-Central Tax (Rate): "
                "Exemption list for GST — Fresh milk and pasteurised milk "
                "attract Nil rate of GST under HSN Code 0401."
            ),
            metadata={
                "source":       "GST_Rate_Notifications",
                "page":         12,
                "notification": "Notification No. 12/2017-Central Tax (Rate)",
                "act":          "CGST Act, 2017",
                "chunk_id":     "notif_12_p12_c1_def456",
            },
        ),
    ]


# ═══════════════════════════════════════════════════════════════
#  GROUP 1: Prompt Engineering Tests
# ═══════════════════════════════════════════════════════════════

class TestPromptEngineering:
    def test_gst_rag_system_contains_anti_hallucination_rules(self):
        from app.prompts.prompt_library import GST_RAG_SYSTEM
        rules = [
            "NEVER state a specific GST rate",
            "tax amount",
            "EXPLICITLY present in the retrieved",
            "Citation is mandatory",
            "RULE 3",
            "I was unable to find",
        ]
        for rule in rules:
            assert rule.lower().replace(" ", "") in GST_RAG_SYSTEM.lower().replace(" ", ""), \
                f"Anti-hallucination rule not found in system prompt: '{rule}'"

    def test_gst_rag_system_requires_citations(self):
        from app.prompts.prompt_library import GST_RAG_SYSTEM
        assert "[Source:" in GST_RAG_SYSTEM or "Source:" in GST_RAG_SYSTEM
        assert "citation" in GST_RAG_SYSTEM.lower()

    def test_agent_system_requires_confirmation_before_payment(self):
        from app.prompts.prompt_library import AGENT_SYSTEM
        confirmation_phrases = [
            "confirm",
            "explicit",
            "CONSTRAINT 1",
        ]
        for phrase in confirmation_phrases:
            assert phrase.lower() in AGENT_SYSTEM.lower(), \
                f"Confirmation requirement not found: '{phrase}'"

    def test_agent_system_bans_invented_amounts(self):
        from app.prompts.prompt_library import AGENT_SYSTEM
        assert "NEVER state" in AGENT_SYSTEM or "ZERO INVENTED" in AGENT_SYSTEM

    def test_agent_system_has_upi_limit(self):
        from app.prompts.prompt_library import AGENT_SYSTEM
        assert "2,00,000" in AGENT_SYSTEM or "200000" in AGENT_SYSTEM

    def test_hallucination_check_prompt_outputs_json(self):
        from app.prompts.prompt_library import HALLUCINATION_CHECK_SYSTEM
        assert "JSON" in HALLUCINATION_CHECK_SYSTEM
        assert "is_grounded" in HALLUCINATION_CHECK_SYSTEM
        assert "verdict" in HALLUCINATION_CHECK_SYSTEM

    def test_query_rewrite_prompt_expands_abbreviations(self):
        from app.prompts.prompt_library import QUERY_REWRITE_SYSTEM
        assert "ITC" in QUERY_REWRITE_SYSTEM
        assert "Input Tax Credit" in QUERY_REWRITE_SYSTEM

    def test_payment_confirmation_template_contains_all_fields(self):
        from app.prompts.prompt_library import PromptLibrary
        formatted = PromptLibrary.format_payment_confirmation(
            payee_name="BESCOM",
            bill_type="Electricity Bill",
            amount=3450.00,
            account_number="bescom@upi",
            consumer_id="KA-001-12345",
            due_date="25 Jul 2024",
            payer_upi_id="vendor001@aura",
        )
        assert "BESCOM"          in formatted
        assert "3,450.00"        in formatted
        assert "bescom@upi"      in formatted
        assert "confirm"         in formatted.lower()
        assert "cancel"          in formatted.lower()

    def test_gst_rag_prompt_has_context_variable(self):
        from app.prompts.prompt_library import GST_RAG_PROMPT
        variables = GST_RAG_PROMPT.input_variables
        assert "context"  in variables
        assert "question" in variables

    def test_agent_prompt_has_required_variables(self):
        from app.prompts.prompt_library import AGENT_SYSTEM
        assert "{msme_id}"          in AGENT_SYSTEM
        assert "{session_id}"        in AGENT_SYSTEM
        assert "{current_datetime}"  in AGENT_SYSTEM


# ═══════════════════════════════════════════════════════════════
#  GROUP 2: Context Formatter Tests
# ═══════════════════════════════════════════════════════════════

class TestContextFormatter:
    def test_formats_chunks_with_citations(self, sample_gst_chunks):
        from app.rag.rag_pipeline import format_retrieved_context
        context = format_retrieved_context(sample_gst_chunks)
        assert "[Chunk 1"   in context
        assert "[Chunk 2"   in context
        assert "Section 17" in context
        assert "Page 45"    in context
        assert "CGST Act"   in context

    def test_empty_docs_returns_no_context_sentinel(self):
        from app.rag.rag_pipeline import format_retrieved_context
        context = format_retrieved_context([])
        assert context == "NO_CONTEXT_RETRIEVED"

    def test_context_includes_source_file_name(self, sample_gst_chunks):
        from app.rag.rag_pipeline import format_retrieved_context
        context = format_retrieved_context(sample_gst_chunks)
        assert "CGST_Act_2017" in context

    def test_chunks_separated_by_delimiter(self, sample_gst_chunks):
        from app.rag.rag_pipeline import format_retrieved_context
        context = format_retrieved_context(sample_gst_chunks)
        assert "---" in context


# ═══════════════════════════════════════════════════════════════
#  GROUP 3: Document Preprocessor Tests
# ═══════════════════════════════════════════════════════════════

class TestDocumentPreprocessor:
    def test_removes_page_numbers(self):
        from app.rag.vector_store import GSTDocumentPreprocessor
        proc = GSTDocumentPreprocessor()
        text = "Some content — 47 — more content\nPage 47 of 200\nActual text here."
        cleaned = proc.clean_text(text)
        assert "47 of 200" not in cleaned
        assert "Actual text here" in cleaned

    def test_collapses_excessive_newlines(self):
        from app.rag.vector_store import GSTDocumentPreprocessor
        proc = GSTDocumentPreprocessor()
        text = "Line one\n\n\n\n\nLine two"
        cleaned = proc.clean_text(text)
        assert "\n\n\n" not in cleaned

    def test_removes_draft_watermark(self):
        from app.rag.vector_store import GSTDocumentPreprocessor
        proc = GSTDocumentPreprocessor()
        text = "DRAFT DOCUMENT — Section 16: Eligibility"
        cleaned = proc.clean_text(text)
        assert "DRAFT" not in cleaned
        assert "Section 16" in cleaned

    def test_extracts_section_metadata(self):
        from app.rag.vector_store import GSTDocumentPreprocessor
        proc = GSTDocumentPreprocessor()
        text = "Section 16 of CGST Act: Eligibility for input tax credit..."
        meta = proc.extract_metadata(text, page_num=20, source_file="CGST_Act")
        assert meta["section"] == "Section 16"
        assert meta["page"]    == 20
        assert meta["source"]  == "CGST_Act"

    def test_extracts_notification_metadata(self):
        from app.rag.vector_store import GSTDocumentPreprocessor
        proc = GSTDocumentPreprocessor()
        text = "Circular No. 123/42/2019-GST clarifies the position..."
        meta = proc.extract_metadata(text, page_num=5, source_file="Circulars")
        assert "Circular" in meta.get("notification", "")

    def test_extracts_act_reference(self):
        from app.rag.vector_store import GSTDocumentPreprocessor
        proc = GSTDocumentPreprocessor()
        text = "As per CGST Act, 2017 Section 9(3) on reverse charge..."
        meta = proc.extract_metadata(text, page_num=10, source_file="CGST")
        assert "CGST Act" in meta.get("act", "")


# ═══════════════════════════════════════════════════════════════
#  GROUP 4: Hallucination Guard Tests
# ═══════════════════════════════════════════════════════════════

class TestHallucinationGuard:
    def test_pass_verdict_for_grounded_answer(self):
        from app.rag.rag_pipeline import HallucinationGuard
        mock_llm = MagicMock()
        mock_llm.invoke.return_value = MagicMock(
            content='{"is_grounded": true, "confidence": 0.95, "unsupported_claims": [], "verdict": "PASS"}'
        )
        guard  = HallucinationGuard(llm=mock_llm)
        result = guard.check("Section 17(5) blocks ITC on motor vehicles", "ITC on cars is blocked under Section 17(5).")
        assert result["verdict"] == "PASS"
        assert result["is_grounded"] is True

    def test_fail_verdict_for_invented_number(self):
        from app.rag.rag_pipeline import HallucinationGuard
        mock_llm = MagicMock()
        mock_llm.invoke.return_value = MagicMock(
            content='{"is_grounded": false, "confidence": 0.1, "unsupported_claims": ["GST rate is 12%"], "verdict": "FAIL"}'
        )
        guard  = HallucinationGuard(llm=mock_llm)
        result = guard.check("context without rate info", "The GST rate is 12% on this item.")
        assert result["verdict"] == "FAIL"
        assert len(result["unsupported_claims"]) > 0

    def test_parse_failure_defaults_to_uncertain(self):
        from app.rag.rag_pipeline import HallucinationGuard
        mock_llm = MagicMock()
        mock_llm.invoke.return_value = MagicMock(content="not valid json {}")
        guard  = HallucinationGuard(llm=mock_llm)
        result = guard.check("context", "answer")
        assert result["verdict"] in ("UNCERTAIN", "PASS")
        assert result["is_grounded"] is True  # fail-safe

    def test_refusal_message_is_professional(self):
        from app.rag.rag_pipeline import HallucinationGuard
        msg = HallucinationGuard.REFUSAL_MESSAGE
        assert "GSTN portal" in msg or "gst.gov.in" in msg
        assert "Chartered Accountant" in msg
        # Must not contain casual language
        assert "sorry" not in msg.lower()
        assert "oops"  not in msg.lower()


# ═══════════════════════════════════════════════════════════════
#  GROUP 5: Intent Classifier Tests
# ═══════════════════════════════════════════════════════════════

class TestIntentClassifier:
    def test_gst_keywords_route_to_gst(self):
        from app.agent.aura_agent import classify_intent
        gst_queries = [
            "What is the GST rate on milk?",
            "Can I claim ITC on my car?",
            "What is GSTR-3B?",
            "Tell me about reverse charge mechanism",
            "What are blocked credits under Section 17(5)?",
        ]
        for query in gst_queries:
            assert classify_intent(query) == "gst_question", \
                f"Expected gst_question for: '{query}'"

    def test_payment_keywords_route_to_payment(self):
        from app.agent.aura_agent import classify_intent
        payment_queries = [
            "Pay my electricity bill",
            "I need to pay my outstanding dues",
            "Clear my pending invoices",
            "Send money to my vendor",
        ]
        for query in payment_queries:
            assert classify_intent(query) == "payment_task", \
                f"Expected payment_task for: '{query}'"

    def test_account_keywords_route_to_account(self):
        from app.agent.aura_agent import classify_intent
        assert classify_intent("What's my account balance?")   == "account_task"
        assert classify_intent("Show my credit score")         == "account_task"
        assert classify_intent("What is my working capital limit") == "account_task"

    def test_general_query_routes_to_general(self):
        from app.agent.aura_agent import classify_intent
        assert classify_intent("Hello, how are you?") == "general"
        assert classify_intent("What can you do?")    == "general"


# ═══════════════════════════════════════════════════════════════
#  GROUP 6: Tool Safety Tests
# ═══════════════════════════════════════════════════════════════

class TestToolSafety:
    @pytest.mark.asyncio
    async def test_payment_tool_rejects_amount_over_2_lakh(self):
        from app.tools.aura_tools import InitiateUPIPaymentTool
        tool   = InitiateUPIPaymentTool()
        result = await tool._arun(
            msme_id="msme001",
            payee_upi_id="bescom@upi",
            amount_inr=300000,  # ₹3L — over limit
            description="Electricity bill",
            idempotency_key="test-key-001",
        )
        data = json.loads(result)
        assert data["status"] == "error"
        assert "limit" in data["error"].lower() or "exceed" in data["error"].lower()

    @pytest.mark.asyncio
    async def test_payment_tool_handles_service_error_gracefully(self):
        import httpx
        from app.tools.aura_tools import InitiateUPIPaymentTool
        tool = InitiateUPIPaymentTool()

        with patch("app.tools.aura_tools.get_http_client") as mock_client_factory:
            mock_client = AsyncMock()
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__  = AsyncMock(return_value=None)
            mock_client.post = AsyncMock(side_effect=Exception("Connection refused"))
            mock_client_factory.return_value = mock_client

            result = await tool._arun(
                msme_id="msme001",
                payee_upi_id="bescom@upi",
                amount_inr=1500.0,
                description="Bill payment",
                idempotency_key="test-key-002",
            )
            data = json.loads(result)
            assert data["status"] == "error"
            # Critical: must tell user no money was deducted
            assert "no money" in data.get("error", "").lower() or \
                   "unavailable" in data.get("error", "").lower()

    @pytest.mark.asyncio
    async def test_fetch_bills_returns_structured_response(self):
        from app.tools.aura_tools import FetchPendingBillsTool

        mock_bills = {
            "bills": [
                {"bill_id": "B001", "type": "Electricity", "amount": 3450.0, "due_date": "2024-07-25"},
                {"bill_id": "B002", "type": "Water",       "amount": 850.0,  "due_date": "2024-07-28"},
            ]
        }

        with patch("app.tools.aura_tools.get_http_client") as mock_factory:
            mock_client = AsyncMock()
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__  = AsyncMock(return_value=None)
            mock_resp = MagicMock()
            mock_resp.json.return_value = mock_bills
            mock_resp.raise_for_status = MagicMock()
            mock_client.get = AsyncMock(return_value=mock_resp)
            mock_factory.return_value = mock_client

            tool   = FetchPendingBillsTool()
            result = await tool._arun(msme_id="msme001")
            data   = json.loads(result)

            assert data["status"] == "success"
            assert data["total"]  == 2
            assert len(data["bills"]) == 2

    def test_all_tools_have_descriptions(self):
        from app.tools.aura_tools import get_all_tools
        tools = get_all_tools()
        for tool in tools:
            assert tool.description, f"Tool '{tool.name}' missing description"
            assert len(tool.description) > 50, f"Tool '{tool.name}' description too short"

    def test_payment_tool_description_warns_about_confirmation(self):
        from app.tools.aura_tools import InitiateUPIPaymentTool
        tool = InitiateUPIPaymentTool()
        desc = tool.description.lower()
        assert "confirm" in desc or "explicit" in desc

    def test_all_tools_have_input_schemas(self):
        from app.tools.aura_tools import get_all_tools
        tools = get_all_tools()
        for tool in tools:
            assert tool.args_schema is not None, f"Tool '{tool.name}' missing args_schema"


# ═══════════════════════════════════════════════════════════════
#  GROUP 7: Conversation Memory Tests
# ═══════════════════════════════════════════════════════════════

class TestConversationMemory:
    def test_in_memory_fallback_stores_history(self):
        from app.rag.rag_pipeline import RedisConversationMemory
        with patch("redis.from_url", side_effect=Exception("Redis unavailable")):
            mem = RedisConversationMemory()
            mem.add_turn("session-1", "What is ITC?", "ITC stands for Input Tax Credit...")
            history = mem.get_history("session-1")
            assert len(history) == 2

    def test_history_persists_multiple_turns(self):
        from app.rag.rag_pipeline import RedisConversationMemory
        with patch("redis.from_url", side_effect=Exception):
            mem = RedisConversationMemory()
            mem.add_turn("s1", "Q1", "A1")
            mem.add_turn("s1", "Q2", "A2")
            history = mem.get_history("s1")
            assert len(history) == 4

    def test_clear_removes_history(self):
        from app.rag.rag_pipeline import RedisConversationMemory
        with patch("redis.from_url", side_effect=Exception):
            mem = RedisConversationMemory()
            mem.add_turn("s1", "Q1", "A1")
            mem.clear("s1")
            assert len(mem.get_history("s1")) == 0

    def test_different_sessions_are_isolated(self):
        from app.rag.rag_pipeline import RedisConversationMemory
        with patch("redis.from_url", side_effect=Exception):
            mem = RedisConversationMemory()
            mem.add_turn("session-A", "Hello", "Hi there!")
            assert len(mem.get_history("session-B")) == 0
            assert len(mem.get_history("session-A")) == 2
