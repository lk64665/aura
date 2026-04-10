# app/routers/assistant.py
# ============================================================
#  Aura — AI Assistant REST API Routes
# ============================================================
from __future__ import annotations

import logging
import uuid
from datetime import datetime
from typing import Optional

from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, HTTPException, Request, UploadFile, status
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app.config.settings import get_settings
from app.middleware.security import rate_limit

logger   = logging.getLogger(__name__)
settings = get_settings()


# ── Request/Response schemas ──────────────────────────────────

class GSTQueryRequest(BaseModel):
    question:   str = Field(..., min_length=5, max_length=1000, description="GST law question")
    session_id: str = Field(default_factory=lambda: str(uuid.uuid4()), description="Conversation session ID")
    namespace:  Optional[str] = Field(None, description="Pinecone namespace (default: gst-laws-india)")
    stream:     bool = Field(False, description="Whether to stream the response")


class GSTQueryResponse(BaseModel):
    answer:              str
    sources:             list[dict]
    retrieval_count:     int
    hallucination_check: dict
    rewritten_query:     str
    latency_ms:          float
    session_id:          str
    generated_at:        str


class AgentRequest(BaseModel):
    message:    str = Field(..., min_length=1, max_length=2000)
    msme_id:    str = Field(..., description="MSME ID of the requesting user")
    session_id: str = Field(default_factory=lambda: str(uuid.uuid4()))


class AgentResponse(BaseModel):
    response:              str
    tool_calls_made:       list[str]
    awaiting_confirmation: bool
    intent:                str
    session_id:            str
    generated_at:          str


class IngestRequest(BaseModel):
    namespace: Optional[str] = None
    source_label: Optional[str] = None


# ── RAG router ────────────────────────────────────────────────

rag_router = APIRouter(
    prefix="/api/v1/gst",
    tags=["GST Law RAG Assistant"],
    dependencies=[Depends(rate_limit)],
)


@rag_router.post(
    "/query",
    response_model=GSTQueryResponse,
    summary="Ask a question about Indian GST laws",
    description="""
    Retrieves relevant sections from the GST law knowledge base and generates
    a grounded, cited answer via GPT-4o.

    **Anti-hallucination:** Every answer is verified against source documents.
    Financial figures are ONLY stated if found in the retrieved context.

    **Citations:** All answers include section numbers, act references, and page citations.
    """,
)
async def query_gst_laws(
    request: Request,
    payload: GSTQueryRequest,
) -> GSTQueryResponse:
    from app.rag.rag_pipeline import get_rag_pipeline

    if payload.stream:
        return StreamingResponse(
            _stream_gst_query(payload),
            media_type="text/event-stream",
        )

    pipeline = get_rag_pipeline()
    try:
        result = await pipeline.query(
            question=payload.question,
            session_id=payload.session_id,
            namespace=payload.namespace,
        )
        return GSTQueryResponse(
            answer=result["answer"],
            sources=result["sources"],
            retrieval_count=result["retrieval_count"],
            hallucination_check=result["hallucination_check"],
            rewritten_query=result["rewritten_query"],
            latency_ms=result["latency_ms"],
            session_id=result["session_id"],
            generated_at=datetime.utcnow().isoformat(),
        )
    except Exception as e:
        logger.exception("GST query failed")
        raise HTTPException(status_code=500, detail=str(e))


async def _stream_gst_query(payload: GSTQueryRequest):
    """SSE stream generator for streaming RAG responses."""
    from app.rag.rag_pipeline import get_rag_pipeline
    pipeline = get_rag_pipeline()
    try:
        async for token in pipeline.stream_query(
            question=payload.question,
            session_id=payload.session_id,
        ):
            yield f"data: {token}\n\n"
        yield "data: [DONE]\n\n"
    except Exception as e:
        yield f"data: ERROR: {str(e)}\n\n"


@rag_router.post(
    "/ingest",
    summary="Ingest a GST law PDF into the vector store",
    description="""
    Upload a PDF (e.g., CGST Act, GSTN circular) to be chunked,
    embedded, and stored in Pinecone for RAG retrieval.
    """,
)
async def ingest_pdf(
    request: Request,
    background_tasks: BackgroundTasks,
    file: UploadFile = File(..., description="PDF file to ingest"),
    namespace: str = Form(default=None),
) -> dict:
    if not file.filename.endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files accepted")

    content = await file.read()
    if len(content) > 100 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="File too large. Max 100MB.")

    # Save to temp file and ingest in background
    import tempfile, os
    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
        tmp.write(content)
        tmp_path = tmp.name

    async def _ingest():
        from app.rag.vector_store import get_vector_store_manager
        try:
            vsm = get_vector_store_manager()
            result = vsm.ingest_pdf(tmp_path, namespace=namespace)
            logger.info(f"Ingestion complete: {result}")
        finally:
            os.unlink(tmp_path)

    background_tasks.add_task(_ingest)
    return {
        "status":   "accepted",
        "message":  f"PDF '{file.filename}' is being processed in the background.",
        "filename": file.filename,
        "namespace": namespace or settings.PINECONE_NAMESPACE_GST,
    }


@rag_router.get("/stats", summary="Get vector store statistics")
async def get_vector_stats() -> dict:
    from app.rag.vector_store import get_vector_store_manager
    vsm = get_vector_store_manager()
    return {"index_stats": vsm.get_index_stats()}


@rag_router.delete(
    "/session/{session_id}",
    summary="Clear conversation history for a session",
)
async def clear_session(session_id: str) -> dict:
    from app.rag.rag_pipeline import get_rag_pipeline
    pipeline = get_rag_pipeline()
    pipeline._memory.clear(session_id)
    return {"status": "cleared", "session_id": session_id}


# ── Agent router ──────────────────────────────────────────────

agent_router = APIRouter(
    prefix="/api/v1/agent",
    tags=["Financial Operations Agent"],
    dependencies=[Depends(rate_limit)],
)


@agent_router.post(
    "/chat",
    response_model=AgentResponse,
    summary="Chat with the Aura financial agent",
    description="""
    Conversational agent that can execute financial operations on behalf of the MSME.

    **Capabilities:**
    - Pay pending bills (electricity, water, insurance, etc.)
    - Check account balance and payment history
    - Fetch GST filing status
    - Query credit score and working capital limit
    - Answer GST law questions (routes to RAG)

    **Safety:**
    - Payment amounts ONLY from verified API responses
    - Explicit confirmation required before any payment execution
    - ₹2,00,000 UPI transaction limit enforced
    """,
)
async def agent_chat(
    request: Request,
    payload: AgentRequest,
) -> AgentResponse:
    from app.agent.aura_agent import get_agent_runner

    runner = get_agent_runner()
    try:
        result = await runner.run(
            user_message=payload.message,
            msme_id=payload.msme_id,
            session_id=payload.session_id,
        )
        return AgentResponse(
            response=result["response"],
            tool_calls_made=result["tool_calls_made"],
            awaiting_confirmation=result["awaiting_confirmation"],
            intent=result["intent"],
            session_id=result["session_id"],
            generated_at=datetime.utcnow().isoformat(),
        )
    except Exception as e:
        logger.exception("Agent chat failed")
        raise HTTPException(status_code=500, detail=str(e))


@agent_router.get("/tools", summary="List all available agent tools")
async def list_tools() -> dict:
    from app.tools.aura_tools import get_all_tools
    tools = get_all_tools()
    return {
        "tools": [
            {
                "name":        t.name,
                "description": t.description[:200],
                "input_schema": t.args_schema.model_json_schema() if t.args_schema else {},
            }
            for t in tools
        ],
        "total": len(tools),
    }
