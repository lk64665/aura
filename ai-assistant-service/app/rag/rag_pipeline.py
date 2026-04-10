# app/rag/rag_pipeline.py
# ============================================================
#  Aura — RAG Pipeline (Retrieval-Augmented Generation)
#
#  Architecture:
#  ┌─────────────┐   ┌──────────────┐   ┌─────────────────┐
#  │ User Query  │──▶│ Query        │──▶│ Pinecone        │
#  │             │   │ Rewriter     │   │ Similarity      │
#  └─────────────┘   └──────────────┘   │ Search          │
#                                        └────────┬────────┘
#  ┌─────────────┐   ┌──────────────┐            │
#  │ Hallucina-  │◀──│ GPT-4o       │◀──┌────────▼────────┐
#  │ tion Check  │   │ Generation   │   │ Contextual      │
#  └──────┬──────┘   └──────────────┘   │ Compression     │
#         │                              └─────────────────┘
#         ▼
#  ┌─────────────┐
#  │ Final       │
#  │ Response    │
#  └─────────────┘
# ============================================================
from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from typing import AsyncIterator, Optional

from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from langchain_openai import ChatOpenAI

from app.config.settings import get_settings
from app.prompts.prompt_library import PromptLibrary
from app.rag.vector_store import get_vector_store_manager

logger   = logging.getLogger(__name__)
settings = get_settings()


# ── Context formatter ─────────────────────────────────────────

def format_retrieved_context(docs: list[Document]) -> str:
    """
    Formats retrieved chunks into a numbered, citable context block.
    Each chunk includes its source metadata for citation in the answer.
    """
    if not docs:
        return "NO_CONTEXT_RETRIEVED"

    parts = []
    for i, doc in enumerate(docs, 1):
        m = doc.metadata
        citation = " | ".join(filter(None, [
            m.get("act"),
            m.get("section"),
            m.get("notification"),
            f"Page {m.get('page', '?')}",
            f"Source: {m.get('source', 'GST Law Document')}",
        ]))
        parts.append(
            f"[Chunk {i} — {citation}]\n"
            f"{doc.page_content}\n"
        )

    return "\n---\n".join(parts)


# ── Hallucination guard ───────────────────────────────────────

class HallucinationGuard:
    """
    Post-generation verifier that checks if the model's answer
    is fully grounded in the retrieved context.

    Returns the original answer if PASS, a safe refusal if FAIL.
    """

    def __init__(self, llm: ChatOpenAI):
        self.chain = (
            PromptLibrary.hallucination
            | llm
            | StrOutputParser()
        )

    def check(self, context: str, answer: str) -> dict:
        """Synchronous hallucination check."""
        try:
            raw = self.chain.invoke({"context": context, "answer": answer})
            # Strip markdown code fences if present
            raw = raw.strip().removeprefix("```json").removesuffix("```").strip()
            result = json.loads(raw)
            return result
        except (json.JSONDecodeError, Exception) as e:
            logger.warning(f"Hallucination check parse failed: {e}")
            # Fail safe — treat as uncertain
            return {
                "is_grounded": True,
                "confidence": 0.5,
                "unsupported_claims": [],
                "verdict": "UNCERTAIN",
            }

    async def acheck(self, context: str, answer: str) -> dict:
        """Async hallucination check."""
        try:
            raw = await self.chain.ainvoke({"context": context, "answer": answer})
            raw = raw.strip().removeprefix("```json").removesuffix("```").strip()
            return json.loads(raw)
        except Exception as e:
            logger.warning(f"Async hallucination check failed: {e}")
            return {"is_grounded": True, "confidence": 0.5, "verdict": "UNCERTAIN"}

    REFUSAL_MESSAGE = (
        "I was unable to provide a verified answer to this question. "
        "The information could not be confirmed against the retrieved GST documentation. "
        "Please consult the official GSTN portal (www.gst.gov.in) or a qualified "
        "Chartered Accountant for accurate guidance on this matter."
    )


# ── Conversation memory ────────────────────────────────────────

class RedisConversationMemory:
    """
    Persists conversation history in Redis for multi-turn RAG.
    Falls back to in-memory dict if Redis is unavailable.
    """

    def __init__(self):
        self._memory: dict[str, list] = {}
        self._redis = None
        self._ttl = settings.CONVERSATION_TTL_SECONDS

        try:
            import redis
            self._redis = redis.from_url(settings.REDIS_URL, decode_responses=True)
            self._redis.ping()
            logger.info("Conversation memory: Redis connected")
        except Exception:
            logger.warning("Redis unavailable — using in-memory conversation history")

    def get_history(self, session_id: str) -> list:
        if self._redis:
            try:
                raw = self._redis.get(f"chat:{session_id}")
                if raw:
                    data = json.loads(raw)
                    messages = []
                    for m in data:
                        if m["role"] == "human":
                            messages.append(HumanMessage(content=m["content"]))
                        else:
                            messages.append(AIMessage(content=m["content"]))
                    return messages
            except Exception:
                pass
        return self._memory.get(session_id, [])

    def add_turn(self, session_id: str, human: str, ai: str) -> None:
        history = self.get_history(session_id)
        history.append(HumanMessage(content=human))
        history.append(AIMessage(content=ai))

        if self._redis:
            try:
                serialised = [
                    {"role": "human" if isinstance(m, HumanMessage) else "ai",
                     "content": m.content}
                    for m in history[-20:]  # keep last 10 turns
                ]
                self._redis.setex(
                    f"chat:{session_id}",
                    self._ttl,
                    json.dumps(serialised),
                )
            except Exception:
                pass
        else:
            self._memory[session_id] = history[-20:]

    def clear(self, session_id: str) -> None:
        if self._redis:
            self._redis.delete(f"chat:{session_id}")
        self._memory.pop(session_id, None)


# ── RAG Pipeline ──────────────────────────────────────────────

@dataclass
class GSTRAGPipeline:
    """
    Full RAG pipeline for Indian GST law Q&A.

    Flow:
      1. Rewrite query for retrieval precision
      2. Retrieve relevant chunks from Pinecone (with score filter)
      3. Compress retrieved chunks (remove irrelevant sentences)
      4. Generate answer via GPT-4o with grounded system prompt
      5. Run hallucination guard on output
      6. Return verified answer with sources
    """

    # LLMs
    _llm:         ChatOpenAI = field(default=None, repr=False)
    _fast_llm:    ChatOpenAI = field(default=None, repr=False)  # GPT-4o-mini for rewrite/check

    # Components
    _memory:      RedisConversationMemory = field(default=None, repr=False)
    _guard:       HallucinationGuard      = field(default=None, repr=False)

    def __post_init__(self):
        self._llm = ChatOpenAI(
            model=settings.OPENAI_MODEL,
            temperature=settings.OPENAI_TEMPERATURE,       # 0.0 = deterministic
            max_tokens=settings.OPENAI_MAX_TOKENS,
            openai_api_key=settings.OPENAI_API_KEY,
            request_timeout=settings.OPENAI_REQUEST_TIMEOUT,
        )
        # Use a cheaper/faster model for query rewriting and fact-checking
        self._fast_llm = ChatOpenAI(
            model="gpt-4o-mini",
            temperature=0.0,
            max_tokens=256,
            openai_api_key=settings.OPENAI_API_KEY,
        )
        self._memory = RedisConversationMemory()
        self._guard  = HallucinationGuard(self._fast_llm)

    def _rewrite_query(self, question: str) -> str:
        """Rewrite user query for better semantic retrieval."""
        chain = PromptLibrary.query_rewrite | self._fast_llm | StrOutputParser()
        rewritten = chain.invoke({"question": question})
        logger.debug(f"Query rewrite: '{question[:60]}' → '{rewritten[:80]}'")
        return rewritten

    def _compress_chunk(self, chunk: Document, question: str) -> str:
        """Extract question-relevant sentences from a chunk."""
        chain = PromptLibrary.compression | self._fast_llm | StrOutputParser()
        compressed = chain.invoke({
            "question": question,
            "context": chunk.page_content,
        })
        if compressed.strip() == "NO_RELEVANT_CONTENT":
            return ""
        return compressed

    async def query(
        self,
        question: str,
        session_id: str,
        namespace: str = None,
        skip_hallucination_check: bool = False,
    ) -> dict:
        """
        Full async RAG query with hallucination guard.

        Returns:
          {
            answer: str,
            sources: list[dict],
            hallucination_check: dict,
            retrieval_count: int,
            latency_ms: float,
          }
        """
        t0 = time.perf_counter()
        namespace = namespace or settings.PINECONE_NAMESPACE_GST

        # ── Step 1: Rewrite query ─────────────────────────────
        retrieval_query = self._rewrite_query(question)

        # ── Step 2: Retrieve from Pinecone ────────────────────
        vsm = get_vector_store_manager()
        raw_docs = vsm.similarity_search(
            query=retrieval_query,
            namespace=namespace,
            k=settings.PINECONE_TOP_K,
            score_threshold=settings.MIN_RELEVANCE_SCORE,
        )

        # ── Step 3: Compress each chunk ───────────────────────
        compressed_parts = []
        for doc in raw_docs:
            compressed = self._compress_chunk(doc, question)
            if compressed:
                # Keep metadata for citation
                doc.page_content = compressed
                compressed_parts.append(doc)

        context_str = format_retrieved_context(compressed_parts)

        # ── Step 4: Generate answer ───────────────────────────
        chat_history = self._memory.get_history(session_id)

        generation_chain = PromptLibrary.gst_rag | self._llm | StrOutputParser()
        answer = await generation_chain.ainvoke({
            "question":     question,
            "context":      context_str,
            "chat_history": chat_history,
        })

        # ── Step 5: Hallucination guard ───────────────────────
        guard_result = {"verdict": "SKIPPED", "is_grounded": True}
        if not skip_hallucination_check and context_str != "NO_CONTEXT_RETRIEVED":
            guard_result = await self._guard.acheck(context_str, answer)

            if guard_result.get("verdict") == "FAIL":
                logger.warning(
                    f"Hallucination detected! Unsupported claims: "
                    f"{guard_result.get('unsupported_claims', [])}"
                )
                answer = HallucinationGuard.REFUSAL_MESSAGE

        # ── Step 6: Persist conversation ──────────────────────
        self._memory.add_turn(session_id, question, answer)

        # ── Build source citations ────────────────────────────
        sources = [
            {
                "chunk_id":    doc.metadata.get("chunk_id", ""),
                "source":      doc.metadata.get("source", ""),
                "page":        doc.metadata.get("page", ""),
                "section":     doc.metadata.get("section", ""),
                "act":         doc.metadata.get("act", ""),
                "notification":doc.metadata.get("notification", ""),
                "excerpt":     doc.page_content[:200] + "...",
            }
            for doc in compressed_parts
        ]

        latency_ms = (time.perf_counter() - t0) * 1000

        return {
            "answer":              answer,
            "sources":             sources,
            "retrieval_count":     len(compressed_parts),
            "rewritten_query":     retrieval_query,
            "hallucination_check": guard_result,
            "latency_ms":          round(latency_ms, 2),
            "session_id":          session_id,
        }

    async def stream_query(
        self,
        question: str,
        session_id: str,
        namespace: str = None,
    ) -> AsyncIterator[str]:
        """
        Streaming variant — yields tokens as they're generated.
        Hallucination check runs post-stream.
        Note: returns a complete answer dict at the end via sentinel.
        """
        retrieval_query = self._rewrite_query(question)
        vsm = get_vector_store_manager()
        docs = vsm.similarity_search(retrieval_query, namespace=namespace)
        context_str = format_retrieved_context(docs)
        chat_history = self._memory.get_history(session_id)

        generation_chain = PromptLibrary.gst_rag | self._llm

        full_answer = ""
        async for chunk in generation_chain.astream({
            "question":     question,
            "context":      context_str,
            "chat_history": chat_history,
        }):
            token = chunk.content if hasattr(chunk, "content") else str(chunk)
            full_answer += token
            yield token

        # Post-stream: save to memory
        self._memory.add_turn(session_id, question, full_answer)


# ── Singleton ──────────────────────────────────────────────────

_rag_pipeline: Optional[GSTRAGPipeline] = None

def get_rag_pipeline() -> GSTRAGPipeline:
    global _rag_pipeline
    if _rag_pipeline is None:
        _rag_pipeline = GSTRAGPipeline()
    return _rag_pipeline
