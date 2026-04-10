# app/rag/vector_store.py
# ============================================================
#  Aura — Pinecone Vector Store Manager
#
#  Responsibilities:
#   • Create / connect to Pinecone index
#   • Ingest PDF documents → chunk → embed → upsert
#   • Semantic search with relevance filtering
#   • Namespace isolation (GST laws / MSME schemes / circulars)
# ============================================================
from __future__ import annotations

import hashlib
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from pinecone import Pinecone, ServerlessSpec

from app.config.settings import get_settings

logger   = logging.getLogger(__name__)
settings = get_settings()


# ── Document preprocessor ─────────────────────────────────────

class GSTDocumentPreprocessor:
    """
    Cleans and enriches GST PDF content before chunking.
    Handles common PDF artefacts: headers, footers, page numbers,
    and structures metadata for citation in RAG answers.
    """

    def __init__(self, chunk_size: int = 800, chunk_overlap: int = 150):
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            # Split on legal document boundaries first
            separators=[
                "\n\nSection ",   # Section breaks
                "\n\nPart ",      # Part breaks
                "\n\nChapter ",   # Chapter breaks
                "\n\n",           # Paragraphs
                "\n",             # Lines
                ". ",             # Sentences
                " ",              # Words (last resort)
            ],
            length_function=len,
            is_separator_regex=False,
        )

    def clean_text(self, text: str) -> str:
        """Remove PDF artefacts common in Indian govt documents."""
        import re
        # Remove page numbers (e.g., "— 47 —", "Page 47 of 200")
        text = re.sub(r"[—–-]\s*\d+\s*[—–-]", " ", text)
        text = re.sub(r"Page\s+\d+\s+of\s+\d+", "", text, flags=re.IGNORECASE)
        # Collapse excessive whitespace
        text = re.sub(r"\n{3,}", "\n\n", text)
        text = re.sub(r" {2,}", " ", text)
        # Remove watermarks (common in CBIC PDFs)
        text = re.sub(r"DRAFT|CONFIDENTIAL|FOR INTERNAL USE", "", text, flags=re.IGNORECASE)
        return text.strip()

    def extract_metadata(self, text: str, page_num: int, source_file: str) -> dict:
        """
        Extract metadata for citation purposes.
        Identifies section numbers, chapter titles, notification numbers.
        """
        import re
        metadata = {
            "source":    source_file,
            "page":      page_num,
            "doc_type":  "gst_law",
        }

        # Detect section number
        section_match = re.search(r"Section\s+(\d+[A-Z]?)", text)
        if section_match:
            metadata["section"] = section_match.group(0)

        # Detect notification/circular number
        notif_match = re.search(r"(Notification|Circular)\s+No\.\s*[\d/\-A-Z]+", text)
        if notif_match:
            metadata["notification"] = notif_match.group(0)

        # Detect Act reference
        act_match = re.search(r"(CGST|IGST|SGST|UTGST)\s+Act,?\s+20\d\d", text)
        if act_match:
            metadata["act"] = act_match.group(0)

        return metadata

    def process_pdf(self, pdf_path: str) -> list[Document]:
        """Full pipeline: load → clean → chunk → enrich metadata."""
        loader = PyPDFLoader(pdf_path)
        raw_pages = loader.load()

        processed_docs = []
        source_name = Path(pdf_path).stem

        for page in raw_pages:
            cleaned = self.clean_text(page.page_content)
            if len(cleaned.strip()) < 50:  # Skip near-empty pages
                continue

            # Enrich metadata
            page.page_content = cleaned
            page.metadata.update(
                self.extract_metadata(cleaned, page.metadata.get("page", 0), source_name)
            )

        # Split all pages into chunks
        chunks = self.splitter.split_documents(raw_pages)

        # Add chunk-level IDs (for deduplication on re-ingestion)
        for i, chunk in enumerate(chunks):
            content_hash = hashlib.md5(chunk.page_content.encode()).hexdigest()[:12]
            chunk.metadata["chunk_id"]    = f"{source_name}_p{chunk.metadata.get('page', 0)}_c{i}_{content_hash}"
            chunk.metadata["chunk_index"] = i
            chunk.metadata["total_chars"] = len(chunk.page_content)

        logger.info(f"PDF processed: {source_name} → {len(chunks)} chunks from {len(raw_pages)} pages")
        return chunks


# ── Pinecone Vector Store Manager ─────────────────────────────

@dataclass
class VectorStoreManager:
    """
    Manages Pinecone index lifecycle: creation, ingestion, and retrieval.
    Uses namespace isolation to separate document types.
    """
    _pc:          Optional[Pinecone]           = field(default=None, repr=False)
    _embeddings:  Optional[OpenAIEmbeddings]   = field(default=None, repr=False)
    _stores:      dict[str, PineconeVectorStore] = field(default_factory=dict, repr=False)

    def __post_init__(self):
        self._pc = Pinecone(api_key=settings.PINECONE_API_KEY)
        self._embeddings = OpenAIEmbeddings(
            model=settings.OPENAI_EMBEDDING_MODEL,
            openai_api_key=settings.OPENAI_API_KEY,
            dimensions=settings.PINECONE_DIMENSION,
        )

    def ensure_index(self) -> None:
        """Create Pinecone index if it doesn't exist."""
        existing = [idx.name for idx in self._pc.list_indexes()]
        if settings.PINECONE_INDEX_NAME not in existing:
            logger.info(f"Creating Pinecone index: {settings.PINECONE_INDEX_NAME}")
            self._pc.create_index(
                name=settings.PINECONE_INDEX_NAME,
                dimension=settings.PINECONE_DIMENSION,
                metric=settings.PINECONE_METRIC,
                spec=ServerlessSpec(
                    cloud="aws",
                    region=settings.PINECONE_ENVIRONMENT,
                ),
            )
            # Wait for index to be ready
            while not self._pc.describe_index(settings.PINECONE_INDEX_NAME).status["ready"]:
                time.sleep(1)
            logger.info("Pinecone index ready")
        else:
            logger.info(f"Pinecone index '{settings.PINECONE_INDEX_NAME}' already exists")

    def get_store(self, namespace: str) -> PineconeVectorStore:
        """Get (or create) a vector store for a given namespace."""
        if namespace not in self._stores:
            self._stores[namespace] = PineconeVectorStore(
                index_name=settings.PINECONE_INDEX_NAME,
                embedding=self._embeddings,
                namespace=namespace,
                pinecone_api_key=settings.PINECONE_API_KEY,
            )
        return self._stores[namespace]

    def ingest_pdf(
        self,
        pdf_path: str,
        namespace: str = None,
        batch_size: int = 100,
    ) -> dict[str, Any]:
        """
        Full ingestion pipeline:
          PDF → preprocess → chunk → embed → upsert to Pinecone.

        Uses batched upsert (100 vectors/batch) to stay within API limits.
        Skips already-ingested chunks via chunk_id deduplication.
        """
        namespace = namespace or settings.PINECONE_NAMESPACE_GST
        self.ensure_index()

        preprocessor = GSTDocumentPreprocessor(
            chunk_size=settings.CHUNK_SIZE,
            chunk_overlap=settings.CHUNK_OVERLAP,
        )
        chunks = preprocessor.process_pdf(pdf_path)

        if not chunks:
            raise ValueError(f"No content extracted from PDF: {pdf_path}")

        store = self.get_store(namespace)

        # Batch upsert
        ingested = 0
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i:i + batch_size]
            texts = [c.page_content for c in batch]
            metas = [c.metadata      for c in batch]
            ids   = [c.metadata["chunk_id"] for c in batch]

            store.add_texts(texts=texts, metadatas=metas, ids=ids)
            ingested += len(batch)
            logger.info(f"Ingested {ingested}/{len(chunks)} chunks...")

        result = {
            "source":          Path(pdf_path).name,
            "namespace":       namespace,
            "total_chunks":    len(chunks),
            "total_ingested":  ingested,
            "index":           settings.PINECONE_INDEX_NAME,
        }
        logger.info(f"Ingestion complete: {result}")
        return result

    def similarity_search(
        self,
        query: str,
        namespace: str = None,
        k: int = None,
        score_threshold: float = None,
        filter_dict: dict | None = None,
    ) -> list[Document]:
        """
        Retrieve top-k relevant chunks with relevance score filtering.
        Documents below MIN_RELEVANCE_SCORE are discarded to prevent
        low-quality context poisoning RAG answers.
        """
        namespace       = namespace or settings.PINECONE_NAMESPACE_GST
        k               = k or settings.PINECONE_TOP_K
        score_threshold = score_threshold or settings.MIN_RELEVANCE_SCORE

        store = self.get_store(namespace)

        results_with_scores = store.similarity_search_with_relevance_scores(
            query=query,
            k=k * 2,  # over-fetch then filter
            filter=filter_dict,
        )

        # Filter by minimum relevance
        filtered = [
            doc for doc, score in results_with_scores
            if score >= score_threshold
        ][:k]

        logger.debug(
            f"Retrieval: query='{query[:60]}...', "
            f"fetched={len(results_with_scores)}, "
            f"after_filter={len(filtered)}, "
            f"threshold={score_threshold}"
        )
        return filtered

    def get_index_stats(self) -> dict:
        """Return Pinecone index statistics."""
        index = self._pc.Index(settings.PINECONE_INDEX_NAME)
        return index.describe_index_stats()


# ── Singleton ──────────────────────────────────────────────────

_vector_store_manager: Optional[VectorStoreManager] = None

def get_vector_store_manager() -> VectorStoreManager:
    global _vector_store_manager
    if _vector_store_manager is None:
        _vector_store_manager = VectorStoreManager()
    return _vector_store_manager
