"""Dual-Engine Annual Report RAG parsing, Ollama embeddings, and sequential queue."""

from backend.rag.embeddings import (
    DEFAULT_QUERY_INSTRUCTION,
    EMBED_BATCH_SIZE,
    EMBED_HTTP_TIMEOUT,
    EMBED_MAX_RETRIES,
    EMBED_RETRY_DELAY_SECONDS,
    EMBEDDING_DIM,
    MockQwen512Embedder,
    embed_texts,
)
from backend.rag.parser import parse_pdf_dual_engine
from backend.rag.queue import RagIngestionQueue
from backend.rag.schemas import (
    DEEP_DOCLING_PAGE_SLICE_SIZE,
    DEFAULT_PARSER_MODE,
    EMBED_COMMIT_BATCH_SIZE,
    JobStatus,
    ParsedRagChunk,
    ParserMode,
    RagIndexedDocumentSummary,
    RagIngestionJobView,
    RagParseResult,
    infer_fiscal_year_from_filename,
    normalize_fiscal_year,
)

__all__ = [
    "DEEP_DOCLING_PAGE_SLICE_SIZE",
    "DEFAULT_PARSER_MODE",
    "DEFAULT_QUERY_INSTRUCTION",
    "EMBEDDING_DIM",
    "EMBED_BATCH_SIZE",
    "EMBED_COMMIT_BATCH_SIZE",
    "EMBED_HTTP_TIMEOUT",
    "EMBED_MAX_RETRIES",
    "EMBED_RETRY_DELAY_SECONDS",
    "JobStatus",
    "MockQwen512Embedder",
    "ParsedRagChunk",
    "ParserMode",
    "RagIndexedDocumentSummary",
    "RagIngestionJobView",
    "RagIngestionQueue",
    "RagParseResult",
    "embed_texts",
    "infer_fiscal_year_from_filename",
    "normalize_fiscal_year",
    "parse_pdf_dual_engine",
]
