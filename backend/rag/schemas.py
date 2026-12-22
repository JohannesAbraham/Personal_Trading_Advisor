"""Shared schemas and filename helpers for Annual Report Hybrid RAG parsing and queueing."""

from __future__ import annotations

import re
from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel, Field

ParserMode = Literal["fast", "deep"]
JobStatus = Literal["queued", "processing", "completed", "failed"]

DEFAULT_PARSER_MODE: ParserMode = "fast"
DEEP_DOCLING_PAGE_SLICE_SIZE = 25
EMBED_COMMIT_BATCH_SIZE = 16

_FY_SHORT_RE = re.compile(r"(?:^|[^a-z0-9])fy[\s_-]*(?:20)?(\d{2})(?:[^a-z0-9]|$)", re.IGNORECASE)
_FY_SPAN_RE = re.compile(r"(?:^|[^0-9])(?:20)?(\d{2})\s*[-_/]\s*(?:20)?(\d{2})(?:[^0-9]|$)")


def normalize_fiscal_year(raw: str | None, fallback: str = "FY26") -> str:
    """Normalize explicit fiscal year input (e.g. 'fy2025' -> 'FY25', 'FY 26' -> 'FY26')."""
    if not raw or not raw.strip():
        return fallback
    cleaned = raw.strip().upper()
    m = re.fullmatch(r"FY[\s_-]*(?:20)?(\d{2})", cleaned)
    if m:
        return f"FY{m.group(1)}"
    return cleaned


def infer_fiscal_year_from_filename(filename: str, fallback: str = "FY26") -> str:
    """Auto-detect FY24/FY25/FY26 tags from an annual report filename."""
    stem = filename.rsplit(".", 1)[0]
    m_short = _FY_SHORT_RE.search(stem)
    if m_short:
        return f"FY{m_short.group(1)}"
    m_span = _FY_SPAN_RE.search(stem)
    if m_span:
        start_yr = int(m_span.group(1))
        end_yr = int(m_span.group(2))
        if end_yr == (start_yr + 1) % 100:
            return f"FY{m_span.group(2)}"
    return normalize_fiscal_year(fallback, fallback="FY26")


class ParsedRagChunk(BaseModel):
    """Table-aware chunk extracted from an annual report or concall PDF."""

    section_title: str
    page_number: int = Field(ge=1)
    content_md: str


class RagParseResult(BaseModel):
    """Dual-engine parse result with fallback provenance metadata."""

    chunks: list[ParsedRagChunk]
    requested_mode: ParserMode
    engine_used: ParserMode
    fallback_used: bool = False
    fallback_reason: str | None = None


class RagIngestionJobView(BaseModel):
    """Status snapshot for a queued or processed annual report PDF ingestion job."""

    job_id: str
    batch_id: str
    symbol: str
    fiscal_year: str
    document_name: str
    parser_mode: ParserMode
    engine_used: ParserMode | None = None
    fallback_used: bool = False
    fallback_reason: str | None = None
    status: JobStatus
    chunks_indexed: int = 0
    error: str | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    started_at: datetime | None = None
    completed_at: datetime | None = None


class RagIndexedDocumentSummary(BaseModel):
    """Per-(symbol, fiscal_year) indexed chunk aggregate returned by GET /api/rag/documents."""

    symbol: str
    fiscal_year: str
    chunk_count: int
    documents: list[str] = Field(default_factory=list)
    last_indexed_at: datetime | None = None
