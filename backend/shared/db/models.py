"""SQLAlchemy 2.0 ORM models for TimescaleDB + pgvector unified database."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pgvector.sqlalchemy import HALFVEC, Vector
from sqlalchemy import (
    BigInteger,
    Boolean,
    Computed,
    DateTime,
    Float,
    ForeignKey,
    Identity,
    Index,
    Integer,
    String,
    Text,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB, TSVECTOR
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    """Declarative base for all ORM models."""


class CandleRecord(Base):
    """OHLCV candle hypertable partitioned by timestamp with TimescaleDB columnstore."""

    __tablename__ = "candles"

    symbol: Mapped[str] = mapped_column(String(32), primary_key=True)
    symbol_token: Mapped[str] = mapped_column(String(32), nullable=False)
    timeframe: Mapped[str] = mapped_column(String(24), primary_key=True)
    timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True), primary_key=True)
    open: Mapped[float] = mapped_column(Float, nullable=False)
    high: Mapped[float] = mapped_column(Float, nullable=False)
    low: Mapped[float] = mapped_column(Float, nullable=False)
    close: Mapped[float] = mapped_column(Float, nullable=False)
    volume: Mapped[int] = mapped_column(BigInteger, nullable=False)


class CompanyFundamental(Base):
    """Deterministic SQL financial metrics and scrip master metadata."""

    __tablename__ = "company_fundamentals"

    symbol: Mapped[str] = mapped_column(String(32), primary_key=True)
    symboltoken: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    name: Mapped[str] = mapped_column(String(128), nullable=False)
    isin: Mapped[str | None] = mapped_column(String(32), nullable=True)
    instrumenttype: Mapped[str] = mapped_column(String(24), nullable=False, default="EQ")
    sector: Mapped[str] = mapped_column(String(64), nullable=False, default="UNKNOWN")
    market_cap_cr: Mapped[float | None] = mapped_column(Float, nullable=True)
    ttm_revenue_cr: Mapped[float | None] = mapped_column(Float, nullable=True)
    net_profit_cr: Mapped[float | None] = mapped_column(Float, nullable=True)
    debt_cr: Mapped[float | None] = mapped_column(Float, nullable=True)
    operating_cash_flow_cr: Mapped[float | None] = mapped_column(Float, nullable=True)
    split_adjusted: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    is_watchlist: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    surveillance_flags: Mapped[dict[str, Any] | None] = mapped_column(JSONB, nullable=True)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
        onupdate=func.now(),
    )


class NewsEvent(Base):
    """Permanent structured Qwen3 8B verdicts and Stage 1 triage logs."""

    __tablename__ = "news_events"

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    source: Mapped[str] = mapped_column(String(32), nullable=False)
    external_id: Mapped[str] = mapped_column(String(256), nullable=False, unique=True)
    symbol: Mapped[str | None] = mapped_column(String(32), nullable=True, index=True)
    title: Mapped[str] = mapped_column(Text, nullable=False)
    raw_url: Mapped[str | None] = mapped_column(Text, nullable=True)
    published_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    stage1_status: Mapped[str] = mapped_column(String(32), nullable=False, default="PENDING")
    event_type: Mapped[str | None] = mapped_column(String(64), nullable=True)
    intent_direction: Mapped[str | None] = mapped_column(String(24), nullable=True)
    materiality_score: Mapped[int | None] = mapped_column(Integer, nullable=True)
    priced_in_risk: Mapped[str | None] = mapped_column(String(24), nullable=True)
    key_numbers: Mapped[dict[str, Any] | None] = mapped_column(JSONB, nullable=True)
    summary: Mapped[str | None] = mapped_column(Text, nullable=True)
    llm_model: Mapped[str | None] = mapped_column(String(64), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )


class NewsVector(Base):
    """Short-term bge-small (384d) embeddings with 7-day TimescaleDB retention policy."""

    __tablename__ = "news_vectors"

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), primary_key=True, server_default=func.now()
    )
    news_event_id: Mapped[int | None] = mapped_column(
        BigInteger, ForeignKey("news_events.id", ondelete="CASCADE"), nullable=True
    )
    symbol: Mapped[str | None] = mapped_column(String(32), nullable=True, index=True)
    embedding: Mapped[list[float]] = mapped_column(Vector(384), nullable=False)


class FundamentalVector(Base):
    """Persistent multi-year annual report & concall Hybrid RAG chunks (halfvec 512 + tsvector)."""

    __tablename__ = "fundamental_vectors"
    __table_args__ = (
        Index("ix_fundamental_vectors_sym_fy", "symbol", "fiscal_year"),
        Index(
            "ix_fundamental_vectors_embedding_hnsw",
            "embedding",
            postgresql_using="hnsw",
            postgresql_ops={"embedding": "halfvec_cosine_ops"},
        ),
        Index(
            "ix_fundamental_vectors_search_tsv_gin",
            "search_tsv",
            postgresql_using="gin",
        ),
    )

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    symbol: Mapped[str] = mapped_column(String(32), nullable=False)
    fiscal_year: Mapped[str] = mapped_column(String(16), nullable=False)
    document_name: Mapped[str] = mapped_column(String(255), nullable=False)
    section_title: Mapped[str] = mapped_column(String(255), nullable=False)
    page_number: Mapped[int] = mapped_column(Integer, nullable=False)
    content_md: Mapped[str] = mapped_column(Text, nullable=False)
    embedding: Mapped[list[float]] = mapped_column(HALFVEC(512), nullable=False)
    search_tsv: Mapped[str | None] = mapped_column(
        TSVECTOR,
        Computed(
            "to_tsvector('english', "
            "coalesce(section_title, '') || ' ' || coalesce(content_md, ''))",
            persisted=True,
        ),
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )


class SwingRagScorecard(Base):
    """Pre-computed multi-year annual report quality and red-flag scorecards."""

    __tablename__ = "swing_rag_scorecards"

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    symbol: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    fiscal_years_covered: Mapped[list[str]] = mapped_column(JSONB, nullable=False)
    red_flag_detected: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    red_flag_details: Mapped[dict[str, Any] | None] = mapped_column(JSONB, nullable=True)
    growth_capex_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    management_promise_audit: Mapped[dict[str, Any] | None] = mapped_column(JSONB, nullable=True)
    overall_quality_score: Mapped[float] = mapped_column(Float, nullable=False)
    citations: Mapped[list[dict[str, Any]] | None] = mapped_column(JSONB, nullable=True)
    model_name: Mapped[str] = mapped_column(String(64), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )


class AlertHistory(Base):
    """Log of every generated analysis notification (Telegram + UI WebSocket)."""

    __tablename__ = "alerts_history"

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    alert_type: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    symbol: Mapped[str | None] = mapped_column(String(32), nullable=True, index=True)
    direction: Mapped[str | None] = mapped_column(String(16), nullable=True)
    confluence_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    regime: Mapped[str | None] = mapped_column(Text, nullable=True)
    entry_zone_low: Mapped[float | None] = mapped_column(Float, nullable=True)
    entry_zone_high: Mapped[float | None] = mapped_column(Float, nullable=True)
    stop_loss: Mapped[float | None] = mapped_column(Float, nullable=True)
    target_price: Mapped[float | None] = mapped_column(Float, nullable=True)
    suggested_qty: Mapped[int | None] = mapped_column(Integer, nullable=True)
    risk_inr: Mapped[float | None] = mapped_column(Float, nullable=True)
    sector_overlap_warning: Mapped[str | None] = mapped_column(Text, nullable=True)
    spread_status: Mapped[str | None] = mapped_column(Text, nullable=True)
    catalyst_summary: Mapped[str | None] = mapped_column(Text, nullable=True)
    payload: Mapped[dict[str, Any] | None] = mapped_column(JSONB, nullable=True)
    telegram_status: Mapped[str] = mapped_column(String(32), nullable=False, default="PENDING")
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )


class SignalOutcome(Base):
    """Post-alert outcome tracker for accuracy auditing and Phase-2 LightGBM training."""

    __tablename__ = "signal_outcomes"

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    alert_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("alerts_history.id", ondelete="CASCADE"), nullable=False, index=True
    )
    symbol: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    strategy_type: Mapped[str] = mapped_column(String(24), nullable=False)
    direction: Mapped[str] = mapped_column(String(16), nullable=False)
    entry_price: Mapped[float] = mapped_column(Float, nullable=False)
    stop_loss: Mapped[float] = mapped_column(Float, nullable=False)
    target_price: Mapped[float] = mapped_column(Float, nullable=False)
    status: Mapped[str] = mapped_column(String(24), nullable=False, default="OPEN", index=True)
    exit_price: Mapped[float | None] = mapped_column(Float, nullable=True)
    pnl_r_multiple: Mapped[float | None] = mapped_column(Float, nullable=True)
    evaluated_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    features_snapshot: Mapped[dict[str, Any] | None] = mapped_column(JSONB, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )


class RagIngestionJob(Base):
    """Persistent status tracking for queued Annual Report PDF ingestion jobs."""

    __tablename__ = "rag_ingestion_jobs"

    job_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    batch_id: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    symbol: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    fiscal_year: Mapped[str] = mapped_column(String(16), nullable=False)
    document_name: Mapped[str] = mapped_column(String(255), nullable=False)
    parser_mode: Mapped[str] = mapped_column(String(16), nullable=False, default="fast")
    engine_used: Mapped[str | None] = mapped_column(String(16), nullable=True)
    fallback_used: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    fallback_reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    status: Mapped[str] = mapped_column(String(24), nullable=False, default="queued", index=True)
    chunks_indexed: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
