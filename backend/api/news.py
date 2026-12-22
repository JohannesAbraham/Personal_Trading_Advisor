"""FastAPI routes for News & Filings ingestion, Stage 1 inspection, and Alerts history."""

from __future__ import annotations

from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Query, Request
from pydantic import BaseModel

from backend.shared.config import Settings
from backend.shared.news_ai.scrapers import fetch_all_news_sources
from backend.shared.news_ai.service import (
    IngestionSummary,
    NewsEventView,
    ingest_news_items,
    query_news_events,
)
from backend.shared.notifications.telegram import TelegramNotifier, load_watchlist_symbols

router = APIRouter(prefix="/api", tags=["news-and-alerts"])


class IngestNewsRequest(BaseModel):
    mode: Literal["live", "fixture", "both"] = "live"


class AlertHistoryResponse(BaseModel):
    dry_run: bool
    retry_queue_size: int
    alerts: list[dict[str, Any]]


@router.get("/news/events", response_model=list[NewsEventView])
async def list_news_events(
    request: Request,
    symbol: str | None = Query(None),
    stage1_status: str | None = Query(None),
    min_materiality: int | None = Query(None, ge=1, le=10),
    limit: int = Query(100, ge=1, le=500),
) -> list[NewsEventView]:
    """List triaged Stage 1 and Qwen3 8B scored news events."""
    return await query_news_events(
        session_factory=getattr(request.app.state, "session_factory", None),
        memory_store=getattr(request.app.state, "news_memory_store", None),
        symbol=symbol,
        stage1_status=stage1_status,
        min_materiality=min_materiality,
        limit=limit,
    )


@router.post("/news/ingest", response_model=IngestionSummary)
async def trigger_news_ingestion(
    request: Request,
    body: IngestNewsRequest,
) -> IngestionSummary:
    """Fetch live BSE/NSE/RSS announcements and run Stage 1 + Qwen3 8B + Telegram."""
    settings: Settings = request.app.state.settings
    if body.mode != "live":
        raise HTTPException(status_code=404, detail="Not Found")

    session_factory = getattr(request.app.state, "session_factory", None)
    watchlist_list = await load_watchlist_symbols(session_factory)
    known_symbols = set(watchlist_list)

    items = await fetch_all_news_sources(known_symbols=known_symbols)

    return await ingest_news_items(
        items,
        settings=settings,
        filter_pipeline=request.app.state.news_filter,
        scorer=request.app.state.news_scorer,
        notifier=getattr(request.app.state, "telegram_notifier", None),
        broadcaster=getattr(request.app.state, "broadcaster", None),
        session_factory=session_factory,
        memory_store=getattr(request.app.state, "news_memory_store", None),
        adapter=getattr(request.app.state, "market_data_adapter", None),
    )


@router.get("/alerts/history", response_model=AlertHistoryResponse)
async def get_alerts_history(
    request: Request,
    limit: int = Query(50, ge=1, le=200),
) -> AlertHistoryResponse:
    """Return recent Telegram/UI notifications and retry queue count."""
    notifier: TelegramNotifier = request.app.state.telegram_notifier
    alerts = await notifier.list_recent_alerts(limit=limit)
    return AlertHistoryResponse(
        dry_run=notifier.dry_run,
        retry_queue_size=len(notifier.retry_queue),
        alerts=alerts,
    )


@router.post("/alerts/flush-retries")
async def flush_alert_retries(request: Request) -> dict[str, int]:
    """Attempt re-delivery of queued Telegram alerts."""
    notifier: TelegramNotifier = request.app.state.telegram_notifier
    delivered = await notifier.flush_retry_queue()
    return {
        "delivered": delivered,
        "remaining_retry_queue": len(notifier.retry_queue),
    }
