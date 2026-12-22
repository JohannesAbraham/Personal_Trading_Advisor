"""System readiness and live-cutover preflight diagnostics API."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query, Request

from backend.shared.config import get_settings
from backend.shared.diagnostics import PreflightReport, run_preflight_checks
from backend.shared.fundamentals import FundamentalsSyncReport, sync_watchlist_fundamentals

router = APIRouter(prefix="/api/system", tags=["system-diagnostics"])


@router.get("/preflight", response_model=PreflightReport)
async def get_system_preflight(
    request: Request,
    force: bool = Query(False),
) -> PreflightReport:
    """Verify TimescaleDB policies, Ollama, Market Data readiness, and Telegram."""
    settings = getattr(request.app.state, "settings", None) or get_settings()
    return await run_preflight_checks(
        settings=settings,
        session_factory=getattr(request.app.state, "session_factory", None),
        adapter=getattr(request.app.state, "market_data_adapter", None),
        notifier=getattr(request.app.state, "telegram_notifier", None),
        ollama_client=getattr(request.app.state, "preflight_http_client", None),
        ollama_timeout_seconds=60.0,
        coordinator=getattr(request.app.state, "ollama_coordinator", None),
        force=force,
        cache=getattr(request.app.state, "preflight_cache", None),
    )


@router.post("/sync-fundamentals", response_model=FundamentalsSyncReport)
async def trigger_fundamentals_sync(request: Request) -> FundamentalsSyncReport:
    """Populate company_fundamentals for watchlist symbols via live yfinance (.NS) calls."""
    session_factory = getattr(request.app.state, "session_factory", None)
    if session_factory is None:
        raise HTTPException(status_code=503, detail="Database session unavailable")
    return await sync_watchlist_fundamentals(session_factory, delay_seconds=1.0)
