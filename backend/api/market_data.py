"""Read-only Market Data and System Status API endpoints."""

from __future__ import annotations

import logging
from datetime import UTC, datetime, timedelta
from typing import Any

from fastapi import APIRouter, HTTPException, Query, Request
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert as pg_insert

from backend.shared.config import Settings
from backend.shared.db.models import CompanyFundamental
from backend.shared.market_data.base import (
    Candle,
    FeedHealth,
    MarketDataAdapter,
    MarketDepthSnapshot,
    Timeframe,
)
from backend.shared.market_data.persistence import load_candles, upsert_candles

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api", tags=["market-data"])


class SyncScripsResponse(BaseModel):
    provider: str
    synced_count: int
    synced_at: datetime


class BackfillRequest(BaseModel):
    symbol: str
    timeframe: Timeframe = "ONE_DAY"
    days: int = 365


class BackfillResponse(BaseModel):
    symbol: str
    timeframe: Timeframe
    candle_count: int
    from_dt: datetime
    to_dt: datetime


class AddWatchlistRequest(BaseModel):
    symbol: str
    sector: str | None = None


class WatchlistInstrument(BaseModel):
    symbol: str
    symboltoken: str
    name: str
    instrumenttype: str
    sector: str
    market_cap_cr: float | None = None
    ttm_revenue_cr: float | None = None
    net_profit_cr: float | None = None
    debt_cr: float | None = None
    operating_cash_flow_cr: float | None = None
    is_watchlist: bool = True
    surveillance_flags: dict[str, Any] | None = None


class SystemStatusResponse(BaseModel):
    app_mode: str
    feed_health: FeedHealth
    config: dict[str, str | int | float | bool]
    regime_status: str
    regime_detail: dict[str, Any] | None = None
    telegram_status: str


def _get_adapter(request: Request) -> MarketDataAdapter:
    return request.app.state.market_data_adapter


@router.get("/system/status", response_model=SystemStatusResponse)
async def get_system_status(request: Request) -> SystemStatusResponse:
    """Return read-only non-secret system status for the UI Status Bar."""
    settings: Settings = request.app.state.settings
    adapter = _get_adapter(request)
    telegram_status = "DRY_RUN" if settings.telegram_dry_run else (
        "CONNECTED" if settings.telegram_bot_token else "UNCONFIGURED"
    )
    analyzer = getattr(request.app.state, "intraday_analyzer", None)
    regime_snapshot = getattr(analyzer, "latest_regime", None) if analyzer else None
    if regime_snapshot is not None:
        vix_str = (
            f"{regime_snapshot.india_vix:.2f}"
            if regime_snapshot.india_vix is not None
            else "—"
        )
        regime_status = f"{regime_snapshot.regime} (VIX {vix_str})"
    else:
        regime_status = "EVALUATING"
    return SystemStatusResponse(
        app_mode=settings.app_mode,
        feed_health=adapter.get_health(),
        config=settings.public_summary(),
        regime_status=regime_status,
        regime_detail=(
            regime_snapshot.model_dump(mode="json") if regime_snapshot is not None else None
        ),
        telegram_status=telegram_status,
    )


@router.get("/market-data/health", response_model=FeedHealth)
async def get_market_data_health(request: Request) -> FeedHealth:
    """Return active market data provider session & WebSocket health."""
    adapter = _get_adapter(request)
    return adapter.get_health()


@router.post("/market-data/reconnect", response_model=FeedHealth)
async def reconnect_market_data(request: Request) -> FeedHealth:
    """Reconnect market data session and restart background tick stream."""
    adapter = _get_adapter(request)
    try:
        await adapter.connect()
        restart_fn = getattr(request.app.state, "restart_tick_stream", None)
        if callable(restart_fn):
            await restart_fn()
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=502, detail=f"Reconnect failed: {exc}") from exc

    health = adapter.get_health()
    broadcaster = getattr(request.app.state, "broadcaster", None)
    if broadcaster is not None:
        await broadcaster.publish_health(health)
    return health


@router.post("/market-data/sync-scrips", response_model=SyncScripsResponse)
async def sync_market_scrips(request: Request) -> SyncScripsResponse:
    """Sync NSE -EQ equities and AMXIDX indices from SmartAPI scrip master."""
    adapter = _get_adapter(request)
    try:
        count = await adapter.sync_scrip_master()
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=502, detail=f"Scrip sync failed: {exc}") from exc

    health = adapter.get_health()
    return SyncScripsResponse(
        provider=health.provider,
        synced_count=count,
        synced_at=datetime.now(UTC),
    )


@router.get("/market-data/watchlist", response_model=list[WatchlistInstrument])
async def get_watchlist(request: Request) -> list[WatchlistInstrument]:
    """Return tracked NSE indices (99926000/99926017/99926009) and equity watchlist from DB."""
    surveillance = getattr(request.app.state, "surveillance_registry", None)
    session_factory = getattr(request.app.state, "session_factory", None)
    if session_factory is not None:
        async with session_factory() as session:
            stmt = (
                select(CompanyFundamental)
                .where(CompanyFundamental.is_watchlist.is_(True))
                .order_by(CompanyFundamental.instrumenttype.asc(), CompanyFundamental.symbol.asc())
            )
            result = await session.execute(stmt)
            rows = list(result.scalars().all())
            return [
                WatchlistInstrument(
                    symbol=r.symbol,
                    symboltoken=r.symboltoken,
                    name=r.name,
                    instrumenttype=r.instrumenttype,
                    sector=r.sector,
                    market_cap_cr=r.market_cap_cr,
                    ttm_revenue_cr=r.ttm_revenue_cr,
                    net_profit_cr=r.net_profit_cr,
                    debt_cr=r.debt_cr,
                    operating_cash_flow_cr=r.operating_cash_flow_cr,
                    is_watchlist=r.is_watchlist,
                    surveillance_flags=(
                        r.surveillance_flags
                        or (
                            surveillance.format_flags_for_symbol(r.symbol)
                            if surveillance
                            else None
                        )
                    ),
                )
                for r in rows
            ]

    test_watchlist: list[dict[str, Any]] = getattr(request.app.state, "test_watchlist", [])
    return [
        WatchlistInstrument(
            symbol=item["symbol"],
            symboltoken=item["symboltoken"],
            name=item["name"],
            instrumenttype=item.get("instrumenttype", "EQ"),
            sector=item.get("sector", "UNKNOWN"),
            market_cap_cr=item.get("market_cap_cr"),
            ttm_revenue_cr=item.get("ttm_revenue_cr"),
            net_profit_cr=item.get("net_profit_cr"),
            debt_cr=item.get("debt_cr"),
            operating_cash_flow_cr=item.get("operating_cash_flow_cr"),
            is_watchlist=item.get("is_watchlist", True),
            surveillance_flags=(
                surveillance.format_flags_for_symbol(item["symbol"]) if surveillance else None
            ),
        )
        for item in test_watchlist
    ]


@router.post("/market-data/watchlist", response_model=WatchlistInstrument)
async def add_watchlist_symbol(
    request: Request,
    body: AddWatchlistRequest,
) -> WatchlistInstrument:
    """Flag a synced NSE symbol for watchlist tracking (no fake financial values)."""
    sym = body.symbol.strip().upper()
    if sym and not sym.endswith("-EQ") and sym not in {"NIFTY", "INDIAVIX", "BANKNIFTY"}:
        sym = f"{sym}-EQ"
    if not sym:
        raise HTTPException(status_code=400, detail="Symbol is required")

    session_factory = getattr(request.app.state, "session_factory", None)
    if session_factory is None:
        raise HTTPException(status_code=503, detail="Database session unavailable")

    adapter = _get_adapter(request)
    async with session_factory() as session:
        existing = await session.get(CompanyFundamental, sym)
        if existing is not None:
            existing.is_watchlist = True
            if body.sector and existing.sector == "UNKNOWN":
                existing.sector = body.sector.strip().upper()
            await session.commit()
            await session.refresh(existing)
            return WatchlistInstrument(
                symbol=existing.symbol,
                symboltoken=existing.symboltoken,
                name=existing.name,
                instrumenttype=existing.instrumenttype,
                sector=existing.sector,
                market_cap_cr=existing.market_cap_cr,
                ttm_revenue_cr=existing.ttm_revenue_cr,
                net_profit_cr=existing.net_profit_cr,
                debt_cr=existing.debt_cr,
                operating_cash_flow_cr=existing.operating_cash_flow_cr,
                is_watchlist=existing.is_watchlist,
                surveillance_flags=existing.surveillance_flags,
            )

        resolve_fn = getattr(adapter, "resolve_token", None)
        if not callable(resolve_fn):
            raise HTTPException(
                status_code=404,
                detail=f"{sym} not found in scrip master. Run Sync Scrips first.",
            )
        try:
            token = str(resolve_fn(sym))
        except KeyError as exc:
            raise HTTPException(
                status_code=404,
                detail=f"{sym} not found in scrip master. Run Sync Scrips first.",
            ) from exc

        stmt = (
            pg_insert(CompanyFundamental)
            .values(
                symbol=sym,
                symboltoken=token,
                name=sym.removesuffix("-EQ"),
                instrumenttype="AMXIDX" if sym in {"NIFTY", "INDIAVIX", "BANKNIFTY"} else "EQ",
                sector=(body.sector or "UNKNOWN").strip().upper(),
                is_watchlist=True,
                split_adjusted=True,
            )
            .on_conflict_do_update(
                index_elements=["symbol"],
                set_={"is_watchlist": True, "symboltoken": token},
            )
        )
        await session.execute(stmt)
        await session.commit()
        created = await session.get(CompanyFundamental, sym)
        assert created is not None
        return WatchlistInstrument(
            symbol=created.symbol,
            symboltoken=created.symboltoken,
            name=created.name,
            instrumenttype=created.instrumenttype,
            sector=created.sector,
            market_cap_cr=created.market_cap_cr,
            ttm_revenue_cr=created.ttm_revenue_cr,
            net_profit_cr=created.net_profit_cr,
            debt_cr=created.debt_cr,
            operating_cash_flow_cr=created.operating_cash_flow_cr,
            is_watchlist=created.is_watchlist,
            surveillance_flags=created.surveillance_flags,
        )


@router.delete("/market-data/watchlist/{symbol}")
async def remove_watchlist_symbol(request: Request, symbol: str) -> dict[str, str]:
    """Remove a symbol from active watchlist tracking."""
    sym = symbol.strip().upper()
    session_factory = getattr(request.app.state, "session_factory", None)
    if session_factory is None:
        raise HTTPException(status_code=503, detail="Database session unavailable")
    async with session_factory() as session:
        existing = await session.get(CompanyFundamental, sym)
        if existing is None:
            raise HTTPException(status_code=404, detail=f"{sym} not found")
        existing.is_watchlist = False
        await session.commit()
    return {"symbol": sym, "status": "removed"}


@router.get("/market-data/candles", response_model=list[Candle])
async def get_candles(
    request: Request,
    symbol: str = Query(..., min_length=1),
    timeframe: Timeframe = Query("FIVE_MINUTE"),
    limit: int = Query(200, ge=1, le=2000),
) -> list[Candle]:
    """Return real persisted TimescaleDB candles or live broker candles (no synthetic fallback)."""
    session_factory = getattr(request.app.state, "session_factory", None)
    if session_factory is not None:
        async with session_factory() as session:
            db_candles = await load_candles(session, symbol, timeframe, limit=limit)
            if db_candles:
                return db_candles

    adapter = _get_adapter(request)
    to_dt = datetime.now(UTC)
    lookback_days = 180 if timeframe == "ONE_DAY" else 14
    try:
        candles = await adapter.get_historical_candles(
            symbol=symbol,
            timeframe=timeframe,
            from_dt=to_dt - timedelta(days=lookback_days),
            to_dt=to_dt,
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "Market data candle fetch failed for %s (%s); returning persisted DB rows only: %s",
            symbol,
            timeframe,
            exc,
        )
        return []

    if session_factory is not None and candles:
        async with session_factory() as session:
            await upsert_candles(session, candles)
    return candles[-limit:]


@router.get("/market-data/depth/{symbol}", response_model=MarketDepthSnapshot)
async def get_depth(request: Request, symbol: str) -> MarketDepthSnapshot:
    """Return 5-level Snap Quote market depth and circuit boundaries."""
    adapter = _get_adapter(request)
    try:
        return await adapter.get_market_depth(symbol)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=503, detail=f"Depth unavailable: {exc}") from exc


@router.post("/market-data/backfill", response_model=BackfillResponse)
async def trigger_backfill(request: Request, body: BackfillRequest) -> BackfillResponse:
    """Trigger chunked 90-day historical backfill for VectorBT / warm-up."""
    if not 1 <= body.days <= 730:
        raise HTTPException(status_code=400, detail="days must be between 1 and 730")

    adapter = _get_adapter(request)
    to_dt = datetime.now(UTC)
    from_dt = to_dt - timedelta(days=body.days)
    candles = await adapter.backfill_historical_candles(
        symbol=body.symbol,
        timeframe=body.timeframe,
        from_dt=from_dt,
        to_dt=to_dt,
    )

    session_factory = getattr(request.app.state, "session_factory", None)
    if session_factory is not None and candles:
        async with session_factory() as session:
            await upsert_candles(session, candles)

    return BackfillResponse(
        symbol=body.symbol,
        timeframe=body.timeframe,
        candle_count=len(candles),
        from_dt=from_dt,
        to_dt=to_dt,
    )
