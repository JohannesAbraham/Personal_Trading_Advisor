"""Database persistence helpers for candles and scrip master records."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession

from backend.shared.db.models import CandleRecord, CompanyFundamental
from backend.shared.market_data.base import Candle, MarketDataAdapter, Timeframe, ensure_utc


async def upsert_candles(session: AsyncSession, candles: list[Candle]) -> int:
    """Idempotently upsert normalized UTC candles into the TimescaleDB candles hypertable."""
    if not candles:
        return 0

    rows = [
        {
            "symbol": c.symbol,
            "symbol_token": c.symbol_token,
            "timeframe": c.timeframe,
            "timestamp": ensure_utc(c.timestamp),
            "open": c.open,
            "high": c.high,
            "low": c.low,
            "close": c.close,
            "volume": c.volume,
        }
        for c in candles
    ]

    # Chunk inserts to keep PostgreSQL bind parameter count safely below 32,767.
    batch_size = 2000
    for idx in range(0, len(rows), batch_size):
        batch = rows[idx : idx + batch_size]
        stmt = insert(CandleRecord).values(batch)
        stmt = stmt.on_conflict_do_update(
            index_elements=["symbol", "timeframe", "timestamp"],
            set_={
                "symbol_token": stmt.excluded.symbol_token,
                "open": stmt.excluded.open,
                "high": stmt.excluded.high,
                "low": stmt.excluded.low,
                "close": stmt.excluded.close,
                "volume": stmt.excluded.volume,
            },
        )
        await session.execute(stmt)

    await session.commit()
    return len(rows)


async def load_candles(
    session: AsyncSession,
    symbol: str,
    timeframe: Timeframe,
    *,
    from_dt: datetime | None = None,
    to_dt: datetime | None = None,
    limit: int = 500,
) -> list[Candle]:
    """Query historical candles ordered chronologically."""
    stmt = select(CandleRecord).where(
        CandleRecord.symbol == symbol,
        CandleRecord.timeframe == timeframe,
    )
    if from_dt is not None:
        stmt = stmt.where(CandleRecord.timestamp >= ensure_utc(from_dt))
    if to_dt is not None:
        stmt = stmt.where(CandleRecord.timestamp <= ensure_utc(to_dt))

    stmt = stmt.order_by(CandleRecord.timestamp.desc()).limit(limit)
    result = await session.execute(stmt)
    records = list(result.scalars().all())
    records.reverse()
    return [
        Candle(
            symbol=r.symbol,
            symbol_token=r.symbol_token,
            timeframe=r.timeframe,  # type: ignore[arg-type]
            timestamp=ensure_utc(r.timestamp),
            open=r.open,
            high=r.high,
            low=r.low,
            close=r.close,
            volume=r.volume,
        )
        for r in records
    ]


async def upsert_scrip_master_entries(
    session: AsyncSession,
    entries: list[dict[str, Any]],
) -> int:
    """Upsert filtered NSE equities and AMXIDX indices into company_fundamentals."""
    if not entries:
        return 0

    batch_size = 1000
    for idx in range(0, len(entries), batch_size):
        batch = entries[idx : idx + batch_size]
        stmt = insert(CompanyFundamental).values(batch)
        stmt = stmt.on_conflict_do_update(
            index_elements=["symbol"],
            set_={
                "symboltoken": stmt.excluded.symboltoken,
                "name": stmt.excluded.name,
                "isin": stmt.excluded.isin,
                "instrumenttype": stmt.excluded.instrumenttype,
            },
        )
        await session.execute(stmt)

    await session.commit()
    return len(entries)


async def backfill_and_store_candles(
    session: AsyncSession,
    adapter: MarketDataAdapter,
    symbol: str,
    timeframe: Timeframe,
    from_dt: datetime,
    to_dt: datetime,
    *,
    chunk_days: int = 90,
    max_requests_per_second: float = 2.0,
) -> int:
    """Backfill 90-day historical chunks via adapter and store into TimescaleDB."""
    candles = await adapter.backfill_historical_candles(
        symbol=symbol,
        timeframe=timeframe,
        from_dt=from_dt,
        to_dt=to_dt,
        chunk_days=chunk_days,
        max_requests_per_second=max_requests_per_second,
    )
    return await upsert_candles(session, candles)
