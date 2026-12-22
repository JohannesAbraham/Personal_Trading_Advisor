"""Abstract market data contract and shared Pydantic v2 schemas (Read-Only)."""

from __future__ import annotations

import asyncio
import time
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from typing import Literal
from zoneinfo import ZoneInfo

from pydantic import BaseModel

IST = ZoneInfo("Asia/Kolkata")

Timeframe = Literal[
    "ONE_MINUTE",
    "FIVE_MINUTE",
    "FIFTEEN_MINUTE",
    "THIRTY_MINUTE",
    "ONE_HOUR",
    "ONE_DAY",
]

TIMEFRAME_MINUTES: dict[Timeframe, int] = {
    "ONE_MINUTE": 1,
    "FIVE_MINUTE": 5,
    "FIFTEEN_MINUTE": 15,
    "THIRTY_MINUTE": 30,
    "ONE_HOUR": 60,
    "ONE_DAY": 1440,
}

# Updated SmartAPI AMXIDX index tokens (never use legacy 26000).
INDEX_SYMBOL_TO_TOKEN: dict[str, str] = {
    "NIFTY": "99926000",
    "NIFTY 50": "99926000",
    "NIFTY50": "99926000",
    "INDIAVIX": "99926017",
    "INDIA VIX": "99926017",
    "BANKNIFTY": "99926009",
    "NIFTY BANK": "99926009",
}


class Candle(BaseModel):
    """Normalized OHLCV candle in UTC."""

    symbol: str
    symbol_token: str
    timeframe: Timeframe
    timestamp: datetime  # Timezone-aware UTC datetime
    open: float
    high: float
    low: float
    close: float
    volume: int


class Tick(BaseModel):
    """Normalized market tick with rupee prices and UTC exchange timestamp."""

    symbol: str
    symbol_token: str
    ltp: float  # Converted from paise -> rupees (/ 100)
    volume: int
    exchange_timestamp: datetime


class DepthLevel(BaseModel):
    """Single level in 5-level order book depth."""

    price: float
    quantity: int
    orders: int


class MarketDepthSnapshot(BaseModel):
    """5-level Snap Quote market depth and circuit limit snapshot."""

    symbol: str
    symbol_token: str
    ltp: float
    upper_circuit: float
    lower_circuit: float
    best_bid: float
    best_ask: float
    spread_pct: float
    top5_buy: list[DepthLevel]
    top5_sell: list[DepthLevel]


class FeedHealth(BaseModel):
    """Read-only feed health status exposed to the UI Status Bar."""

    provider: Literal["angelone", "mock"]
    session_active: bool
    websocket_connected: bool
    subscribed_count: int
    last_tick_at: datetime | None
    is_stale: bool  # True if >10s without tick during market hours
    degraded: bool = False
    degraded_reason: str | None = None


def ensure_utc(dt: datetime) -> datetime:
    """Convert any datetime to timezone-aware UTC."""
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def is_nse_market_hours(dt_utc: datetime | None = None) -> bool:
    """Return True if dt falls within NSE trading hours (09:15-15:30 IST, non-holiday Mon-Fri)."""
    from backend.shared.filters.holidays import is_nse_trading_day

    target = ensure_utc(dt_utc or datetime.now(UTC))
    if not is_nse_trading_day(target):
        return False
    now_ist = target.astimezone(IST)
    minutes_of_day = now_ist.hour * 60 + now_ist.minute
    return (9 * 60 + 15) <= minutes_of_day < (15 * 60 + 30)


class MarketDataAdapter(ABC):
    """Abstract read-only interface for all market data providers."""

    @abstractmethod
    async def connect(self) -> None: ...

    @abstractmethod
    async def sync_scrip_master(self) -> int: ...

    @abstractmethod
    async def get_historical_candles(
        self,
        symbol: str,
        timeframe: Timeframe,
        from_dt: datetime,
        to_dt: datetime,
    ) -> list[Candle]: ...

    @abstractmethod
    async def get_market_depth(self, symbol: str) -> MarketDepthSnapshot: ...

    @abstractmethod
    def stream_ticks(self, symbols: list[str]) -> AsyncIterator[Tick]: ...

    @abstractmethod
    def get_health(self) -> FeedHealth: ...

    async def backfill_historical_candles(
        self,
        symbol: str,
        timeframe: Timeframe,
        from_dt: datetime,
        to_dt: datetime,
        *,
        chunk_days: int = 90,
        max_requests_per_second: float = 2.0,
    ) -> list[Candle]:
        """Pull historical candles in rate-limited <=90-day chunks (<=2 req/s for SmartAPI)."""
        start_utc = ensure_utc(from_dt)
        end_utc = ensure_utc(to_dt)
        if start_utc >= end_utc:
            return []
        if not 1 <= chunk_days <= 90:
            raise ValueError("chunk_days must be between 1 and 90")
        if max_requests_per_second <= 0 or max_requests_per_second > 2.0:
            raise ValueError("max_requests_per_second must be in (0, 2.0]")

        min_interval = 1.0 / max_requests_per_second
        deduped: dict[datetime, Candle] = {}
        cursor = start_utc
        last_request_at: float | None = None

        while cursor < end_utc:
            chunk_end = min(cursor + timedelta(days=chunk_days), end_utc)
            if last_request_at is not None:
                elapsed = time.monotonic() - last_request_at
                remaining = min_interval - elapsed
                if remaining > 0:
                    await asyncio.sleep(remaining)

            last_request_at = time.monotonic()
            candles = await self.get_historical_candles(symbol, timeframe, cursor, chunk_end)
            for candle in candles:
                ts = ensure_utc(candle.timestamp)
                if ts not in deduped:
                    deduped[ts] = candle.model_copy(update={"timestamp": ts})

            cursor = chunk_end

        return [deduped[ts] for ts in sorted(deduped)]
