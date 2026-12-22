"""Deterministic offline MockMarketDataAdapter for dev, weekend preview, and pytest."""

from __future__ import annotations

import asyncio
import hashlib
import math
import random
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta

from backend.shared.db.seeds import DEFAULT_INDEX_INSTRUMENTS
from backend.shared.market_data.base import (
    TIMEFRAME_MINUTES,
    Candle,
    DepthLevel,
    FeedHealth,
    MarketDataAdapter,
    MarketDepthSnapshot,
    Tick,
    Timeframe,
    ensure_utc,
)

BASE_PRICES: dict[str, float] = {
    "NIFTY": 24350.0,
    "INDIAVIX": 13.85,
    "BANKNIFTY": 52180.0,
    "RELIANCE-EQ": 1295.0,
    "TCS-EQ": 4120.0,
    "HDFCBANK-EQ": 1735.0,
    "INFY-EQ": 1865.0,
    "ICICIBANK-EQ": 1280.0,
    "SBIN-EQ": 825.0,
    "LT-EQ": 3640.0,
    "TATAMOTORS-EQ": 890.0,
}


MOCK_EQUITY_TOKENS: dict[str, str] = {
    "RELIANCE-EQ": "2885",
    "TCS-EQ": "11536",
    "HDFCBANK-EQ": "1333",
    "INFY-EQ": "1594",
    "ICICIBANK-EQ": "4963",
    "SBIN-EQ": "3045",
    "LT-EQ": "11483",
    "TATAMOTORS-EQ": "3456",
}


class MockMarketDataAdapter(MarketDataAdapter):
    """Realistic offline NSE market data simulator with injectable edge scenarios."""

    def __init__(
        self,
        *,
        tick_interval_seconds: float = 1.0,
        stale_threshold_seconds: int = 10,
        simulate_stale_tick: bool = False,
        wide_spread_symbols: set[str] | None = None,
        near_circuit_symbols: set[str] | None = None,
    ) -> None:
        self._tick_interval_seconds = tick_interval_seconds
        self._stale_threshold_seconds = stale_threshold_seconds
        self.simulate_stale_tick = simulate_stale_tick
        self.wide_spread_symbols = set(wide_spread_symbols or set())
        self.near_circuit_symbols = set(near_circuit_symbols or set())

        self._session_active = False
        self._websocket_connected = False
        self._subscribed_symbols: list[str] = []
        self._last_tick_at: datetime | None = None
        self._symbol_tokens: dict[str, str] = {
            **{row["symbol"]: row["symboltoken"] for row in DEFAULT_INDEX_INSTRUMENTS},
            **MOCK_EQUITY_TOKENS,
        }
        self._last_prices: dict[str, float] = dict(BASE_PRICES)
        self._cum_volumes: dict[str, int] = {sym: 120_000 for sym in self._symbol_tokens}

    def resolve_token(self, symbol: str) -> str:
        """Resolve canonical symbol or index alias to SmartAPI token."""
        if symbol in self._symbol_tokens:
            return self._symbol_tokens[symbol]
        # Deterministic fallback token for custom test symbols
        return str(10000 + (int(hashlib.md5(symbol.encode()).hexdigest()[:6], 16) % 89999))

    async def connect(self) -> None:
        self._session_active = True

    async def sync_scrip_master(self) -> int:
        return len(self._symbol_tokens)

    async def get_historical_candles(
        self,
        symbol: str,
        timeframe: Timeframe,
        from_dt: datetime,
        to_dt: datetime,
    ) -> list[Candle]:
        start_utc = ensure_utc(from_dt)
        end_utc = ensure_utc(to_dt)
        if start_utc >= end_utc:
            return []

        token = self.resolve_token(symbol)
        step = timedelta(minutes=TIMEFRAME_MINUTES[timeframe])
        seed_int = int(hashlib.md5(f"{symbol}:{timeframe}".encode()).hexdigest()[:8], 16)
        rng = random.Random(seed_int)

        price = BASE_PRICES.get(symbol, 1000.0)
        candles: list[Candle] = []
        cursor = start_utc
        max_bars = 5000

        while cursor < end_utc and len(candles) < max_bars:
            drift = math.sin(cursor.timestamp() / 14400.0) * 0.002 + rng.uniform(-0.004, 0.0045)
            open_px = round(price, 2)
            close_px = round(max(1.0, open_px * (1.0 + drift)), 2)
            wick_up = abs(rng.uniform(0.0005, 0.003)) * open_px
            wick_down = abs(rng.uniform(0.0005, 0.003)) * open_px
            high_px = round(max(open_px, close_px) + wick_up, 2)
            low_px = round(max(0.5, min(open_px, close_px) - wick_down), 2)
            volume = (
                0
                if symbol in {"NIFTY", "INDIAVIX", "BANKNIFTY"}
                else rng.randint(8000, 125000)
            )

            candles.append(
                Candle(
                    symbol=symbol,
                    symbol_token=token,
                    timeframe=timeframe,
                    timestamp=cursor,
                    open=open_px,
                    high=high_px,
                    low=low_px,
                    close=close_px,
                    volume=volume,
                )
            )
            price = close_px
            cursor += step

        return candles

    async def get_market_depth(self, symbol: str) -> MarketDepthSnapshot:
        token = self.resolve_token(symbol)
        ltp = round(self._last_prices.get(symbol, BASE_PRICES.get(symbol, 1000.0)), 2)

        if symbol in self.near_circuit_symbols:
            upper_circuit = round(ltp * 1.006, 2)  # Within 0.6% (< 1.5% threshold)
            lower_circuit = round(ltp * 0.85, 2)
        else:
            upper_circuit = round(ltp * 1.10, 2)
            lower_circuit = round(ltp * 0.90, 2)

        half_spread = ltp * (0.0025 if symbol in self.wide_spread_symbols else 0.0002)
        best_bid = round(ltp - half_spread, 2)
        best_ask = round(ltp + half_spread, 2)
        spread_pct = round(((best_ask - best_bid) / ltp) * 100.0, 4)

        tick_size = 0.05
        top5_buy = [
            DepthLevel(
                price=round(best_bid - i * tick_size, 2),
                quantity=150 * (i + 1),
                orders=3 + i,
            )
            for i in range(5)
        ]
        top5_sell = [
            DepthLevel(
                price=round(best_ask + i * tick_size, 2),
                quantity=140 * (i + 1),
                orders=2 + i,
            )
            for i in range(5)
        ]

        return MarketDepthSnapshot(
            symbol=symbol,
            symbol_token=token,
            ltp=ltp,
            upper_circuit=upper_circuit,
            lower_circuit=lower_circuit,
            best_bid=best_bid,
            best_ask=best_ask,
            spread_pct=spread_pct,
            top5_buy=top5_buy,
            top5_sell=top5_sell,
        )

    async def stream_ticks(self, symbols: list[str]) -> AsyncIterator[Tick]:
        if not self._session_active:
            await self.connect()
        self._subscribed_symbols = list(symbols)
        self._websocket_connected = True
        rng = random.Random(42)

        try:
            while self._websocket_connected:
                now = datetime.now(UTC)
                for symbol in self._subscribed_symbols:
                    token = self.resolve_token(symbol)
                    prev = self._last_prices.get(symbol, BASE_PRICES.get(symbol, 1000.0))
                    new_ltp = round(max(1.0, prev * (1.0 + rng.uniform(-0.0012, 0.0012))), 2)
                    self._last_prices[symbol] = new_ltp
                    vol_inc = (
                        0
                        if symbol in {"NIFTY", "INDIAVIX", "BANKNIFTY"}
                        else rng.randint(25, 400)
                    )
                    self._cum_volumes[symbol] = self._cum_volumes.get(symbol, 50_000) + vol_inc

                    if not self.simulate_stale_tick:
                        self._last_tick_at = now

                    yield Tick(
                        symbol=symbol,
                        symbol_token=token,
                        ltp=new_ltp,
                        volume=self._cum_volumes[symbol],
                        exchange_timestamp=now,
                    )
                await asyncio.sleep(self._tick_interval_seconds)
        finally:
            self._websocket_connected = False

    def get_health(self) -> FeedHealth:
        now = datetime.now(UTC)
        is_stale = self.simulate_stale_tick or (
            self._websocket_connected
            and self._last_tick_at is not None
            and (now - self._last_tick_at).total_seconds() > self._stale_threshold_seconds
        )
        return FeedHealth(
            provider="mock",
            session_active=self._session_active,
            websocket_connected=self._websocket_connected,
            subscribed_count=len(self._subscribed_symbols),
            last_tick_at=self._last_tick_at,
            is_stale=is_stale,
        )
