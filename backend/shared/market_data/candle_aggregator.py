"""IST 09:15-aligned Tick-to-Candle Aggregator for 5m / 30m / 1H bars."""

from __future__ import annotations

import inspect
import math
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from typing import Literal
from zoneinfo import ZoneInfo

from backend.shared.market_data.base import TIMEFRAME_MINUTES, Candle, Tick, Timeframe, ensure_utc

IST = ZoneInfo("Asia/Kolkata")
NSE_OPEN_TIME = time(9, 15)
NSE_CLOSE_TIME = time(15, 30)

CandleCloseHandler = Callable[[Candle], Awaitable[None] | None]


def _to_utc(ts: datetime) -> datetime:
    return ts.replace(tzinfo=UTC) if ts.tzinfo is None else ts.astimezone(UTC)


@dataclass
class _WorkingBar:
    symbol: str
    symbol_token: str
    timeframe: Timeframe
    bucket_start_utc: datetime
    bucket_end_utc: datetime
    open: float
    high: float
    low: float
    close: float
    volume: int

    def to_candle(self) -> Candle:
        return Candle(
            symbol=self.symbol,
            symbol_token=self.symbol_token,
            timeframe=self.timeframe,
            timestamp=self.bucket_start_utc,
            open=self.open,
            high=self.high,
            low=self.low,
            close=self.close,
            volume=self.volume,
        )


def compute_ist_bucket_bounds(
    ts_utc: datetime,
    timeframe: Timeframe,
    *,
    market_hours_only: bool = True,
) -> tuple[datetime, datetime] | None:
    """Compute (bucket_start_utc, bucket_end_utc) anchored strictly to 09:15 IST.

    Returns None if ``market_hours_only`` is True and the timestamp falls outside
    [09:15, 15:30) IST.
    """
    if timeframe == "ONE_DAY":
        tick_ist = ensure_utc(ts_utc).astimezone(IST)
        if market_hours_only and (
            tick_ist.time() < NSE_OPEN_TIME or tick_ist.time() >= NSE_CLOSE_TIME
        ):
            return None
        start_ist = datetime.combine(tick_ist.date(), NSE_OPEN_TIME, tzinfo=IST)
        end_ist = datetime.combine(tick_ist.date(), NSE_CLOSE_TIME, tzinfo=IST)
        return start_ist.astimezone(UTC), end_ist.astimezone(UTC)

    tick_ist = ensure_utc(ts_utc).astimezone(IST)
    anchor_ist = datetime.combine(tick_ist.date(), NSE_OPEN_TIME, tzinfo=IST)
    close_ist = datetime.combine(tick_ist.date(), NSE_CLOSE_TIME, tzinfo=IST)

    if market_hours_only and (tick_ist < anchor_ist or tick_ist >= close_ist):
        return None

    interval_seconds = TIMEFRAME_MINUTES[timeframe] * 60
    elapsed_seconds = (tick_ist - anchor_ist).total_seconds()
    bucket_idx = math.floor(elapsed_seconds / interval_seconds)
    bucket_start_ist = anchor_ist + timedelta(seconds=bucket_idx * interval_seconds)
    bucket_end_ist = bucket_start_ist + timedelta(seconds=interval_seconds)

    if market_hours_only:
        bucket_end_ist = min(bucket_end_ist, close_ist)

    return bucket_start_ist.astimezone(UTC), bucket_end_ist.astimezone(UTC)


class CandleAggregator:
    """Aggregates live ticks into closed 5m/30m/1H candles aligned to 09:15 IST."""

    def __init__(
        self,
        timeframes: tuple[Timeframe, ...] = ("FIVE_MINUTE", "THIRTY_MINUTE", "ONE_HOUR"),
        *,
        market_hours_only: bool = True,
        volume_mode: Literal["cumulative_day", "delta"] = "cumulative_day",
        on_candle_close: list[CandleCloseHandler] | None = None,
        wall_grace_seconds: float = 180.0,
        exchange_grace_seconds: float = 10.0,
    ) -> None:
        self.timeframes = timeframes
        self.market_hours_only = market_hours_only
        self.volume_mode = volume_mode
        self._wall_grace_seconds = float(wall_grace_seconds)
        self._exchange_grace_seconds = float(exchange_grace_seconds)
        self._handlers: list[CandleCloseHandler] = list(on_candle_close or [])
        self._bars: dict[tuple[str, Timeframe], _WorkingBar] = {}
        self._last_day_volume: dict[tuple[str, date], int] = {}
        self._last_flushed_bucket: dict[tuple[str, str], datetime] = {}
        self._max_exchange_ts: datetime | None = None

    def register_handler(self, handler: CandleCloseHandler) -> None:
        """Register a sync or async callback invoked whenever a candle closes."""
        self._handlers.append(handler)

    def _extract_volume_delta(self, tick: Tick, tick_ist: datetime) -> int:
        if self.volume_mode == "delta":
            return max(0, tick.volume)

        key = (tick.symbol, tick_ist.date())
        prev_day_vol = self._last_day_volume.get(key)
        self._last_day_volume[key] = max(0, tick.volume)

        if prev_day_vol is None:
            # If subscribed right at market open (09:15), treat day-start volume as delta;
            # mid-day connects use first tick as baseline to avoid injecting full-morning volume.
            if tick_ist.time() < time(9, 16):
                return max(0, tick.volume)
            return 0

        if tick.volume < prev_day_vol:
            return max(0, tick.volume)
        return tick.volume - prev_day_vol

    async def _emit(self, candle: Candle) -> None:
        for handler in self._handlers:
            result = handler(candle)
            if inspect.isawaitable(result):
                await result

    async def process_tick(self, tick: Tick) -> list[Candle]:
        """Ingest one Tick and return any candles closed by a bucket rollover or market close."""
        tick_utc = _to_utc(ensure_utc(tick.exchange_timestamp))
        if self._max_exchange_ts is None or tick_utc > self._max_exchange_ts:
            self._max_exchange_ts = tick_utc
        tick_ist = tick_utc.astimezone(IST)
        vol_delta = self._extract_volume_delta(tick, tick_ist)

        closed_candles: list[Candle] = []

        # Flush active bars when a 15:30+ market-close tick arrives under market_hours_only.
        if self.market_hours_only and tick_ist.time() >= NSE_CLOSE_TIME:
            for tf in self.timeframes:
                key = (tick.symbol, tf)
                bar = self._bars.pop(key, None)
                if bar is not None:
                    candle = bar.to_candle()
                    closed_candles.append(candle)
                    await self._emit(candle)
            return closed_candles

        for tf in self.timeframes:
            bounds = compute_ist_bucket_bounds(
                tick_utc, tf, market_hours_only=self.market_hours_only
            )
            if bounds is None:
                continue

            bucket_start_utc, bucket_end_utc = bounds
            bucket_start_utc = _to_utc(bucket_start_utc)
            bucket_end_utc = _to_utc(bucket_end_utc)
            key = (tick.symbol, tf)
            last_flushed = self._last_flushed_bucket.get(key)
            if last_flushed is not None and bucket_start_utc <= last_flushed:
                continue  # Never reopen or mutate an already-flushed bucket
            active = self._bars.get(key)

            if active is not None and bucket_start_utc > active.bucket_start_utc:
                self._last_flushed_bucket[key] = _to_utc(active.bucket_start_utc)
                closed = active.to_candle()
                closed_candles.append(closed)
                await self._emit(closed)
                active = None
                self._bars.pop(key, None)

            if active is None:
                self._bars[key] = _WorkingBar(
                    symbol=tick.symbol,
                    symbol_token=tick.symbol_token,
                    timeframe=tf,
                    bucket_start_utc=bucket_start_utc,
                    bucket_end_utc=bucket_end_utc,
                    open=tick.ltp,
                    high=tick.ltp,
                    low=tick.ltp,
                    close=tick.ltp,
                    volume=vol_delta,
                )
            elif bucket_start_utc == active.bucket_start_utc:
                active.high = max(active.high, tick.ltp)
                active.low = min(active.low, tick.ltp)
                active.close = tick.ltp
                active.volume += vol_delta

        return closed_candles

    async def flush_expired(self, now_utc: datetime | None = None) -> list[Candle]:
        """Close and emit any working bars whose bucket end timestamp has passed."""
        wall_now = _to_utc(now_utc) if now_utc is not None else datetime.now(UTC)
        expired_keys: list[tuple[str, Timeframe]] = []
        for key, bar in self._bars.items():
            bucket_end = _to_utc(bar.bucket_end_utc)
            if now_utc is not None:
                should_flush = bucket_end <= wall_now
            else:
                exchange_expired = (
                    self._max_exchange_ts is not None
                    and self._max_exchange_ts
                    >= bucket_end + timedelta(seconds=self._exchange_grace_seconds)
                )
                wall_expired = wall_now >= bucket_end + timedelta(seconds=self._wall_grace_seconds)
                should_flush = exchange_expired or wall_expired
            if should_flush:
                expired_keys.append(key)

        closed: list[Candle] = []
        for key in expired_keys:
            bar = self._bars.pop(key)
            self._last_flushed_bucket[key] = _to_utc(bar.bucket_start_utc)
            candle = bar.to_candle()
            closed.append(candle)
            await self._emit(candle)
        return closed

    async def flush_all(self) -> list[Candle]:
        """Close and emit all remaining working bars (e.g., EOD or shutdown)."""
        keys = list(self._bars.keys())
        closed: list[Candle] = []
        for key in keys:
            bar = self._bars.pop(key)
            candle = bar.to_candle()
            closed.append(candle)
            await self._emit(candle)
        return closed
