"""Tests for IST 09:15-aligned Tick-to-Candle Aggregator."""

from __future__ import annotations

from datetime import UTC, datetime
from zoneinfo import ZoneInfo

import pytest

from backend.shared.market_data.base import Candle, Tick
from backend.shared.market_data.candle_aggregator import (
    CandleAggregator,
    compute_ist_bucket_bounds,
)

IST = ZoneInfo("Asia/Kolkata")


def _ist_dt(year: int, month: int, day: int, hour: int, minute: int, second: int = 0) -> datetime:
    return datetime(year, month, day, hour, minute, second, tzinfo=IST)


def test_ist_0915_bucket_alignment_for_30m_and_1h() -> None:
    t1 = _ist_dt(2026, 11, 20, 9, 15, 0)
    t2 = _ist_dt(2026, 11, 20, 9, 44, 59)
    t3 = _ist_dt(2026, 11, 20, 9, 45, 0)

    b1 = compute_ist_bucket_bounds(t1, "THIRTY_MINUTE")
    b2 = compute_ist_bucket_bounds(t2, "THIRTY_MINUTE")
    b3 = compute_ist_bucket_bounds(t3, "THIRTY_MINUTE")

    assert b1 is not None and b2 is not None and b3 is not None
    assert b1 == b2
    assert b1[0].astimezone(IST).strftime("%H:%M") == "09:15"
    assert b1[1].astimezone(IST).strftime("%H:%M") == "09:45"
    assert b3[0].astimezone(IST).strftime("%H:%M") == "09:45"
    assert b3[1].astimezone(IST).strftime("%H:%M") == "10:15"

    h1 = compute_ist_bucket_bounds(_ist_dt(2026, 11, 20, 10, 14, 59), "ONE_HOUR")
    h2 = compute_ist_bucket_bounds(_ist_dt(2026, 11, 20, 10, 15, 0), "ONE_HOUR")
    assert h1 is not None and h2 is not None
    assert h1[0].astimezone(IST).strftime("%H:%M") == "09:15"
    assert h2[0].astimezone(IST).strftime("%H:%M") == "10:15"

    # Pre-open tick before 09:15 IST is excluded under market_hours_only=True
    assert compute_ist_bucket_bounds(_ist_dt(2026, 11, 20, 9, 10, 0), "FIVE_MINUTE") is None


@pytest.mark.asyncio
async def test_candle_aggregator_closes_bars_and_emits_events() -> None:
    emitted: list[Candle] = []

    async def on_close(candle: Candle) -> None:
        emitted.append(candle)

    agg = CandleAggregator(
        timeframes=("FIVE_MINUTE", "THIRTY_MINUTE", "ONE_HOUR"),
        market_hours_only=True,
        volume_mode="cumulative_day",
        on_candle_close=[on_close],
    )

    ticks = [
        Tick(
            symbol="RELIANCE-EQ",
            symbol_token="2885",
            ltp=1300.0,
            volume=100,
            exchange_timestamp=_ist_dt(2026, 11, 20, 9, 15, 5).astimezone(UTC),
        ),
        Tick(
            symbol="RELIANCE-EQ",
            symbol_token="2885",
            ltp=1306.0,
            volume=250,
            exchange_timestamp=_ist_dt(2026, 11, 20, 9, 19, 50).astimezone(UTC),
        ),
        # Crosses 09:20 -> closes 5m bar (09:15-09:20)
        Tick(
            symbol="RELIANCE-EQ",
            symbol_token="2885",
            ltp=1304.0,
            volume=310,
            exchange_timestamp=_ist_dt(2026, 11, 20, 9, 20, 2).astimezone(UTC),
        ),
        # Crosses 09:45 -> closes active 5m (09:20) & 30m (09:15) bars; 1H remains open
        Tick(
            symbol="RELIANCE-EQ",
            symbol_token="2885",
            ltp=1312.0,
            volume=600,
            exchange_timestamp=_ist_dt(2026, 11, 20, 9, 45, 1).astimezone(UTC),
        ),
    ]

    for t in ticks:
        await agg.process_tick(t)

    assert len(emitted) == 3
    five_m_first = [c for c in emitted if c.timeframe == "FIVE_MINUTE"][0]
    assert five_m_first.timestamp == _ist_dt(2026, 11, 20, 9, 15, 0).astimezone(UTC)
    assert five_m_first.open == 1300.0
    assert five_m_first.high == 1306.0
    assert five_m_first.low == 1300.0
    assert five_m_first.close == 1306.0
    assert five_m_first.volume == 250

    thirty_m_first = [c for c in emitted if c.timeframe == "THIRTY_MINUTE"][0]
    assert thirty_m_first.timestamp == _ist_dt(2026, 11, 20, 9, 15, 0).astimezone(UTC)
    assert thirty_m_first.close == 1304.0
    assert thirty_m_first.volume == 310

    # Market close tick at 15:30 IST flushes remaining open bars
    closed_eod = await agg.process_tick(
        Tick(
            symbol="RELIANCE-EQ",
            symbol_token="2885",
            ltp=1315.0,
            volume=900,
            exchange_timestamp=_ist_dt(2026, 11, 20, 15, 30, 0).astimezone(UTC),
        )
    )
    assert {c.timeframe for c in closed_eod} == {"FIVE_MINUTE", "THIRTY_MINUTE", "ONE_HOUR"}


@pytest.mark.asyncio
async def test_reopen_guard_blocks_late_ticks_for_flushed_bucket() -> None:
    agg = CandleAggregator(
        timeframes=("FIVE_MINUTE",),
        market_hours_only=True,
        volume_mode="cumulative_day",
        wall_grace_seconds=180.0,
        exchange_grace_seconds=10.0,
    )
    # 07:40:00Z - 07:45:00Z UTC == 13:10 - 13:15 IST
    t_open = datetime(2026, 12, 21, 7, 40, 10, tzinfo=UTC)
    t_late = datetime(2026, 12, 21, 7, 42, 50, tzinfo=UTC)
    t_flush = datetime(2026, 12, 21, 7, 45, 10, tzinfo=UTC)

    await agg.process_tick(
        Tick(
            symbol="TMPV-EQ",
            symbol_token="3456",
            ltp=250.5,
            volume=1000,
            exchange_timestamp=t_open,
        )
    )
    flushed = await agg.flush_expired(now_utc=t_flush)
    assert len(flushed) == 1
    assert flushed[0].timestamp == datetime(2026, 12, 21, 7, 40, 0, tzinfo=UTC)

    # Late tick stamped inside the already-flushed 07:40:00Z bucket must NOT reopen it.
    await agg.process_tick(
        Tick(
            symbol="TMPV-EQ",
            symbol_token="3456",
            ltp=251.0,
            volume=1500,
            exchange_timestamp=t_late,
        )
    )
    assert await agg.flush_expired(now_utc=datetime(2026, 12, 21, 7, 50, 0, tzinfo=UTC)) == []


@pytest.mark.asyncio
async def test_wsl2_clock_jump_guard_waits_for_exchange_or_wall_grace(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    agg = CandleAggregator(
        timeframes=("FIVE_MINUTE",),
        market_hours_only=True,
        volume_mode="cumulative_day",
        wall_grace_seconds=180.0,
        exchange_grace_seconds=10.0,
    )
    await agg.process_tick(
        Tick(
            symbol="TMPV-EQ",
            symbol_token="3456",
            ltp=250.6,
            volume=1000,
            exchange_timestamp=datetime(2026, 12, 21, 7, 42, 49, tzinfo=UTC),
        )
    )

    class _FrozenDatetime(datetime):
        @classmethod
        def now(cls, tz: object = None) -> datetime:
            return datetime(2026, 12, 21, 7, 45, 6, tzinfo=UTC)

    monkeypatch.setattr(
        "backend.shared.market_data.candle_aggregator.datetime",
        _FrozenDatetime,
    )
    # Container wall clock jumped 137s ahead (6s past bucket_end), still within 180s wall grace.
    assert await agg.flush_expired() == []

    # Exchange watermark reaches 07:45:10Z (10s past 07:45:00Z bucket_end) -> flushes cleanly.
    await agg.process_tick(
        Tick(
            symbol="INFY-EQ",
            symbol_token="1594",
            ltp=1114.0,
            volume=5000,
            exchange_timestamp=datetime(2026, 12, 21, 7, 45, 10, tzinfo=UTC),
        )
    )
    flushed = await agg.flush_expired()
    assert len(flushed) == 1
    assert flushed[0].symbol == "TMPV-EQ"
    assert flushed[0].timestamp == datetime(2026, 12, 21, 7, 40, 0, tzinfo=UTC)
