"""Unit tests for MockMarketDataAdapter, AngelOneDataAdapter, and backfill."""

from __future__ import annotations

import asyncio
import time
from datetime import UTC, datetime, timedelta
from typing import Any
from unittest.mock import AsyncMock, patch

import pyotp
import pytest
from SmartApi.smartExceptions import DataException

from backend.shared.market_data.angelone_adapter import (
    AngelOneDataAdapter,
    enqueue_queue_item_safely,
    filter_nse_scrip_master,
)
from backend.shared.market_data.base import Candle
from backend.shared.market_data.mock_adapter import MockMarketDataAdapter


@pytest.mark.asyncio
async def test_mock_adapter_candles_depth_and_test_scenarios(
    mock_adapter: MockMarketDataAdapter,
) -> None:
    await mock_adapter.connect()
    now = datetime(2026, 11, 20, 9, 0, tzinfo=UTC)
    candles = await mock_adapter.get_historical_candles(
        "RELIANCE-EQ", "FIVE_MINUTE", now - timedelta(hours=20), now
    )
    assert len(candles) >= 200
    assert all(c.timestamp.tzinfo == UTC for c in candles)

    normal_depth = await mock_adapter.get_market_depth("RELIANCE-EQ")
    assert len(normal_depth.top5_buy) == 5
    assert len(normal_depth.top5_sell) == 5
    assert normal_depth.spread_pct < 0.15

    mock_adapter.wide_spread_symbols.add("INFY-EQ")
    wide_depth = await mock_adapter.get_market_depth("INFY-EQ")
    assert wide_depth.spread_pct > 0.15

    mock_adapter.near_circuit_symbols.add("SBIN-EQ")
    circuit_depth = await mock_adapter.get_market_depth("SBIN-EQ")
    dist_pct = ((circuit_depth.upper_circuit - circuit_depth.ltp) / circuit_depth.ltp) * 100.0
    assert dist_pct < 1.5

    mock_adapter.simulate_stale_tick = True
    assert mock_adapter.get_health().is_stale is True


def test_filter_nse_scrip_master_retains_eq_and_amxidx_tokens() -> None:
    sample = [
        {
            "exch_seg": "NSE",
            "symbol": "RELIANCE-EQ",
            "token": "2885",
            "name": "RELIANCE",
            "instrumenttype": "",
        },
        {
            "exch_seg": "NSE",
            "symbol": "Nifty 50",
            "token": "99926000",
            "name": "NIFTY",
            "instrumenttype": "AMXIDX",
        },
        {
            "exch_seg": "NSE",
            "symbol": "India VIX",
            "token": "99926017",
            "name": "INDIAVIX",
            "instrumenttype": "AMXIDX",
        },
        {
            "exch_seg": "NSE",
            "symbol": "Nifty Bank",
            "token": "99926009",
            "name": "BANKNIFTY",
            "instrumenttype": "AMXIDX",
        },
        {
            "exch_seg": "BSE",
            "symbol": "RELIANCE",
            "token": "500325",
            "name": "RELIANCE",
            "instrumenttype": "",
        },
        {
            "exch_seg": "NFO",
            "symbol": "NIFTY26NOVFUT",
            "token": "55555",
            "name": "NIFTY",
            "instrumenttype": "FUTIDX",
        },
    ]
    filtered = filter_nse_scrip_master(sample)
    tokens_by_sym = {item["symbol"]: item["symboltoken"] for item in filtered}

    assert tokens_by_sym == {
        "RELIANCE-EQ": "2885",
        "NIFTY": "99926000",
        "INDIAVIX": "99926017",
        "BANKNIFTY": "99926009",
    }


def test_angelone_normalize_ws_tick_divides_paise_by_100() -> None:
    msg = {
        "token": "2885",
        "last_traded_price": 129545,  # paise
        "volume_trade_for_the_day": 450120,
        "exchange_timestamp": 1795000000000,
    }
    tick = AngelOneDataAdapter.normalize_ws_tick(msg, {"2885": "RELIANCE-EQ"})
    assert tick is not None
    assert tick.symbol == "RELIANCE-EQ"
    assert tick.ltp == 1295.45
    assert tick.volume == 450120
    assert tick.exchange_timestamp.tzinfo == UTC


@pytest.mark.asyncio
async def test_angelone_connect_candles_and_depth_with_mock_sdk() -> None:
    totp_secret = pyotp.random_base32()

    class FakeSmartConnect:
        def __init__(self, api_key: str) -> None:
            self.api_key = api_key

        def generateSession(self, client_id: str, pin: str, totp: str) -> dict[str, Any]:
            assert client_id == "C123"
            assert pin == "1234"
            assert len(totp) == 6
            return {"status": True, "data": {"jwtToken": "jwt-abc"}}

        def getfeedToken(self) -> str:
            return "feed-xyz"

        def getCandleData(self, payload: dict[str, Any]) -> dict[str, Any]:
            assert payload["symboltoken"] == "99926000"
            return {
                "status": True,
                "data": [
                    ["2026-11-20T09:15:00+05:30", 24300.0, 24350.0, 24290.0, 24340.0, 12000],
                ],
            }

        def getMarketData(self, mode: str, exchange_tokens: dict[str, list[str]]) -> dict[str, Any]:
            assert mode == "FULL"
            assert exchange_tokens == {"NSE": ["2885"]}
            return {
                "status": True,
                "data": {
                    "fetched": [
                        {
                            "ltp": 1300.0,
                            "upperCircuit": 1430.0,
                            "lowerCircuit": 1170.0,
                            "depth": {
                                "buy": [{"price": 1299.9, "quantity": 100, "orders": 2}],
                                "sell": [{"price": 1300.1, "quantity": 120, "orders": 3}],
                            },
                        }
                    ]
                },
            }

    adapter = AngelOneDataAdapter(
        api_key="key",
        client_id="C123",
        pin="1234",
        totp_secret=totp_secret,
        symbol_tokens={"RELIANCE-EQ": "2885"},
        smart_connect_cls=FakeSmartConnect,
    )
    await adapter.connect()
    assert adapter.get_health().session_active is True

    candles = await adapter.get_historical_candles(
        "NIFTY",
        "FIVE_MINUTE",
        datetime(2026, 11, 20, 3, 45, tzinfo=UTC),
        datetime(2026, 11, 20, 4, 0, tzinfo=UTC),
    )
    assert len(candles) == 1
    assert candles[0].symbol_token == "99926000"
    assert candles[0].timestamp == datetime(2026, 11, 20, 3, 45, tzinfo=UTC)

    depth = await adapter.get_market_depth("RELIANCE-EQ")
    assert depth.best_bid == 1299.9
    assert depth.best_ask == 1300.1
    assert depth.spread_pct > 0


@pytest.mark.asyncio
async def test_backfill_historical_candles_chunks_90_days_and_rate_limits() -> None:
    adapter = MockMarketDataAdapter()
    from_dt = datetime(2025, 1, 1, 0, 0, tzinfo=UTC)
    to_dt = from_dt + timedelta(days=200)  # Should produce 3 chunks: 90, 90, 20 days

    chunk_ranges: list[tuple[datetime, datetime]] = []

    async def fake_get_candles(
        symbol: str,
        timeframe: str,
        start: datetime,
        end: datetime,
    ) -> list[Candle]:
        chunk_ranges.append((start, end))
        # Intentionally include boundary point to verify deduplication.
        return [
            Candle(
                symbol=symbol,
                symbol_token="2885",
                timeframe=timeframe,  # type: ignore[arg-type]
                timestamp=start,
                open=100.0,
                high=105.0,
                low=99.0,
                close=104.0,
                volume=1000,
            ),
            Candle(
                symbol=symbol,
                symbol_token="2885",
                timeframe=timeframe,  # type: ignore[arg-type]
                timestamp=end,
                open=104.0,
                high=106.0,
                low=103.0,
                close=105.0,
                volume=1200,
            ),
        ]

    with (
        patch.object(adapter, "get_historical_candles", side_effect=fake_get_candles),
        patch(
            "backend.shared.market_data.base.asyncio.sleep",
            new_callable=AsyncMock,
        ) as mock_sleep,
    ):
        result = await adapter.backfill_historical_candles(
            "RELIANCE-EQ",
            "ONE_DAY",
            from_dt,
            to_dt,
            chunk_days=90,
            max_requests_per_second=2.0,
        )

    assert len(chunk_ranges) == 3
    assert (chunk_ranges[0][1] - chunk_ranges[0][0]).days == 90
    assert (chunk_ranges[1][1] - chunk_ranges[1][0]).days == 90
    assert (chunk_ranges[2][1] - chunk_ranges[2][0]).days == 20
    # Rate-limiter sleeps between chunks (chunk 2 and chunk 3)
    assert mock_sleep.await_count == 2
    # Overlapping chunk boundaries deduplicated cleanly & chronologically sorted
    assert len(result) == 4
    assert result == sorted(result, key=lambda c: c.timestamp)


@pytest.mark.asyncio
async def test_angelone_stream_ticks_threaded_ws_to_async_queue() -> None:
    import pandas_ta_classic  # noqa: F401

    totp_secret = pyotp.random_base32()

    class FakeSmartConnect:
        def __init__(self, api_key: str) -> None:
            self.api_key = api_key

        def generateSession(self, client_id: str, pin: str, totp: str) -> dict[str, Any]:
            return {"status": True, "data": {"jwtToken": "jwt-ws"}}

        def getfeedToken(self) -> str:
            return "feed-ws"

    class FakeWebSocketV2:
        def __init__(
            self, auth_token: str, api_key: str, client_code: str, feed_token: str
        ) -> None:
            self.subscribed: list[Any] = []
            self.closed = False
            self.on_open: Any = None
            self.on_data: Any = None
            self.on_error: Any = None
            self.on_close: Any = None

        def subscribe(self, correlation_id: str, mode: int, token_list: list[Any]) -> None:
            self.subscribed.append((correlation_id, mode, token_list))

        def connect(self) -> None:
            if self.on_open:
                self.on_open(self)
            if self.on_data:
                self.on_data(
                    self,
                    {
                        "token": "99926000",
                        "last_traded_price": 2435075,  # 24350.75 INR
                        "volume_trade_for_the_day": 0,
                        "exchange_timestamp": 1795000000000,
                    },
                )

        def close_connection(self) -> None:
            self.closed = True

    adapter = AngelOneDataAdapter(
        api_key="key",
        client_id="C123",
        pin="1234",
        totp_secret=totp_secret,
        smart_connect_cls=FakeSmartConnect,
        websocket_cls=FakeWebSocketV2,
    )
    stream = adapter.stream_ticks(["NIFTY"])
    tick = await stream.__anext__()
    await stream.aclose()

    assert tick.symbol == "NIFTY"
    assert tick.symbol_token == "99926000"
    assert tick.ltp == 24350.75
    assert tick.exchange_timestamp.tzinfo == UTC
    assert adapter.get_health().subscribed_count == 1


@pytest.mark.asyncio
async def test_angelone_connect_deduplicates_concurrent_logins() -> None:
    login_calls = 0

    class CountingSmartConnect:
        def __init__(self, api_key: str) -> None:
            self.api_key = api_key

        def generateSession(self, client_id: str, pin: str, totp: str) -> dict[str, Any]:
            nonlocal login_calls
            login_calls += 1
            time.sleep(0.02)
            return {"status": True, "data": {"jwtToken": f"jwt-{login_calls}"}}

        def getfeedToken(self) -> str:
            return f"feed-{login_calls}"

    adapter = AngelOneDataAdapter(
        api_key="key",
        client_id="C123",
        pin="1234",
        totp_secret=pyotp.random_base32(),
        rest_min_interval_seconds=0.0,
        smart_connect_cls=CountingSmartConnect,
    )

    await asyncio.gather(*(adapter.connect() for _ in range(5)))
    assert login_calls == 1
    assert adapter._jwt_token == "jwt-1"
    assert adapter._feed_token == "feed-1"

    # Subsequent connect() reuses existing session unless force=True.
    await adapter.connect()
    assert login_calls == 1

    await adapter.connect(force=True)
    assert login_calls == 2


@pytest.mark.asyncio
async def test_angelone_rate_limited_rest_spacing_and_retry() -> None:
    call_timestamps: list[float] = []

    def _record_call(idx: int) -> int:
        call_timestamps.append(time.monotonic())
        return idx

    adapter = AngelOneDataAdapter(
        api_key="key",
        client_id="C123",
        pin="1234",
        totp_secret=pyotp.random_base32(),
        rest_min_interval_seconds=0.05,
        rest_max_retries=3,
        rest_retry_base_delay_seconds=0.02,
    )

    results = await asyncio.gather(
        adapter._rate_limited_rest(_record_call, 1),
        adapter._rate_limited_rest(_record_call, 2),
        adapter._rate_limited_rest(_record_call, 3),
    )
    assert results == [1, 2, 3]
    assert len(call_timestamps) == 3
    assert call_timestamps[1] - call_timestamps[0] >= 0.04
    assert call_timestamps[2] - call_timestamps[1] >= 0.04

    retry_adapter = AngelOneDataAdapter(
        api_key="key",
        client_id="C123",
        pin="1234",
        totp_secret=pyotp.random_base32(),
        rest_min_interval_seconds=0.0,
        rest_max_retries=3,
        rest_retry_base_delay_seconds=0.02,
        rate_limit_cooldown_seconds=0.0,
    )
    attempts = 0
    sleep_delays: list[float] = []
    real_sleep = asyncio.sleep

    async def _recording_sleep(delay: float) -> None:
        sleep_delays.append(delay)
        await real_sleep(0.001)

    def _flaky_rate_limited_call() -> dict[str, Any]:
        nonlocal attempts
        attempts += 1
        if attempts <= 2:
            raise DataException("Access denied because of exceeding access rate", code=403)
        return {"status": True, "ok": True}

    with patch("backend.shared.market_data.angelone_adapter.asyncio.sleep", _recording_sleep):
        payload = await retry_adapter._rate_limited_rest(_flaky_rate_limited_call)

    assert payload == {"status": True, "ok": True}
    assert attempts == 3
    assert sleep_delays == [pytest.approx(0.02, rel=0.05), pytest.approx(0.04, rel=0.05)]


@pytest.mark.asyncio
async def test_angelone_ws_single_instance_max_retry_zero_and_4arg_on_close() -> None:
    created_instances: list[dict[str, Any]] = []

    class FakeSmartConnect:
        def __init__(self, api_key: str) -> None:
            self.api_key = api_key

        def generateSession(self, client_id: str, pin: str, totp: str) -> dict[str, Any]:
            return {"status": True, "data": {"jwtToken": "jwt-ok"}}

        def getfeedToken(self) -> str:
            return "feed-ok"

    class StrictSignatureWebSocketV2:
        def __init__(
            self,
            auth_token: str,
            api_key: str,
            client_code: str,
            feed_token: str,
            max_retry_attempt: int = 1,
        ) -> None:
            self.auth_token = auth_token
            self.max_retry_attempt = max_retry_attempt
            self.on_open: Any = None
            self.on_data: Any = None
            self.on_error: Any = None
            self.on_close: Any = None
            self.closed = False
            self.idx = len(created_instances) + 1
            created_instances.append(
                {
                    "idx": self.idx,
                    "max_retry_attempt": max_retry_attempt,
                    "instance": self,
                }
            )

        def subscribe(self, correlation_id: str, mode: int, token_list: list[Any]) -> None:
            return None

        # Mimic smartapi-python v1.5.5 signature that only took (self, wsapp).
        def _on_close(self, wsapp: Any) -> None:
            if self.on_close:
                self.on_close(wsapp)

        def connect(self) -> None:
            if self.idx == 1:
                # Simulate WebSocketApp calling _on_close with (wsapp, code, msg) on 429 drop
                self.on_error(self, "Handshake status 429 Connection Limit Exceeded")
                self._on_close(self, 1006, "Abnormal closure")
                return
            self.on_open(self)
            self.on_data(
                self,
                {
                    "token": "99926000",
                    "last_traded_price": 2450050,
                    "volume_trade_for_the_day": 100,
                    "exchange_timestamp": 1795000005000,
                },
            )

        def close_connection(self) -> None:
            self.closed = True

    class StaleWsClient:
        def __init__(self) -> None:
            self.closed = False

        def close_connection(self) -> None:
            self.closed = True

    stale_ws = StaleWsClient()
    adapter = AngelOneDataAdapter(
        api_key="key",
        client_id="C123",
        pin="1234",
        totp_secret=pyotp.random_base32(),
        ws_reconnect_base_delay_seconds=0.01,
        ws_reconnect_max_delay_seconds=0.05,
        max_ws_reconnect_attempts=3,
        rest_min_interval_seconds=0.0,
        smart_connect_cls=FakeSmartConnect,
        websocket_cls=StrictSignatureWebSocketV2,
    )
    adapter._ws_client = stale_ws

    stream = adapter.stream_ticks(["NIFTY"])
    tick = await stream.__anext__()
    await stream.aclose()

    assert stale_ws.closed is True
    assert len(created_instances) == 2
    assert all(entry["max_retry_attempt"] == 0 for entry in created_instances)
    assert created_instances[0]["instance"].closed is True
    assert tick.ltp == 24500.5
    assert adapter._ws_client is None


@pytest.mark.asyncio
async def test_angelone_candle_1s_spacing_shared_cooldown_and_depth_cache() -> None:
    depth_calls = 0
    candle_calls = 0

    class MockSmartApi:
        def __init__(self, api_key: str) -> None:
            self.api_key = api_key

        def generateSession(self, client_id: str, pin: str, totp: str) -> dict[str, Any]:
            return {"status": True, "data": {"jwtToken": "jwt-1"}}

        def getfeedToken(self) -> str:
            return "feed-1"

        def getCandleData(self, payload: dict[str, Any]) -> dict[str, Any]:
            nonlocal candle_calls
            candle_calls += 1
            if candle_calls == 3:
                raise DataException("Access denied because of exceeding access rate", code=403)
            return {
                "status": True,
                "data": [["2026-11-20T09:15:00+05:30", 1300.0, 1305.0, 1298.0, 1304.0, 5000]],
            }

        def getMarketData(self, mode: str, payload: dict[str, Any]) -> dict[str, Any]:
            nonlocal depth_calls
            depth_calls += 1
            return {
                "status": True,
                "data": {
                    "fetched": [
                        {
                            "ltp": 1300.0,
                            "upperCircuit": 1430.0,
                            "lowerCircuit": 1170.0,
                            "depth": {
                                "buy": [{"price": 1299.9, "quantity": 100, "orders": 2}],
                                "sell": [{"price": 1300.1, "quantity": 120, "orders": 3}],
                            },
                        }
                    ]
                },
            }

    sleep_delays: list[float] = []
    real_sleep = asyncio.sleep

    async def _recording_sleep(delay: float) -> None:
        sleep_delays.append(delay)
        await real_sleep(0.001)

    adapter = AngelOneDataAdapter(
        api_key="key",
        client_id="C123",
        pin="1234",
        totp_secret=pyotp.random_base32(),
        rest_min_interval_seconds=0.5,
        candle_min_interval_seconds=2.0,
        rate_limit_cooldown_seconds=30.0,
        depth_cache_ttl_seconds=5.0,
        symbol_tokens={"RELIANCE-EQ": "2885", "TCS-EQ": "11536"},
        smart_connect_cls=MockSmartApi,
    )
    assert adapter._candle_rest_min_interval_seconds == 2.0
    assert adapter._rate_limit_cooldown_seconds == 30.0

    # Verify defaults match 2.0s candle spacing and 30.0s shared cooldown
    default_adapter = AngelOneDataAdapter(
        api_key="key",
        client_id="C123",
        pin="1234",
        totp_secret=pyotp.random_base32(),
    )
    assert default_adapter._candle_rest_min_interval_seconds == 2.0
    assert default_adapter._rate_limit_cooldown_seconds == 30.0

    from_dt = datetime(2026, 11, 20, 3, 45, tzinfo=UTC)
    to_dt = datetime(2026, 11, 20, 4, 0, tzinfo=UTC)

    with patch("backend.shared.market_data.angelone_adapter.asyncio.sleep", _recording_sleep):
        await adapter.connect()
        await adapter.get_historical_candles("RELIANCE-EQ", "FIVE_MINUTE", from_dt, to_dt)
        await adapter.get_historical_candles("RELIANCE-EQ", "FIVE_MINUTE", from_dt, to_dt)

    # Second getCandleData slept ~2.0s due to candle_min_interval_seconds=2.0
    assert any(1.95 <= d <= 2.05 for d in sleep_delays)

    # Trigger exceeding access rate on 3rd getCandleData -> sets _rate_limit_until (~+30s) and waits
    sleep_delays.clear()
    before = time.monotonic()
    with patch("backend.shared.market_data.angelone_adapter.asyncio.sleep", _recording_sleep):
        res = await adapter.get_historical_candles("TCS-EQ", "FIVE_MINUTE", from_dt, to_dt)
    assert len(res) == 1
    assert adapter._rate_limit_until >= before + 29.0
    assert any(d >= 29.0 for d in sleep_delays)

    # Clear shared cooldown and verify AB1021 / Too many requests dict response trips 30s cooldown
    adapter._rate_limit_until = 0.0
    sleep_delays.clear()
    ab_attempts = 0

    def _ab1021_call() -> dict[str, Any]:
        nonlocal ab_attempts
        ab_attempts += 1
        if ab_attempts == 1:
            return {"status": False, "errorcode": "AB1021", "message": "Too many requests"}
        return {"status": True, "ok": True}

    before_ab = time.monotonic()
    with patch("backend.shared.market_data.angelone_adapter.asyncio.sleep", _recording_sleep):
        ab_res = await adapter._rate_limited_rest(_ab1021_call)
    assert ab_res == {"status": True, "ok": True}
    assert adapter._rate_limit_until >= before_ab + 29.0
    assert any(d >= 29.0 for d in sleep_delays)

    # Clear shared cooldown for isolated depth cache verification
    adapter._rate_limit_until = 0.0

    # Concurrent + rapid repeated get_market_depth calls hit cache -> only 1 getMarketData call
    depths = await asyncio.gather(*(adapter.get_market_depth("RELIANCE-EQ") for _ in range(5)))
    again = await adapter.get_market_depth("RELIANCE-EQ")
    assert depth_calls == 1
    assert len(depths) == 5
    assert again.ltp == 1300.0


@pytest.mark.asyncio
async def test_enqueue_queue_item_safely_drops_oldest_and_deduplicates_ws_tokens(
    caplog: pytest.LogCaptureFixture,
) -> None:
    import logging

    caplog.set_level(logging.WARNING)
    q: asyncio.Queue[tuple[str, Any]] = asyncio.Queue(maxsize=2)
    warn_ref: list[float | None] = [None]

    for idx in range(5):
        enqueue_queue_item_safely(
            q,
            ("tick", f"tick-{idx}"),
            last_warn_ref=warn_ref,
            warn_interval_seconds=30.0,
        )

    assert q.qsize() == 2
    items = [q.get_nowait()[1], q.get_nowait()[1]]
    assert items == ["tick-3", "tick-4"]

    overflow_logs = [
        rec.getMessage() for rec in caplog.records if "tick queue full" in rec.getMessage()
    ]
    assert len(overflow_logs) == 1
    assert "deque(" not in overflow_logs[0]

    # Verify stream_ticks deduplicates duplicate symbols cleanly (11 -> 11, not 22)
    subscribed_tokens_seen: list[list[str]] = []

    class _FakeSmartConnect:
        def __init__(self, api_key: str) -> None:
            self.api_key = api_key

        def generateSession(self, client_id: str, pin: str, totp: str) -> dict[str, Any]:
            return {"status": True, "data": {"jwtToken": "jwt-dedup"}}

        def getfeedToken(self) -> str:
            return "feed-dedup"

    class _FakeWS:
        def __init__(
            self, auth_token: str, api_key: str, client_code: str, feed_token: str
        ) -> None:
            self.on_open: Any = None
            self.on_data: Any = None
            self.on_error: Any = None
            self.on_close: Any = None

        def subscribe(self, correlation_id: str, mode: int, token_list: list[Any]) -> None:
            subscribed_tokens_seen.append(list(token_list[0]["tokens"]))

        def connect(self) -> None:
            self.on_open(self)
            self.on_data(
                self,
                {
                    "token": "99926000",
                    "last_traded_price": 2440000,
                    "volume_trade_for_the_day": 1,
                    "exchange_timestamp": 1795000000000,
                },
            )

        def close_connection(self) -> None:
            return None

    adapter = AngelOneDataAdapter(
        api_key="key",
        client_id="C123",
        pin="1234",
        totp_secret=pyotp.random_base32(),
        rest_min_interval_seconds=0.0,
        symbol_tokens={"RELIANCE-EQ": "2885"},
        smart_connect_cls=_FakeSmartConnect,
        websocket_cls=_FakeWS,
    )
    stream = adapter.stream_ticks(["NIFTY", "RELIANCE-EQ", "NIFTY", "RELIANCE-EQ"])
    tick = await stream.__anext__()
    await stream.aclose()

    assert tick.symbol == "NIFTY"
    assert subscribed_tokens_seen == [["99926000", "2885"]]
    assert adapter.get_health().subscribed_count == 2
