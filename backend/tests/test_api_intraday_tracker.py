"""FastAPI integration tests for Intraday, Regime, Tracker, Surveillance, and Scheduler."""

from __future__ import annotations

import asyncio
import inspect
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta

import pytest
from fastapi.testclient import TestClient

from backend.main import create_app
from backend.shared.config import Settings
from backend.shared.market_data.base import Tick
from backend.shared.market_data.mock_adapter import MockMarketDataAdapter


def _build_client(*, enable_dev_simulation: bool = False) -> TestClient:
    settings = Settings(
        market_data_provider="mock",
        use_mock_ai=True,
        telegram_dry_run=True,
        auto_migrate_on_startup=False,
        enable_dev_simulation=enable_dev_simulation,
    )
    adapter = MockMarketDataAdapter(tick_interval_seconds=0.1)
    app = create_app(settings=settings, adapter=adapter, skip_db=True, start_stream=False)
    return TestClient(app)


def test_all_scheduler_jobs_are_async_coroutines() -> None:
    with _build_client() as client:
        scheduler = client.app.state.scheduler
        for job_id in (
            "daily_market_data_login",
            "daily_surveillance_sync",
            "daily_pre_market_brief",
            "daily_eod_recap",
            "flush_expired_candles",
            "broadcast_feed_health",
            "refresh_market_regime",
            "flush_telegram_retries",
        ):
            job = scheduler.get_job(job_id)
            assert job is not None, f"Missing job {job_id}"
            assert inspect.iscoroutinefunction(job.func), f"Job {job_id} is not async def"
        regime_job = scheduler.get_job("refresh_market_regime")
        assert regime_job is not None
        assert regime_job.trigger.interval.total_seconds() == 300.0


def test_intraday_and_tracker_endpoints() -> None:
    import time as time_mod

    from backend.api.intraday import (
        _build_synthetic_breakout_candles,
        _build_synthetic_daily_bars,
    )

    with _build_client() as client:
        regime_resp = client.get("/api/intraday/regime", params={"refresh": True})
        assert regime_resp.status_code == 200
        assert regime_resp.json()["regime"] in {
            "Trending Bull",
            "Sideways Chop",
            "High-VIX Shock",
        }

        chart_resp = client.get("/api/intraday/chart/RELIANCE-EQ")
        assert chart_resp.status_code == 200
        chart_json = chart_resp.json()
        assert len(chart_json["bars"]) > 20
        assert "vwap" in chart_json["bars"][-1]
        bars_before_sim = [dict(b) for b in chart_json["bars"]]

        # Simulation endpoint is disabled (404) by default in live-production mode
        disabled_sim_resp = client.post(
            "/api/intraday/simulate",
            json={"symbol": "RELIANCE-EQ", "direction": "LONG"},
        )
        assert disabled_sim_resp.status_code == 404
        assert client.get("/api/intraday/chart/RELIANCE-EQ").json()["bars"] == bars_before_sim
        assert client.get("/api/intraday/signals").json() == []
        assert client.get("/api/tracker/outcomes").json()["kpis"]["total_signals"] == 0

        # Real closed candle path populates /api/intraday/signals and /api/tracker/outcomes
        analyzer = client.app.state.intraday_analyzer
        bars_5m, bars_30m = _build_synthetic_breakout_candles("RELIANCE-EQ", "2885")
        bars_1d = _build_synthetic_daily_bars("RELIANCE-EQ", "2885")
        analyzer._candles[("RELIANCE-EQ", "FIVE_MINUTE")].clear()
        analyzer._candles[("RELIANCE-EQ", "THIRTY_MINUTE")].clear()
        analyzer._candles[("RELIANCE-EQ", "ONE_DAY")].clear()
        analyzer._buffer_candles(bars_1d)
        analyzer._buffer_candles(bars_30m)
        analyzer._buffer_candles(bars_5m[:-1])
        analyzer._bars_5m_fetched.add("RELIANCE-EQ")
        analyzer._bars_30m_fetched.add("RELIANCE-EQ")
        analyzer._bars_1d_fetched_at["RELIANCE-EQ"] = time_mod.monotonic()
        analyzer.bypass_time_window = True
        client.portal.call(analyzer.on_candle_closed, bars_5m[-1])

        signals_resp = client.get("/api/intraday/signals")
        assert signals_resp.status_code == 200
        assert len(signals_resp.json()) >= 1

        outcomes_resp = client.get("/api/tracker/outcomes")
        assert outcomes_resp.status_code == 200
        outcomes_json = outcomes_resp.json()
        assert outcomes_json["kpis"]["total_signals"] >= 1

        surv_resp = client.post("/api/tracker/surveillance/sync")
        assert surv_resp.status_code == 200
        surv_json = surv_resp.json()
        assert surv_json["count"] == len(surv_json["entries"])

        cal_resp = client.get("/api/tracker/calendar")
        assert cal_resp.status_code == 200
        assert "scheduled_events" in cal_resp.json()["calendar"]
        assert "brent_crude_usd" in cal_resp.json()["global_pulse"]


def test_intraday_simulate_allowed_only_with_dev_simulation_flag() -> None:
    with _build_client(enable_dev_simulation=True) as client:
        chart_before = client.get("/api/intraday/chart/RELIANCE-EQ").json()["bars"]
        sim_resp = client.post(
            "/api/intraday/simulate",
            json={"symbol": "RELIANCE-EQ", "direction": "LONG"},
        )
        assert sim_resp.status_code == 200
        sim_json = sim_resp.json()
        assert sim_json["symbol"] == "RELIANCE-EQ"
        assert sim_json["confluence_score"] >= 75.0
        assert sim_json["trade_plan"] is not None
        assert client.get("/api/intraday/chart/RELIANCE-EQ").json()["bars"] == chart_before
        assert client.get("/api/intraday/signals").json() == []
        assert client.get("/api/tracker/outcomes").json()["kpis"]["total_signals"] == 0


def test_regime_endpoint_refresh_false_is_readonly_and_handles_data_exception(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from SmartApi.smartExceptions import DataException

    with _build_client() as client:
        analyzer = client.app.state.intraday_analyzer
        adapter = client.app.state.market_data_adapter
        analyzer.latest_regime = None

        rest_calls = 0

        async def _raising_candles(*args: object, **kwargs: object) -> list[object]:
            nonlocal rest_calls
            rest_calls += 1
            raise DataException("Access denied because of exceeding access rate", code=403)

        monkeypatch.setattr(adapter, "get_historical_candles", _raising_candles)

        # refresh=false MUST NOT trigger any live REST call even when latest_regime is None
        ro_resp = client.get("/api/intraday/regime", params={"refresh": False})
        assert ro_resp.status_code == 200
        ro_data = ro_resp.json()
        assert ro_data["stale"] is True
        assert ro_data["regime"] == "Sideways Chop"
        assert ro_data["suppress_breakouts"] is False
        assert rest_calls == 0

        # refresh=true catches DataException and returns stale fallback instead of HTTP 500
        rf_resp = client.get("/api/intraday/regime", params={"refresh": True})
        assert rf_resp.status_code == 200
        rf_data = rf_resp.json()
        assert rf_data["stale"] is True
        assert rest_calls >= 1


@pytest.mark.asyncio
async def test_tick_worker_preserves_ws_stream_when_candle_eval_hits_data_exception(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from SmartApi.smartExceptions import DataException

    stream_starts = 0
    processed_ticks: list[float] = []
    done_event = asyncio.Event()

    class _StreamAndRateLimitAdapter(MockMarketDataAdapter):
        async def stream_ticks(self, symbols: list[str]) -> AsyncIterator[Tick]:
            nonlocal stream_starts
            stream_starts += 1
            t0 = datetime(2026, 12, 3, 4, 0, tzinfo=UTC)
            # Tick 1 opens 5m bar, Tick 2 rolls bar (triggering eval), Tick 3 proves stream alive
            ticks = [
                Tick(
                    symbol="RELIANCE-EQ",
                    symbol_token="2885",
                    ltp=1300.0,
                    volume=100,
                    exchange_timestamp=t0,
                ),
                Tick(
                    symbol="RELIANCE-EQ",
                    symbol_token="2885",
                    ltp=1305.0,
                    volume=200,
                    exchange_timestamp=t0 + timedelta(minutes=5),
                ),
                Tick(
                    symbol="RELIANCE-EQ",
                    symbol_token="2885",
                    ltp=1307.0,
                    volume=250,
                    exchange_timestamp=t0 + timedelta(minutes=6),
                ),
            ]
            for tick in ticks:
                processed_ticks.append(tick.ltp)
                yield tick
                await asyncio.sleep(0.01)
            done_event.set()
            await asyncio.sleep(5.0)

    adapter = _StreamAndRateLimitAdapter()
    settings = Settings(
        market_data_provider="mock",
        use_mock_ai=True,
        telegram_dry_run=True,
        auto_migrate_on_startup=False,
    )
    app = create_app(settings=settings, adapter=adapter, skip_db=True, start_stream=True)

    async def _raising_on_candle_closed(*args: object, **kwargs: object) -> None:
        raise DataException("Access denied because of exceeding access rate", code=403)

    async with app.router.lifespan_context(app):
        app.state.candle_aggregator.market_hours_only = False
        app.state.intraday_analyzer.bypass_time_window = True
        monkeypatch.setattr(
            app.state.intraday_analyzer,
            "on_candle_closed",
            _raising_on_candle_closed,
        )
        await asyncio.wait_for(done_event.wait(), timeout=3.0)

    assert stream_starts == 1
    assert processed_ticks == [1300.0, 1305.0, 1307.0]
