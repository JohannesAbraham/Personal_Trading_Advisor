"""Tests for closed-candle Intraday 4-Pillar Engine and Virtual Signal Outcome Tracker."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from zoneinfo import ZoneInfo

import pytest

from backend.api.intraday import _build_synthetic_breakout_candles
from backend.shared.config import Settings
from backend.shared.db.outcome_tracker import VirtualSignalOutcomeTracker, compute_outcome_kpis
from backend.shared.filters import MarketRegimeSnapshot, SurveillanceEntry, SurveillanceRegistry
from backend.shared.market_data.base import Candle
from backend.shared.market_data.mock_adapter import MockMarketDataAdapter
from backend.shared.notifications.telegram import TelegramNotifier
from backend.short_term import IntradayFourPillarAnalyzer, is_intraday_signal_window

IST = ZoneInfo("Asia/Kolkata")


def _bull_regime() -> MarketRegimeSnapshot:
    return MarketRegimeSnapshot(
        regime="Trending Bull",
        nifty_ltp=24450.0,
        nifty_vwap=24380.0,
        nifty_ema20=24400.0,
        nifty_ema50=24320.0,
        nifty_adx14=26.5,
        india_vix=13.5,
        suppress_breakouts=False,
        evaluated_at=datetime.now(UTC),
    )


def _shock_regime() -> MarketRegimeSnapshot:
    return MarketRegimeSnapshot(
        regime="High-VIX Shock",
        nifty_ltp=23800.0,
        nifty_vwap=24050.0,
        nifty_ema20=23920.0,
        nifty_ema50=24100.0,
        nifty_adx14=31.0,
        india_vix=25.4,
        suppress_breakouts=True,
        warning_badge="High-VIX Shock: Breakouts suppressed",
        evaluated_at=datetime.now(UTC),
    )


def test_intraday_window_ist_boundaries() -> None:
    # Thursday 2026-12-03
    t_0920 = datetime(2026, 12, 3, 9, 20, tzinfo=IST).astimezone(UTC)
    t_0925 = datetime(2026, 12, 3, 9, 25, tzinfo=IST).astimezone(UTC)
    t_1430 = datetime(2026, 12, 3, 14, 30, tzinfo=IST).astimezone(UTC)
    t_1435 = datetime(2026, 12, 3, 14, 35, tzinfo=IST).astimezone(UTC)
    assert is_intraday_signal_window(t_0920) is False
    assert is_intraday_signal_window(t_0925) is True
    assert is_intraday_signal_window(t_1430) is True
    assert is_intraday_signal_window(t_1435) is False


@pytest.mark.asyncio
async def test_closed_candle_evaluation_and_safety_suppressions() -> None:
    settings = Settings(market_data_provider="mock", use_mock_ai=True, telegram_dry_run=True)
    adapter = MockMarketDataAdapter(wide_spread_symbols={"INFY-EQ"})
    surveillance = SurveillanceRegistry()
    surveillance.set_entries([SurveillanceEntry(symbol="TCS-EQ", categories=["ASM", "T2T"])])
    tracker = VirtualSignalOutcomeTracker()
    notifier = TelegramNotifier(dry_run=True)

    analyzer = IntradayFourPillarAnalyzer(
        settings=settings,
        adapter=adapter,
        surveillance=surveillance,
        outcome_tracker=tracker,
        notifier=notifier,
        bypass_time_window=False,
    )
    analyzer.latest_regime = _bull_regime()

    # 1. Pre-window closed candle (09:20 IST on Thursday) -> ignored when bypass_time_window=False
    early_ts = datetime(2026, 12, 3, 9, 20, tzinfo=IST).astimezone(UTC)
    early_bar = Candle(
        symbol="HDFCBANK-EQ",
        symbol_token="1333",
        timeframe="FIVE_MINUTE",
        timestamp=early_ts,
        open=1730.0,
        high=1740.0,
        low=1728.0,
        close=1738.0,
        volume=100_000,
    )
    assert await analyzer.on_candle_closed(early_bar) is None

    # 2. Clean Trending Bull setup inside window -> ALERT_SENT + recorded in signal_outcomes
    analyzer.bypass_time_window = True
    bars_5m, bars_30m = _build_synthetic_breakout_candles("RELIANCE-EQ", "2885", base_price=1295.0)
    analyzer._buffer_candles(bars_30m)
    analyzer._buffer_candles(bars_5m[:-1])

    eval_ok = await analyzer.on_candle_closed(bars_5m[-1])
    assert eval_ok is not None
    assert eval_ok.confluence_score >= 75.0
    assert eval_ok.status == "ALERT_SENT"
    assert eval_ok.trade_plan is not None
    assert eval_ok.trade_plan.risk_reward_ratio == 2.0

    outcomes = await tracker.list_outcomes()
    assert len(outcomes) == 1
    assert outcomes[0].status == "OPEN"
    assert outcomes[0].features_snapshot is not None
    assert "rsi14" in outcomes[0].features_snapshot

    # 3. High-VIX Shock suppresses breakout even with >=75 score
    suppressed_shock = await analyzer.evaluate_symbol(
        "RELIANCE-EQ", regime_override=_shock_regime()
    )
    assert suppressed_shock.status == "SUPPRESSED"
    assert any("High-VIX Shock" in r for r in suppressed_shock.suppression_reasons)

    # 4. ASM/T2T blacklist excludes TCS-EQ from intraday alerts
    tcs_5m, tcs_30m = _build_synthetic_breakout_candles("TCS-EQ", "11536", base_price=4120.0)
    analyzer._buffer_candles(tcs_30m)
    analyzer._buffer_candles(tcs_5m)
    suppressed_surv = await analyzer.evaluate_symbol("TCS-EQ", regime_override=_bull_regime())
    assert suppressed_surv.status == "SUPPRESSED"
    assert any("Surveillance Blacklist" in r for r in suppressed_surv.suppression_reasons)

    # 5. Wide spread (> 0.15%) suppresses INFY-EQ
    infy_5m, infy_30m = _build_synthetic_breakout_candles("INFY-EQ", "1594", base_price=1865.0)
    analyzer._buffer_candles(infy_30m)
    analyzer._buffer_candles(infy_5m)
    suppressed_spread = await analyzer.evaluate_symbol("INFY-EQ", regime_override=_bull_regime())
    assert suppressed_spread.status == "SUPPRESSED"
    assert any("spread" in r.lower() for r in suppressed_spread.suppression_reasons)


@pytest.mark.asyncio
async def test_virtual_signal_outcome_tracker_resolves_target_stop_and_eod() -> None:
    tracker = VirtualSignalOutcomeTracker()
    t0 = datetime(2026, 12, 3, 4, 30, tzinfo=UTC)

    sig_target = await tracker.record_signal(
        alert_id=1,
        symbol="RELIANCE-EQ",
        strategy_type="INTRADAY",
        direction="LONG",
        entry_price=1300.0,
        stop_loss=1285.0,
        target_price=1330.0,
        features_snapshot={"rsi14": 62.0},
        created_at=t0,
    )
    sig_stop = await tracker.record_signal(
        alert_id=2,
        symbol="SBIN-EQ",
        strategy_type="INTRADAY",
        direction="LONG",
        entry_price=825.0,
        stop_loss=815.0,
        target_price=845.0,
        features_snapshot={"rsi14": 58.0},
        created_at=t0,
    )
    await tracker.record_signal(
        alert_id=3,
        symbol="LT-EQ",
        strategy_type="INTRADAY",
        direction="LONG",
        entry_price=3640.0,
        stop_loss=3610.0,
        target_price=3700.0,
        features_snapshot={"rsi14": 60.0},
        created_at=t0,
    )
    assert sig_target.status == "OPEN" and sig_stop.status == "OPEN"

    # Closed candle breaches target for RELIANCE-EQ
    resolved_rel = await tracker.evaluate_candle(
        Candle(
            symbol="RELIANCE-EQ",
            symbol_token="2885",
            timeframe="FIVE_MINUTE",
            timestamp=t0 + timedelta(minutes=15),
            open=1315.0,
            high=1332.0,
            low=1314.0,
            close=1331.0,
            volume=40_000,
        )
    )
    assert len(resolved_rel) == 1
    assert resolved_rel[0].status == "TARGET_HIT"
    assert resolved_rel[0].pnl_r_multiple == 2.0

    # Closed candle breaches stop for SBIN-EQ
    resolved_sbin = await tracker.evaluate_candle(
        Candle(
            symbol="SBIN-EQ",
            symbol_token="3045",
            timeframe="FIVE_MINUTE",
            timestamp=t0 + timedelta(minutes=20),
            open=820.0,
            high=821.0,
            low=814.0,
            close=815.5,
            volume=50_000,
        )
    )
    assert len(resolved_sbin) == 1
    assert resolved_sbin[0].status == "STOP_HIT"
    assert resolved_sbin[0].pnl_r_multiple == -1.0

    # EOD expiration marks LT-EQ EXPIRED at closing mark 3655 (+0.5R)
    expired_lt = await tracker.expire_eod_intraday(closing_prices={"LT-EQ": 3655.0})
    assert len(expired_lt) == 1
    assert expired_lt[0].status == "EXPIRED"
    assert expired_lt[0].pnl_r_multiple == 0.5

    kpis = compute_outcome_kpis(await tracker.list_outcomes())
    assert kpis.total_signals == 3
    assert kpis.target_hit_count == 1
    assert kpis.stop_hit_count == 1
    assert kpis.expired_count == 1
    assert kpis.win_rate_pct == 50.0
    assert kpis.total_r_multiple == 1.5


@pytest.mark.asyncio
async def test_analyzer_caches_5m_and_1d_candles_and_skips_data_exception(
    caplog: pytest.LogCaptureFixture,
) -> None:
    import logging
    from collections import Counter

    from SmartApi.smartExceptions import DataException

    from backend.shared.market_data.candle_aggregator import CandleAggregator

    settings = Settings(market_data_provider="mock", use_mock_ai=True, telegram_dry_run=True)
    base_adapter = MockMarketDataAdapter()
    surveillance = SurveillanceRegistry()
    tracker = VirtualSignalOutcomeTracker()
    notifier = TelegramNotifier(dry_run=True)

    hist_calls: Counter[tuple[str, str]] = Counter()
    orig_get_candles = base_adapter.get_historical_candles

    async def _counting_get_candles(
        symbol: str,
        timeframe: str,
        from_dt: datetime,
        to_dt: datetime,
    ) -> list[Candle]:
        hist_calls[(symbol, timeframe)] += 1
        if symbol == "SBIN-EQ":
            raise DataException("Access denied because of exceeding access rate", code=403)
        return await orig_get_candles(symbol, timeframe, from_dt, to_dt)  # type: ignore[arg-type]

    base_adapter.get_historical_candles = _counting_get_candles  # type: ignore[method-assign]

    analyzer = IntradayFourPillarAnalyzer(
        settings=settings,
        adapter=base_adapter,
        surveillance=surveillance,
        outcome_tracker=tracker,
        notifier=notifier,
        bypass_time_window=True,
        bars_5m_maxlen=120,
        bars_1d_ttl_seconds=1800.0,
    )
    analyzer.latest_regime = _bull_regime()

    t0 = datetime(2026, 12, 3, 4, 0, tzinfo=UTC)
    c1 = Candle(
        symbol="RELIANCE-EQ",
        symbol_token="2885",
        timeframe="FIVE_MINUTE",
        timestamp=t0,
        open=1300.0,
        high=1304.0,
        low=1299.0,
        close=1303.0,
        volume=50_000,
    )
    c2 = c1.model_copy(update={"timestamp": t0 + timedelta(minutes=5), "close": 1306.0})
    c3 = c1.model_copy(update={"timestamp": t0 + timedelta(minutes=10), "close": 1309.0})

    # First 5m close triggers one cache-miss fetch; next closes append in-memory with zero REST.
    await analyzer.on_candle_closed(c1)
    assert hist_calls[("RELIANCE-EQ", "FIVE_MINUTE")] == 1
    assert hist_calls[("RELIANCE-EQ", "THIRTY_MINUTE")] == 1
    assert hist_calls[("RELIANCE-EQ", "ONE_DAY")] == 1

    await analyzer.on_candle_closed(c2)
    await analyzer.on_candle_closed(c3)
    assert hist_calls[("RELIANCE-EQ", "FIVE_MINUTE")] == 1
    assert hist_calls[("RELIANCE-EQ", "THIRTY_MINUTE")] == 1
    assert hist_calls[("RELIANCE-EQ", "ONE_DAY")] == 1
    cached_timestamps = [c.timestamp for c in analyzer._candles[("RELIANCE-EQ", "FIVE_MINUTE")]]
    assert c1.timestamp in cached_timestamps
    assert c2.timestamp in cached_timestamps
    assert c3.timestamp in cached_timestamps

    # Simulate stale ONE_DAY cache (>4d old + cooldown expired) -> refreshes ONE_DAY only
    stale_1d = [
        c.model_copy(update={"timestamp": c.timestamp - timedelta(days=5)})
        for c in analyzer._candles[("RELIANCE-EQ", "ONE_DAY")]
    ]
    analyzer._candles[("RELIANCE-EQ", "ONE_DAY")].clear()
    analyzer._buffer_candles(stale_1d)
    analyzer._last_rest_fetch[("RELIANCE-EQ", "ONE_DAY")] -= 3605.0
    analyzer._bars_1d_fetched_at["RELIANCE-EQ"] -= 1805.0
    await analyzer.evaluate_symbol("RELIANCE-EQ")
    assert hist_calls[("RELIANCE-EQ", "ONE_DAY")] == 2
    assert hist_calls[("RELIANCE-EQ", "FIVE_MINUTE")] == 1

    # DataException inside CandleAggregator.flush_expired -> logs warning and skips cleanly
    caplog.set_level(logging.WARNING)
    aggregator = CandleAggregator(
        timeframes=("FIVE_MINUTE",),
        market_hours_only=False,
        on_candle_close=[analyzer.on_candle_closed],
    )
    from backend.shared.market_data.base import Tick

    await aggregator.process_tick(
        Tick(
            symbol="SBIN-EQ",
            symbol_token="3045",
            ltp=820.0,
            volume=1000,
            exchange_timestamp=t0,
        )
    )
    closed = await aggregator.flush_expired(now_utc=t0 + timedelta(minutes=10))
    assert len(closed) == 1
    assert await analyzer.evaluate_symbol("SBIN-EQ") is None
    assert any("DataException" in rec.getMessage() for rec in caplog.records)


@pytest.mark.asyncio
async def test_30m_ema50_lookback_and_chart_cache_60s_ttl() -> None:
    from collections import Counter

    from backend.short_term.analyzer import (
        THIRTY_MINUTE_LOOKBACK_DAYS,
        compute_intraday_overlays,
    )

    assert THIRTY_MINUTE_LOOKBACK_DAYS >= 25

    settings = Settings(market_data_provider="mock", use_mock_ai=True, telegram_dry_run=True)
    adapter = MockMarketDataAdapter()
    tracker = VirtualSignalOutcomeTracker()
    analyzer = IntradayFourPillarAnalyzer(
        settings=settings,
        adapter=adapter,
        surveillance=SurveillanceRegistry(),
        outcome_tracker=tracker,
        bypass_time_window=True,
        chart_rest_ttl_seconds=60.0,
    )

    # Guard against pandas_ta short-series warning (< 50 rows)
    short_bars, bars_30m = _build_synthetic_breakout_candles("RELIANCE-EQ", "2885")
    assert len(short_bars) == 40
    points, _, _ = compute_intraday_overlays(short_bars)
    assert len(points) == 40
    assert all(p.ema50 is None for p in points)

    # Chart bundle respects 60s REST TTL even when returned history has <60 bars
    _, tcs_bars_30m = _build_synthetic_breakout_candles("TCS-EQ", "11536")
    calls: Counter[str] = Counter()

    async def _short_history(
        symbol: str,
        timeframe: str,
        from_dt: datetime,
        to_dt: datetime,
    ) -> list[Candle]:
        calls[timeframe] += 1
        return list(tcs_bars_30m[:40])

    adapter.get_historical_candles = _short_history  # type: ignore[method-assign]

    b1 = await analyzer.get_chart_bundle("TCS-EQ", timeframe="THIRTY_MINUTE")
    b2 = await analyzer.get_chart_bundle("TCS-EQ", timeframe="THIRTY_MINUTE")
    assert len(b1.bars) == 40
    assert len(b2.bars) == 40
    assert calls["THIRTY_MINUTE"] == 1

    # When TimescaleDB has candles, chart bundle serves from DB/memory with zero REST calls
    from unittest.mock import patch

    class _FakeScalarResult:
        def scalar_one_or_none(self) -> None:
            return None

    class _FakeDbSession:
        async def __aenter__(self) -> _FakeDbSession:
            return self

        async def __aexit__(self, exc_type: object, exc: object, tb: object) -> None:
            return None

        async def get(self, model: object, key: object) -> None:
            return None

        async def execute(self, stmt: object) -> _FakeScalarResult:
            return _FakeScalarResult()

    class _FakeSessionFactory:
        def __call__(self) -> _FakeDbSession:
            return _FakeDbSession()

    db_analyzer = IntradayFourPillarAnalyzer(
        settings=settings,
        adapter=adapter,
        surveillance=SurveillanceRegistry(),
        outcome_tracker=tracker,
        session_factory=_FakeSessionFactory(),  # type: ignore[arg-type]
        bypass_time_window=True,
    )
    calls.clear()
    with patch(
        "backend.short_term.analyzer.load_candles",
        return_value=list(tcs_bars_30m),
    ):
        db_bundle = await db_analyzer.get_chart_bundle("TCS-EQ", timeframe="THIRTY_MINUTE")
    assert len(db_bundle.bars) == 60
    assert calls["THIRTY_MINUTE"] == 0


@pytest.mark.asyncio
async def test_evaluate_symbol_override_and_persist_false_isolates_caches_and_storage() -> None:
    settings = Settings(market_data_provider="mock", use_mock_ai=True, telegram_dry_run=True)
    adapter = MockMarketDataAdapter()
    tracker = VirtualSignalOutcomeTracker()
    notifier = TelegramNotifier(dry_run=True)
    analyzer = IntradayFourPillarAnalyzer(
        settings=settings,
        adapter=adapter,
        surveillance=SurveillanceRegistry(),
        outcome_tracker=tracker,
        notifier=notifier,
        bypass_time_window=True,
    )
    analyzer.latest_regime = _bull_regime()

    # Preload 1 real 5m bar so we verify override does NOT overwrite existing live buffer
    real_ts = datetime(2026, 12, 3, 4, 0, tzinfo=UTC)
    real_bar = Candle(
        symbol="RELIANCE-EQ",
        symbol_token="2885",
        timeframe="FIVE_MINUTE",
        timestamp=real_ts,
        open=1250.0,
        high=1255.0,
        low=1248.0,
        close=1252.0,
        volume=10_000,
    )
    analyzer._buffer_candles([real_bar])

    bars_5m, bars_30m = _build_synthetic_breakout_candles("RELIANCE-EQ", "2885", base_price=1500.0)
    res = await analyzer.evaluate_symbol(
        "RELIANCE-EQ",
        candle_timestamp=bars_5m[-1].timestamp,
        bars_5m_override=bars_5m,
        bars_30m_override=bars_30m,
        bars_1d_override=[],
        persist_state=False,
    )
    assert res is not None
    assert res.confluence_score >= 75.0
    assert res.status == "ALERT_SENT"
    # Verify live buffers, signals, outcomes, and Telegram state were completely untouched
    assert list(analyzer._candles[("RELIANCE-EQ", "FIVE_MINUTE")]) == [real_bar]
    assert list(analyzer._candles[("RELIANCE-EQ", "THIRTY_MINUTE")]) == []
    assert analyzer.latest_signals == {}
    assert list(analyzer.evaluation_history) == []
    assert await tracker.list_outcomes() == []
    assert await notifier.list_recent_alerts() == []


@pytest.mark.asyncio
async def test_evaluate_symbol_uses_cached_db_candles_on_rest_rate_limit(
    caplog: pytest.LogCaptureFixture,
) -> None:
    import logging
    from unittest.mock import patch

    from SmartApi.smartExceptions import DataException

    settings = Settings(market_data_provider="mock", use_mock_ai=True, telegram_dry_run=True)
    adapter = MockMarketDataAdapter()
    tracker = VirtualSignalOutcomeTracker()
    notifier = TelegramNotifier(dry_run=True)

    rest_calls = 0

    async def _rate_limited_candles(
        symbol: str,
        timeframe: str,
        from_dt: datetime,
        to_dt: datetime,
    ) -> list[Candle]:
        nonlocal rest_calls
        rest_calls += 1
        raise DataException("Access denied because of exceeding access rate", code=403)

    adapter.get_historical_candles = _rate_limited_candles  # type: ignore[method-assign]

    class _FakeScalarResult:
        def scalar_one_or_none(self) -> None:
            return None

    class _FakeDbSession:
        async def __aenter__(self) -> _FakeDbSession:
            return self

        async def __aexit__(self, exc_type: object, exc: object, tb: object) -> None:
            return None

        async def get(self, model: object, key: object) -> None:
            return None

        async def execute(self, stmt: object) -> _FakeScalarResult:
            return _FakeScalarResult()

    class _FakeSessionFactory:
        def __call__(self) -> _FakeDbSession:
            return _FakeDbSession()

    bars_5m, _ = _build_synthetic_breakout_candles("RELIANCE-EQ", "2885", base_price=1300.0)

    async def _fake_load_candles(
        session: object,
        symbol: str,
        timeframe: str,
        *,
        limit: int = 200,
    ) -> list[Candle]:
        if timeframe == "FIVE_MINUTE":
            return list(bars_5m)
        return []

    analyzer = IntradayFourPillarAnalyzer(
        settings=settings,
        adapter=adapter,
        surveillance=SurveillanceRegistry(),
        outcome_tracker=tracker,
        notifier=notifier,
        session_factory=_FakeSessionFactory(),  # type: ignore[arg-type]
        bypass_time_window=True,
    )
    analyzer.latest_regime = _bull_regime()

    caplog.set_level(logging.WARNING)
    with patch("backend.short_term.analyzer.load_candles", side_effect=_fake_load_candles):
        res = await analyzer.evaluate_symbol("RELIANCE-EQ")

    assert res is not None
    assert res.symbol == "RELIANCE-EQ"
    assert res.ltp == bars_5m[-1].close
    assert rest_calls >= 1
    assert any(
        "Using cached TimescaleDB candles for RELIANCE-EQ" in rec.getMessage()
        for rec in caplog.records
    )


@pytest.mark.asyncio
async def test_evaluate_symbol_skips_rest_when_db_candles_are_fresh() -> None:
    from unittest.mock import patch

    settings = Settings(market_data_provider="mock", use_mock_ai=True, telegram_dry_run=True)
    adapter = MockMarketDataAdapter()
    tracker = VirtualSignalOutcomeTracker()
    notifier = TelegramNotifier(dry_run=True)

    rest_calls = 0

    async def _counting_candles(
        symbol: str,
        timeframe: str,
        from_dt: datetime,
        to_dt: datetime,
    ) -> list[Candle]:
        nonlocal rest_calls
        rest_calls += 1
        return []

    adapter.get_historical_candles = _counting_candles  # type: ignore[method-assign]

    class _FakeScalarResult:
        def scalar_one_or_none(self) -> None:
            return None

    class _FakeDbSession:
        async def __aenter__(self) -> _FakeDbSession:
            return self

        async def __aexit__(self, exc_type: object, exc: object, tb: object) -> None:
            return None

        async def get(self, model: object, key: object) -> None:
            return None

        async def execute(self, stmt: object) -> _FakeScalarResult:
            return _FakeScalarResult()

    class _FakeSessionFactory:
        def __call__(self) -> _FakeDbSession:
            return _FakeDbSession()

    now_utc = datetime.now(UTC)

    def _build_series(timeframe: str, count: int, step_minutes: int) -> list[Candle]:
        return [
            Candle(
                symbol="RELIANCE-EQ",
                symbol_token="2885",
                timeframe=timeframe,  # type: ignore[arg-type]
                timestamp=now_utc - timedelta(minutes=step_minutes * (count - 1 - idx)),
                open=1300.0 + idx * 0.2,
                high=1302.0 + idx * 0.2,
                low=1299.0 + idx * 0.2,
                close=1301.0 + idx * 0.2,
                volume=50_000 + idx * 100,
            )
            for idx in range(count)
        ]

    db_data = {
        "FIVE_MINUTE": _build_series("FIVE_MINUTE", 60, 5),
        "THIRTY_MINUTE": _build_series("THIRTY_MINUTE", 55, 30),
        "ONE_DAY": _build_series("ONE_DAY", 20, 1440),
    }

    async def _fake_load_candles(
        session: object,
        symbol: str,
        timeframe: str,
        *,
        limit: int = 200,
    ) -> list[Candle]:
        return list(db_data.get(timeframe, []))

    analyzer = IntradayFourPillarAnalyzer(
        settings=settings,
        adapter=adapter,
        surveillance=SurveillanceRegistry(),
        outcome_tracker=tracker,
        notifier=notifier,
        session_factory=_FakeSessionFactory(),  # type: ignore[arg-type]
        bypass_time_window=True,
    )
    analyzer.latest_regime = _bull_regime()

    with patch("backend.short_term.analyzer.load_candles", side_effect=_fake_load_candles):
        res = await analyzer.evaluate_symbol("RELIANCE-EQ")

    assert res is not None
    assert res.symbol == "RELIANCE-EQ"
    assert rest_calls == 0


@pytest.mark.asyncio
async def test_on_candle_closed_skips_duplicate_symbol_timestamp() -> None:
    from unittest.mock import AsyncMock

    settings = Settings(market_data_provider="mock", use_mock_ai=True, telegram_dry_run=True)
    analyzer = IntradayFourPillarAnalyzer(
        settings=settings,
        adapter=MockMarketDataAdapter(),
        surveillance=SurveillanceRegistry(),
        outcome_tracker=VirtualSignalOutcomeTracker(),
        notifier=TelegramNotifier(dry_run=True),
        bypass_time_window=True,
    )
    bars_5m, bars_30m = _build_synthetic_breakout_candles("RELIANCE-EQ", "2885", base_price=1300.0)
    analyzer._buffer_candles(bars_30m)
    analyzer._buffer_candles(bars_5m[:-1])
    analyzer.latest_regime = _bull_regime()

    eval_spy = AsyncMock(wraps=analyzer.evaluate_symbol)
    analyzer.evaluate_symbol = eval_spy  # type: ignore[method-assign]

    bar = bars_5m[-1]
    first = await analyzer.on_candle_closed(bar)
    second = await analyzer.on_candle_closed(bar)

    assert first is not None
    assert second is None
    assert eval_spy.await_count == 1
