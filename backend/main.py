"""FastAPI application factory, lifespan orchestration, and scheduler setup."""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from typing import Any

from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.triggers.cron import CronTrigger
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from SmartApi.smartExceptions import DataException
from sqlalchemy import select

from backend.api.backtest import router as backtest_router
from backend.api.diagnostics import router as diagnostics_router
from backend.api.intraday import router as intraday_router
from backend.api.market_data import router as market_data_router
from backend.api.news import router as news_router
from backend.api.rag import router as rag_router
from backend.api.swing import router as swing_router
from backend.api.tracker import router as tracker_router
from backend.api.ws import WebSocketBroadcaster
from backend.api.ws import router as ws_router
from backend.backtest.lgbm_meta_labeler import MetaLabelScorer
from backend.long_term import SwingAnalyzer
from backend.rag import RagIngestionQueue
from backend.shared.config import Settings, get_settings
from backend.shared.db import CompanyFundamental, create_engine_and_sessionmaker, run_migrations
from backend.shared.db.outcome_tracker import (
    VirtualSignalOutcomeTracker,
    compute_outcome_kpis,
)
from backend.shared.db.seeds import DEFAULT_INDEX_INSTRUMENTS
from backend.shared.filters import (
    SurveillanceRegistry,
    evaluate_event_calendar,
    fetch_global_pulse,
    get_nse_holiday_name,
    is_nse_trading_day,
)
from backend.shared.fundamentals import sync_watchlist_fundamentals
from backend.shared.logging_config import configure_structured_logging
from backend.shared.market_data import (
    Candle,
    CandleAggregator,
    MarketDataAdapter,
    create_market_data_adapter,
    is_nse_market_hours,
    upsert_candles,
    upsert_scrip_master_entries,
)
from backend.shared.news_ai.deep_rag import HybridRagService, InMemoryRagStore
from backend.shared.news_ai.filter_pipeline import Stage1FilterPipeline
from backend.shared.news_ai.llm_client import QwenNewsScorer
from backend.shared.news_ai.ollama_lock import OllamaModelCoordinator
from backend.shared.news_ai.scrapers import fetch_all_news_sources
from backend.shared.news_ai.service import InMemoryNewsStore, ingest_news_items
from backend.shared.notifications.telegram import (
    EodRecapData,
    PreMarketBriefData,
    TelegramNotifier,
    load_watchlist_symbols,
)
from backend.short_term import IntradayFourPillarAnalyzer

logger = logging.getLogger(__name__)


def _parse_hhmm(value: str) -> tuple[int, int]:
    parts = value.strip().split(":")
    if len(parts) != 2:
        return 8, 45
    return int(parts[0]), int(parts[1])


def create_app(
    settings: Settings | None = None,
    *,
    adapter: MarketDataAdapter | None = None,
    skip_db: bool = False,
    start_stream: bool = True,
) -> FastAPI:
    """Build and configure the FastAPI application (read-only analysis & alerts)."""
    cfg = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        configure_structured_logging(cfg)
        app.state.settings = cfg
        app.state.broadcaster = WebSocketBroadcaster()
        app.state.engine = None
        app.state.session_factory = None
        app.state.latest_backtest = None

        if not skip_db:
            engine, session_factory = create_engine_and_sessionmaker(
                cfg.database_url, echo=cfg.db_echo
            )
            app.state.engine = engine
            app.state.session_factory = session_factory
            if cfg.auto_migrate_on_startup:
                await run_migrations(engine)

        async def _persist_scrips(entries: list[dict[str, Any]]) -> None:
            sf = app.state.session_factory
            if sf is not None:
                async with sf() as session:
                    await upsert_scrip_master_entries(session, entries)

        active_adapter = adapter or create_market_data_adapter(
            cfg,
            scrip_master_persister=_persist_scrips,
            allow_mock=False,
        )
        app.state.market_data_adapter = active_adapter

        # Load persisted scrip tokens from DB into the live adapter (no hardcoded equity seeds).
        if app.state.session_factory is not None:
            register_fn = getattr(active_adapter, "register_symbol_tokens", None)
            if callable(register_fn):
                with contextlib.suppress(Exception):
                    async with app.state.session_factory() as session:
                        rows = (
                            await session.execute(
                                select(
                                    CompanyFundamental.symbol,
                                    CompanyFundamental.symboltoken,
                                ).order_by(
                                    CompanyFundamental.is_watchlist.asc(),
                                    CompanyFundamental.symbol.asc(),
                                )
                            )
                        ).all()
                        register_fn({str(sym): str(tok) for sym, tok in rows})

        try:
            await active_adapter.connect()
        except Exception as exc:  # noqa: BLE001
            logger.warning("Initial market data connect deferred: %s", exc)

        # Milestone 2, 3, and 4 domain services
        app.state.news_memory_store = InMemoryNewsStore()
        app.state.news_filter = Stage1FilterPipeline(
            use_mock_ai=cfg.use_mock_ai,
            dedup_cosine_threshold=cfg.news_dedup_cosine_threshold,
        )
        app.state.news_scorer = QwenNewsScorer(
            ollama_base_url=cfg.ollama_base_url,
            model_name=cfg.ollama_model,
            use_mock_ai=cfg.use_mock_ai,
        )
        app.state.telegram_notifier = TelegramNotifier(
            bot_token=cfg.telegram_bot_token,
            chat_id=cfg.telegram_chat_id,
            dry_run=cfg.telegram_dry_run,
            intraday_cooldown_minutes=cfg.telegram_intraday_cooldown_minutes,
            swing_cooldown_hours=cfg.telegram_swing_cooldown_hours,
            session_factory=app.state.session_factory,
            broadcaster=app.state.broadcaster,
        )
        app.state.surveillance_registry = SurveillanceRegistry()
        if app.state.session_factory is not None:
            with contextlib.suppress(Exception):
                await app.state.surveillance_registry.load_from_db(app.state.session_factory)
        app.state.outcome_tracker = VirtualSignalOutcomeTracker(
            session_factory=app.state.session_factory
        )
        app.state.meta_scorer = MetaLabelScorer(
            model_path=cfg.lightgbm_model_path,
            min_samples=cfg.lightgbm_min_samples,
            min_probability=cfg.lightgbm_min_probability,
        )
        app.state.intraday_analyzer = IntradayFourPillarAnalyzer(
            settings=cfg,
            adapter=active_adapter,
            surveillance=app.state.surveillance_registry,
            outcome_tracker=app.state.outcome_tracker,
            notifier=app.state.telegram_notifier,
            broadcaster=app.state.broadcaster,
            session_factory=app.state.session_factory,
            news_memory_store=app.state.news_memory_store,
            meta_scorer=app.state.meta_scorer,
            bypass_time_window=False,
        )
        app.state.ollama_coordinator = OllamaModelCoordinator()
        app.state.preflight_cache = {}
        app.state.rag_memory_store = InMemoryRagStore()
        app.state.rag_service = HybridRagService(
            embedding_model=cfg.ollama_embedding_model,
            reranker_model=cfg.rag_reranker_model,
            reranker_mode=cfg.rag_reranker_mode,
            ollama_base_url=cfg.ollama_base_url,
            llm_model=cfg.ollama_model,
            use_mock_ai=cfg.use_mock_ai,
            session_factory=app.state.session_factory,
            memory_store=app.state.rag_memory_store,
        )
        app.state.rag_queue = RagIngestionQueue(
            app.state.rag_service,
            session_factory=app.state.session_factory,
            ollama_coordinator=app.state.ollama_coordinator,
        )
        await app.state.rag_queue.mark_stale_jobs_failed()
        app.state.swing_analyzer = SwingAnalyzer(
            settings=cfg,
            adapter=active_adapter,
            rag_service=app.state.rag_service,
            surveillance=app.state.surveillance_registry,
            outcome_tracker=app.state.outcome_tracker,
            notifier=app.state.telegram_notifier,
            broadcaster=app.state.broadcaster,
            session_factory=app.state.session_factory,
        )

        with contextlib.suppress(Exception):
            await app.state.intraday_analyzer.refresh_regime()

        candle_close_queue: asyncio.Queue[Candle] = asyncio.Queue(maxsize=500)
        app.state.candle_close_queue = candle_close_queue

        async def _process_closed_candle(candle: Candle) -> None:
            sf = app.state.session_factory
            if sf is not None:
                try:
                    async with sf() as session:
                        await upsert_candles(session, [candle])
                except Exception as exc:  # noqa: BLE001
                    logger.warning(
                        "Failed persisting closed %s candle for %s: %s",
                        candle.timeframe,
                        candle.symbol,
                        exc,
                    )
            try:
                await app.state.broadcaster.broadcast_json(
                    {"type": "candle_closed", "data": candle.model_dump(mode="json")}
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning("Failed broadcasting candle_closed event: %s", exc)
            try:
                await app.state.intraday_analyzer.on_candle_closed(candle)
            except DataException as exc:
                logger.warning(
                    "SmartAPI DataException during closed-candle analysis for %s; skipped: %s",
                    candle.symbol,
                    exc,
                    extra={"event": "candle_close_rate_limited", "symbol": candle.symbol},
                )
            except Exception:  # noqa: BLE001
                logger.exception(
                    "Unexpected error during closed-candle analysis for %s",
                    candle.symbol,
                )

        async def _candle_eval_worker() -> None:
            while True:
                candle = await candle_close_queue.get()
                try:
                    await _process_closed_candle(candle)
                finally:
                    candle_close_queue.task_done()

        async def _on_candle_closed(candle: Candle) -> None:
            # Dispatch closed-candle DB/REST work off the tick loop so ticks drain continuously.
            if candle_close_queue.full():
                with contextlib.suppress(asyncio.QueueEmpty):
                    candle_close_queue.get_nowait()
                    candle_close_queue.task_done()
            with contextlib.suppress(asyncio.QueueFull):
                candle_close_queue.put_nowait(candle)

        candle_worker_task = asyncio.create_task(
            _candle_eval_worker(), name="closed-candle-worker"
        )

        aggregator = CandleAggregator(
            timeframes=("FIVE_MINUTE", "THIRTY_MINUTE", "ONE_HOUR"),
            market_hours_only=(adapter is None or cfg.market_data_provider == "angelone"),
            volume_mode="cumulative_day",
            on_candle_close=[_on_candle_closed],
            wall_grace_seconds=180.0,
            exchange_grace_seconds=10.0,
        )
        app.state.candle_aggregator = aggregator

        stream_task: asyncio.Task[None] | None = None

        async def _resolve_stream_symbols() -> list[str]:
            index_syms = [row["symbol"] for row in DEFAULT_INDEX_INSTRUMENTS]
            db_watchlist = await load_watchlist_symbols(app.state.session_factory)
            extra = [
                row["symbol"]
                for row in getattr(app.state, "test_watchlist", [])
                if isinstance(row, dict) and row.get("symbol")
            ]
            combined = list(dict.fromkeys([*index_syms, *db_watchlist, *extra]))
            resolve_fn = getattr(active_adapter, "resolve_token", None)
            if not callable(resolve_fn):
                return combined
            resolvable: list[str] = []
            for sym in combined:
                try:
                    resolve_fn(sym)
                    resolvable.append(sym)
                except KeyError:
                    logger.warning(
                        "Skipping WebSocket subscription for %s until scrip master is synced",
                        sym,
                    )
            return resolvable

        async def _tick_worker() -> None:
            while True:
                try:
                    stream_symbols = await _resolve_stream_symbols()
                    async for tick in active_adapter.stream_ticks(stream_symbols):
                        try:
                            await aggregator.process_tick(tick)
                        except DataException as exc:
                            logger.warning(
                                "SmartAPI DataException during tick/candle processing "
                                "(WS preserved): %s",
                                exc,
                                extra={
                                    "event": "tick_candle_rate_limited",
                                    "symbol": tick.symbol,
                                },
                            )
                        except Exception as exc:  # noqa: BLE001
                            logger.warning(
                                "Candle processing error (WS preserved) for %s: %s",
                                tick.symbol,
                                exc,
                                extra={
                                    "event": "tick_candle_error",
                                    "symbol": tick.symbol,
                                },
                            )
                        try:
                            await app.state.broadcaster.publish_tick(tick)
                        except Exception as exc:  # noqa: BLE001
                            logger.warning(
                                "Tick broadcast error (WS preserved) for %s: %s",
                                tick.symbol,
                                exc,
                            )
                except asyncio.CancelledError:
                    raise
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Tick stream worker interrupted: %s", exc)
                    await asyncio.sleep(2.0)

        async def _restart_tick_stream() -> None:
            nonlocal stream_task
            if stream_task is not None and not stream_task.done():
                stream_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await stream_task
            if start_stream:
                stream_task = asyncio.create_task(_tick_worker(), name="market-tick-worker")

        app.state.restart_tick_stream = _restart_tick_stream

        if start_stream:
            await _restart_tick_stream()

        # Scheduled async def coroutine jobs (never lambdas)
        last_stale_warn_at: datetime | None = None

        async def _broadcast_health() -> None:
            await app.state.broadcaster.publish_health(active_adapter.get_health())

        async def _job_daily_login_and_warmup() -> None:
            if not is_nse_trading_day():
                logger.info(
                    "Skipping daily login & warmup on NSE holiday/weekend",
                    extra={"event": "holiday_skip", "holiday": get_nse_holiday_name()},
                )
                return
            await active_adapter.connect()
            watchlist = await load_watchlist_symbols(app.state.session_factory)
            await app.state.intraday_analyzer.preload_warmup_candles(watchlist)

        async def _job_sync_fundamentals() -> None:
            with contextlib.suppress(Exception):
                await sync_watchlist_fundamentals(app.state.session_factory, delay_seconds=1.0)

        async def _job_surveillance_sync() -> None:
            await app.state.surveillance_registry.sync(
                use_live=(cfg.market_data_provider == "angelone"),
                session_factory=app.state.session_factory,
            )

        async def _job_premarket_swing_scan() -> None:
            if not is_nse_trading_day():
                logger.info(
                    "Skipping premarket swing scan on NSE holiday/weekend",
                    extra={"event": "holiday_skip", "holiday": get_nse_holiday_name()},
                )
                return
            watchlist = await load_watchlist_symbols(app.state.session_factory)
            await app.state.swing_analyzer.scan_watchlist(watchlist)

        async def _job_pre_market_brief() -> None:
            if not is_nse_trading_day():
                logger.info(
                    "Skipping pre-market Telegram brief on NSE holiday/weekend",
                    extra={"event": "holiday_skip", "holiday": get_nse_holiday_name()},
                )
                return
            pulse = await fetch_global_pulse(use_live=not cfg.use_mock_ai)
            cal = evaluate_event_calendar()
            await app.state.telegram_notifier.send_pre_market_brief(
                PreMarketBriefData(
                    global_pulse=pulse.to_brief_map(),
                    events_today=cal.events_today,
                    surveillance_blacklist_count=app.state.surveillance_registry.count(),
                )
            )

        async def _job_overnight_rag_audit() -> None:
            watchlist = await load_watchlist_symbols(app.state.session_factory)
            for sym in watchlist:
                if sym in {"NIFTY", "INDIAVIX", "BANKNIFTY"}:
                    continue
                with contextlib.suppress(Exception):
                    await app.state.rag_service.run_overnight_scorecard(sym)

        async def _job_eod_recap() -> None:
            if not is_nse_trading_day():
                logger.info(
                    "Skipping EOD recap on NSE holiday/weekend",
                    extra={"event": "holiday_skip", "holiday": get_nse_holiday_name()},
                )
                return
            closing_prices = {
                sym: float(tick["ltp"])
                for sym, tick in app.state.broadcaster.latest_ticks.items()
                if isinstance(tick, dict) and "ltp" in tick
            }
            await app.state.outcome_tracker.expire_eod_intraday(closing_prices)
            watchlist = await load_watchlist_symbols(app.state.session_factory)
            swing_evals = await app.state.swing_analyzer.scan_watchlist(watchlist)
            top_swing = [
                f"{s.symbol} ({s.setup_type}, {s.confluence_score:.0f}/100)"
                for s in swing_evals
                if s.status == "ALERT_SENT"
            ][:5]

            outcomes = await app.state.outcome_tracker.list_outcomes(limit=200)
            kpis = compute_outcome_kpis(outcomes)
            alerts = await app.state.telegram_notifier.list_recent_alerts(limit=100)
            await app.state.telegram_notifier.send_eod_recap(
                EodRecapData(
                    total_alerts_today=len(alerts),
                    outcomes_summary={
                        "TARGET_HIT": kpis.target_hit_count,
                        "STOP_HIT": kpis.stop_hit_count,
                        "EXPIRED": kpis.expired_count,
                        "OPEN": kpis.open_count,
                    },
                    top_swing_setups=top_swing,
                )
            )

        async def _job_stale_tick_monitor() -> None:
            nonlocal last_stale_warn_at
            health = active_adapter.get_health()
            now = datetime.now(UTC)
            if is_nse_market_hours(now) and health.is_stale:
                set_stale = getattr(active_adapter, "set_stale_alert_active", None)
                if callable(set_stale):
                    set_stale(True)
                if (
                    last_stale_warn_at is None
                    or (now - last_stale_warn_at) >= timedelta(minutes=5)
                ):
                    last_stale_warn_at = now
                    logger.warning(
                        "Stale tick threshold exceeded during NSE market hours",
                        extra={
                            "event": "stale_tick_detected",
                            "provider": health.provider,
                            "threshold_seconds": cfg.stale_tick_threshold_seconds,
                        },
                    )
                    await app.state.telegram_notifier.send_stale_tick_warning(
                        health, cfg.stale_tick_threshold_seconds
                    )
            elif not health.is_stale and getattr(active_adapter, "stale_alert_active", False):
                set_stale = getattr(active_adapter, "set_stale_alert_active", None)
                if callable(set_stale):
                    set_stale(False)
                last_stale_warn_at = None
                logger.info(
                    "Market tick stream recovered from stale state",
                    extra={"event": "stale_tick_recovered", "provider": health.provider},
                )

        async def _job_refresh_regime() -> None:
            if (
                app.state.intraday_analyzer.latest_regime is not None
                and not is_nse_market_hours(datetime.now(UTC))
            ):
                return
            with contextlib.suppress(Exception):
                await app.state.intraday_analyzer.refresh_regime()

        async def _poll_live_news() -> None:
            if app.state.ollama_coordinator.is_embedding_locked:
                logger.info(
                    "Deferring live news LLM triage while Ollama is locked for RAG embedding (%s)",
                    app.state.ollama_coordinator.active_document or "active PDF",
                    extra={"event": "news_poll_deferred_embedding_lock"},
                )
                return
            watchlist = await load_watchlist_symbols(app.state.session_factory)
            items = await fetch_all_news_sources(known_symbols=set(watchlist))
            if not items:
                return
            await ingest_news_items(
                items,
                settings=cfg,
                filter_pipeline=app.state.news_filter,
                scorer=app.state.news_scorer,
                notifier=app.state.telegram_notifier,
                broadcaster=app.state.broadcaster,
                session_factory=app.state.session_factory,
                memory_store=app.state.news_memory_store,
                adapter=active_adapter,
            )

        async def _flush_telegram_retries() -> None:
            await app.state.telegram_notifier.flush_retry_queue()

        app.state.broadcast_health_job = _broadcast_health
        app.state.poll_live_news_job = _poll_live_news
        app.state.refresh_regime_job = _job_refresh_regime

        scheduler = AsyncIOScheduler(timezone=cfg.candle_timezone)
        login_hour, login_minute = _parse_hhmm(cfg.angelone_daily_login_ist)
        scheduler.add_job(
            _job_overnight_rag_audit,
            CronTrigger(hour=1, minute=30, timezone=cfg.candle_timezone),
            id="overnight_rag_audit",
            replace_existing=True,
        )
        scheduler.add_job(
            _job_sync_fundamentals,
            CronTrigger(hour=8, minute=35, timezone=cfg.candle_timezone),
            id="daily_fundamentals_sync",
            replace_existing=True,
        )
        scheduler.add_job(
            _job_daily_login_and_warmup,
            CronTrigger(hour=login_hour, minute=login_minute, timezone=cfg.candle_timezone),
            id="daily_market_data_login",
            replace_existing=True,
        )
        scheduler.add_job(
            _job_surveillance_sync,
            CronTrigger(hour=8, minute=50, timezone=cfg.candle_timezone),
            id="daily_surveillance_sync",
            replace_existing=True,
        )
        scheduler.add_job(
            _job_premarket_swing_scan,
            CronTrigger(hour=8, minute=55, timezone=cfg.candle_timezone),
            id="premarket_swing_scan",
            replace_existing=True,
        )
        scheduler.add_job(
            _job_pre_market_brief,
            CronTrigger(hour=9, minute=5, timezone=cfg.candle_timezone),
            id="daily_pre_market_brief",
            replace_existing=True,
        )
        scheduler.add_job(
            _job_eod_recap,
            CronTrigger(hour=15, minute=45, timezone=cfg.candle_timezone),
            id="daily_eod_recap",
            replace_existing=True,
        )
        scheduler.add_job(
            aggregator.flush_expired,
            "interval",
            seconds=15,
            id="flush_expired_candles",
            replace_existing=True,
        )
        scheduler.add_job(
            _broadcast_health,
            "interval",
            seconds=5,
            id="broadcast_feed_health",
            replace_existing=True,
        )
        scheduler.add_job(
            _job_refresh_regime,
            "interval",
            seconds=300,
            id="refresh_market_regime",
            replace_existing=True,
        )
        scheduler.add_job(
            _flush_telegram_retries,
            "interval",
            seconds=60,
            id="flush_telegram_retries",
            replace_existing=True,
        )
        if start_stream:
            scheduler.add_job(
                _job_stale_tick_monitor,
                "interval",
                seconds=10,
                id="stale_tick_monitor",
                replace_existing=True,
            )
            scheduler.add_job(
                _poll_live_news,
                "interval",
                seconds=cfg.news_poll_interval_seconds,
                id="poll_live_news",
                replace_existing=True,
            )
        scheduler.start()
        app.state.scheduler = scheduler

        try:
            yield
        finally:
            scheduler.shutdown(wait=False)
            if stream_task is not None and not stream_task.done():
                stream_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await stream_task
            await app.state.rag_queue.shutdown()
            await aggregator.flush_all()
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(candle_close_queue.join(), timeout=2.0)
            if not candle_worker_task.done():
                candle_worker_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await candle_worker_task
            if app.state.engine is not None:
                await app.state.engine.dispose()

    app = FastAPI(
        title="Personal Indian Equity AI Trading Analyst (Alerts Only)",
        version="0.4.0",
        description="Read-only market intelligence, news analysis, and Telegram alert platform.",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(market_data_router)
    app.include_router(diagnostics_router)
    app.include_router(news_router)
    app.include_router(intraday_router)
    app.include_router(swing_router)
    app.include_router(rag_router)
    app.include_router(backtest_router)
    app.include_router(tracker_router)
    app.include_router(ws_router)
    return app


app = create_app()
