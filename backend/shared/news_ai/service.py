"""End-to-end news ingestion orchestrator: Stage 1 -> Fast PDF -> Qwen3 8B -> Alerts."""

from __future__ import annotations

from collections import deque
from datetime import UTC, datetime, timedelta
from typing import Any

from pydantic import BaseModel, Field
from sqlalchemy import desc, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from backend.api.ws import WebSocketBroadcaster
from backend.shared.config import Settings
from backend.shared.db.models import CompanyFundamental, NewsEvent, NewsVector
from backend.shared.market_data.base import MarketDataAdapter
from backend.shared.news_ai.fast_path import fetch_and_extract_filing_text
from backend.shared.news_ai.filter_pipeline import Stage1FilterPipeline, Stage1FilterResult
from backend.shared.news_ai.llm_client import FundamentalContext, NewsVerdict, QwenNewsScorer
from backend.shared.news_ai.scrapers import RawNewsItem
from backend.shared.notifications.telegram import BreakingNewsAlertData, TelegramNotifier


class NewsEventView(BaseModel):
    """API/UI representation of a triaged and/or LLM-scored news filing."""

    id: int
    source: str
    external_id: str
    symbol: str | None = None
    title: str
    raw_url: str | None = None
    published_at: datetime
    stage1_status: str
    stage1_reason: str | None = None
    max_cosine_similarity: float | None = None
    router_route: str | None = None
    event_type: str | None = None
    intent_direction: str | None = None
    materiality_score: int | None = None
    priced_in_risk: str | None = None
    key_numbers: dict[str, Any] | None = None
    summary: str | None = None
    llm_model: str | None = None
    extraction_method: str | None = None
    breaking_alert_triggered: bool = False
    created_at: datetime


class IngestionSummary(BaseModel):
    """Aggregate counts returned by POST /api/news/ingest."""

    total_fetched: int
    skipped_existing: int = 0
    filtered_non_watchlist: int = 0
    blocked_reg30_noise: int = 0
    deduped_cosine: int = 0
    dropped_routine_router: int = 0
    scored_by_llm: int = 0
    breaking_alerts_sent: int = 0
    events: list[NewsEventView] = Field(default_factory=list)


class InMemoryNewsStore:
    """Fallback store when running FastAPI with skip_db=True in tests or UI preview."""

    def __init__(self) -> None:
        self._seq = 0
        self.events: deque[NewsEventView] = deque(maxlen=500)
        self.seen_external_ids: set[str] = set()

    def add(self, view: NewsEventView) -> NewsEventView:
        self._seq += 1
        stored = view.model_copy(update={"id": self._seq})
        self.events.appendleft(stored)
        self.seen_external_ids.add(stored.external_id)
        return stored


async def _load_watchlist_contexts(
    session_factory: async_sessionmaker[AsyncSession] | None,
    *,
    watchlist_contexts_override: dict[str, FundamentalContext] | None = None,
) -> dict[str, FundamentalContext]:
    if session_factory is None:
        return dict(watchlist_contexts_override or {})

    async with session_factory() as session:
        stmt = select(CompanyFundamental).where(
            CompanyFundamental.is_watchlist.is_(True),
            CompanyFundamental.instrumenttype != "AMXIDX",
        )
        rows = list((await session.execute(stmt)).scalars().all())
        return {
            r.symbol: FundamentalContext(
                symbol=r.symbol,
                market_cap_cr=r.market_cap_cr,
                ttm_revenue_cr=r.ttm_revenue_cr,
                net_profit_cr=r.net_profit_cr,
                debt_cr=r.debt_cr,
            )
            for r in rows
        }


async def _compute_return_5d_pct(
    symbol: str,
    adapter: MarketDataAdapter | None,
) -> float | None:
    if adapter is None:
        return None
    try:
        to_dt = datetime.now(UTC)
        from_dt = to_dt - timedelta(days=12)
        candles = await adapter.get_historical_candles(symbol, "ONE_DAY", from_dt, to_dt)
        if len(candles) < 6:
            return None
        base_close = candles[-6].close
        latest_close = candles[-1].close
        if base_close <= 0:
            return None
        return round(((latest_close - base_close) / base_close) * 100.0, 2)
    except Exception:  # noqa: BLE001
        return None


async def _filter_unseen_items(
    items: list[RawNewsItem],
    *,
    session_factory: async_sessionmaker[AsyncSession] | None,
    memory_store: InMemoryNewsStore | None,
) -> tuple[list[RawNewsItem], int]:
    if not items:
        return [], 0

    existing_ids: set[str] = set()
    ext_ids = [item.external_id for item in items]

    if session_factory is not None:
        async with session_factory() as session:
            stmt = select(NewsEvent.external_id).where(NewsEvent.external_id.in_(ext_ids))
            existing_ids = set((await session.execute(stmt)).scalars().all())
    elif memory_store is not None:
        existing_ids = set(memory_store.seen_external_ids)

    fresh: list[RawNewsItem] = []
    skipped = 0
    seen_in_batch: set[str] = set()
    for item in items:
        if item.external_id in existing_ids or item.external_id in seen_in_batch:
            skipped += 1
            continue
        seen_in_batch.add(item.external_id)
        fresh.append(item)
    return fresh, skipped


async def _persist_news_result(
    *,
    session_factory: async_sessionmaker[AsyncSession] | None,
    memory_store: InMemoryNewsStore | None,
    stage1: Stage1FilterResult,
    verdict: NewsVerdict | None,
    model_used: str | None,
    extraction_method: str | None,
    breaking_sent: bool,
) -> NewsEventView:
    now = datetime.now(UTC)
    item = stage1.item

    if session_factory is None:
        view = NewsEventView(
            id=0,
            source=item.source,
            external_id=item.external_id,
            symbol=stage1.matched_symbol or item.symbol,
            title=item.title,
            raw_url=item.raw_url,
            published_at=item.published_at,
            stage1_status=stage1.status,
            stage1_reason=stage1.reason,
            max_cosine_similarity=stage1.max_cosine_similarity,
            router_route=stage1.router_route,
            event_type=verdict.event_type if verdict else None,
            intent_direction=verdict.intent_direction if verdict else None,
            materiality_score=verdict.materiality_score if verdict else None,
            priced_in_risk=verdict.priced_in_risk if verdict else None,
            key_numbers=verdict.key_numbers if verdict else None,
            summary=verdict.summary if verdict else stage1.reason,
            llm_model=model_used,
            extraction_method=extraction_method,
            breaking_alert_triggered=breaking_sent,
            created_at=now,
        )
        return memory_store.add(view) if memory_store is not None else view

    async with session_factory() as session:
        event_row = NewsEvent(
            source=item.source,
            external_id=item.external_id,
            symbol=stage1.matched_symbol or item.symbol,
            title=item.title,
            raw_url=item.raw_url,
            published_at=item.published_at,
            stage1_status=stage1.status,
            event_type=verdict.event_type if verdict else None,
            intent_direction=verdict.intent_direction if verdict else None,
            materiality_score=verdict.materiality_score if verdict else None,
            priced_in_risk=verdict.priced_in_risk if verdict else None,
            key_numbers=verdict.key_numbers if verdict else None,
            summary=verdict.summary if verdict else stage1.reason,
            llm_model=model_used,
            created_at=now,
        )
        session.add(event_row)
        await session.flush()

        # Store non-duplicate embeddings into TimescaleDB 7-day news_vectors hypertable.
        if stage1.embedding is not None and stage1.status != "DEDUPED_COSINE":
            session.add(
                NewsVector(
                    news_event_id=event_row.id,
                    symbol=stage1.matched_symbol or item.symbol,
                    created_at=now,
                    embedding=stage1.embedding,
                )
            )

        await session.commit()
        await session.refresh(event_row)
        return NewsEventView(
            id=int(event_row.id),
            source=event_row.source,
            external_id=event_row.external_id,
            symbol=event_row.symbol,
            title=event_row.title,
            raw_url=event_row.raw_url,
            published_at=event_row.published_at,
            stage1_status=event_row.stage1_status,
            stage1_reason=stage1.reason,
            max_cosine_similarity=stage1.max_cosine_similarity,
            router_route=stage1.router_route,
            event_type=event_row.event_type,
            intent_direction=event_row.intent_direction,
            materiality_score=event_row.materiality_score,
            priced_in_risk=event_row.priced_in_risk,
            key_numbers=event_row.key_numbers,
            summary=event_row.summary,
            llm_model=event_row.llm_model,
            extraction_method=extraction_method,
            breaking_alert_triggered=breaking_sent,
            created_at=event_row.created_at,
        )


async def ingest_news_items(
    items: list[RawNewsItem],
    *,
    settings: Settings,
    filter_pipeline: Stage1FilterPipeline,
    scorer: QwenNewsScorer,
    notifier: TelegramNotifier | None = None,
    broadcaster: WebSocketBroadcaster | None = None,
    session_factory: async_sessionmaker[AsyncSession] | None = None,
    memory_store: InMemoryNewsStore | None = None,
    adapter: MarketDataAdapter | None = None,
    watchlist_contexts_override: dict[str, FundamentalContext] | None = None,
) -> IngestionSummary:
    """Process a batch of RawNewsItem through Stage 1 -> Fast PDF -> Qwen3 8B -> Alerts."""
    fresh_items, skipped_existing = await _filter_unseen_items(
        items,
        session_factory=session_factory,
        memory_store=memory_store,
    )
    contexts = await _load_watchlist_contexts(
        session_factory,
        watchlist_contexts_override=watchlist_contexts_override,
    )
    watchlist_symbols = set(contexts.keys())

    summary = IngestionSummary(
        total_fetched=len(items),
        skipped_existing=skipped_existing,
    )

    for item in fresh_items:
        if session_factory is not None:
            async with session_factory() as session:
                stage1 = await filter_pipeline.evaluate_item(
                    item,
                    watchlist_symbols=watchlist_symbols,
                    session=session,
                )
        else:
            stage1 = await filter_pipeline.evaluate_item(
                item,
                watchlist_symbols=watchlist_symbols,
                session=None,
            )

        if stage1.status == "FILTERED_NON_WATCHLIST":
            summary.filtered_non_watchlist += 1
        elif stage1.status == "BLOCKED_REG30_NOISE":
            summary.blocked_reg30_noise += 1
        elif stage1.status == "DEDUPED_COSINE":
            summary.deduped_cosine += 1
        elif stage1.status == "DROPPED_ROUTINE_ROUTER":
            summary.dropped_routine_router += 1

        verdict: NewsVerdict | None = None
        model_used: str | None = None
        extraction_method: str | None = None
        breaking_sent = False

        if stage1.should_call_llm and stage1.matched_symbol:
            filing_text, extraction_method = await fetch_and_extract_filing_text(
                item,
                max_pages=settings.news_max_pdf_pages,
            )
            base_ctx = contexts.get(
                stage1.matched_symbol,
                FundamentalContext(symbol=stage1.matched_symbol),
            )
            return_5d = await _compute_return_5d_pct(stage1.matched_symbol, adapter)
            ctx = base_ctx.model_copy(update={"return_5d_pct": return_5d})

            verdict, model_used = await scorer.score_news(item, filing_text, ctx)
            summary.scored_by_llm += 1

            if (
                verdict.materiality_score >= settings.breaking_news_min_materiality
                and notifier is not None
            ):
                delivery = await notifier.send_breaking_news_alert(
                    BreakingNewsAlertData(
                        symbol=verdict.symbol,
                        source=item.source,
                        event_type=verdict.event_type,
                        intent_direction=verdict.intent_direction,
                        materiality_score=verdict.materiality_score,
                        priced_in_risk=verdict.priced_in_risk,
                        key_numbers=verdict.key_numbers,
                        summary=verdict.summary,
                        raw_url=item.raw_url,
                    )
                )
                if delivery.status in {"SENT", "DRY_RUN", "QUEUED_RETRY"}:
                    breaking_sent = True
                    summary.breaking_alerts_sent += 1

        view = await _persist_news_result(
            session_factory=session_factory,
            memory_store=memory_store,
            stage1=stage1,
            verdict=verdict,
            model_used=model_used,
            extraction_method=extraction_method,
            breaking_sent=breaking_sent,
        )
        summary.events.append(view)

        if broadcaster is not None:
            await broadcaster.broadcast_json(
                {"type": "news_event", "data": view.model_dump(mode="json")}
            )

    return summary


async def query_news_events(
    *,
    session_factory: async_sessionmaker[AsyncSession] | None,
    memory_store: InMemoryNewsStore | None,
    symbol: str | None = None,
    stage1_status: str | None = None,
    min_materiality: int | None = None,
    limit: int = 100,
) -> list[NewsEventView]:
    """Query triaged/scored news events from TimescaleDB/Postgres or memory fallback."""
    if session_factory is None:
        items = list(memory_store.events) if memory_store else []
        if symbol:
            items = [e for e in items if e.symbol == symbol.upper()]
        if stage1_status:
            items = [e for e in items if e.stage1_status == stage1_status]
        if min_materiality is not None:
            items = [
                e
                for e in items
                if e.materiality_score is not None and e.materiality_score >= min_materiality
            ]
        return items[:limit]

    async with session_factory() as session:
        stmt = select(NewsEvent).order_by(desc(NewsEvent.published_at)).limit(limit)
        if symbol:
            stmt = stmt.where(NewsEvent.symbol == symbol.upper())
        if stage1_status:
            stmt = stmt.where(NewsEvent.stage1_status == stage1_status)
        if min_materiality is not None:
            stmt = stmt.where(NewsEvent.materiality_score >= min_materiality)

        rows = list((await session.execute(stmt)).scalars().all())
        return [
            NewsEventView(
                id=int(r.id),
                source=r.source,
                external_id=r.external_id,
                symbol=r.symbol,
                title=r.title,
                raw_url=r.raw_url,
                published_at=r.published_at,
                stage1_status=r.stage1_status,
                event_type=r.event_type,
                intent_direction=r.intent_direction,
                materiality_score=r.materiality_score,
                priced_in_risk=r.priced_in_risk,
                key_numbers=r.key_numbers,
                summary=r.summary,
                llm_model=r.llm_model,
                breaking_alert_triggered=(
                    r.materiality_score is not None and r.materiality_score >= 8
                ),
                created_at=r.created_at,
            )
            for r in rows
        ]
