"""API integration tests for health scheduler bugfix, news ingestion, and alerts history."""

from __future__ import annotations

import inspect
import warnings

import pytest
from fastapi.testclient import TestClient

from backend.main import create_app
from backend.shared.config import Settings
from backend.shared.market_data.mock_adapter import MockMarketDataAdapter


def _build_client() -> TestClient:
    settings = Settings(
        market_data_provider="mock",
        use_mock_ai=True,
        telegram_dry_run=True,
        auto_migrate_on_startup=False,
    )
    adapter = MockMarketDataAdapter(tick_interval_seconds=0.1)
    app = create_app(settings=settings, adapter=adapter, skip_db=True, start_stream=False)
    return TestClient(app)


@pytest.mark.asyncio
async def test_broadcast_feed_health_scheduler_job_is_awaited_coroutine() -> None:
    """Verify Milestone 1 bugfix: broadcast_feed_health is an async def coroutine (no warning)."""
    with _build_client() as client:
        app = client.app
        job = app.state.scheduler.get_job("broadcast_feed_health")
        assert job is not None
        assert inspect.iscoroutinefunction(job.func)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", RuntimeWarning)
            await job.func()

        runtime_warnings = [w for w in caught if issubclass(w.category, RuntimeWarning)]
        assert not runtime_warnings


def test_news_ingest_live_pipeline_gates_fixture_mode_and_breaking_news_alert(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from backend.shared.news_ai.llm_client import FundamentalContext
    from backend.tests.conftest import TEST_FUNDAMENTAL_CONTEXTS, build_test_news_items

    sample_items = build_test_news_items()
    watchlist_syms = ["RELIANCE-EQ", "TCS-EQ", "INFY-EQ", "LT-EQ", "TATAMOTORS-EQ", "SBIN-EQ"]

    async def _fake_fetch_all(*, known_symbols: set[str] | None = None) -> list[object]:  # noqa: ARG001
        return list(sample_items)

    async def _fake_load_watchlist(sf: object) -> list[str]:  # noqa: ARG001
        return list(watchlist_syms)

    async def _fake_load_contexts(
        sf: object,  # noqa: ARG001
        *,
        watchlist_contexts_override: dict[str, FundamentalContext] | None = None,  # noqa: ARG001
    ) -> dict[str, FundamentalContext]:
        return {
            **{s: FundamentalContext(symbol=s) for s in watchlist_syms},
            **TEST_FUNDAMENTAL_CONTEXTS,
        }

    monkeypatch.setattr("backend.api.news.fetch_all_news_sources", _fake_fetch_all)
    monkeypatch.setattr("backend.api.news.load_watchlist_symbols", _fake_load_watchlist)
    monkeypatch.setattr(
        "backend.shared.news_ai.service._load_watchlist_contexts",
        _fake_load_contexts,
    )

    with _build_client() as client:
        # Non-live fixture mode is strictly rejected with 404
        blocked = client.post("/api/news/ingest", json={"mode": "fixture"})
        assert blocked.status_code == 404

        resp = client.post("/api/news/ingest", json={"mode": "live"})
        assert resp.status_code == 200
        summary = resp.json()

        assert summary["total_fetched"] == 7
        assert summary["filtered_non_watchlist"] == 1
        assert summary["blocked_reg30_noise"] == 2
        assert summary["deduped_cosine"] == 1
        assert summary["scored_by_llm"] == 3
        assert summary["breaking_alerts_sent"] == 1

        # Repeating ingestion skips already-processed external_ids
        resp_repeat = client.post("/api/news/ingest", json={"mode": "live"})
        assert resp_repeat.status_code == 200
        assert resp_repeat.json()["skipped_existing"] == 7

        # Filterable GET /api/news/events
        breaking = client.get("/api/news/events", params={"min_materiality": 8})
        assert breaking.status_code == 200
        breaking_rows = breaking.json()
        assert len(breaking_rows) == 1
        assert breaking_rows[0]["symbol"] == "LT-EQ"
        assert breaking_rows[0]["breaking_alert_triggered"] is True

        # Alerts history shows the auto-triggered Breaking News Alert
        alerts_resp = client.get("/api/alerts/history")
        assert alerts_resp.status_code == 200
        alerts_json = alerts_resp.json()
        assert alerts_json["dry_run"] is True
        assert len(alerts_json["alerts"]) == 1
        assert alerts_json["alerts"][0]["alert_type"] == "BREAKING_NEWS"
        assert alerts_json["alerts"][0]["symbol"] == "LT-EQ"
