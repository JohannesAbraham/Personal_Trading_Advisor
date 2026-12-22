"""End-to-End integration test verifying the entire Milestone 1-4 pipeline."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from zoneinfo import ZoneInfo

import pymupdf
import pytest
from fastapi.testclient import TestClient

from backend.api.swing import _build_synthetic_swing_candles
from backend.main import create_app
from backend.shared.config import Settings
from backend.shared.market_data.base import Candle, Tick
from backend.shared.market_data.mock_adapter import MockMarketDataAdapter

IST = ZoneInfo("Asia/Kolkata")


def _make_pdf_bytes(pages: list[str]) -> bytes:
    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        page.insert_text((72, 72), text)
    return doc.tobytes()


@pytest.mark.asyncio
async def test_full_end_to_end_pipeline_across_all_four_milestones() -> None:
    """E2E: Ticks -> Aggregator -> 4-Pillar -> Filters -> Telegram -> Outcomes -> VBT -> RAG."""
    settings = Settings(
        market_data_provider="mock",
        use_mock_ai=True,
        telegram_dry_run=True,
        auto_migrate_on_startup=False,
    )
    adapter = MockMarketDataAdapter(tick_interval_seconds=0.05)
    app = create_app(settings=settings, adapter=adapter, skip_db=True, start_stream=False)

    with TestClient(app) as client:
        # 1. Tick -> CandleAggregator (09:15 IST aligned) produces closed 5m candle
        agg = app.state.candle_aggregator
        t_open = datetime(2026, 12, 4, 9, 15, 10, tzinfo=IST).astimezone(UTC)
        t_next = datetime(2026, 12, 4, 9, 20, 5, tzinfo=IST).astimezone(UTC)
        await agg.process_tick(
            Tick(
                symbol="RELIANCE-EQ",
                symbol_token="2885",
                ltp=1300.0,
                volume=1000,
                exchange_timestamp=t_open,
            )
        )
        closed = await agg.process_tick(
            Tick(
                symbol="RELIANCE-EQ",
                symbol_token="2885",
                ltp=1304.0,
                volume=1500,
                exchange_timestamp=t_next,
            )
        )
        assert any(c.timeframe == "FIVE_MINUTE" for c in closed)

        # 2. Verify simulation/fixture endpoints are disabled (404) in strict live mode;
        # real closed-candle evaluation records signal_outcomes & Telegram dry-run alert.
        assert (
            client.post(
                "/api/intraday/simulate",
                json={"symbol": "RELIANCE-EQ", "direction": "LONG"},
            ).status_code
            == 404
        )
        assert (
            client.post(
                "/api/swing/simulate",
                json={"symbol": "RELIANCE-EQ", "setup_type": "TREND_PULLBACK"},
            ).status_code
            == 404
        )
        assert client.post("/api/rag/ingest-fixtures", json={}).status_code == 404
        assert (
            client.post("/api/news/ingest", json={"mode": "fixture"}).status_code == 404
        )

        latest_before_live = app.state.intraday_analyzer.latest_signals.get("RELIANCE-EQ")
        assert latest_before_live is None or latest_before_live.status != "ALERT_SENT"
        assert client.get("/api/tracker/outcomes").json()["kpis"]["total_signals"] == 0
        assert client.get("/api/alerts/history").json()["alerts"] == []

        import time as time_mod

        from backend.api.intraday import (
            _build_synthetic_breakout_candles,
            _build_synthetic_daily_bars,
        )

        analyzer = app.state.intraday_analyzer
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
        live_eval = await analyzer.on_candle_closed(bars_5m[-1])
        assert live_eval is not None
        assert live_eval.status == "ALERT_SENT"
        assert live_eval.confluence_score >= 75.0
        assert live_eval.trade_plan is not None
        target_px = live_eval.trade_plan.target_price

        # 3. Subsequent closed candle breaches target -> resolves signal_outcomes to TARGET_HIT
        future_ts = live_eval.candle_timestamp + timedelta(minutes=10)
        resolved = await app.state.outcome_tracker.evaluate_candle(
            Candle(
                symbol="RELIANCE-EQ",
                symbol_token="2885",
                timeframe="FIVE_MINUTE",
                timestamp=future_ts,
                open=live_eval.ltp,
                high=target_px + 2.0,
                low=live_eval.ltp - 1.0,
                close=target_px + 1.0,
                volume=90_000,
            )
        )
        assert len(resolved) >= 1
        assert resolved[0].status == "TARGET_HIT"

        outcomes_resp = client.get("/api/tracker/outcomes")
        assert outcomes_resp.status_code == 200
        assert outcomes_resp.json()["kpis"]["target_hit_count"] >= 1

        # 4. VectorBT walk-forward backtest + LightGBM Phase-1 readiness
        bt_resp = client.post(
            "/api/backtest/run",
            json={
                "symbol": "RELIANCE-EQ",
                "timeframe": "ONE_DAY",
                "lookback_days": 450,
                "strategy_name": "SWING_EMA_PULLBACK",
            },
        )
        assert bt_resp.status_code == 200
        assert bt_resp.json()["bars_evaluated"] >= 400

        meta_status = client.get("/api/backtest/meta-model/status")
        assert meta_status.status_code == 200
        assert meta_status.json()["mode"] == "PHASE_1_PASSTHROUGH"

        # 5. Hybrid RAG PDF ingestion -> overnight scorecards -> cited Q&A
        app.state.rag_service.sql_fundamentals_override = {
            "RELIANCE-EQ": {
                "market_cap_cr": 1820000.0,
                "ttm_revenue_cr": 925000.0,
                "net_profit_cr": 71500.0,
                "debt_cr": 324000.0,
                "operating_cash_flow_cr": 158000.0,
            },
            "TATAMOTORS-EQ": {
                "market_cap_cr": 355000.0,
                "ttm_revenue_cr": 438000.0,
                "net_profit_cr": 31800.0,
                "debt_cr": 98500.0,
                "operating_cash_flow_cr": 67000.0,
            },
        }
        rel_pdf = _make_pdf_bytes(
            [
                "Standalone & Consolidated Capex Guidance\n"
                "New Energy Gigafactory capex target Rs 28,500 Cr commissioning H2 FY26.\n"
                "Independent Auditor issued an unmodified clean audit opinion for FY25.",
            ]
        )
        tm_pdf = _make_pdf_bytes(
            [
                "Auditor Emphasis of Matter & Contingent Liabilities\n"
                "AUDITOR RED FLAG NOTICE: Statutory auditor highlighted qualified disclosure "
                "and Emphasis of Matter regarding unprovided contingent tax litigation of "
                "Rs 4,850 Cr and related-party restructuring advances.",
            ]
        )
        rel_chunks = await app.state.rag_service.ingest_pdf(
            symbol="RELIANCE-EQ",
            fiscal_year="FY25",
            document_name="Reliance_AR_FY25.pdf",
            pdf_bytes=rel_pdf,
            parser_mode="fast",
        )
        tm_chunks = await app.state.rag_service.ingest_pdf(
            symbol="TATAMOTORS-EQ",
            fiscal_year="FY25",
            document_name="TataMotors_AR_FY25.pdf",
            pdf_bytes=tm_pdf,
            parser_mode="fast",
        )
        assert rel_chunks >= 1 and tm_chunks >= 1

        rel_card = client.post("/api/rag/analyze/RELIANCE-EQ")
        tm_card = client.post("/api/rag/analyze/TATAMOTORS-EQ")
        assert rel_card.status_code == 200 and rel_card.json()["red_flag_detected"] is False
        assert tm_card.status_code == 200 and tm_card.json()["red_flag_detected"] is True

        rag_qa = client.post(
            "/api/rag/query",
            json={"symbol": "RELIANCE-EQ", "question": "New energy gigafactory capex target"},
        )
        assert rag_qa.status_code == 200
        assert len(rag_qa.json()["citations"]) >= 1
        assert rag_qa.json()["citations"][0]["reranker_score"] > 0

        # 6. Swing evaluation: RELIANCE-EQ alerts cleanly, TATAMOTORS-EQ suppressed by Red Flag
        rel_d, rel_h = _build_synthetic_swing_candles(
            "RELIANCE-EQ",
            "2885",
            setup_type="TREND_PULLBACK",
        )
        swing_rel = await app.state.swing_analyzer.evaluate_symbol(
            "RELIANCE-EQ",
            daily_candles_override=rel_d,
            hourly_candles_override=rel_h,
        )
        assert swing_rel.status == "ALERT_SENT"

        tm_d, tm_h = _build_synthetic_swing_candles(
            "TATAMOTORS-EQ",
            "3456",
            setup_type="LOW_ATR_BREAKOUT",
        )
        swing_tm = await app.state.swing_analyzer.evaluate_symbol(
            "TATAMOTORS-EQ",
            daily_candles_override=tm_d,
            hourly_candles_override=tm_h,
        )
        assert swing_tm.status == "SUPPRESSED_RED_FLAG"
        assert swing_tm.red_flag_detected is True

        # Verify Swing chart endpoint & Alerts History log
        swing_chart = client.get("/api/swing/chart/RELIANCE-EQ")
        assert swing_chart.status_code == 200
        assert len(swing_chart.json()["bars"]) > 50

        alerts_resp = client.get("/api/alerts/history")
        assert alerts_resp.status_code == 200
        alert_types = {a["alert_type"] for a in alerts_resp.json()["alerts"]}
        assert {"INTRADAY", "SWING"} <= alert_types
