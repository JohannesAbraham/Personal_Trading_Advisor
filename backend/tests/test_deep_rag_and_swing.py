"""Tests for Deep Annual Report Hybrid RAG (512d MRL, RRF, Reranker) and Swing Analyzer."""

from __future__ import annotations

import json

import httpx
import pymupdf
import pytest

from backend.api.swing import _build_synthetic_swing_candles
from backend.long_term import SwingAnalyzer
from backend.shared.config import Settings
from backend.shared.db.outcome_tracker import VirtualSignalOutcomeTracker
from backend.shared.filters import SurveillanceRegistry
from backend.shared.market_data.mock_adapter import MockMarketDataAdapter
from backend.shared.news_ai.deep_rag import (
    EMBEDDING_DIM,
    HybridRagService,
    compute_rrf_scores,
    unload_models,
)
from backend.shared.notifications.telegram import TelegramNotifier


def _make_annual_report_pdf(pages: list[str]) -> bytes:
    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        page.insert_text((72, 72), text)
    raw = doc.tobytes()
    doc.close()
    return raw


def test_compute_rrf_scores_fuses_dense_and_lexical_ranks() -> None:
    dense_ids = [10, 20, 30, 40]
    lexical_ids = [30, 10, 50, 20]
    fused = compute_rrf_scores(dense_ids, lexical_ids, k=60, top_n=4)
    # 10 (rank 1 + rank 2) and 30 (rank 3 + rank 1) should lead 50 (only lexical)
    top_ids = [doc_id for doc_id, _ in fused]
    assert set(top_ids[:2]) == {10, 30}
    assert fused[0][1] > fused[-1][1]


@pytest.mark.asyncio
async def test_hybrid_rag_pdf_ingestion_rrf_rerank_citations_and_unload() -> None:
    sql_override = {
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
    rag = HybridRagService(
        use_mock_ai=True,
        reranker_mode="mock",
        sql_fundamentals_override=sql_override,
    )
    pdf_bytes = _make_annual_report_pdf(
        [
            "Capex & New Energy Outlook\nCompany plans Rs 28,500 Cr Jamnagar Solar Gigafactory.",
            "Independent Auditor Report\nClean unmodified audit opinion with zero qualifications.",
        ]
    )
    count = await rag.ingest_pdf(
        symbol="RELIANCE-EQ",
        fiscal_year="FY26",
        document_name="Reliance_FY26_AR.pdf",
        pdf_bytes=pdf_bytes,
    )
    assert count == 2
    assert len(rag.memory_store.chunks[0]["embedding"]) == EMBEDDING_DIM

    ans = await rag.answer_question(
        symbol="RELIANCE-EQ",
        question="What solar gigafactory capex plans were announced?",
        fiscal_year="FY26",
    )
    assert "28,500" in ans.answer
    assert ans.sql_fundamentals["market_cap_cr"] == 1820000.0
    assert len(ans.citations) >= 1
    assert ans.citations[0].fiscal_year == "FY26"
    assert ans.citations[0].page_number >= 1
    assert ans.citations[0].reranker_score > 0

    dummy = object()
    assert unload_models(dummy) >= 0


@pytest.mark.asyncio
async def test_swing_analyzer_gates_bullish_alerts_on_rag_red_flags() -> None:
    settings = Settings(market_data_provider="mock", telegram_dry_run=True, use_mock_ai=True)
    adapter = MockMarketDataAdapter()
    sql_override = {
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
    rag = HybridRagService(
        use_mock_ai=True,
        reranker_mode="mock",
        sql_fundamentals_override=sql_override,
    )
    await rag.ingest_fixtures()

    clean_card = await rag.run_overnight_scorecard("RELIANCE-EQ")
    red_card = await rag.run_overnight_scorecard("TATAMOTORS-EQ")
    assert clean_card.red_flag_detected is False
    assert clean_card.overall_quality_score >= 7.0
    assert red_card.red_flag_detected is True

    notifier = TelegramNotifier(dry_run=True, swing_cooldown_hours=24)
    tracker = VirtualSignalOutcomeTracker()
    swing = SwingAnalyzer(
        settings=settings,
        adapter=adapter,
        rag_service=rag,
        surveillance=SurveillanceRegistry(),
        outcome_tracker=tracker,
        notifier=notifier,
    )

    # 1. Clean Reliance Trend Pullback -> ALERT_SENT
    rel_daily, rel_1h = _build_synthetic_swing_candles(
        "RELIANCE-EQ", "2885", base_price=1295.0, setup_type="TREND_PULLBACK"
    )
    rel_eval = await swing.evaluate_symbol(
        "RELIANCE-EQ",
        daily_candles_override=rel_daily,
        hourly_candles_override=rel_1h,
    )
    assert rel_eval.setup_type == "TREND_PULLBACK"
    assert rel_eval.red_flag_detected is False
    assert rel_eval.status == "ALERT_SENT"
    assert rel_eval.trade_plan is not None

    # Second alert immediately -> blocked by 24h Swing Telegram cooldown
    rel_repeat = await swing.evaluate_symbol(
        "RELIANCE-EQ",
        daily_candles_override=rel_daily,
        hourly_candles_override=rel_1h,
    )
    assert rel_repeat.status == "SUPPRESSED"
    assert any("24h" in r for r in rel_repeat.suppression_reasons)

    # 2. Tata Motors Low-ATR Breakout with Auditor Red Flag -> SUPPRESSED_RED_FLAG
    tm_daily, tm_1h = _build_synthetic_swing_candles(
        "TATAMOTORS-EQ", "3456", base_price=890.0, setup_type="LOW_ATR_BREAKOUT"
    )
    tm_eval = await swing.evaluate_symbol(
        "TATAMOTORS-EQ",
        daily_candles_override=tm_daily,
        hourly_candles_override=tm_1h,
    )
    assert tm_eval.setup_type == "LOW_ATR_BREAKOUT"
    assert tm_eval.red_flag_detected is True
    assert tm_eval.status == "SUPPRESSED_RED_FLAG"
    assert any("Red-Flag" in r for r in tm_eval.suppression_reasons)


@pytest.mark.asyncio
async def test_qwen_rag_prompt_requires_markdown_chunk_citations_and_objectivity() -> None:
    from backend.shared.news_ai.deep_rag import RagCitation

    captured_payloads: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/chat":
            captured_payloads.append(json.loads(request.content.decode("utf-8")))
            return httpx.Response(
                200,
                json={
                    "message": {
                        "content": (
                            "<think>reasoning</think>\n"
                            "### Strengths\n"
                            "- Capex rose to Rs 28,500 Cr (FY26, p.14).\n"
                            "### Risks\n"
                            "- Execution timeline remains staged (FY25, p.118)."
                        )
                    }
                },
            )
        return httpx.Response(404)

    rag = HybridRagService(
        use_mock_ai=False,
        reranker_mode="mock",
        ollama_base_url="http://mock-ollama:11434",
        llm_model="qwen3:8b",
    )

    orig_client = httpx.AsyncClient

    def _patched_client(*args: object, **kwargs: object) -> httpx.AsyncClient:
        return orig_client(transport=httpx.MockTransport(handler))

    import backend.shared.news_ai.deep_rag as deep_rag_mod

    old_cls = deep_rag_mod.httpx.AsyncClient
    deep_rag_mod.httpx.AsyncClient = _patched_client  # type: ignore[misc,assignment]
    try:
        citations = [
            RagCitation(
                symbol="RELIANCE-EQ",
                fiscal_year="FY26",
                document_name="Reliance_FY26.pdf",
                section_title="Solar Capex",
                page_number=14,
                reranker_score=0.92,
                rrf_score=0.032,
                excerpt="Plans Rs 28,500 Cr Jamnagar Solar Gigafactory capex.",
            )
        ]
        answer, model_used = await rag._synthesize_answer_with_qwen(
            symbol="RELIANCE-EQ",
            question="Analyze capex outlook and risks.",
            citations=citations,
            sql_metrics={"market_cap_cr": 1820000.0},
        )
    finally:
        deep_rag_mod.httpx.AsyncClient = old_cls  # type: ignore[misc]

    assert model_used == "qwen3:8b"
    assert "<think>" not in answer
    assert "### Strengths" in answer
    assert "(FY26, p.14)" in answer

    assert len(captured_payloads) == 1
    msgs = captured_payloads[0]["messages"]
    sys_msg = msgs[0]["content"]  # type: ignore[index]
    user_msg = msgs[1]["content"]  # type: ignore[index]
    assert "Markdown" in sys_msg
    assert "single unstructured paragraph" in sys_msg
    assert "(FYxx, p.NNN)" in sys_msg
    assert "Do not invest" in sys_msg
    assert "[FY26 | Solar Capex | p.14 | rerank=0.920]" in user_msg
