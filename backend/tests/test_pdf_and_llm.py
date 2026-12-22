"""Tests for PyMuPDF4LLM (+ RapidOCR fallback) and Qwen3 8B Pydantic JSON scoring."""

from __future__ import annotations

import json
from typing import Any
from unittest.mock import AsyncMock, patch

import pymupdf
import pytest

from backend.shared.news_ai.fast_path import extract_pdf_markdown
from backend.shared.news_ai.llm_client import (
    FundamentalContext,
    NewsVerdict,
    QwenNewsScorer,
)
from backend.shared.news_ai.scrapers import RawNewsItem


def _make_text_pdf_bytes(text: str) -> bytes:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), text)
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


def _make_blank_scanned_pdf_bytes() -> bytes:
    doc = pymupdf.open()
    doc.new_page()
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


@pytest.mark.asyncio
async def test_fast_path_pdf_extracts_text_and_falls_back_to_rapidocr() -> None:
    rich_pdf = _make_text_pdf_bytes(
        "Larsen & Toubro Limited Exchange Filing: Awarded Rs 18,400 Crore EPC Order "
        "by Ministry of Defence for execution over 42 months."
    )
    md_text, method = await extract_pdf_markdown(rich_pdf, max_pages=10)
    assert method == "pymupdf4llm"
    assert "18,400" in md_text

    scanned_pdf = _make_blank_scanned_pdf_bytes()

    def fake_ocr(_img: Any) -> tuple[list[tuple[Any, str, float]], float]:
        return [([[0, 0]], "Scanned Filing: Rs 2,500 Crore Capex Approved", 0.99)], 0.01

    ocr_text, ocr_method = await extract_pdf_markdown(
        scanned_pdf,
        max_pages=10,
        ocr_engine=fake_ocr,
    )
    assert ocr_method == "pymupdf4llm+rapidocr"
    assert "2,500 Crore Capex Approved" in ocr_text


@pytest.mark.asyncio
async def test_qwen_mock_scorer_injects_sql_context_and_exhaustion() -> None:
    scorer = QwenNewsScorer(use_mock_ai=True)
    item = RawNewsItem(
        source="BSE",
        external_id="lt-mega",
        symbol="LT-EQ",
        title="L&T wins mega Rs 18,400 Crore defence & metro infrastructure EPC order",
        summary_text="Execution over 42 months with 11.2% EBITDA margin guidance.",
    )
    ctx = FundamentalContext(
        symbol="LT-EQ",
        market_cap_cr=495000.0,
        ttm_revenue_cr=232000.0,
        return_5d_pct=8.4,  # >7.5% -> HIGH priced-in risk
    )
    verdict, model_label = await scorer.score_news(item, item.summary_text, ctx)
    assert model_label == "mock:qwen3:8b"
    assert verdict.symbol == "LT-EQ"
    assert verdict.event_type == "ORDER_WIN"
    assert verdict.intent_direction == "BULLISH"
    assert verdict.materiality_score >= 8
    assert verdict.priced_in_risk == "HIGH"
    assert verdict.key_numbers["pct_of_ttm_revenue"] == round((18400 / 232000) * 100, 2)


@pytest.mark.asyncio
async def test_qwen_ollama_client_sends_think_false_temp_0_and_decodes_json() -> None:
    captured: dict[str, Any] = {}

    class FakeResp:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, Any]:
            body = {
                "symbol": "LT-EQ",
                "event_type": "ORDER_WIN",
                "intent_direction": "BULLISH",
                "materiality_score": 9,
                "priced_in_risk": "LOW",
                "key_numbers": {"order_value_cr": 18400},
                "summary": "L&T won an Rs 18,400 Cr EPC order.",
            }
            return {"message": {"content": f"<think>hidden</think>\n{json.dumps(body)}"}}

    async def fake_post(url: str, json: dict[str, Any]) -> FakeResp:  # noqa: A002
        captured["url"] = url
        captured["payload"] = json
        return FakeResp()

    scorer = QwenNewsScorer(
        ollama_base_url="http://host.docker.internal:11434",
        model_name="qwen3:8b",
        use_mock_ai=False,
    )
    item = RawNewsItem(
        source="BSE",
        external_id="lt-ollama",
        symbol="LT-EQ",
        title="L&T wins mega Rs 18,400 Crore order",
    )
    ctx = FundamentalContext(symbol="LT-EQ", market_cap_cr=495000.0, ttm_revenue_cr=232000.0)

    with patch("backend.shared.news_ai.llm_client.httpx.AsyncClient") as client_cls:
        client_instance = AsyncMock()
        client_instance.post = fake_post
        client_cls.return_value.__aenter__.return_value = client_instance

        verdict, model_used = await scorer.score_news(item, "Order details", ctx)

    assert model_used == "qwen3:8b"
    assert scorer.timeout_seconds == 180.0
    client_cls.assert_called_once_with(timeout=180.0)
    assert isinstance(verdict, NewsVerdict)
    assert verdict.materiality_score == 9
    assert captured["url"] == "http://host.docker.internal:11434/api/chat"
    assert captured["payload"]["think"] is False
    assert captured["payload"]["options"]["temperature"] == 0
    assert "Market Cap (Cr INR): 495000.0" in captured["payload"]["messages"][1]["content"]
