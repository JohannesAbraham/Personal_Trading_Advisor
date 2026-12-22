"""Tests for Stage 1 fail-open filter, zero FinBERT gate, and cosine > 0.85 dedup."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from backend.shared.news_ai.filter_pipeline import Stage1FilterPipeline, cosine_similarity
from backend.shared.news_ai.scrapers import (
    RawNewsItem,
    resolve_symbol,
)
from backend.tests.conftest import build_test_news_items


def test_no_finbert_or_sentiment_gating_anywhere_in_backend() -> None:
    """AST-verify GEMINI.md constraint: NEVER use FinBERT or sentiment-analysis pipelines."""
    backend_root = Path(__file__).resolve().parents[1]
    for py_file in backend_root.rglob("*.py"):
        if py_file.name == "test_news_pipeline.py":
            continue
        source = py_file.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert "finbert" not in alias.name.lower()
            elif isinstance(node, ast.ImportFrom):
                mod = (node.module or "").lower()
                assert "finbert" not in mod
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                val = node.value.lower()
                assert "prosusai/finbert" not in val
                assert "sentiment-analysis" not in val


def test_resolve_symbol_and_company_aliases() -> None:
    known = {"RELIANCE-EQ", "LT-EQ", "TCS-EQ", "SBIN-EQ"}
    assert resolve_symbol("RELIANCE", known_symbols=known) == "RELIANCE-EQ"
    assert (
        resolve_symbol(
            company_name="Larsen & Toubro Ltd",
            text_hint="wins metro contract",
            known_symbols=known,
        )
        == "LT-EQ"
    )
    assert resolve_symbol(text_hint="State Bank of India penalty", known_symbols=known) == "SBIN-EQ"


@pytest.mark.asyncio
async def test_stage1_pipeline_order_dedup_and_fail_open() -> None:
    pipeline = Stage1FilterPipeline(use_mock_ai=True, dedup_cosine_threshold=0.85)
    watchlist = {"RELIANCE-EQ", "TCS-EQ", "INFY-EQ", "LT-EQ", "TATAMOTORS-EQ", "SBIN-EQ"}
    fixtures = build_test_news_items()

    results = await pipeline.evaluate_batch(fixtures, watchlist_symbols=watchlist)
    by_ext = {r.item.external_id: r for r in results}

    # 1. Non-watchlist stock filtered immediately
    assert by_ext["test:non-watchlist-zomato"].status == "FILTERED_NON_WATCHLIST"

    # 2. SEBI Reg 30 routine noise blocked
    assert by_ext["test:reg30-noise-tcs"].status == "BLOCKED_REG30_NOISE"
    assert by_ext["test:reg30-noise-infy"].status == "BLOCKED_REG30_NOISE"

    # 3. Primary LT order win passes, near-duplicate headline dropped via cosine > 0.85
    lt_primary = by_ext["test:breaking-lt-order-win"]
    lt_dup = by_ext["test:dup-lt-order-win"]
    assert lt_primary.should_call_llm is True
    assert lt_dup.status == "DEDUPED_COSINE"
    assert lt_dup.max_cosine_similarity is not None
    assert lt_dup.max_cosine_similarity > 0.85

    # Verify raw cosine between the primary and duplicate vectors exceeds 0.85
    assert lt_primary.embedding is not None and lt_dup.embedding is not None
    assert cosine_similarity(lt_primary.embedding, lt_dup.embedding) > 0.85

    # 4. Uncertain / ambiguous item routes fail-open directly to LLM
    uncertain = by_ext["test:uncertain-tatamotors-clarification"]
    assert uncertain.status == "PASSED_FAIL_OPEN"
    assert uncertain.should_call_llm is True

    # 5. Adverse regulatory news (negative sentiment) is NEVER filtered out by polarity
    adverse = by_ext["test:adverse-sbin-rbi-penalty"]
    assert adverse.should_call_llm is True


@pytest.mark.asyncio
async def test_stage1_unrelated_item_for_same_ticker_is_not_deduped() -> None:
    pipeline = Stage1FilterPipeline(use_mock_ai=True, dedup_cosine_threshold=0.85)
    watchlist = {"RELIANCE-EQ"}
    items = [
        RawNewsItem(
            source="BSE",
            external_id="rel-1",
            symbol="RELIANCE-EQ",
            title="Reliance Industries commissions 10 GW solar wafer facility in Jamnagar",
            summary_text="Green energy capex milestone.",
        ),
        RawNewsItem(
            source="NSE",
            external_id="rel-2",
            symbol="RELIANCE-EQ",
            title="Reliance Jio launches enterprise AI cloud region in Mumbai",
            summary_text="Telecom and cloud services expansion.",
        ),
    ]
    results = await pipeline.evaluate_batch(items, watchlist_symbols=watchlist)
    assert all(r.status != "DEDUPED_COSINE" for r in results)
    assert all(r.should_call_llm for r in results)
