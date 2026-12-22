"""Qwen3 8B structured JSON news scorer with deterministic SQL fundamental injection."""

from __future__ import annotations

import json
import re
from typing import Any, Literal

import httpx
from pydantic import BaseModel, Field

from backend.shared.news_ai.scrapers import RawNewsItem

SYSTEM_PROMPT = """You are a disciplined Indian Equity Corporate Filing Analyst (NSE/BSE).
Analyze ONLY the supplied filing/news text and deterministic SQL company fundamentals.
Never invent numbers not present in the input. Evaluate materiality relative to Market Cap
and TTM Revenue, and assess whether a recent 5-day price surge (>7.5%) already priced in the news.
Return ONLY valid JSON matching the required schema."""


class FundamentalContext(BaseModel):
    """Deterministic SQL financial context injected into Qwen3 8B prompt."""

    symbol: str
    market_cap_cr: float | None = None
    ttm_revenue_cr: float | None = None
    net_profit_cr: float | None = None
    debt_cr: float | None = None
    return_5d_pct: float | None = None


class NewsVerdict(BaseModel):
    """Strict Pydantic JSON output decoded from Qwen3 8B."""

    symbol: str
    event_type: str
    intent_direction: Literal["BULLISH", "BEARISH", "NEUTRAL", "MIXED"]
    materiality_score: int = Field(..., ge=1, le=10)
    priced_in_risk: Literal["LOW", "MEDIUM", "HIGH"]
    key_numbers: dict[str, Any] = Field(default_factory=dict)
    summary: str


def _strip_think_and_fences(raw_text: str) -> str:
    cleaned = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL).strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, flags=re.DOTALL)
    if fence_match:
        return fence_match.group(1).strip()
    return cleaned


def build_news_prompt(
    item: RawNewsItem,
    filing_text: str,
    context: FundamentalContext,
) -> str:
    """Build deterministic prompt injecting SQL fundamentals alongside extracted filing text."""
    def _fmt(val: float | None) -> str:
        return "Unavailable (NULL in SQL)" if val is None else str(val)

    return (
        f"Symbol: {context.symbol}\n"
        f"Source: {item.source}\n"
        f"Headline: {item.title}\n\n"
        "Deterministic Company Fundamentals (from SQL):\n"
        f"- Market Cap (Cr INR): {_fmt(context.market_cap_cr)}\n"
        f"- TTM Revenue (Cr INR): {_fmt(context.ttm_revenue_cr)}\n"
        f"- Net Profit (Cr INR): {_fmt(context.net_profit_cr)}\n"
        f"- Total Debt (Cr INR): {_fmt(context.debt_cr)}\n"
        f"- Prior 5-Day Stock Return (%): {_fmt(context.return_5d_pct)}\n\n"
        "Extracted Filing / News Content:\n"
        f"{filing_text[:6000]}"
    )


def _mock_score_news(
    item: RawNewsItem,
    filing_text: str,
    context: FundamentalContext,
) -> NewsVerdict:
    """Deterministic offline scorer for pytest and local UI preview when USE_MOCK_AI=true."""
    text = f"{item.title} {filing_text}"
    lower = text.lower()
    key_numbers: dict[str, Any] = {}

    crore_match = re.search(r"(?:rs\.?|inr)\s*([\d,]+(?:\.\d+)?)\s*(?:crore|cr)", lower)
    if crore_match:
        amount_cr = float(crore_match.group(1).replace(",", ""))
        key_numbers["deal_or_impact_cr"] = amount_cr
        if context.ttm_revenue_cr and context.ttm_revenue_cr > 0:
            key_numbers["pct_of_ttm_revenue"] = round(
                (amount_cr / context.ttm_revenue_cr) * 100.0, 2
            )

    margin_match = re.search(r"(\d+(?:\.\d+)?)\s*%\s*(?:ebitda|margin)", lower)
    if margin_match:
        key_numbers["margin_guidance_pct"] = float(margin_match.group(1))

    if context.return_5d_pct is not None:
        key_numbers["return_5d_pct"] = round(context.return_5d_pct, 2)

    priced_in: Literal["LOW", "MEDIUM", "HIGH"] = "LOW"
    if context.return_5d_pct is not None:
        if context.return_5d_pct > 7.5:
            priced_in = "HIGH"
        elif context.return_5d_pct >= 4.0:
            priced_in = "MEDIUM"

    if any(w in lower for w in ("order", "contract", "wins", "bags", "awarded")):
        amount = float(key_numbers.get("deal_or_impact_cr", 0.0))
        rev_ratio = float(key_numbers.get("pct_of_ttm_revenue", 0.0))
        score = 9 if (amount >= 5000 or rev_ratio >= 5.0) else 7
        return NewsVerdict(
            symbol=context.symbol,
            event_type="ORDER_WIN",
            intent_direction="BULLISH",
            materiality_score=score,
            priced_in_risk=priced_in,
            key_numbers=key_numbers,
            summary=(
                f"{context.symbol} secured a major order"
                + (f" worth Rs {amount:,.0f} Cr" if amount else "")
                + (f" ({rev_ratio:.1f}% of TTM revenue)." if rev_ratio else ".")
            ),
        )

    if any(w in lower for w in ("penalty", "rbi imposes", "sebi", "show cause", "ban")):
        amount = float(key_numbers.get("deal_or_impact_cr", 0.0))
        score = 8 if amount >= 500 else 6
        return NewsVerdict(
            symbol=context.symbol,
            event_type="REGULATORY_ACTION",
            intent_direction="BEARISH",
            materiality_score=score,
            priced_in_risk=priced_in,
            key_numbers=key_numbers,
            summary=(
                f"Regulatory action flagged on {context.symbol}"
                + (f" involving Rs {amount:,.1f} Cr penalty." if amount else ".")
            ),
        )

    if any(w in lower for w in ("q1", "q2", "q3", "q4", "results", "net profit", "ebitda")):
        return NewsVerdict(
            symbol=context.symbol,
            event_type="EARNINGS",
            intent_direction="MIXED" if "miss" in lower else "BULLISH",
            materiality_score=7,
            priced_in_risk=priced_in,
            key_numbers=key_numbers,
            summary=f"Earnings disclosure parsed for {context.symbol}: {item.title[:120]}.",
        )

    return NewsVerdict(
        symbol=context.symbol,
        event_type="OTHER",
        intent_direction="NEUTRAL",
        materiality_score=5,
        priced_in_risk=priced_in,
        key_numbers=key_numbers,
        summary=(
            f"Unverified/ambiguous development for {context.symbol}: "
            f"{item.title[:140]}."
        ),
    )


class QwenNewsScorer:
    """Async Qwen3 8B Ollama client with temperature=0, think=false, and Pydantic validation."""

    def __init__(
        self,
        *,
        ollama_base_url: str = "http://host.docker.internal:11434",
        model_name: str = "qwen3:8b",
        use_mock_ai: bool = True,
        timeout_seconds: float = 180.0,
    ) -> None:
        self.ollama_base_url = ollama_base_url.rstrip("/")
        self.model_name = model_name
        self.use_mock_ai = use_mock_ai
        self.timeout_seconds = timeout_seconds

    async def score_news(
        self,
        item: RawNewsItem,
        filing_text: str,
        context: FundamentalContext,
    ) -> tuple[NewsVerdict, str]:
        """Score a filing/news item and return (NewsVerdict, model_label)."""
        if self.use_mock_ai:
            return _mock_score_news(item, filing_text, context), f"mock:{self.model_name}"

        prompt = build_news_prompt(item, filing_text, context)
        payload = {
            "model": self.model_name,
            "stream": False,
            "think": False,
            "options": {"temperature": 0},
            "format": NewsVerdict.model_json_schema(),
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
        }
        async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
            resp = await client.post(f"{self.ollama_base_url}/api/chat", json=payload)
            resp.raise_for_status()
            data = resp.json()

        raw_content = str((data.get("message") or {}).get("content") or "")
        cleaned_json = _strip_think_and_fences(raw_content)
        # Validate and ensure canonical symbol matches context.symbol.
        parsed = json.loads(cleaned_json)
        parsed["symbol"] = context.symbol
        verdict = NewsVerdict.model_validate(parsed)
        return verdict, self.model_name
