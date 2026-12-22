"""Shared pytest fixtures and offline test payloads (kept strictly inside backend/tests)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from backend.shared.config import Settings
from backend.shared.db.seeds import DEFAULT_INDEX_INSTRUMENTS
from backend.shared.market_data.mock_adapter import MOCK_EQUITY_TOKENS, MockMarketDataAdapter
from backend.shared.news_ai.llm_client import FundamentalContext
from backend.shared.news_ai.scrapers import RawNewsItem

TEST_WATCHLIST_INSTRUMENTS: list[dict[str, object]] = [
    *DEFAULT_INDEX_INSTRUMENTS,
    *[
        {
            "symbol": sym,
            "symboltoken": tok,
            "name": sym.removesuffix("-EQ"),
            "instrumenttype": "EQ",
            "sector": "TEST_SECTOR",
            "market_cap_cr": None,
            "is_watchlist": True,
        }
        for sym, tok in MOCK_EQUITY_TOKENS.items()
    ],
]

TEST_FUNDAMENTAL_CONTEXTS: dict[str, FundamentalContext] = {
    "LT-EQ": FundamentalContext(
        symbol="LT-EQ",
        market_cap_cr=495000.0,
        ttm_revenue_cr=232000.0,
        net_profit_cr=13800.0,
        debt_cr=114000.0,
    ),
    "RELIANCE-EQ": FundamentalContext(
        symbol="RELIANCE-EQ",
        market_cap_cr=1820000.0,
        ttm_revenue_cr=925000.0,
        net_profit_cr=71500.0,
        debt_cr=324000.0,
    ),
}


def build_test_news_items(reference_time: datetime | None = None) -> list[RawNewsItem]:
    """Deterministic unit-test news items covering Reg 30 noise, dedup, fail-open, and breaking."""
    now = reference_time or datetime.now(UTC)
    return [
        RawNewsItem(
            source="BSE",
            external_id="test:non-watchlist-zomato",
            symbol="ZOMATO-EQ",
            company_name="Zomato Ltd",
            title="Zomato opens 120 new quick-commerce dark stores in tier-2 cities",
            summary_text="Expansion across tier-2 markets under Blinkit vertical.",
            raw_url="https://example.local/filings/zomato-expansion",
            published_at=now - timedelta(minutes=25),
            category="General",
        ),
        RawNewsItem(
            source="BSE",
            external_id="test:reg30-noise-tcs",
            symbol="TCS-EQ",
            company_name="Tata Consultancy Services Ltd",
            title="Intimation of Closure of Trading Window and Certificate under Regulation 74(5)",
            summary_text=(
                "Routine SEBI PIT trading window closure intimation and Regulation 74(5) "
                "certificate from Registrar and Share Transfer Agent."
            ),
            raw_url="https://example.local/filings/tcs-reg74-5",
            published_at=now - timedelta(minutes=20),
            category="Reg 30 Routine",
        ),
        RawNewsItem(
            source="NSE",
            external_id="test:reg30-noise-infy",
            symbol="INFY-EQ",
            company_name="Infosys Ltd",
            title="Loss of Share Certificates / Issue of Duplicate Share Certificate",
            summary_text="Intimation under Regulation 39(3) regarding duplicate share certificate.",
            raw_url="https://example.local/filings/infy-share-cert",
            published_at=now - timedelta(minutes=18),
            category="Reg 39(3)",
        ),
        RawNewsItem(
            source="BSE",
            external_id="test:breaking-lt-order-win",
            symbol="LT-EQ",
            company_name="Larsen & Toubro Ltd",
            title=(
                "Larsen & Toubro wins mega Rs 18,400 Crore defence and metro rail "
                "infrastructure EPC order"
            ),
            summary_text=(
                "L&T Heavy Civil Infrastructure & Defence IC awarded mega EPC order worth "
                "Rs 18,400 crore to be executed over 42 months with 11.2% EBITDA margin guidance."
            ),
            raw_url="https://example.local/filings/lt-mega-order",
            published_at=now - timedelta(minutes=12),
            category="Order Win",
        ),
        RawNewsItem(
            source="LIVEMINT",
            external_id="test:dup-lt-order-win",
            symbol="LT-EQ",
            company_name="Larsen & Toubro Ltd",
            title=(
                "Larsen & Toubro wins mega Rs 18,400 crore defence & metro rail "
                "infrastructure EPC order"
            ),
            summary_text=(
                "L&T Heavy Civil Infrastructure & Defence IC awarded mega EPC order worth "
                "Rs 18,400 crore over 42 months."
            ),
            raw_url="https://example.local/news/lt-mega-order-mint",
            published_at=now - timedelta(minutes=8),
            category="Markets",
        ),
        RawNewsItem(
            source="NSE",
            external_id="test:uncertain-tatamotors-clarification",
            symbol="TATAMOTORS-EQ",
            company_name="Tata Motors Ltd",
            title=(
                "Clarification on media speculation regarding European EV battery supply "
                "chain restructuring"
            ),
            summary_text=(
                "Company notes press articles on European battery cell sourcing alignment "
                "and states strategic vendor discussions remain ongoing without binding terms."
            ),
            raw_url="https://example.local/filings/tatamotors-clarification",
            published_at=now - timedelta(minutes=5),
            category="Clarification",
        ),
        RawNewsItem(
            source="NSE",
            external_id="test:adverse-sbin-rbi-penalty",
            symbol="SBIN-EQ",
            company_name="State Bank of India",
            title="RBI imposes Rs 4.5 Crore monetary penalty on State Bank of India",
            summary_text=(
                "Reserve Bank of India imposes Rs 4.5 crore penalty for non-compliance "
                "with select KYC and loan-exposure reporting norms."
            ),
            raw_url="https://example.local/filings/sbin-rbi-penalty",
            published_at=now - timedelta(minutes=2),
            category="Regulatory Action",
        ),
    ]


@pytest.fixture
def test_settings() -> Settings:
    return Settings(
        market_data_provider="mock",
        use_mock_ai=True,
        telegram_dry_run=True,
        auto_migrate_on_startup=False,
    )


@pytest.fixture
def mock_adapter() -> MockMarketDataAdapter:
    return MockMarketDataAdapter(tick_interval_seconds=0.05)
