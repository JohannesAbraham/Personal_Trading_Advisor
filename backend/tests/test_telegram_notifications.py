"""Tests for Telegram notification cooldowns, retry queue, formatters, and read-only commands."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from backend.shared.market_data.base import FeedHealth
from backend.shared.notifications.telegram import (
    BreakingNewsAlertData,
    EodRecapData,
    PreMarketBriefData,
    TelegramNotifier,
    TradeSetupCardData,
    build_telegram_application,
    format_eod_recap,
    format_pre_market_brief,
    format_regime_reply,
    format_stale_tick_warning,
    format_status_reply,
    format_trade_setup_card,
    format_watchlist_reply,
)


@pytest.mark.asyncio
async def test_telegram_per_ticker_cooldowns() -> None:
    notifier = TelegramNotifier(
        dry_run=True,
        intraday_cooldown_minutes=45,
        swing_cooldown_hours=24,
    )
    t0 = datetime(2026, 12, 3, 4, 0, tzinfo=UTC)

    news = BreakingNewsAlertData(
        symbol="LT-EQ",
        source="BSE",
        event_type="ORDER_WIN",
        intent_direction="BULLISH",
        materiality_score=9,
        priced_in_risk="LOW",
        key_numbers={"order_value_cr": 18400},
        summary="Larsen & Toubro won an Rs 18,400 Cr order.",
    )
    first = await notifier.send_breaking_news_alert(news, now_utc=t0)
    assert first.status == "DRY_RUN"
    assert "&amp;" in first.message_html  # HTML escaped safely

    # Within 45-minute cooldown -> suppressed
    second = await notifier.send_breaking_news_alert(news, now_utc=t0 + timedelta(minutes=20))
    assert second.status == "SUPPRESSED_COOLDOWN"

    # After 46 minutes -> allowed
    third = await notifier.send_breaking_news_alert(news, now_utc=t0 + timedelta(minutes=46))
    assert third.status == "DRY_RUN"

    # Swing 24-hour cooldown check
    swing_card = TradeSetupCardData(
        strategy="SWING",
        symbol="RELIANCE-EQ",
        direction="LONG",
        confluence_score=82.5,
        regime="Trending Bull",
        pillars={"Trend": "Above 20/50/200 EMA"},
        catalyst_summary="Clean RAG scorecard",
        liquidity_status="Spread 0.04% OK",
        entry_zone_low=1290.0,
        entry_zone_high=1298.0,
        stop_loss=1260.0,
        target_price=1360.0,
        suggested_qty=120,
        risk_inr=3750.0,
    )
    s1 = await notifier.send_trade_setup_card(swing_card, now_utc=t0)
    s2 = await notifier.send_trade_setup_card(swing_card, now_utc=t0 + timedelta(hours=12))
    s3 = await notifier.send_trade_setup_card(swing_card, now_utc=t0 + timedelta(hours=25))
    assert s1.status == "DRY_RUN"
    assert s2.status == "SUPPRESSED_COOLDOWN"
    assert s3.status == "DRY_RUN"


@pytest.mark.asyncio
async def test_telegram_retry_queue_resilience_when_api_unreachable() -> None:
    should_fail = True
    delivered_texts: list[str] = []

    async def flaky_sender(chat_id: str, text: str) -> None:  # noqa: ARG001
        if should_fail:
            raise ConnectionError("Telegram API unreachable")
        delivered_texts.append(text)

    notifier = TelegramNotifier(
        bot_token="12345:TEST",
        chat_id="-100999",
        dry_run=False,
        max_immediate_retries=1,
        base_retry_delay_seconds=0.01,
        sender_fn=flaky_sender,
    )
    news = BreakingNewsAlertData(
        symbol="SBIN-EQ",
        source="NSE",
        event_type="REGULATORY_ACTION",
        intent_direction="BEARISH",
        materiality_score=8,
        priced_in_risk="LOW",
        summary="RBI action notice.",
    )
    # Must NOT raise even though Telegram fails
    res = await notifier.send_breaking_news_alert(news)
    assert res.status == "QUEUED_RETRY"
    assert res.attempts == 2
    assert len(notifier.retry_queue) == 1

    # Recover network and flush queue
    should_fail = False
    flushed = await notifier.flush_retry_queue(now_utc=datetime.now(UTC) + timedelta(minutes=1))
    assert flushed == 1
    assert len(notifier.retry_queue) == 0
    assert len(delivered_texts) == 1


def test_telegram_templates_and_readonly_commands() -> None:
    brief_html = format_pre_market_brief(
        PreMarketBriefData(
            global_pulse={"GIFT Nifty": "+0.45%", "Brent": "$73.2"},
            events_today=["RBI MPC Rate Decision"],
            surveillance_blacklist_count=14,
        )
    )
    assert "PRE-MARKET BRIEF" in brief_html
    assert "RBI MPC Rate Decision" in brief_html

    setup_html = format_trade_setup_card(
        TradeSetupCardData(
            strategy="INTRADAY",
            symbol="ICICIBANK-EQ",
            direction="LONG",
            confluence_score=84.0,
            regime="Trending Bull",
            pillars={"30m EMA": "Bullish", "VWAP & ORH": "Breakout", "RSI": "62", "RVOL": "2.1x"},
            catalyst_summary="Sector strength",
            liquidity_status="0.03% spread",
            sector_overlap_warning="Multiple BANKING alerts active today",
            entry_zone_low=1280.0,
            entry_zone_high=1284.0,
            stop_loss=1268.0,
            target_price=1312.0,
            suggested_qty=250,
            risk_inr=3500.0,
        )
    )
    assert "Entry Zone" in setup_html
    assert "Sector Warning" in setup_html

    recap_html = format_eod_recap(
        EodRecapData(
            total_alerts_today=3,
            outcomes_summary={"TARGET_HIT": 2, "OPEN": 1},
            top_swing_setups=["LT-EQ (Quality 8.4/10)"],
        )
    )
    assert "EOD RECAP" in recap_html

    health = FeedHealth(
        provider="mock",
        session_active=True,
        websocket_connected=True,
        subscribed_count=11,
        last_tick_at=datetime.now(UTC),
        is_stale=True,
    )
    assert "STALE MARKET FEED" in format_stale_tick_warning(health, 10)
    assert "ALERTS ONLY" in format_status_reply(health, 0)
    assert "Trending Bull" in format_regime_reply("Trending Bull")
    assert "RELIANCE-EQ" in format_watchlist_reply(["RELIANCE-EQ", "LT-EQ"])

    app = build_telegram_application(
        bot_token="12345:TEST_TOKEN",
        get_health_fn=lambda: health,
        get_regime_fn=lambda: "Trending Bull",
        get_watchlist_fn=lambda: _async_list(["RELIANCE-EQ"]),
        notifier=TelegramNotifier(dry_run=True),
    )
    registered = {
        next(iter(h.commands))
        for h in app.handlers.get(0, [])
        if hasattr(h, "commands")
    }
    assert registered == {"status", "regime", "watchlist"}


async def _async_list(vals: list[str]) -> list[str]:
    return vals
