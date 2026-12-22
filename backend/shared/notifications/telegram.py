"""Async Telegram notification dispatcher, cooldown manager, retry queue, and read-only bot."""

from __future__ import annotations

import asyncio
import html
import logging
from collections import deque
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any, Literal
from zoneinfo import ZoneInfo

from pydantic import BaseModel, Field
from sqlalchemy import desc, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from telegram import Bot, Update
from telegram.constants import ParseMode
from telegram.ext import Application, CommandHandler, ContextTypes

from backend.api.ws import WebSocketBroadcaster
from backend.shared.db.models import AlertHistory, CompanyFundamental
from backend.shared.market_data.base import FeedHealth

logger = logging.getLogger(__name__)
IST = ZoneInfo("Asia/Kolkata")

AlertType = Literal[
    "INTRADAY",
    "SWING",
    "BREAKING_NEWS",
    "PRE_MARKET",
    "EOD_RECAP",
    "SYSTEM_WARNING",
]
DeliveryStatus = Literal["DRY_RUN", "SENT", "QUEUED_RETRY", "SUPPRESSED_COOLDOWN"]


class TradeSetupCardData(BaseModel):
    """Structured analysis data for an Intraday or Swing trade setup notification."""

    strategy: Literal["INTRADAY", "SWING"]
    symbol: str
    direction: Literal["LONG", "SHORT"]
    confluence_score: float = Field(..., ge=0, le=100)
    regime: str
    pillars: dict[str, str] = Field(default_factory=dict)
    catalyst_summary: str | None = None
    liquidity_status: str
    sector_overlap_warning: str | None = None
    entry_zone_low: float
    entry_zone_high: float
    stop_loss: float
    target_price: float
    suggested_qty: int
    risk_inr: float


class BreakingNewsAlertData(BaseModel):
    """Immediate alert payload for watchlist news with materiality_score >= 8."""

    symbol: str
    source: str
    event_type: str
    intent_direction: str
    materiality_score: int
    priced_in_risk: str
    key_numbers: dict[str, Any] = Field(default_factory=dict)
    summary: str
    raw_url: str | None = None


class PreMarketBriefData(BaseModel):
    """09:05 AM IST pre-market brief payload."""

    global_pulse: dict[str, str]
    events_today: list[str]
    surveillance_blacklist_count: int


class EodRecapData(BaseModel):
    """03:45 PM IST end-of-day recap payload."""

    total_alerts_today: int
    outcomes_summary: dict[str, int]
    top_swing_setups: list[str]


class AlertDispatchRequest(BaseModel):
    """Unified dispatch envelope stored in alerts_history and pushed over Telegram/WS."""

    alert_type: AlertType
    symbol: str | None = None
    direction: str | None = None
    confluence_score: float | None = None
    regime: str | None = None
    entry_zone_low: float | None = None
    entry_zone_high: float | None = None
    stop_loss: float | None = None
    target_price: float | None = None
    suggested_qty: int | None = None
    risk_inr: float | None = None
    sector_overlap_warning: str | None = None
    spread_status: str | None = None
    catalyst_summary: str | None = None
    payload: dict[str, Any] = Field(default_factory=dict)
    message_html: str


class TelegramDeliveryResult(BaseModel):
    """Result of attempting to dispatch a notification."""

    alert_id: int | None = None
    alert_type: AlertType
    symbol: str | None = None
    status: DeliveryStatus
    message_html: str
    attempts: int = 0
    error: str | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


@dataclass
class _RetryItem:
    alert_id: int | None
    request: AlertDispatchRequest
    attempts: int = 1
    next_attempt_at: datetime = datetime.now(UTC)


def _esc(value: object) -> str:
    return html.escape(str(value))


def format_pre_market_brief(data: PreMarketBriefData) -> str:
    """Render 09:05 AM IST Pre-Market Brief HTML."""
    pulse_lines = "\n".join(
        f"• <b>{_esc(k)}:</b> {_esc(v)}" for k, v in data.global_pulse.items()
    ) or "• Unavailable"
    events_lines = "\n".join(f"• {_esc(ev)}" for ev in data.events_today) or "• None scheduled"
    return (
        "<b>[PRE-MARKET BRIEF · 09:05 IST]</b>\n"
        "<i>Mode: Analysis &amp; Alerts Only</i>\n\n"
        f"<b>Global Pulse:</b>\n{pulse_lines}\n\n"
        f"<b>Macro &amp; Expiry Events Today:</b>\n{events_lines}\n\n"
        f"<b>ASM/GSM/ESM/T2T Blacklist Count:</b> {data.surveillance_blacklist_count}"
    )


def format_trade_setup_card(card: TradeSetupCardData) -> str:
    """Render Intraday or Swing Trade Setup Card HTML (analysis text only)."""
    pillar_lines = "\n".join(
        f"• <b>{_esc(k)}:</b> {_esc(v)}" for k, v in card.pillars.items()
    )
    sector_warn = (
        f"\n<b>Sector Warning:</b> {_esc(card.sector_overlap_warning)}"
        if card.sector_overlap_warning
        else ""
    )
    catalyst_line = (
        f"\n<b>Catalyst / Scorecard:</b> {_esc(card.catalyst_summary)}"
        if card.catalyst_summary
        else ""
    )
    return (
        f"<b>[{_esc(card.strategy)} SETUP · {_esc(card.symbol)} · {_esc(card.direction)}]</b>\n"
        f"<b>Confluence:</b> {card.confluence_score:.1f}/100 | "
        f"<b>Regime:</b> {_esc(card.regime)}\n\n"
        f"<b>4-Pillar Breakdown:</b>\n{pillar_lines}"
        f"{catalyst_line}\n"
        f"<b>Liquidity / Spread:</b> {_esc(card.liquidity_status)}"
        f"{sector_warn}\n\n"
        "<b>Suggested Trade Plan (Analysis Only):</b>\n"
        f"• Entry Zone: Rs {card.entry_zone_low:.2f} - {card.entry_zone_high:.2f}\n"
        f"• ATR Stop-Loss: Rs {card.stop_loss:.2f}\n"
        f"• Target (1:2): Rs {card.target_price:.2f}\n"
        f"• Suggested Qty: {card.suggested_qty} shares (Risk: Rs {card.risk_inr:,.0f})"
    )


def format_breaking_news_alert(news: BreakingNewsAlertData) -> str:
    """Render immediate Breaking News Alert HTML for materiality_score >= 8."""
    nums = (
        ", ".join(f"{_esc(k)}={_esc(v)}" for k, v in news.key_numbers.items())
        if news.key_numbers
        else "None extracted"
    )
    link_line = f"\n<b>Source Link:</b> {_esc(news.raw_url)}" if news.raw_url else ""
    return (
        f"<b>[BREAKING NEWS · {_esc(news.symbol)} · Score {news.materiality_score}/10]</b>\n"
        f"<b>Source:</b> {_esc(news.source)} | <b>Type:</b> {_esc(news.event_type)} | "
        f"<b>Intent:</b> {_esc(news.intent_direction)}\n"
        f"<b>Priced-In Risk:</b> {_esc(news.priced_in_risk)}\n"
        f"<b>Key Numbers:</b> {nums}\n\n"
        f"<b>Qwen3 8B Summary:</b> {_esc(news.summary)}"
        f"{link_line}"
    )


def format_eod_recap(recap: EodRecapData) -> str:
    """Render 03:45 PM IST End-of-Day Recap HTML."""
    outcome_str = (
        ", ".join(f"{_esc(k)}: {v}" for k, v in recap.outcomes_summary.items())
        if recap.outcomes_summary
        else "No signals resolved today"
    )
    setups_str = (
        "\n".join(f"• {_esc(s)}" for s in recap.top_swing_setups)
        if recap.top_swing_setups
        else "• None flagged for tomorrow"
    )
    return (
        "<b>[EOD RECAP · 15:45 IST]</b>\n"
        f"<b>Alerts Sent Today:</b> {recap.total_alerts_today}\n"
        f"<b>Signal Outcomes:</b> {outcome_str}\n\n"
        f"<b>Top Swing Setups for Tomorrow:</b>\n{setups_str}"
    )


def format_stale_tick_warning(health: FeedHealth, threshold_seconds: int = 10) -> str:
    """Render live feed stale-tick warning HTML."""
    last_tick = (
        health.last_tick_at.astimezone(IST).strftime("%H:%M:%S IST")
        if health.last_tick_at
        else "Never"
    )
    return (
        "<b>[SYSTEM WARNING · STALE MARKET FEED]</b>\n"
        f"<b>Provider:</b> {_esc(health.provider)} | "
        f"<b>Threshold:</b> &gt;{threshold_seconds}s\n"
        f"<b>Last Tick:</b> {_esc(last_tick)} | "
        f"<b>Subscribed:</b> {health.subscribed_count}"
    )


class TelegramNotifier:
    """Resilient one-way Telegram notifier with cooldowns and exponential-backoff retries."""

    def __init__(
        self,
        *,
        bot_token: str = "",
        chat_id: str = "",
        dry_run: bool = True,
        intraday_cooldown_minutes: int = 45,
        swing_cooldown_hours: int = 24,
        max_immediate_retries: int = 2,
        base_retry_delay_seconds: float = 0.5,
        session_factory: async_sessionmaker[AsyncSession] | None = None,
        broadcaster: WebSocketBroadcaster | None = None,
        sender_fn: Callable[[str, str], Awaitable[None]] | None = None,
    ) -> None:
        self.bot_token = bot_token
        self.chat_id = chat_id
        self.dry_run = dry_run or not (bot_token and chat_id)
        self.intraday_cooldown = timedelta(minutes=intraday_cooldown_minutes)
        self.swing_cooldown = timedelta(hours=swing_cooldown_hours)
        self.max_immediate_retries = max_immediate_retries
        self.base_retry_delay_seconds = base_retry_delay_seconds
        self.session_factory = session_factory
        self.broadcaster = broadcaster
        self._sender_fn = sender_fn
        self._bot: Bot | None = Bot(token=bot_token) if (bot_token and not dry_run) else None

        # Key: (cooldown_group, symbol) -> last dispatched UTC timestamp
        self._cooldowns: dict[tuple[str, str], datetime] = {}
        self.retry_queue: deque[_RetryItem] = deque(maxlen=200)
        self.history_buffer: deque[dict[str, Any]] = deque(maxlen=200)
        self._memory_id_seq = 0

    def _cooldown_duration(self, alert_type: AlertType) -> timedelta | None:
        if alert_type in {"INTRADAY", "BREAKING_NEWS"}:
            return self.intraday_cooldown
        if alert_type == "SWING":
            return self.swing_cooldown
        return None

    def is_on_cooldown(
        self,
        alert_type: AlertType,
        symbol: str | None,
        *,
        now_utc: datetime | None = None,
    ) -> bool:
        """Return True if ticker is inside per-ticker anti-spam cooldown window."""
        if not symbol:
            return False
        duration = self._cooldown_duration(alert_type)
        if duration is None:
            return False
        key = (alert_type, symbol)
        last_sent = self._cooldowns.get(key)
        if last_sent is None:
            return False
        now = now_utc or datetime.now(UTC)
        return (now - last_sent) < duration

    def _mark_sent(self, alert_type: AlertType, symbol: str | None, ts: datetime) -> None:
        if symbol and self._cooldown_duration(alert_type) is not None:
            self._cooldowns[(alert_type, symbol)] = ts

    async def _send_html(self, message_html: str) -> None:
        if self._sender_fn is not None:
            await self._sender_fn(self.chat_id, message_html)
            return
        if self._bot is None:
            raise RuntimeError("Telegram Bot client is not initialized")
        await self._bot.send_message(
            chat_id=self.chat_id,
            text=message_html,
            parse_mode=ParseMode.HTML,
            disable_web_page_preview=True,
        )

    async def _send_with_backoff(self, message_html: str) -> tuple[bool, int, str | None]:
        attempts = 0
        last_error: str | None = None
        for attempt in range(self.max_immediate_retries + 1):
            attempts = attempt + 1
            try:
                await self._send_html(message_html)
                return True, attempts, None
            except Exception as exc:  # noqa: BLE001
                last_error = str(exc)
                logger.warning("Telegram send attempt %s failed: %s", attempts, exc)
                if attempt < self.max_immediate_retries:
                    delay = self.base_retry_delay_seconds * (2**attempt)
                    await asyncio.sleep(delay)
        logger.error(
            "Telegram alert delivery exhausted immediate retries; queueing retry",
            extra={
                "event": "telegram_delivery_failure",
                "attempts": attempts,
                "error": last_error or "unknown error",
            },
        )
        return False, attempts, last_error

    async def _persist_alert(
        self,
        req: AlertDispatchRequest,
        status: DeliveryStatus,
        created_at: datetime,
    ) -> int | None:
        if self.session_factory is None:
            self._memory_id_seq += 1
            record = {
                "id": self._memory_id_seq,
                "alert_type": req.alert_type,
                "symbol": req.symbol,
                "direction": req.direction,
                "confluence_score": req.confluence_score,
                "regime": req.regime,
                "entry_zone_low": req.entry_zone_low,
                "entry_zone_high": req.entry_zone_high,
                "stop_loss": req.stop_loss,
                "target_price": req.target_price,
                "suggested_qty": req.suggested_qty,
                "risk_inr": req.risk_inr,
                "sector_overlap_warning": req.sector_overlap_warning,
                "spread_status": req.spread_status,
                "catalyst_summary": req.catalyst_summary,
                "payload": req.payload,
                "telegram_status": status,
                "created_at": created_at.isoformat(),
            }
            self.history_buffer.appendleft(record)
            return self._memory_id_seq

        async with self.session_factory() as session:
            row = AlertHistory(
                alert_type=req.alert_type,
                symbol=req.symbol,
                direction=req.direction,
                confluence_score=req.confluence_score,
                regime=req.regime,
                entry_zone_low=req.entry_zone_low,
                entry_zone_high=req.entry_zone_high,
                stop_loss=req.stop_loss,
                target_price=req.target_price,
                suggested_qty=req.suggested_qty,
                risk_inr=req.risk_inr,
                sector_overlap_warning=req.sector_overlap_warning,
                spread_status=req.spread_status,
                catalyst_summary=req.catalyst_summary,
                payload={**req.payload, "message_html": req.message_html},
                telegram_status=status,
                created_at=created_at,
            )
            session.add(row)
            await session.commit()
            await session.refresh(row)
            return int(row.id)

    async def dispatch_alert(
        self,
        req: AlertDispatchRequest,
        *,
        now_utc: datetime | None = None,
    ) -> TelegramDeliveryResult:
        """Send alert to Telegram (or dry-run), persist to alerts_history, and push to WS."""
        now = now_utc or datetime.now(UTC)

        if self.is_on_cooldown(req.alert_type, req.symbol, now_utc=now):
            return TelegramDeliveryResult(
                alert_type=req.alert_type,
                symbol=req.symbol,
                status="SUPPRESSED_COOLDOWN",
                message_html=req.message_html,
                created_at=now,
            )

        status: DeliveryStatus
        attempts = 0
        error: str | None = None

        if self.dry_run:
            status = "DRY_RUN"
            logger.info("[TELEGRAM DRY-RUN] %s (%s)", req.alert_type, req.symbol or "SYSTEM")
        else:
            ok, attempts, error = await self._send_with_backoff(req.message_html)
            status = "SENT" if ok else "QUEUED_RETRY"

        self._mark_sent(req.alert_type, req.symbol, now)
        alert_id = await self._persist_alert(req, status, now)

        if status == "QUEUED_RETRY":
            delay = self.base_retry_delay_seconds * (2**self.max_immediate_retries)
            self.retry_queue.append(
                _RetryItem(
                    alert_id=alert_id,
                    request=req,
                    attempts=attempts,
                    next_attempt_at=now + timedelta(seconds=delay),
                )
            )

        result = TelegramDeliveryResult(
            alert_id=alert_id,
            alert_type=req.alert_type,
            symbol=req.symbol,
            status=status,
            message_html=req.message_html,
            attempts=attempts,
            error=error,
            created_at=now,
        )

        if self.broadcaster is not None:
            await self.broadcaster.broadcast_json(
                {"type": "alert", "data": result.model_dump(mode="json")}
            )

        return result

    async def flush_retry_queue(self, *, now_utc: datetime | None = None) -> int:
        """Attempt re-delivery of queued Telegram notifications without throwing."""
        if self.dry_run or not self.retry_queue:
            return 0

        now = now_utc or datetime.now(UTC)
        delivered = 0
        pending_count = len(self.retry_queue)

        for _ in range(pending_count):
            item = self.retry_queue.popleft()
            if item.next_attempt_at > now:
                self.retry_queue.append(item)
                continue
            try:
                await self._send_html(item.request.message_html)
                delivered += 1
                if self.session_factory is not None and item.alert_id is not None:
                    async with self.session_factory() as session:
                        row = await session.get(AlertHistory, item.alert_id)
                        if row is not None:
                            row.telegram_status = "SENT"
                            await session.commit()
            except Exception as exc:  # noqa: BLE001
                item.attempts += 1
                backoff_sec = min(300.0, self.base_retry_delay_seconds * (2**item.attempts))
                item.next_attempt_at = now + timedelta(seconds=backoff_sec)
                logger.warning(
                    "Retry #%s failed for alert %s: %s",
                    item.attempts,
                    item.alert_id,
                    exc,
                    extra={
                        "event": "telegram_delivery_failure",
                        "alert_id": item.alert_id,
                        "attempts": item.attempts,
                        "error": str(exc),
                    },
                )
                self.retry_queue.append(item)

        return delivered

    async def send_preflight_ping(self) -> tuple[bool, str | None]:
        """Send a read-only system readiness ping when live Telegram mode is enabled."""
        if self.dry_run:
            return True, None
        ping_html = (
            "<b>[PREFLIGHT] Personal AI Trading Analyst (ALERTS ONLY)</b>\n"
            "Live Telegram delivery channel verified."
        )
        ok, _attempts, error = await self._send_with_backoff(ping_html)
        return ok, error

    async def send_breaking_news_alert(
        self,
        news: BreakingNewsAlertData,
        *,
        now_utc: datetime | None = None,
    ) -> TelegramDeliveryResult:
        req = AlertDispatchRequest(
            alert_type="BREAKING_NEWS",
            symbol=news.symbol,
            direction=news.intent_direction,
            catalyst_summary=news.summary,
            payload=news.model_dump(mode="json"),
            message_html=format_breaking_news_alert(news),
        )
        return await self.dispatch_alert(req, now_utc=now_utc)

    async def send_trade_setup_card(
        self,
        card: TradeSetupCardData,
        *,
        now_utc: datetime | None = None,
    ) -> TelegramDeliveryResult:
        req = AlertDispatchRequest(
            alert_type=card.strategy,
            symbol=card.symbol,
            direction=card.direction,
            confluence_score=card.confluence_score,
            regime=card.regime,
            entry_zone_low=card.entry_zone_low,
            entry_zone_high=card.entry_zone_high,
            stop_loss=card.stop_loss,
            target_price=card.target_price,
            suggested_qty=card.suggested_qty,
            risk_inr=card.risk_inr,
            sector_overlap_warning=card.sector_overlap_warning,
            spread_status=card.liquidity_status,
            catalyst_summary=card.catalyst_summary,
            payload=card.model_dump(mode="json"),
            message_html=format_trade_setup_card(card),
        )
        return await self.dispatch_alert(req, now_utc=now_utc)

    async def send_pre_market_brief(self, data: PreMarketBriefData) -> TelegramDeliveryResult:
        req = AlertDispatchRequest(
            alert_type="PRE_MARKET",
            catalyst_summary=f"{len(data.events_today)} scheduled events today",
            payload=data.model_dump(mode="json"),
            message_html=format_pre_market_brief(data),
        )
        return await self.dispatch_alert(req)

    async def send_eod_recap(self, data: EodRecapData) -> TelegramDeliveryResult:
        req = AlertDispatchRequest(
            alert_type="EOD_RECAP",
            catalyst_summary=f"{data.total_alerts_today} alerts today",
            payload=data.model_dump(mode="json"),
            message_html=format_eod_recap(data),
        )
        return await self.dispatch_alert(req)

    async def send_stale_tick_warning(
        self,
        health: FeedHealth,
        threshold_seconds: int = 10,
    ) -> TelegramDeliveryResult:
        req = AlertDispatchRequest(
            alert_type="SYSTEM_WARNING",
            catalyst_summary=f"Stale feed detected on {health.provider}",
            payload=health.model_dump(mode="json"),
            message_html=format_stale_tick_warning(health, threshold_seconds),
        )
        return await self.dispatch_alert(req)

    async def list_recent_alerts(self, limit: int = 50) -> list[dict[str, Any]]:
        if self.session_factory is None:
            return list(self.history_buffer)[:limit]

        async with self.session_factory() as session:
            stmt = select(AlertHistory).order_by(desc(AlertHistory.created_at)).limit(limit)
            rows = list((await session.execute(stmt)).scalars().all())
            return [
                {
                    "id": r.id,
                    "alert_type": r.alert_type,
                    "symbol": r.symbol,
                    "direction": r.direction,
                    "confluence_score": r.confluence_score,
                    "regime": r.regime,
                    "entry_zone_low": r.entry_zone_low,
                    "entry_zone_high": r.entry_zone_high,
                    "stop_loss": r.stop_loss,
                    "target_price": r.target_price,
                    "suggested_qty": r.suggested_qty,
                    "risk_inr": r.risk_inr,
                    "sector_overlap_warning": r.sector_overlap_warning,
                    "spread_status": r.spread_status,
                    "catalyst_summary": r.catalyst_summary,
                    "payload": r.payload,
                    "telegram_status": r.telegram_status,
                    "created_at": r.created_at.isoformat(),
                }
                for r in rows
            ]


def format_status_reply(health: FeedHealth, retry_queue_len: int) -> str:
    """Format read-only /status reply text."""
    return (
        "<b>System Status (ALERTS ONLY)</b>\n"
        f"Provider: <code>{_esc(health.provider)}</code>\n"
        f"Session Active: <code>{health.session_active}</code>\n"
        f"WebSocket Connected: <code>{health.websocket_connected}</code>\n"
        f"Subscribed Count: <code>{health.subscribed_count}</code>\n"
        f"Stale Feed: <code>{health.is_stale}</code>\n"
        f"Telegram Retry Queue: <code>{retry_queue_len}</code>"
    )


def format_regime_reply(regime_text: str) -> str:
    """Format read-only /regime reply text."""
    return f"<b>Current Market Regime:</b> {_esc(regime_text)}"


def format_watchlist_reply(symbols: list[str]) -> str:
    """Format read-only /watchlist reply text."""
    joined = ", ".join(symbols) if symbols else "Empty"
    return f"<b>Active NSE Watchlist ({len(symbols)}):</b>\n<code>{_esc(joined)}</code>"


def build_telegram_application(
    *,
    bot_token: str,
    get_health_fn: Callable[[], FeedHealth],
    get_regime_fn: Callable[[], str],
    get_watchlist_fn: Callable[[], Awaitable[list[str]]],
    notifier: TelegramNotifier,
) -> Application[Any, Any, Any, Any, Any, Any]:
    """Create python-telegram-bot Application with read-only /status, /regime, /watchlist."""
    app = Application.builder().token(bot_token).build()

    async def _cmd_status(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:  # noqa: ARG001
        if update.message is None:
            return
        reply = format_status_reply(get_health_fn(), len(notifier.retry_queue))
        await update.message.reply_html(reply)

    async def _cmd_regime(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:  # noqa: ARG001
        if update.message is None:
            return
        await update.message.reply_html(format_regime_reply(get_regime_fn()))

    async def _cmd_watchlist(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:  # noqa: ARG001
        if update.message is None:
            return
        symbols = await get_watchlist_fn()
        await update.message.reply_html(format_watchlist_reply(symbols))

    app.add_handler(CommandHandler("status", _cmd_status))
    app.add_handler(CommandHandler("regime", _cmd_regime))
    app.add_handler(CommandHandler("watchlist", _cmd_watchlist))
    return app


async def load_watchlist_symbols(
    session_factory: async_sessionmaker[AsyncSession] | None,
) -> list[str]:
    """Return active watchlist equity + index symbols strictly from DB."""
    if session_factory is None:
        return []
    async with session_factory() as session:
        stmt = select(CompanyFundamental.symbol).where(CompanyFundamental.is_watchlist.is_(True))
        return list((await session.execute(stmt)).scalars().all())
