"""Event calendar gate (RBI, Budget, MSCI, Tuesday expiry) & 9:05 AM Global Pulse."""

from __future__ import annotations

import json
import logging
from datetime import UTC, date, datetime, time
from pathlib import Path
from typing import Any, Literal
from zoneinfo import ZoneInfo

import httpx
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)
IST = ZoneInfo("Asia/Kolkata")
CALENDAR_PATH = Path(__file__).resolve().with_name("event_calendar.json")


class ScheduledEvent(BaseModel):
    date: str
    name: str
    severity: str
    block_new_breakouts: bool = False
    note: str = ""


class WeeklyWindow(BaseModel):
    name: str
    weekday: int
    start_ist: str
    end_ist: str
    severity: str
    block_new_breakouts: bool = False
    note: str = ""


class EventCalendarData(BaseModel):
    recurring_weekly: list[WeeklyWindow] = Field(default_factory=list)
    scheduled_events: list[ScheduledEvent] = Field(default_factory=list)


class CalendarCheckResult(BaseModel):
    evaluated_at_ist: datetime
    events_today: list[str] = Field(default_factory=list)
    in_high_volatility_window: bool = False
    block_new_breakouts: bool = False
    tag: str | None = None


class GlobalPulseSnapshot(BaseModel):
    gift_nifty_chg_pct: float | None = None
    sp500_close_chg_pct: float | None = None
    nasdaq_close_chg_pct: float | None = None
    brent_crude_usd: float | None = None
    usd_inr: float | None = None
    source: Literal["live", "unavailable"] = "unavailable"
    fetched_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    def to_brief_map(self) -> dict[str, str]:
        return {
            "GIFT Nifty": (
                f"{self.gift_nifty_chg_pct:+.2f}%"
                if self.gift_nifty_chg_pct is not None
                else "Unavailable"
            ),
            "S&P 500 Close": (
                f"{self.sp500_close_chg_pct:+.2f}%"
                if self.sp500_close_chg_pct is not None
                else "Unavailable"
            ),
            "Nasdaq Close": (
                f"{self.nasdaq_close_chg_pct:+.2f}%"
                if self.nasdaq_close_chg_pct is not None
                else "Unavailable"
            ),
            "Brent Crude": (
                f"${self.brent_crude_usd:.2f}"
                if self.brent_crude_usd is not None
                else "Unavailable"
            ),
            "USD/INR": f"{self.usd_inr:.2f}" if self.usd_inr is not None else "Unavailable",
        }


def load_event_calendar(path: Path | None = None) -> EventCalendarData:
    target = path or CALENDAR_PATH
    raw = json.loads(target.read_text(encoding="utf-8"))
    return EventCalendarData.model_validate(raw)


def _parse_hhmm(raw: str) -> time:
    hh, mm = raw.split(":")
    return time(int(hh), int(mm))


def evaluate_event_calendar(
    now_utc: datetime | None = None,
    *,
    calendar_path: Path | None = None,
) -> CalendarCheckResult:
    """Evaluate today's macro calendar events and weekly Tuesday afternoon expiry window."""
    cal = load_event_calendar(calendar_path)
    dt_utc = now_utc or datetime.now(UTC)
    dt_ist = dt_utc.astimezone(IST) if dt_utc.tzinfo else dt_utc.replace(tzinfo=UTC).astimezone(IST)
    today_iso = dt_ist.date().isoformat()
    now_time = dt_ist.time()

    events_today: list[str] = []
    high_vol = False
    block_breakouts = False
    tags: list[str] = []

    for ev in cal.scheduled_events:
        if ev.date == today_iso:
            events_today.append(f"{ev.name} ({ev.severity})")
            tags.append(ev.name)
            if ev.severity in {"HIGH", "CRITICAL"}:
                high_vol = True
            if ev.block_new_breakouts:
                block_breakouts = True

    for win in cal.recurring_weekly:
        if dt_ist.weekday() == win.weekday:
            start_t = _parse_hhmm(win.start_ist)
            end_t = _parse_hhmm(win.end_ist)
            events_today.append(f"{win.name} ({win.start_ist}-{win.end_ist} IST)")
            if start_t <= now_time <= end_t:
                high_vol = True
                tags.append(win.name)
                if win.block_new_breakouts:
                    block_breakouts = True

    return CalendarCheckResult(
        evaluated_at_ist=dt_ist,
        events_today=events_today,
        in_high_volatility_window=high_vol,
        block_new_breakouts=block_breakouts,
        tag=" | ".join(tags) if tags else None,
    )


async def _fetch_yahoo_last_and_chg(
    client: httpx.AsyncClient, ticker: str
) -> tuple[float, float] | None:
    try:
        url = f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}?range=5d&interval=1d"
        resp = await client.get(url)
        if resp.status_code != 200:
            return None
        data: dict[str, Any] = resp.json()
        result = ((data.get("chart") or {}).get("result") or [None])[0]
        if not result:
            return None
        meta = result.get("meta") or {}
        price = float(meta.get("regularMarketPrice") or 0.0)
        prev_close = float(meta.get("chartPreviousClose") or meta.get("previousClose") or 0.0)
        if price <= 0 or prev_close <= 0:
            return None
        chg_pct = ((price - prev_close) / prev_close) * 100.0
        return round(price, 2), round(chg_pct, 2)
    except Exception:  # noqa: BLE001
        return None


async def fetch_global_pulse(*, use_live: bool = False) -> GlobalPulseSnapshot:
    """Fetch 9:05 AM Global Pulse metrics live; leave unavailable values None (never fake)."""
    if not use_live:
        return GlobalPulseSnapshot(source="unavailable")

    try:
        headers = {"User-Agent": "Mozilla/5.0"}
        async with httpx.AsyncClient(headers=headers, timeout=10.0) as client:
            sp = await _fetch_yahoo_last_and_chg(client, "%5EGSPC")
            ndx = await _fetch_yahoo_last_and_chg(client, "%5EIXIC")
            brent = await _fetch_yahoo_last_and_chg(client, "BZ%3DF")
            usdinr = await _fetch_yahoo_last_and_chg(client, "INR%3DX")
            nifty_fut = await _fetch_yahoo_last_and_chg(client, "%5ENSEI")

        has_any = any(x is not None for x in (sp, ndx, brent, usdinr, nifty_fut))
        return GlobalPulseSnapshot(
            gift_nifty_chg_pct=nifty_fut[1] if nifty_fut else None,
            sp500_close_chg_pct=sp[1] if sp else None,
            nasdaq_close_chg_pct=ndx[1] if ndx else None,
            brent_crude_usd=brent[0] if brent else None,
            usd_inr=usdinr[0] if usdinr else None,
            source="live" if has_any else "unavailable",
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("Global pulse fetch failed cleanly (returning null fields): %s", exc)
        return GlobalPulseSnapshot(source="unavailable")


def is_same_ist_day(dt_a: datetime, dt_b: datetime) -> bool:
    """Return True if two UTC datetimes belong to the same Asia/Kolkata calendar date."""
    d1: date = dt_a.astimezone(IST).date()
    d2: date = dt_b.astimezone(IST).date()
    return d1 == d2
