"""NSE equity holiday calendar and trading-day guard."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from zoneinfo import ZoneInfo

IST = ZoneInfo("Asia/Kolkata")
HOLIDAYS_PATH = Path(__file__).resolve().with_name("nse_holidays.json")


@lru_cache(maxsize=4)
def load_nse_holidays(path: Path | None = None) -> dict[str, str]:
    """Return mapping of ISO YYYY-MM-DD holiday dates to holiday names."""
    target = path or HOLIDAYS_PATH
    if not target.exists():
        return {}
    raw = json.loads(target.read_text(encoding="utf-8"))
    return {
        str(entry["date"]): str(entry["name"])
        for entry in (raw.get("holidays") or [])
        if entry.get("date")
    }


def get_nse_holiday_name(
    dt_utc: datetime | None = None,
    *,
    holidays_path: Path | None = None,
) -> str | None:
    """Return holiday name if IST date is an NSE holiday, else None."""
    dt = dt_utc or datetime.now(UTC)
    dt_ist = dt.astimezone(IST) if dt.tzinfo else dt.replace(tzinfo=UTC).astimezone(IST)
    return load_nse_holidays(holidays_path).get(dt_ist.date().isoformat())


def is_nse_trading_day(
    dt_utc: datetime | None = None,
    *,
    holidays_path: Path | None = None,
) -> bool:
    """Return True if IST date is Mon-Fri and NOT an NSE market holiday."""
    dt = dt_utc or datetime.now(UTC)
    dt_ist = dt.astimezone(IST) if dt.tzinfo else dt.replace(tzinfo=UTC).astimezone(IST)
    if dt_ist.weekday() >= 5:
        return False
    return dt_ist.date().isoformat() not in load_nse_holidays(holidays_path)
