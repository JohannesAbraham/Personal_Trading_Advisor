"""Daily 8:50 AM IST NSE/BSE ASM, GSM, ESM, and Trade-to-Trade (T2T) surveillance blacklist."""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from typing import Any

import httpx
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from backend.shared.db.models import CompanyFundamental

logger = logging.getLogger(__name__)

NSE_SURVEILLANCE_URLS: dict[str, str] = {
    "ASM": "https://www.nseindia.com/api/report-asm",
    "GSM": "https://www.nseindia.com/api/report-gsm",
    "T2T": "https://www.nseindia.com/api/trade-to-trade",
}

DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json, text/plain, */*",
    "Referer": "https://www.nseindia.com/",
}


class SurveillanceEntry(BaseModel):
    """Single stock flagged on NSE/BSE surveillance or Trade-to-Trade lists."""

    symbol: str
    categories: list[str] = Field(default_factory=list)
    stage: str | None = None
    source: str = "NSE"
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


def _normalize_eq_symbol(raw: str) -> str:
    sym = raw.strip().upper()
    if not sym:
        return ""
    return sym if sym.endswith("-EQ") else f"{sym}-EQ"


class SurveillanceRegistry:
    """In-memory + SQL-backed registry for ASM, GSM, ESM, and T2T exclusions."""

    def __init__(self) -> None:
        self._entries: dict[str, SurveillanceEntry] = {}
        self.last_synced_at: datetime | None = None

    async def load_from_db(
        self,
        session_factory: async_sessionmaker[AsyncSession] | None,
    ) -> int:
        """Restore previously synced real surveillance flags from PostgreSQL."""
        if session_factory is None:
            return 0
        async with session_factory() as session:
            stmt = select(CompanyFundamental).where(
                CompanyFundamental.surveillance_flags.is_not(None)
            )
            rows = list((await session.execute(stmt)).scalars().all())
            loaded: list[SurveillanceEntry] = []
            for row in rows:
                flags = row.surveillance_flags or {}
                if flags.get("blacklisted"):
                    loaded.append(
                        SurveillanceEntry(
                            symbol=row.symbol,
                            categories=[str(c) for c in (flags.get("categories") or [])],
                            stage=flags.get("stage"),
                            source=str(flags.get("source") or "NSE"),
                        )
                    )
            if loaded:
                self.set_entries(loaded)
            return len(loaded)

    def set_entries(self, entries: list[SurveillanceEntry]) -> None:
        merged: dict[str, SurveillanceEntry] = {}
        for entry in entries:
            sym = _normalize_eq_symbol(entry.symbol)
            if not sym:
                continue
            existing = merged.get(sym)
            if existing is None:
                merged[sym] = entry.model_copy(update={"symbol": sym})
            else:
                cats = sorted(set(existing.categories) | set(entry.categories))
                merged[sym] = existing.model_copy(update={"categories": cats})
        self._entries = merged
        self.last_synced_at = datetime.now(UTC)

    def list_entries(self) -> list[SurveillanceEntry]:
        return sorted(self._entries.values(), key=lambda e: e.symbol)

    def count(self) -> int:
        return len(self._entries)

    def is_blacklisted(self, symbol: str) -> tuple[bool, list[str]]:
        """Return (is_blocked, categories) for intraday alert exclusion and UI flagging."""
        norm = _normalize_eq_symbol(symbol)
        entry = self._entries.get(norm)
        if entry is None:
            return False, []
        return True, list(entry.categories)

    async def sync(
        self,
        *,
        use_live: bool = False,
        session_factory: async_sessionmaker[AsyncSession] | None = None,
    ) -> int:
        """Fetch daily 8:50 AM surveillance lists from live NSE endpoints (never fake seeds)."""
        entries: list[SurveillanceEntry] = []
        live_ok = False

        if use_live:
            try:
                async with httpx.AsyncClient(
                    headers=DEFAULT_HEADERS,
                    follow_redirects=True,
                    timeout=15.0,
                ) as client:
                    await client.get("https://www.nseindia.com")
                    any_200 = False
                    for cat, url in NSE_SURVEILLANCE_URLS.items():
                        resp = await client.get(url)
                        if resp.status_code != 200:
                            continue
                        any_200 = True
                        payload = resp.json()
                        rows = (
                            payload.get("data", [])
                            if isinstance(payload, dict)
                            else payload
                        )
                        for row in rows or []:
                            raw_sym = str(row.get("symbol") or row.get("SYMBOL") or "")
                            sym = _normalize_eq_symbol(raw_sym)
                            if sym:
                                entries.append(
                                    SurveillanceEntry(
                                        symbol=sym,
                                        categories=[cat],
                                        stage=str(row.get("stage") or cat),
                                        source="NSE",
                                    )
                                )
                    live_ok = any_200
            except Exception as exc:  # noqa: BLE001
                logger.warning("Live surveillance sync failed (keeping existing state): %s", exc)
                return len(self._entries)

        if not live_ok:
            return len(self._entries)

        self.set_entries(entries)

        if session_factory is not None:
            async with session_factory() as session:
                all_rows = list((await session.execute(select(CompanyFundamental))).scalars().all())
                for row in all_rows:
                    entry = self._entries.get(row.symbol)
                    row.surveillance_flags = (
                        {
                            "blacklisted": True,
                            "categories": entry.categories,
                            "stage": entry.stage,
                            "source": entry.source,
                            "updated_at": entry.updated_at.isoformat(),
                        }
                        if entry is not None
                        else None
                    )
                await session.commit()

        return len(self._entries)

    def format_flags_for_symbol(self, symbol: str) -> dict[str, Any] | None:
        entry = self._entries.get(_normalize_eq_symbol(symbol))
        if entry is None:
            return None
        return {
            "blacklisted": True,
            "categories": entry.categories,
            "stage": entry.stage,
        }
