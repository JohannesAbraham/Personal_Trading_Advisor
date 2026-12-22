"""Free corporate announcement & financial RSS scrapers (BSE, NSE, LiveMint, ET)."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import logging
import re
from datetime import UTC, datetime, timedelta
from email.utils import parsedate_to_datetime
from typing import Literal
from zoneinfo import ZoneInfo

import feedparser
import httpx
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)
IST = ZoneInfo("Asia/Kolkata")

NewsSource = Literal["BSE", "NSE", "LIVEMINT", "ET"]

DEFAULT_BROWSER_HEADERS: dict[str, str] = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "en-US,en;q=0.9",
}

COMPANY_ALIASES: dict[str, str] = {
    "RELIANCE INDUSTRIES": "RELIANCE-EQ",
    "RELIANCE": "RELIANCE-EQ",
    "TATA CONSULTANCY SERVICES": "TCS-EQ",
    "TCS": "TCS-EQ",
    "HDFC BANK": "HDFCBANK-EQ",
    "INFOSYS": "INFY-EQ",
    "ICICI BANK": "ICICIBANK-EQ",
    "STATE BANK OF INDIA": "SBIN-EQ",
    "SBI": "SBIN-EQ",
    "LARSEN & TOUBRO": "LT-EQ",
    "LARSEN AND TOUBRO": "LT-EQ",
    "L&T": "LT-EQ",
    "TATA MOTORS": "TATAMOTORS-EQ",
}

LIVEMINT_RSS_URLS: tuple[str, ...] = (
    "https://www.livemint.com/rss/markets",
    "https://www.livemint.com/rss/companies",
)
ET_RSS_URLS: tuple[str, ...] = (
    "https://economictimes.indiatimes.com/markets/rssfeeds/1977021501.cms",
    "https://economictimes.indiatimes.com/markets/stocks/rssfeeds/2146842.cms",
)


class RawNewsItem(BaseModel):
    """Normalized announcement or news item prior to Stage 1 filtering."""

    source: NewsSource
    external_id: str
    symbol: str | None = None
    company_name: str | None = None
    title: str
    summary_text: str = ""
    raw_url: str | None = None
    pdf_url: str | None = None
    published_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    category: str | None = None


def build_external_id(source: str, unique_hint: str) -> str:
    """Create a deterministic external ID <= 256 chars for idempotent news ingestion."""
    digest = hashlib.sha256(f"{source}:{unique_hint}".encode()).hexdigest()[:32]
    return f"{source.lower()}:{digest}"


def resolve_symbol(
    raw_symbol: str | None = None,
    *,
    company_name: str | None = None,
    text_hint: str = "",
    known_symbols: set[str] | None = None,
) -> str | None:
    """Normalize a raw ticker or company text into an NSE symbol (e.g. RELIANCE-EQ)."""
    if raw_symbol:
        clean = raw_symbol.strip().upper()
        if clean:
            if clean in {"NIFTY", "INDIAVIX", "BANKNIFTY"}:
                return clean
            candidate = clean if clean.endswith("-EQ") else f"{clean}-EQ"
            if known_symbols is None or candidate in known_symbols:
                return candidate
            return candidate

    haystack = f"{company_name or ''} {text_hint}".upper()
    for alias, mapped_symbol in COMPANY_ALIASES.items():
        if re.search(rf"(?<![A-Z0-9]){re.escape(alias)}(?![A-Z0-9])", haystack):
            return mapped_symbol

    if known_symbols:
        for sym in known_symbols:
            base = sym.removesuffix("-EQ")
            pattern = rf"(?<![A-Z0-9]){re.escape(base)}(?![A-Z0-9])"
            if len(base) >= 3 and re.search(pattern, haystack):
                return sym

    return None


def _parse_ist_datetime(raw: str | None) -> datetime:
    if not raw:
        return datetime.now(UTC)
    text = raw.strip()
    for fmt in (
        "%Y-%m-%dT%H:%M:%S.%f",
        "%Y-%m-%dT%H:%M:%S",
        "%d-%b-%Y %H:%M:%S",
        "%d-%m-%Y %H:%M:%S",
        "%d %b %Y %H:%M",
    ):
        try:
            dt = datetime.strptime(text, fmt)
            return dt.replace(tzinfo=IST).astimezone(UTC)
        except ValueError:
            continue
    try:
        dt = parsedate_to_datetime(text)
        return dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)
    except (TypeError, ValueError):
        return datetime.now(UTC)


class BseAnnouncementsScraper:
    """Async fetcher for BSE India corporate announcements."""

    BASE_URL = "https://www.bseindia.com/"
    ANN_PAGE_URL = "https://www.bseindia.com/corporates/ann.html"
    API_URL = "https://api.bseindia.com/BseIndiaAPI/api/AnnSubCategoryGetData/w"
    ATTACH_BASE = "https://www.bseindia.com/xml-data/corpfiling/AttachLive/"

    async def fetch(
        self,
        *,
        days_back: int = 1,
        known_symbols: set[str] | None = None,
    ) -> list[RawNewsItem]:
        now_ist = datetime.now(IST)
        from_date = (now_ist - timedelta(days=days_back)).strftime("%Y%m%d")
        to_date = now_ist.strftime("%Y%m%d")
        params = {
            "pageno": "1",
            "strCat": "-1",
            "strPrevDate": from_date,
            "strScrip": "",
            "strSearch": "P",
            "strToDate": to_date,
            "strType": "C",
            "subcategory": "-1",
        }
        headers = {
            **DEFAULT_BROWSER_HEADERS,
            "Referer": self.ANN_PAGE_URL,
            "Origin": "https://www.bseindia.com",
            "Sec-Fetch-Site": "same-site",
            "Sec-Fetch-Mode": "cors",
            "Sec-Fetch-Dest": "empty",
        }
        warmup_headers = {
            "User-Agent": DEFAULT_BROWSER_HEADERS["User-Agent"],
            "Accept": (
                "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,"
                "image/webp,*/*;q=0.8"
            ),
            "Accept-Language": DEFAULT_BROWSER_HEADERS["Accept-Language"],
        }
        async with httpx.AsyncClient(
            headers=headers,
            follow_redirects=True,
            timeout=20.0,
        ) as client:
            with contextlib.suppress(httpx.HTTPError):
                await client.get(self.ANN_PAGE_URL, headers=warmup_headers)
            resp = await client.get(self.API_URL, params=params)
            if resp.status_code in {401, 403}:
                with contextlib.suppress(httpx.HTTPError):
                    await client.get(self.BASE_URL, headers=warmup_headers)
                    await client.get(self.ANN_PAGE_URL, headers=warmup_headers)
                resp = await client.get(self.API_URL, params=params)
            resp.raise_for_status()
            payload = resp.json()

        items: list[RawNewsItem] = []
        for row in payload.get("Table") or []:
            title = str(row.get("HEADLINE") or row.get("NEWSSUB") or "").strip()
            if not title:
                continue
            company = str(row.get("SLONGNAME") or "").strip() or None
            attachment = str(row.get("ATTACHMENTNAME") or "").strip()
            pdf_url = f"{self.ATTACH_BASE}{attachment}" if attachment else None
            news_id = str(row.get("NEWSID") or f"{company}:{title}:{row.get('NEWS_DT')}")
            symbol = resolve_symbol(
                row.get("NSESYM") or row.get("SCRIP_CD"),
                company_name=company,
                text_hint=title,
                known_symbols=known_symbols,
            )
            items.append(
                RawNewsItem(
                    source="BSE",
                    external_id=build_external_id("BSE", news_id),
                    symbol=symbol,
                    company_name=company,
                    title=title,
                    summary_text=str(row.get("MORE") or row.get("NEWSSUB") or title).strip(),
                    raw_url=str(row.get("NSURL") or pdf_url or ""),
                    pdf_url=pdf_url,
                    published_at=_parse_ist_datetime(row.get("NEWS_DT")),
                    category=str(row.get("CATEGORYNAME") or "").strip() or None,
                )
            )
        return items


class NseAnnouncementsScraper:
    """Async fetcher for NSE corporate announcements with browser session cookie warm-up."""

    BASE_URL = "https://www.nseindia.com"
    FILINGS_PAGE = "https://www.nseindia.com/companies-listing/corporate-filings-announcements"
    API_URL = "https://www.nseindia.com/api/corporate-announcements?index=equities"

    async def fetch(
        self,
        *,
        known_symbols: set[str] | None = None,
    ) -> list[RawNewsItem]:
        headers = {
            **DEFAULT_BROWSER_HEADERS,
            "Accept": "application/json, text/javascript, */*; q=0.01",
            "Referer": self.FILINGS_PAGE,
            "X-Requested-With": "XMLHttpRequest",
        }
        async with httpx.AsyncClient(
            headers=headers,
            follow_redirects=True,
            timeout=25.0,
        ) as client:
            # Cookie warm-up required by NSE edge protection before API request.
            await client.get(self.BASE_URL)
            resp = await client.get(self.API_URL)
            if resp.status_code in {401, 403}:
                await client.get(self.FILINGS_PAGE)
                resp = await client.get(self.API_URL)
            resp.raise_for_status()
            rows = resp.json()

        items: list[RawNewsItem] = []
        if not isinstance(rows, list):
            return items

        for row in rows:
            title = str(row.get("desc") or row.get("attchmntText") or "").strip()
            if not title:
                continue
            raw_sym = str(row.get("symbol") or "").strip()
            company = str(row.get("sm_name") or "").strip() or None
            attachment = str(row.get("attchmntFile") or "").strip() or None
            seq_id = str(row.get("seq_id") or f"{raw_sym}:{title}:{row.get('an_dt')}")
            symbol = resolve_symbol(
                raw_sym,
                company_name=company,
                text_hint=title,
                known_symbols=known_symbols,
            )
            items.append(
                RawNewsItem(
                    source="NSE",
                    external_id=build_external_id("NSE", seq_id),
                    symbol=symbol,
                    company_name=company,
                    title=title,
                    summary_text=str(row.get("attchmntText") or title).strip(),
                    raw_url=attachment or self.FILINGS_PAGE,
                    pdf_url=(
                        attachment
                        if attachment and attachment.lower().endswith(".pdf")
                        else None
                    ),
                    published_at=_parse_ist_datetime(row.get("an_dt")),
                    category=str(row.get("smIndustry") or "").strip() or None,
                )
            )
        return items


class RssNewsScraper:
    """Async RSS fetcher for LiveMint & Economic Times using httpx + feedparser."""

    async def fetch_feed(
        self,
        url: str,
        source: Literal["LIVEMINT", "ET"],
        *,
        known_symbols: set[str] | None = None,
    ) -> list[RawNewsItem]:
        async with httpx.AsyncClient(
            headers=DEFAULT_BROWSER_HEADERS,
            follow_redirects=True,
            timeout=20.0,
        ) as client:
            resp = await client.get(url)
            resp.raise_for_status()
            xml_text = resp.text

        parsed = await asyncio.to_thread(feedparser.parse, xml_text)
        items: list[RawNewsItem] = []
        for entry in parsed.entries:
            title = str(entry.get("title") or "").strip()
            if not title:
                continue
            summary = str(entry.get("summary") or entry.get("description") or "").strip()
            link = str(entry.get("link") or "").strip() or None
            entry_id = str(entry.get("id") or link or title)
            published_raw = str(entry.get("published") or entry.get("updated") or "")
            symbol = resolve_symbol(
                text_hint=f"{title} {summary}",
                known_symbols=known_symbols,
            )
            items.append(
                RawNewsItem(
                    source=source,
                    external_id=build_external_id(source, entry_id),
                    symbol=symbol,
                    title=title,
                    summary_text=summary,
                    raw_url=link,
                    published_at=_parse_ist_datetime(published_raw),
                )
            )
        return items

    async def fetch_all(
        self,
        *,
        known_symbols: set[str] | None = None,
    ) -> list[RawNewsItem]:
        tasks = [
            *(
                self.fetch_feed(url, "LIVEMINT", known_symbols=known_symbols)
                for url in LIVEMINT_RSS_URLS
            ),
            *(
                self.fetch_feed(url, "ET", known_symbols=known_symbols)
                for url in ET_RSS_URLS
            ),
        ]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        items: list[RawNewsItem] = []
        for res in results:
            if isinstance(res, BaseException):
                logger.warning("RSS feed fetch warning: %s", res)
                continue
            items.extend(res)
        return items


async def fetch_all_news_sources(
    *,
    known_symbols: set[str] | None = None,
) -> list[RawNewsItem]:
    """Fetch filings & RSS news across live free sources (BSE, NSE, LiveMint, ET)."""
    collected: list[RawNewsItem] = []

    bse = BseAnnouncementsScraper()
    nse = NseAnnouncementsScraper()
    rss = RssNewsScraper()
    results = await asyncio.gather(
        bse.fetch(known_symbols=known_symbols),
        nse.fetch(known_symbols=known_symbols),
        rss.fetch_all(known_symbols=known_symbols),
        return_exceptions=True,
    )
    source_names = ("BSE", "NSE", "RSS")
    for src_name, result in zip(source_names, results, strict=True):
        if isinstance(result, BaseException):
            logger.warning(
                "%s scraper skipped due to network/upstream error: %s", src_name, result
            )
            continue
        collected.extend(result)

    return collected
