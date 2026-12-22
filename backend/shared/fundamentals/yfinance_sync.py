"""Real-time company_fundamentals sync via yfinance ({SYMBOL}.NS).

Reads marketCap, sector, industry, totalDebt, totalRevenue, and Net Income from
ticker.info, ticker.income_stmt, and ticker.balance_sheet (never deprecated .earnings).
Preserves genuinely missing metrics as SQL NULL (None) rather than fake zeros.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import math
import re
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

import pandas as pd
import yfinance as yf
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from backend.shared.db.models import CompanyFundamental

logger = logging.getLogger(__name__)

_CRORE_DIVISOR = 10_000_000.0
_INDEX_SYMBOLS = frozenset({"NIFTY", "INDIAVIX", "BANKNIFTY"})


class YFinanceFundamentalsSnapshot(BaseModel):
    """Normalized fundamental snapshot extracted from yfinance in Crores INR / NULL."""

    yf_symbol: str
    sector: str | None = None
    industry: str | None = None
    market_cap_cr: float | None = None
    ttm_revenue_cr: float | None = None
    net_profit_cr: float | None = None
    debt_cr: float | None = None
    operating_cash_flow_cr: float | None = None
    available: bool = False
    missing_fields: list[str] = Field(default_factory=list)


class FundamentalsSyncItem(BaseModel):
    """Per-symbol outcome returned by POST /api/system/sync-fundamentals."""

    symbol: str
    yf_symbol: str
    status: str
    sector: str | None = None
    industry: str | None = None
    market_cap_cr: float | None = None
    ttm_revenue_cr: float | None = None
    net_profit_cr: float | None = None
    debt_cr: float | None = None
    missing_fields: list[str] = Field(default_factory=list)
    error: str | None = None


class FundamentalsSyncReport(BaseModel):
    """Aggregate summary of a watchlist fundamentals sync run."""

    synced_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    total_watchlist: int = 0
    updated_count: int = 0
    skipped_count: int = 0
    items: list[FundamentalsSyncItem] = Field(default_factory=list)


def nse_symbol_to_yfinance(symbol: str) -> str:
    """Map NSE symbol (e.g. RELIANCE-EQ) to Yahoo Finance NSE ticker (RELIANCE.NS)."""
    clean = symbol.strip().upper()
    base = re.sub(r"-(?:EQ|BE|BL|BZ|SM)$", "", clean)
    return f"{base}.NS"


def _to_finite_float(raw: Any) -> float | None:
    if raw is None or isinstance(raw, bool):
        return None
    try:
        if pd.isna(raw):
            return None
    except (TypeError, ValueError):
        pass
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return None
    return val if math.isfinite(val) else None


def _to_crores(raw: Any) -> float | None:
    val = _to_finite_float(raw)
    if val is None:
        return None
    return round(val / _CRORE_DIVISOR, 2)


def _extract_statement_value(df: Any, row_names: tuple[str, ...]) -> float | None:
    """Read the most recent finite numeric entry from a yfinance financial statement DataFrame."""
    if not isinstance(df, pd.DataFrame) or df.empty:
        return None
    for row_label in row_names:
        if row_label not in df.index:
            continue
        series = df.loc[row_label]
        if isinstance(series, pd.DataFrame):
            series = series.iloc[0]
        # Order columns descending by timestamp when possible so latest fiscal period wins.
        cols = list(series.index)
        with contextlib.suppress(TypeError):
            cols = sorted(cols, reverse=True)
        for col in cols:
            val = _to_crores(series[col])
            if val is not None:
                return val
    return None


def extract_yfinance_snapshot(
    ticker_obj: Any,
    *,
    yf_symbol: str,
) -> YFinanceFundamentalsSnapshot:
    """Extract normalized metrics from ticker.info, ticker.income_stmt, ticker.balance_sheet."""
    info: dict[str, Any] = {}
    try:
        raw_info = getattr(ticker_obj, "info", None)
        if isinstance(raw_info, dict):
            info = raw_info
    except Exception as exc:  # noqa: BLE001
        logger.warning("yfinance info unavailable for %s: %s", yf_symbol, exc)

    income_stmt: Any = None
    try:
        income_stmt = getattr(ticker_obj, "income_stmt", None)
    except Exception as exc:  # noqa: BLE001
        logger.warning("yfinance income_stmt unavailable for %s: %s", yf_symbol, exc)

    balance_sheet: Any = None
    try:
        balance_sheet = getattr(ticker_obj, "balance_sheet", None)
    except Exception as exc:  # noqa: BLE001
        logger.warning("yfinance balance_sheet unavailable for %s: %s", yf_symbol, exc)

    raw_sector = info.get("sector")
    raw_industry = info.get("industry")
    sector = str(raw_sector).strip().upper()[:64] if raw_sector else None
    industry = str(raw_industry).strip().upper()[:64] if raw_industry else None

    market_cap_cr = _to_crores(info.get("marketCap"))
    ttm_revenue_cr = _to_crores(info.get("totalRevenue"))
    if ttm_revenue_cr is None:
        ttm_revenue_cr = _extract_statement_value(
            income_stmt, ("Total Revenue", "Operating Revenue")
        )

    net_profit_cr = _extract_statement_value(
        income_stmt,
        (
            "Net Income",
            "Net Income Common Stockholders",
            "Net Income Continuous Operations",
            "Net Income Including Noncontrolling Interests",
        ),
    )
    if net_profit_cr is None:
        net_profit_cr = _to_crores(info.get("netIncomeToCommon"))

    debt_cr = _extract_statement_value(
        balance_sheet,
        ("Total Debt", "Total Debt And Capital Lease Obligation"),
    )
    if debt_cr is None:
        debt_cr = _to_crores(info.get("totalDebt"))

    operating_cash_flow_cr = _to_crores(info.get("operatingCashflow"))
    if operating_cash_flow_cr is None:
        try:
            cashflow_df = getattr(ticker_obj, "cashflow", None)
            operating_cash_flow_cr = _extract_statement_value(
                cashflow_df,
                ("Operating Cash Flow", "Cash Flow From Continuing Operating Activities"),
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("yfinance cashflow unavailable for %s: %s", yf_symbol, exc)

    field_checks = {
        "sector": sector or industry,
        "market_cap_cr": market_cap_cr,
        "ttm_revenue_cr": ttm_revenue_cr,
        "net_profit_cr": net_profit_cr,
        "debt_cr": debt_cr,
    }
    missing_fields = [name for name, value in field_checks.items() if value is None]
    available = any(value is not None for value in field_checks.values())

    return YFinanceFundamentalsSnapshot(
        yf_symbol=yf_symbol,
        sector=sector,
        industry=industry,
        market_cap_cr=market_cap_cr,
        ttm_revenue_cr=ttm_revenue_cr,
        net_profit_cr=net_profit_cr,
        debt_cr=debt_cr,
        operating_cash_flow_cr=operating_cash_flow_cr,
        available=available,
        missing_fields=missing_fields,
    )


def fetch_yfinance_snapshot_sync(
    yf_symbol: str,
    *,
    ticker_factory: Callable[[str], Any] | None = None,
) -> YFinanceFundamentalsSnapshot:
    """Synchronous yfinance fetch helper executed in worker thread."""
    factory = ticker_factory or yf.Ticker
    ticker_obj = factory(yf_symbol)
    return extract_yfinance_snapshot(ticker_obj, yf_symbol=yf_symbol)


async def sync_watchlist_fundamentals(
    session_factory: async_sessionmaker[AsyncSession] | None,
    *,
    delay_seconds: float = 1.0,
    symbols: list[str] | None = None,
    ticker_factory: Callable[[str], Any] | None = None,
) -> FundamentalsSyncReport:
    """Populate company_fundamentals for watchlist equities using live yfinance (.NS) data."""
    if session_factory is None:
        return FundamentalsSyncReport()

    filter_symbols = {s.strip().upper() for s in symbols if s.strip()} if symbols else None

    async with session_factory() as session:
        stmt = (
            select(CompanyFundamental)
            .where(
                CompanyFundamental.is_watchlist.is_(True),
                CompanyFundamental.instrumenttype != "AMXIDX",
            )
            .order_by(CompanyFundamental.symbol.asc())
        )
        rows = list((await session.execute(stmt)).scalars().all())
        target_symbols = [
            row.symbol
            for row in rows
            if row.symbol not in _INDEX_SYMBOLS
            and (filter_symbols is None or row.symbol in filter_symbols)
        ]

    report = FundamentalsSyncReport(total_watchlist=len(target_symbols))
    for idx, symbol in enumerate(target_symbols):
        if idx > 0 and delay_seconds > 0:
            await asyncio.sleep(delay_seconds)

        yf_sym = nse_symbol_to_yfinance(symbol)
        try:
            snap = await asyncio.to_thread(
                fetch_yfinance_snapshot_sync,
                yf_sym,
                ticker_factory=ticker_factory,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "yfinance fundamentals sync failed for %s (%s): %s",
                symbol,
                yf_sym,
                exc,
                extra={"event": "fundamentals_sync_failed", "symbol": symbol},
            )
            report.skipped_count += 1
            report.items.append(
                FundamentalsSyncItem(
                    symbol=symbol,
                    yf_symbol=yf_sym,
                    status="SKIPPED_ERROR",
                    error=str(exc),
                )
            )
            continue

        if not snap.available:
            logger.info(
                "Skipping %s fundamentals update: no yfinance data available",
                symbol,
                extra={"event": "fundamentals_sync_unavailable", "symbol": symbol},
            )
            report.skipped_count += 1
            report.items.append(
                FundamentalsSyncItem(
                    symbol=symbol,
                    yf_symbol=yf_sym,
                    status="SKIPPED_UNAVAILABLE",
                    missing_fields=snap.missing_fields,
                )
            )
            continue

        async with session_factory() as session:
            db_row = await session.get(CompanyFundamental, symbol)
            if db_row is None:
                report.skipped_count += 1
                continue
            resolved_sector = snap.sector or snap.industry
            incoming_clean = (resolved_sector or "").strip()
            existing_clean = (db_row.sector or "").strip()
            if incoming_clean and (
                incoming_clean.upper() != "UNKNOWN"
                or not existing_clean
                or existing_clean.upper() == "UNKNOWN"
            ):
                db_row.sector = incoming_clean
            # Preserve genuinely unavailable metrics as SQL NULL (never fake zeros).
            db_row.market_cap_cr = snap.market_cap_cr
            db_row.ttm_revenue_cr = snap.ttm_revenue_cr
            db_row.net_profit_cr = snap.net_profit_cr
            db_row.debt_cr = snap.debt_cr
            db_row.operating_cash_flow_cr = snap.operating_cash_flow_cr
            db_row.updated_at = datetime.now(UTC)
            await session.commit()

        report.updated_count += 1
        report.items.append(
            FundamentalsSyncItem(
                symbol=symbol,
                yf_symbol=yf_sym,
                status="UPDATED",
                sector=resolved_sector,
                industry=snap.industry,
                market_cap_cr=snap.market_cap_cr,
                ttm_revenue_cr=snap.ttm_revenue_cr,
                net_profit_cr=snap.net_profit_cr,
                debt_cr=snap.debt_cr,
                missing_fields=snap.missing_fields,
            )
        )

    return report
