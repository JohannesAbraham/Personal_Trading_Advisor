"""FastAPI routes for Market Regime, Intraday 4-Pillar Signals, and Chart Overlays."""

from __future__ import annotations

import logging
from datetime import UTC, datetime, timedelta
from typing import Literal
from zoneinfo import ZoneInfo

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from pydantic import BaseModel
from SmartApi.smartExceptions import DataException

from backend.api import require_dev_simulation
from backend.shared.filters import MarketRegimeSnapshot
from backend.shared.market_data.base import Candle
from backend.short_term import (
    IntradayChartBundle,
    IntradayFourPillarAnalyzer,
    IntradaySignalEvaluation,
)

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/intraday", tags=["intraday"])
IST = ZoneInfo("Asia/Kolkata")


class SimulateSignalRequest(BaseModel):
    symbol: str = "RELIANCE-EQ"
    direction: Literal["LONG", "SHORT"] = "LONG"


def _build_synthetic_breakout_candles(
    symbol: str,
    symbol_token: str,
    *,
    base_price: float = 1300.0,
    direction: Literal["LONG", "SHORT"] = "LONG",
) -> tuple[list[Candle], list[Candle]]:
    """Build deterministic 5m + 30m closed candles exhibiting strong 4-pillar confluence."""
    now_ist = datetime.now(IST).replace(second=0, microsecond=0)
    session_open_ist = now_ist.replace(hour=9, minute=15)

    bars_30m: list[Candle] = []
    bars_5m: list[Candle] = []
    step_sign = 1.0 if direction == "LONG" else -1.0

    # 60 thirty-minute bars establishing clean EMA20/EMA50 alignment
    for i in range(60):
        ts = (session_open_ist - timedelta(minutes=30 * (59 - i))).astimezone(UTC)
        px = base_price + step_sign * (i * 0.45)
        bars_30m.append(
            Candle(
                symbol=symbol,
                symbol_token=symbol_token,
                timeframe="THIRTY_MINUTE",
                timestamp=ts,
                open=round(px - step_sign * 0.2, 2),
                high=round(px + 1.2, 2),
                low=round(px - 1.2, 2),
                close=round(px, 2),
                volume=120_000,
            )
        )

    # Today's 5m bars from 09:15 IST onward + prior warmup (oscillating to keep RSI 55-70)
    for i in range(40):
        ts_ist = session_open_ist - timedelta(minutes=5 * (30 - i))
        ts = ts_ist.astimezone(UTC)
        if i < 30:
            wiggle = 1.6 if i % 2 == 0 else -1.4
            px = base_price - step_sign * 2.0 + wiggle
            vol = 35_000
        elif i < 33:
            # 15m Opening Range (09:15-09:30)
            px = base_price + (0.6 if i == 31 else -0.4)
            vol = 42_000
        elif i < 39:
            wiggle = -0.8 if i % 2 == 1 else 1.2
            px = base_price + step_sign * ((i - 32) * 0.65) + wiggle
            vol = 44_000
        else:
            # Final closed breakout bar with RVOL > 2.2x and RSI inside 52..72
            px = base_price + step_sign * 6.5
            vol = 120_000

        bars_5m.append(
            Candle(
                symbol=symbol,
                symbol_token=symbol_token,
                timeframe="FIVE_MINUTE",
                timestamp=ts,
                open=round(px - step_sign * 0.8, 2),
                high=round(max(px, px - step_sign * 0.8) + 1.5, 2),
                low=round(min(px, px - step_sign * 0.8) - 1.5, 2),
                close=round(px, 2),
                volume=vol,
            )
        )

    return bars_5m, bars_30m


def _neutral_fallback_regime(
    existing: MarketRegimeSnapshot | None = None,
    *,
    reason: str | None = None,
) -> MarketRegimeSnapshot:
    """Return a cached or neutral stale regime snapshot without invoking broker REST."""
    if existing is not None:
        return existing.model_copy(
            update={
                "stale": True,
                "warning_badge": reason or existing.warning_badge,
            }
        )
    return MarketRegimeSnapshot(
        regime="Sideways Chop",
        nifty_ltp=None,
        india_vix=None,
        suppress_breakouts=False,
        warning_badge=reason or "Regime cache awaiting live market data (read-only fallback)",
        evaluated_at=datetime.now(UTC),
        stale=True,
    )


@router.get("/regime", response_model=MarketRegimeSnapshot)
async def get_market_regime(
    request: Request,
    refresh: bool = Query(False),
) -> MarketRegimeSnapshot:
    """Return latest deterministic Market Regime (Nifty 50 + India VIX)."""
    analyzer: IntradayFourPillarAnalyzer = request.app.state.intraday_analyzer
    if not refresh:
        if analyzer.latest_regime is not None:
            return analyzer.latest_regime
        return _neutral_fallback_regime(
            reason="Regime not yet populated (awaiting live or persisted Nifty/VIX candles)"
        )

    try:
        return await analyzer.refresh_regime()
    except (DataException, RuntimeError, OSError) as exc:
        logger.warning(
            "Broker failure on /api/intraday/regime?refresh=true; "
            "serving cached/stale fallback: %s",
            exc,
            extra={"event": "regime_refresh_degraded", "error": str(exc)},
        )
        return _neutral_fallback_regime(
            analyzer.latest_regime,
            reason=f"Stale/degraded regime (Broker unavailable: {exc})",
        )


@router.get("/signals", response_model=list[IntradaySignalEvaluation])
async def list_intraday_signals(request: Request) -> list[IntradaySignalEvaluation]:
    """List recent closed-candle intraday 4-pillar signal evaluations."""
    analyzer: IntradayFourPillarAnalyzer = request.app.state.intraday_analyzer
    return list(analyzer.evaluation_history)


@router.get("/chart/{symbol}", response_model=IntradayChartBundle)
async def get_intraday_chart(
    request: Request,
    symbol: str,
    timeframe: Literal["FIVE_MINUTE", "THIRTY_MINUTE"] = Query("FIVE_MINUTE"),
    limit: int = Query(120, ge=20, le=500),
) -> IntradayChartBundle:
    """Return OHLCV + VWAP, EMA 20/50, RSI(14), 15m ORH/ORL overlays for lightweight-charts."""
    analyzer: IntradayFourPillarAnalyzer = request.app.state.intraday_analyzer
    return await analyzer.get_chart_bundle(symbol, timeframe=timeframe, limit=limit)


def _build_synthetic_daily_bars(
    symbol: str,
    symbol_token: str,
    *,
    base_price: float = 1300.0,
) -> list[Candle]:
    """Build flat neutral 7-day daily bars for isolated simulation exhaustion checks."""
    now_ist = datetime.now(IST).replace(hour=9, minute=15, second=0, microsecond=0)
    return [
        Candle(
            symbol=symbol,
            symbol_token=symbol_token,
            timeframe="ONE_DAY",
            timestamp=(now_ist - timedelta(days=6 - i)).astimezone(UTC),
            open=round(base_price, 2),
            high=round(base_price * 1.01, 2),
            low=round(base_price * 0.99, 2),
            close=round(base_price, 2),
            volume=1_000_000,
        )
        for i in range(7)
    ]


@router.post(
    "/simulate",
    response_model=IntradaySignalEvaluation,
    dependencies=[Depends(require_dev_simulation)],
)
async def simulate_intraday_signal(
    request: Request,
    body: SimulateSignalRequest,
) -> IntradaySignalEvaluation:
    """Run isolated synthetic 5m/30m 4-pillar preview without mutating DB, charts, or logs."""
    analyzer: IntradayFourPillarAnalyzer = request.app.state.intraday_analyzer
    adapter = request.app.state.market_data_adapter
    depth = await adapter.get_market_depth(body.symbol)

    bars_5m, bars_30m = _build_synthetic_breakout_candles(
        body.symbol,
        depth.symbol_token,
        base_price=depth.ltp,
        direction=body.direction,
    )
    bars_1d = _build_synthetic_daily_bars(
        body.symbol,
        depth.symbol_token,
        base_price=depth.ltp,
    )

    prev_bypass = analyzer.bypass_time_window
    analyzer.bypass_time_window = True
    try:
        result = await analyzer.evaluate_symbol(
            body.symbol,
            candle_timestamp=bars_5m[-1].timestamp,
            bars_5m_override=bars_5m,
            bars_30m_override=bars_30m,
            bars_1d_override=bars_1d,
            persist_state=False,
        )
        if result is None:
            raise HTTPException(
                status_code=503,
                detail="Intraday evaluation temporarily skipped due to rate limit",
            )
        return result
    finally:
        analyzer.bypass_time_window = prev_bypass
