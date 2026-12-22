"""FastAPI routes for Long-Term Swing Signals, 1H/Daily charts, and RAG Red-Flag gating."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Literal

from fastapi import APIRouter, Depends, Query, Request
from pydantic import BaseModel

from backend.api import require_dev_simulation
from backend.long_term import SwingAnalyzer, SwingChartBundle, SwingSignalEvaluation
from backend.shared.market_data.base import Candle
from backend.shared.notifications.telegram import load_watchlist_symbols

router = APIRouter(prefix="/api/swing", tags=["swing"])


class SwingScanRequest(BaseModel):
    symbol: str | None = None


class SimulateSwingRequest(BaseModel):
    symbol: str = "RELIANCE-EQ"
    setup_type: Literal["TREND_PULLBACK", "LOW_ATR_BREAKOUT"] = "TREND_PULLBACK"


def _build_synthetic_swing_candles(
    symbol: str,
    symbol_token: str,
    *,
    base_price: float = 1300.0,
    setup_type: Literal["TREND_PULLBACK", "LOW_ATR_BREAKOUT"] = "TREND_PULLBACK",
) -> tuple[list[Candle], list[Candle]]:
    """Build deterministic Daily & 1H bars for a Trend Pullback or Low-ATR Base Breakout."""
    now = datetime.now(UTC).replace(hour=10, minute=0, second=0, microsecond=0)
    daily: list[Candle] = []
    hourly: list[Candle] = []

    if setup_type == "TREND_PULLBACK":
        # 240 days of clean uptrend followed by gentle pullback to ~EMA20 & bullish bounce
        for i in range(240):
            ts = now - timedelta(days=239 - i)
            if i < 232:
                px = base_price * 0.72 + i * (base_price * 0.28 / 232.0)
                low_px = px * 0.99
            elif i < 239:
                # Mild 7-day pullback toward EMA20
                px = base_price - (i - 231) * (base_price * 0.0025)
                low_px = px * 0.992
            else:
                # Bullish bounce close above EMA20 with RSI in [45, 65]
                px = base_price * 0.992
                low_px = base_price * 0.978
            daily.append(
                Candle(
                    symbol=symbol,
                    symbol_token=symbol_token,
                    timeframe="ONE_DAY",
                    timestamp=ts,
                    open=round(px * 0.994, 2),
                    high=round(px * 1.008, 2),
                    low=round(low_px, 2),
                    close=round(px, 2),
                    volume=850_000,
                )
            )
    else:
        # Low-ATR Base Breakout: 210 days uptrend -> 25 days tight ATR compression -> breakout bar
        for i in range(240):
            ts = now - timedelta(days=239 - i)
            if i < 210:
                px = base_price * 0.75 + i * (base_price * 0.25 / 210.0)
                rng_pct = 0.014
                vol = 650_000
            elif i < 239:
                px = base_price + (0.5 if i % 2 == 0 else -0.5)
                rng_pct = 0.004  # Tight base contraction
                vol = 520_000
            else:
                px = base_price * 1.028
                rng_pct = 0.011
                vol = 1_450_000
            daily.append(
                Candle(
                    symbol=symbol,
                    symbol_token=symbol_token,
                    timeframe="ONE_DAY",
                    timestamp=ts,
                    open=round(px * (1.0 - rng_pct * 0.4), 2),
                    high=round(px * (1.0 + rng_pct * 0.5), 2),
                    low=round(px * (1.0 - rng_pct * 0.5), 2),
                    close=round(px, 2),
                    volume=vol,
                )
            )

    for i in range(40):
        ts = now - timedelta(hours=39 - i)
        px = daily[-1].close * (0.992 + (i / 40.0) * 0.008)
        hourly.append(
            Candle(
                symbol=symbol,
                symbol_token=symbol_token,
                timeframe="ONE_HOUR",
                timestamp=ts,
                open=round(px * 0.998, 2),
                high=round(px * 1.003, 2),
                low=round(px * 0.996, 2),
                close=round(px, 2),
                volume=120_000,
            )
        )
    return daily, hourly


@router.get("/signals", response_model=list[SwingSignalEvaluation])
async def list_swing_signals(request: Request) -> list[SwingSignalEvaluation]:
    """Return recent swing setup evaluations and RAG red-flag gate outcomes."""
    analyzer: SwingAnalyzer = request.app.state.swing_analyzer
    return list(analyzer.signal_history)


@router.get("/chart/{symbol}", response_model=SwingChartBundle)
async def get_swing_chart(
    request: Request,
    symbol: str,
    timeframe: Literal["ONE_HOUR", "ONE_DAY"] = Query("ONE_DAY"),
    limit: int = Query(240, ge=30, le=500),
) -> SwingChartBundle:
    """Return 1H/Daily candles with 20/50/200 EMA overlays and RAG Scorecard."""
    analyzer: SwingAnalyzer = request.app.state.swing_analyzer
    return await analyzer.get_chart_bundle(
        symbol.strip().upper(), timeframe=timeframe, limit=limit
    )


@router.post("/scan", response_model=list[SwingSignalEvaluation])
async def scan_swing_watchlist(
    request: Request,
    body: SwingScanRequest,
) -> list[SwingSignalEvaluation]:
    """Scan one symbol or the entire watchlist for Swing setups."""
    analyzer: SwingAnalyzer = request.app.state.swing_analyzer
    if body.symbol:
        return [await analyzer.evaluate_symbol(body.symbol.strip().upper())]
    symbols = await load_watchlist_symbols(getattr(request.app.state, "session_factory", None))
    return await analyzer.scan_watchlist(symbols)


@router.post(
    "/simulate",
    response_model=SwingSignalEvaluation,
    dependencies=[Depends(require_dev_simulation)],
)
async def simulate_swing_setup(
    request: Request,
    body: SimulateSwingRequest,
) -> SwingSignalEvaluation:
    """Inject a deterministic Daily+1H swing setup to verify RAG gating & Swing Trade Card."""
    analyzer: SwingAnalyzer = request.app.state.swing_analyzer
    adapter = request.app.state.market_data_adapter
    sym = body.symbol.strip().upper()
    depth = await adapter.get_market_depth(sym)
    daily, hourly = _build_synthetic_swing_candles(
        sym,
        depth.symbol_token,
        base_price=depth.ltp,
        setup_type=body.setup_type,
    )
    return await analyzer.evaluate_symbol(
        sym,
        daily_candles_override=daily,
        hourly_candles_override=hourly,
    )
