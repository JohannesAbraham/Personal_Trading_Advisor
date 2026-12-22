"""Deterministic Long-Term Swing Analyzer (1H/Daily, EOD 15:45 IST & Pre-Market).

Detects Trend Pullbacks (20/50/200 EMA) and Low-ATR Base Breakouts via pandas-ta-classic,
gated strictly by swing_rag_scorecards (suppresses bullish alerts if red_flag_detected=True).
"""

from __future__ import annotations

import logging
from collections import deque
from datetime import UTC, datetime, timedelta
from typing import Any, Literal

import pandas as pd
import pandas_ta_classic as ta
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from backend.api.ws import WebSocketBroadcaster
from backend.shared.config import Settings
from backend.shared.db.models import CompanyFundamental
from backend.shared.db.outcome_tracker import VirtualSignalOutcomeTracker
from backend.shared.filters import (
    DepthCheckResult,
    MarketRegimeSnapshot,
    SurveillanceRegistry,
    TradePlanResult,
    calculate_atr14,
    calculate_trade_plan,
    evaluate_depth_safety,
    evaluate_live_regime,
)
from backend.shared.filters.regime import candles_to_dataframe
from backend.shared.market_data.base import Candle, MarketDataAdapter
from backend.shared.market_data.persistence import load_candles, upsert_candles
from backend.shared.news_ai.deep_rag import HybridRagService, SwingScorecardView
from backend.shared.notifications.telegram import TelegramNotifier, TradeSetupCardData

logger = logging.getLogger(__name__)


class SwingOverlayPoint(BaseModel):
    timestamp: int
    open: float
    high: float
    low: float
    close: float
    volume: int
    ema20: float | None = None
    ema50: float | None = None
    ema200: float | None = None
    atr14: float | None = None


class SwingSignalEvaluation(BaseModel):
    symbol: str
    sector: str
    setup_type: Literal["TREND_PULLBACK", "LOW_ATR_BREAKOUT", "NO_SETUP"]
    direction: Literal["LONG"] = "LONG"
    candle_timestamp: datetime | None = None
    ltp: float | None = None
    confluence_score: float
    ema20: float | None = None
    ema50: float | None = None
    ema200: float | None = None
    atr14: float | None = None
    atr_compression_ratio: float | None = None
    rag_scorecard: SwingScorecardView | None = None
    red_flag_detected: bool = False
    depth_check: DepthCheckResult | None = None
    trade_plan: TradePlanResult | None = None
    status: Literal["ALERT_SENT", "SUPPRESSED_RED_FLAG", "SUPPRESSED", "NO_SETUP"]
    suppression_reasons: list[str] = Field(default_factory=list)
    alert_id: int | None = None
    summary: str


class SwingChartBundle(BaseModel):
    symbol: str
    timeframe: Literal["ONE_HOUR", "ONE_DAY"]
    bars: list[SwingOverlayPoint]
    scorecard: SwingScorecardView | None = None
    latest_signal: SwingSignalEvaluation | None = None


def compute_swing_overlays(
    candles: list[Candle],
    *,
    limit: int = 240,
) -> list[SwingOverlayPoint]:
    """Compute Daily/1H EMA 20/50/200 and ATR(14) overlays for lightweight-charts."""
    if not candles:
        return []
    df = candles_to_dataframe(candles)
    ema20 = ta.ema(df["close"], length=20)
    ema50 = ta.ema(df["close"], length=50)
    ema200 = ta.ema(df["close"], length=200)
    atr14 = ta.atr(df["high"], df["low"], df["close"], length=14)

    start_idx = max(0, len(df) - limit)
    points: list[SwingOverlayPoint] = []
    for idx in range(start_idx, len(df)):
        row = df.iloc[idx]
        points.append(
            SwingOverlayPoint(
                timestamp=int(row["timestamp"].timestamp()),
                open=round(float(row["open"]), 2),
                high=round(float(row["high"]), 2),
                low=round(float(row["low"]), 2),
                close=round(float(row["close"]), 2),
                volume=int(row["volume"]),
                ema20=(
                    round(float(ema20.iloc[idx]), 2)
                    if ema20 is not None and pd.notna(ema20.iloc[idx])
                    else None
                ),
                ema50=(
                    round(float(ema50.iloc[idx]), 2)
                    if ema50 is not None and pd.notna(ema50.iloc[idx])
                    else None
                ),
                ema200=(
                    round(float(ema200.iloc[idx]), 2)
                    if ema200 is not None and pd.notna(ema200.iloc[idx])
                    else None
                ),
                atr14=(
                    round(float(atr14.iloc[idx]), 2)
                    if atr14 is not None and pd.notna(atr14.iloc[idx])
                    else None
                ),
            )
        )
    return points


def detect_swing_setup(
    daily_candles: list[Candle],
    hourly_candles: list[Candle] | None = None,
) -> tuple[
    Literal["TREND_PULLBACK", "LOW_ATR_BREAKOUT", "NO_SETUP"],
    float,
    dict[str, Any],
]:
    """Detect Trend Pullback (20/50/200 EMA) or Low-ATR Base Breakout deterministically."""
    if len(daily_candles) < 30:
        return "NO_SETUP", 0.0, {}

    df = candles_to_dataframe(daily_candles)
    close = df["close"]
    ema20_s = ta.ema(close, length=20)
    ema50_s = ta.ema(close, length=50)
    ema200_s = ta.ema(close, length=200)
    atr_s = ta.atr(df["high"], df["low"], close, length=14)
    rsi_s = ta.rsi(close, length=14)

    c_last = float(close.iloc[-1])
    o_last = float(df["open"].iloc[-1])
    low_last = float(df["low"].iloc[-1])
    e20 = float(ema20_s.iloc[-1]) if ema20_s is not None and pd.notna(ema20_s.iloc[-1]) else c_last
    e50 = (
        float(ema50_s.iloc[-1])
        if ema50_s is not None and pd.notna(ema50_s.iloc[-1])
        else e20 * 0.98
    )
    e200 = (
        float(ema200_s.iloc[-1])
        if ema200_s is not None and pd.notna(ema200_s.iloc[-1])
        else float(close.iloc[: max(1, len(close) // 2)].mean())
    )
    atr_val = (
        float(atr_s.iloc[-1])
        if atr_s is not None and pd.notna(atr_s.iloc[-1])
        else calculate_atr14(daily_candles)
    )
    rsi_val = (
        float(rsi_s.iloc[-1]) if rsi_s is not None and pd.notna(rsi_s.iloc[-1]) else 55.0
    )

    # ATR compression ratio on the pre-breakout base (iloc[-2] vs trailing 20-bar median)
    atr_pct_series = (atr_s / close).dropna() if atr_s is not None else pd.Series(dtype=float)
    atr_comp_ratio: float | None = None
    if len(atr_pct_series) >= 16:
        median_atr_pct = float(atr_pct_series.iloc[-22:-2].median())
        if median_atr_pct > 0:
            atr_comp_ratio = round(float(atr_pct_series.iloc[-2]) / median_atr_pct, 3)

    # Hourly confirmation (optional)
    hourly_bullish = True
    if hourly_candles and len(hourly_candles) >= 25:
        df_1h = candles_to_dataframe(hourly_candles)
        e20_1h = ta.ema(df_1h["close"], length=20)
        if e20_1h is not None and pd.notna(e20_1h.iloc[-1]):
            hourly_bullish = float(df_1h["close"].iloc[-1]) >= float(e20_1h.iloc[-1]) * 0.995

    metrics = {
        "ema20": round(e20, 2),
        "ema50": round(e50, 2),
        "ema200": round(e200, 2),
        "atr14": round(atr_val, 4),
        "rsi14": round(rsi_val, 2),
        "atr_compression_ratio": atr_comp_ratio,
        "hourly_bullish": hourly_bullish,
    }

    # 1. Low-ATR Base Breakout: tight prior base + close above 15-bar resistance + volume expansion
    prior_highs = df["high"].iloc[-16:-1] if len(df) >= 16 else df["high"].iloc[:-1]
    prior_vols = df["volume"].iloc[-21:-1]
    avg_vol = float(prior_vols[prior_vols > 0].mean()) if not prior_vols.empty else 0.0
    vol_ratio = float(df["volume"].iloc[-1]) / avg_vol if avg_vol > 0 else 1.0

    is_breakout = (
        c_last > float(prior_highs.max())
        and c_last > e20 > e50
        and (atr_comp_ratio is None or atr_comp_ratio <= 1.05)
        and vol_ratio >= 1.25
    )
    if is_breakout:
        score = 84.0 + (6.0 if c_last > e200 else 0.0) + (4.0 if hourly_bullish else 0.0)
        return "LOW_ATR_BREAKOUT", round(min(100.0, score), 1), metrics

    # 2. Trend Pullback: aligned 20/50/200 EMA stack + pullback touch near EMA20 + bounce close
    in_uptrend = e20 > e50 > e200
    touched_ema20 = low_last <= e20 * 1.012 and c_last >= e50
    bullish_bounce = c_last >= o_last and c_last >= e20 * 0.995 and 42.0 <= rsi_val <= 66.0
    if in_uptrend and touched_ema20 and bullish_bounce:
        score = 80.0 + (8.0 if hourly_bullish else 0.0) + (4.0 if c_last > e20 else 0.0)
        return "TREND_PULLBACK", round(min(100.0, score), 1), metrics

    return "NO_SETUP", 45.0, metrics


class SwingAnalyzer:
    """EOD/Pre-market Swing Analyzer gated by Annual Report Hybrid RAG red-flag scorecards."""

    def __init__(
        self,
        *,
        settings: Settings,
        adapter: MarketDataAdapter,
        rag_service: HybridRagService,
        surveillance: SurveillanceRegistry,
        outcome_tracker: VirtualSignalOutcomeTracker,
        notifier: TelegramNotifier | None = None,
        broadcaster: WebSocketBroadcaster | None = None,
        session_factory: async_sessionmaker[AsyncSession] | None = None,
    ) -> None:
        self.settings = settings
        self.adapter = adapter
        self.rag_service = rag_service
        self.surveillance = surveillance
        self.outcome_tracker = outcome_tracker
        self.notifier = notifier
        self.broadcaster = broadcaster
        self.session_factory = session_factory
        self._sector_map: dict[str, str] = {}
        self.latest_signals: dict[str, SwingSignalEvaluation] = {}
        self.signal_history: deque[SwingSignalEvaluation] = deque(maxlen=100)

    async def _get_sector(self, symbol: str) -> str:
        if symbol in self._sector_map:
            return self._sector_map[symbol]
        if self.session_factory is not None:
            async with self.session_factory() as session:
                if hasattr(session, "get"):
                    row = await session.get(CompanyFundamental, symbol)
                    if row is not None and row.sector:
                        self._sector_map[symbol] = row.sector
                        return row.sector
        return "UNKNOWN"

    async def _load_symbol_candles(
        self,
        symbol: str,
        timeframe: Literal["ONE_HOUR", "ONE_DAY"],
        *,
        days: int,
        limit: int,
    ) -> list[Candle]:
        to_dt = datetime.now(UTC)
        from_dt = to_dt - timedelta(days=days)
        try:
            candles = await self.adapter.get_historical_candles(symbol, timeframe, from_dt, to_dt)
            if candles and self.session_factory is not None:
                async with self.session_factory() as session:
                    if hasattr(session, "execute"):
                        await upsert_candles(session, candles)
            if candles:
                return candles
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Swing broker candle fetch failed for %s (%s); "
                "loading persisted TimescaleDB candles: %s",
                symbol,
                timeframe,
                exc,
            )

        if self.session_factory is not None:
            async with self.session_factory() as session:
                if hasattr(session, "execute"):
                    return await load_candles(session, symbol, timeframe, limit=limit)
        return []

    async def evaluate_symbol(
        self,
        symbol: str,
        *,
        daily_candles_override: list[Candle] | None = None,
        hourly_candles_override: list[Candle] | None = None,
        regime_override: MarketRegimeSnapshot | None = None,
    ) -> SwingSignalEvaluation:
        """Evaluate 1H/Daily setup, check RAG red flags, size with ATR(14), and alert."""
        daily = (
            daily_candles_override
            if daily_candles_override is not None
            else await self._load_symbol_candles(symbol, "ONE_DAY", days=365, limit=365)
        )
        hourly = (
            hourly_candles_override
            if hourly_candles_override is not None
            else await self._load_symbol_candles(symbol, "ONE_HOUR", days=45, limit=300)
        )

        sector = await self._get_sector(symbol)
        scorecard = await self.rag_service.get_latest_scorecard(symbol)
        red_flag = bool(scorecard and scorecard.red_flag_detected)

        if not daily:
            ev = SwingSignalEvaluation(
                symbol=symbol,
                sector=sector,
                setup_type="NO_SETUP",
                candle_timestamp=None,
                ltp=None,
                confluence_score=0.0,
                rag_scorecard=scorecard,
                red_flag_detected=red_flag,
                status="NO_SETUP",
                summary=f"No live or persisted Daily candle data available for {symbol} yet.",
            )
            self.latest_signals[symbol] = ev
            return ev

        setup_type, score, metrics = detect_swing_setup(daily, hourly)
        latest_bar = daily[-1]
        ltp = latest_bar.close
        atr14 = float(metrics.get("atr14") or calculate_atr14(daily))

        if setup_type == "NO_SETUP":
            ev = SwingSignalEvaluation(
                symbol=symbol,
                sector=sector,
                setup_type="NO_SETUP",
                candle_timestamp=latest_bar.timestamp,
                ltp=round(ltp, 2),
                confluence_score=score,
                ema20=metrics.get("ema20"),
                ema50=metrics.get("ema50"),
                ema200=metrics.get("ema200"),
                atr14=atr14,
                atr_compression_ratio=metrics.get("atr_compression_ratio"),
                rag_scorecard=scorecard,
                red_flag_detected=red_flag,
                status="NO_SETUP",
                summary=f"No daily pullback or low-ATR breakout detected on {symbol}.",
            )
            self.latest_signals[symbol] = ev
            return ev

        trade_plan = calculate_trade_plan(
            symbol=symbol,
            ltp=ltp,
            atr14=atr14,
            direction="LONG",
            capital_inr=self.settings.account_capital_inr,
            risk_per_trade_pct=self.settings.risk_per_trade_pct,
        )
        depth_check: DepthCheckResult | None = None
        try:
            depth_snapshot = await self.adapter.get_market_depth(symbol)
            depth_check = evaluate_depth_safety(
                depth_snapshot,
                suggested_qty=trade_plan.suggested_qty,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("Swing market depth check failed for %s: %s", symbol, exc)
            depth_check = DepthCheckResult(
                symbol=symbol,
                passed=False,
                action="SUPPRESS",
                spread_pct=0.0,
                upper_circuit_distance_pct=0.0,
                lower_circuit_distance_pct=0.0,
                top5_buy_qty=0,
                top5_sell_qty=0,
                reasons=[f"Snap Quote depth unavailable: {exc}"],
            )
        regime = regime_override or await evaluate_live_regime(
            self.adapter,
            session_factory=self.session_factory,
        )

        suppression_reasons: list[str] = []
        status: Literal["ALERT_SENT", "SUPPRESSED_RED_FLAG", "SUPPRESSED", "NO_SETUP"]

        if red_flag:
            reason = (
                "RAG Red-Flag Gate: Auditor/Governance red flag detected in annual report "
                "(bullish swing alert suppressed)"
            )
            suppression_reasons.append(reason)

        is_blacklisted, surv_cats = self.surveillance.is_blacklisted(symbol)
        if is_blacklisted:
            suppression_reasons.append(f"Surveillance Blacklist ({'/'.join(surv_cats)})")

        if not depth_check.passed:
            suppression_reasons.extend(depth_check.reasons)

        alert_id: int | None = None
        if red_flag:
            status = "SUPPRESSED_RED_FLAG"
            logger.warning(
                "Swing setup suppressed by RAG governance red-flag gate",
                extra={
                    "event": "filter_suppression",
                    "strategy": "SWING",
                    "symbol": symbol,
                    "score": round(score, 2),
                    "reasons": suppression_reasons,
                },
            )
        elif suppression_reasons:
            status = "SUPPRESSED"
            logger.info(
                "Swing setup suppressed by deterministic safety filters",
                extra={
                    "event": "filter_suppression",
                    "strategy": "SWING",
                    "symbol": symbol,
                    "score": round(score, 2),
                    "reasons": suppression_reasons,
                },
            )
        else:
            status = "ALERT_SENT"
            rag_summary = (
                f"RAG Quality {scorecard.overall_quality_score:.1f}/10 · Clean Audit"
                if scorecard
                else None
            )
            if self.notifier is not None:
                delivery = await self.notifier.send_trade_setup_card(
                    TradeSetupCardData(
                        strategy="SWING",
                        symbol=symbol,
                        direction="LONG",
                        confluence_score=score,
                        regime=regime.regime,
                        pillars={
                            "1. Setup": setup_type,
                            "2. EMA 20/50/200": (
                                f"{metrics.get('ema20')}/{metrics.get('ema50')}/{metrics.get('ema200')}"
                            ),
                            "3. Daily ATR(14)": f"Rs {atr14:.2f}",
                            "4. RAG Audit": rag_summary or "Not Audited Yet",
                        },
                        catalyst_summary=rag_summary,
                        liquidity_status=depth_check.summary_label,
                        entry_zone_low=trade_plan.entry_zone_low,
                        entry_zone_high=trade_plan.entry_zone_high,
                        stop_loss=trade_plan.stop_loss,
                        target_price=trade_plan.target_price,
                        suggested_qty=trade_plan.suggested_qty,
                        risk_inr=trade_plan.risk_inr,
                    ),
                    now_utc=latest_bar.timestamp,
                )
                alert_id = delivery.alert_id
                if delivery.status == "SUPPRESSED_COOLDOWN":
                    status = "SUPPRESSED"
                    suppression_reasons.append("Per-ticker 24h swing Telegram cooldown active")

        avg_daily_vol = (
            sum(c.volume for c in daily[-21:-1]) / max(1, len(daily[-21:-1]))
            if len(daily) > 1
            else 0.0
        )
        computed_rvol = round(daily[-1].volume / avg_daily_vol, 2) if avg_daily_vol > 0 else 0.0
        computed_5d_ret = (
            round(((daily[-1].close - daily[-6].close) / daily[-6].close) * 100.0, 2)
            if len(daily) >= 6 and daily[-6].close > 0
            else 0.0
        )
        features_snapshot = {
            "rsi14": metrics.get("rsi14"),
            "rvol": computed_rvol,
            "atr14": atr14,
            "regime": regime.regime,
            "india_vix": regime.india_vix,
            "ist_hour": 15,
            "ist_minute": 45,
            "news_materiality": 0,
            "spread_pct": depth_check.spread_pct,
            "return_5d_pct": computed_5d_ret,
        }
        if status == "ALERT_SENT":
            await self.outcome_tracker.record_signal(
                alert_id=alert_id or 0,
                symbol=symbol,
                strategy_type="SWING",
                direction="LONG",
                entry_price=ltp,
                stop_loss=trade_plan.stop_loss,
                target_price=trade_plan.target_price,
                features_snapshot=features_snapshot,
                created_at=latest_bar.timestamp,
            )

        ev = SwingSignalEvaluation(
            symbol=symbol,
            sector=sector,
            setup_type=setup_type,
            candle_timestamp=latest_bar.timestamp,
            ltp=round(ltp, 2),
            confluence_score=score,
            ema20=metrics.get("ema20"),
            ema50=metrics.get("ema50"),
            ema200=metrics.get("ema200"),
            atr14=atr14,
            atr_compression_ratio=metrics.get("atr_compression_ratio"),
            rag_scorecard=scorecard,
            red_flag_detected=red_flag,
            depth_check=depth_check,
            trade_plan=trade_plan,
            status=status,
            suppression_reasons=suppression_reasons,
            alert_id=alert_id,
            summary=(
                f"{setup_type} on {symbol} (Score {score:.1f}/100)"
                + (" · SUPPRESSED: Annual Report Red Flag" if red_flag else "")
            ),
        )
        self.latest_signals[symbol] = ev
        self.signal_history.appendleft(ev)

        if self.broadcaster is not None:
            await self.broadcaster.broadcast_json(
                {"type": "swing_signal", "data": ev.model_dump(mode="json")}
            )
        return ev

    async def scan_watchlist(self, symbols: list[str]) -> list[SwingSignalEvaluation]:
        results: list[SwingSignalEvaluation] = []
        for sym in symbols:
            if sym in {"NIFTY", "INDIAVIX", "BANKNIFTY"}:
                continue
            results.append(await self.evaluate_symbol(sym))
        return results

    async def get_chart_bundle(
        self,
        symbol: str,
        *,
        timeframe: Literal["ONE_HOUR", "ONE_DAY"] = "ONE_DAY",
        limit: int = 240,
    ) -> SwingChartBundle:
        days = 365 if timeframe == "ONE_DAY" else 45
        candles = await self._load_symbol_candles(
            symbol, timeframe, days=days, limit=max(limit, 240)
        )
        bars = compute_swing_overlays(candles, limit=limit)
        scorecard = await self.rag_service.get_latest_scorecard(symbol)
        return SwingChartBundle(
            symbol=symbol,
            timeframe=timeframe,
            bars=bars,
            scorecard=scorecard,
            latest_signal=self.latest_signals.get(symbol),
        )
