"""Deterministic Intraday 4-Pillar Analyzer (5m/30m, 09:25 AM - 02:30 PM IST).

Evaluates strictly on completed candle closes (zero mid-candle repainting).
All technicals, confluence scoring, safety gating, and ATR sizing run in pure Python.
"""

from __future__ import annotations

import logging
import time as time_mod
from collections import defaultdict, deque
from datetime import UTC, datetime, time, timedelta
from typing import Any, Literal
from zoneinfo import ZoneInfo

import pandas as pd
import pandas_ta_classic as ta
from pydantic import BaseModel, Field
from SmartApi.smartExceptions import DataException
from sqlalchemy import desc, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from backend.api.ws import WebSocketBroadcaster
from backend.backtest.lgbm_meta_labeler import MetaLabelScorer
from backend.shared.config import Settings
from backend.shared.db.models import CompanyFundamental, NewsEvent
from backend.shared.db.outcome_tracker import VirtualSignalOutcomeTracker
from backend.shared.filters import (
    DepthCheckResult,
    MarketRegimeSnapshot,
    SurveillanceRegistry,
    TradePlanResult,
    calculate_atr14,
    calculate_trade_plan,
    check_five_day_exhaustion,
    check_sector_overlap,
    evaluate_depth_safety,
    evaluate_event_calendar,
    evaluate_live_regime,
)
from backend.shared.filters.holidays import is_nse_trading_day
from backend.shared.filters.regime import candles_to_dataframe, compute_session_vwap_series
from backend.shared.market_data.base import Candle, MarketDataAdapter, ensure_utc
from backend.shared.market_data.persistence import load_candles, upsert_candles
from backend.shared.news_ai.service import InMemoryNewsStore
from backend.shared.notifications.telegram import TelegramNotifier, TradeSetupCardData

logger = logging.getLogger(__name__)
IST = ZoneInfo("Asia/Kolkata")
INTRADAY_START_IST = time(9, 25)
INTRADAY_END_IST = time(14, 30)
THIRTY_MINUTE_LOOKBACK_DAYS = 35
CHART_REST_CACHE_TTL_SECONDS = 60.0


class PillarScoreBreakdown(BaseModel):
    """Deterministic score breakdown across the 4 intraday pillars (max 25 pts each)."""

    trend_30m_score: float
    trend_30m_detail: str
    vwap_orh_score: float
    vwap_orh_detail: str
    rsi_momentum_score: float
    rsi_momentum_detail: str
    rvol_catalyst_score: float
    rvol_catalyst_detail: str
    exhaustion_penalty: float = 0.0
    total_score: float


class IntradaySignalEvaluation(BaseModel):
    """Complete deterministic intraday setup evaluation & safety-gate decision."""

    symbol: str
    sector: str
    direction: Literal["LONG", "SHORT"]
    candle_timestamp: datetime
    ltp: float
    confluence_score: float
    threshold: float = 75.0
    pillars: PillarScoreBreakdown
    regime: MarketRegimeSnapshot
    depth_check: DepthCheckResult | None = None
    trade_plan: TradePlanResult | None = None
    surveillance_flags: list[str] = Field(default_factory=list)
    calendar_tag: str | None = None
    sector_overlap_warning: str | None = None
    exhaustion_warning: str | None = None
    catalyst_summary: str | None = None
    news_materiality_score: int | None = None
    status: Literal["ALERT_SENT", "SUPPRESSED", "BELOW_THRESHOLD"]
    suppression_reasons: list[str] = Field(default_factory=list)
    alert_id: int | None = None
    features_snapshot: dict[str, Any] = Field(default_factory=dict)


class IndicatorOverlayPoint(BaseModel):
    """Single timestamped bar + deterministic indicator overlay for lightweight-charts."""

    timestamp: int  # Unix epoch seconds
    open: float
    high: float
    low: float
    close: float
    volume: int
    ema20: float | None = None
    ema50: float | None = None
    vwap: float | None = None
    rsi14: float | None = None
    orh: float | None = None
    orl: float | None = None


class IntradayChartBundle(BaseModel):
    """OHLCV + indicator overlay payload returned to the React Intraday Charts page."""

    symbol: str
    timeframe: Literal["FIVE_MINUTE", "THIRTY_MINUTE"]
    orh: float | None = None
    orl: float | None = None
    bars: list[IndicatorOverlayPoint]
    latest_signal: IntradaySignalEvaluation | None = None


def is_intraday_signal_window(ts_utc: datetime) -> bool:
    """Return True if timestamp falls inside 09:25 AM - 02:30 PM IST on an NSE trading day."""
    target = ensure_utc(ts_utc)
    if not is_nse_trading_day(target):
        return False
    ts_ist = target.astimezone(IST)
    return INTRADAY_START_IST <= ts_ist.time() <= INTRADAY_END_IST


def detect_rsi_divergence(
    close_series: pd.Series,
    rsi_series: pd.Series,
    *,
    lookback: int = 24,
) -> Literal["BULLISH", "BEARISH", "NONE"]:
    """Detect programmatic RSI divergence between two recent price pivots."""
    if len(close_series) < lookback or len(rsi_series) < lookback:
        return "NONE"

    closes = close_series.iloc[-lookback:].reset_index(drop=True)
    rsis = rsi_series.iloc[-lookback:].reset_index(drop=True)
    if closes.isna().any() or rsis.isna().any():
        return "NONE"

    half = lookback // 2
    p1_low_idx = int(closes.iloc[:half].idxmin())
    p2_low_idx = int(closes.iloc[half:].idxmin())
    p1_low, p2_low = float(closes.iloc[p1_low_idx]), float(closes.iloc[p2_low_idx])
    r1_low, r2_low = float(rsis.iloc[p1_low_idx]), float(rsis.iloc[p2_low_idx])

    if p2_low <= p1_low * 1.001 and r2_low > r1_low + 3.0:
        return "BULLISH"

    p1_high_idx = int(closes.iloc[:half].idxmax())
    p2_high_idx = int(closes.iloc[half:].idxmax())
    p1_high, p2_high = float(closes.iloc[p1_high_idx]), float(closes.iloc[p2_high_idx])
    r1_high, r2_high = float(rsis.iloc[p1_high_idx]), float(rsis.iloc[p2_high_idx])

    if p2_high >= p1_high * 0.999 and r2_high < r1_high - 3.0:
        return "BEARISH"

    return "NONE"


def _compute_15m_opening_range(df_5m: pd.DataFrame) -> tuple[float | None, float | None]:
    if df_5m.empty:
        return None, None
    latest_date = df_5m["ist_date"].iloc[-1]
    session_bars = df_5m[df_5m["ist_date"] == latest_date].copy()
    if session_bars.empty:
        return None, None
    session_times = session_bars["timestamp"].dt.tz_convert(IST).dt.time
    or_bars = session_bars[(session_times >= time(9, 15)) & (session_times < time(9, 30))]
    if or_bars.empty:
        # Off-hours synthetic fallback: first 3 bars of the latest session date
        or_bars = session_bars.iloc[:3]
    if or_bars.empty:
        return None, None
    return round(float(or_bars["high"].max()), 2), round(float(or_bars["low"].min()), 2)


def compute_intraday_overlays(
    candles_5m: list[Candle],
    *,
    limit: int = 120,
) -> tuple[list[IndicatorOverlayPoint], float | None, float | None]:
    """Compute EMA 20/50, session VWAP, RSI(14), and 15m ORH/ORL for chart rendering."""
    if not candles_5m:
        return [], None, None

    df = candles_to_dataframe(candles_5m)
    ema20 = ta.ema(df["close"], length=20) if len(df) >= 20 else None
    ema50 = ta.ema(df["close"], length=50) if len(df) >= 50 else None
    vwap = compute_session_vwap_series(df)
    rsi14 = ta.rsi(df["close"], length=14) if len(df) >= 15 else None
    orh, orl = _compute_15m_opening_range(df)

    start_idx = max(0, len(df) - limit)
    points: list[IndicatorOverlayPoint] = []
    for idx in range(start_idx, len(df)):
        row = df.iloc[idx]
        points.append(
            IndicatorOverlayPoint(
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
                vwap=(
                    round(float(vwap.iloc[idx]), 2)
                    if not vwap.empty and pd.notna(vwap.iloc[idx])
                    else None
                ),
                rsi14=(
                    round(float(rsi14.iloc[idx]), 2)
                    if rsi14 is not None and pd.notna(rsi14.iloc[idx])
                    else None
                ),
                orh=orh,
                orl=orl,
            )
        )
    return points, orh, orl


def score_four_pillars(
    *,
    candles_5m: list[Candle],
    candles_30m: list[Candle],
    direction: Literal["LONG", "SHORT"],
    news_direction: str | None = None,
    news_materiality: int | None = None,
    exhaustion_penalty: float = 0.0,
) -> tuple[PillarScoreBreakdown, dict[str, Any]]:
    """Pure deterministic 4-pillar confluence calculation on closed 5m and 30m candles."""
    df_5m = candles_to_dataframe(candles_5m)
    df_30m = candles_to_dataframe(candles_30m) if candles_30m else df_5m

    close_5m = float(df_5m["close"].iloc[-1])

    # Pillar 1: 30m EMA 20 / EMA 50 trend alignment (max 25)
    ema20_30 = ta.ema(df_30m["close"], length=20) if len(df_30m) >= 20 else None
    ema50_30 = ta.ema(df_30m["close"], length=50) if len(df_30m) >= 50 else None
    e20 = (
        float(ema20_30.iloc[-1])
        if ema20_30 is not None and pd.notna(ema20_30.iloc[-1])
        else float(df_30m["close"].mean())
    )
    e50 = (
        float(ema50_30.iloc[-1])
        if ema50_30 is not None and pd.notna(ema50_30.iloc[-1])
        else float(df_30m["close"].mean())
    )
    c30 = float(df_30m["close"].iloc[-1])

    if direction == "LONG":
        if c30 > e20 > e50:
            p1_score = 25.0
            p1_detail = f"Bullish 30m stack (C {c30:.1f} > E20 {e20:.1f} > E50 {e50:.1f})"
        elif e20 > e50 or c30 > e20:
            p1_score = 12.0
            p1_detail = f"Partial bullish 30m trend (E20 {e20:.1f}, E50 {e50:.1f})"
        else:
            p1_score = 0.0
            p1_detail = f"Bearish 30m EMA stack (E20 {e20:.1f} <= E50 {e50:.1f})"
    else:
        if c30 < e20 < e50:
            p1_score = 25.0
            p1_detail = f"Bearish 30m stack (C {c30:.1f} < E20 {e20:.1f} < E50 {e50:.1f})"
        elif e20 < e50 or c30 < e20:
            p1_score = 12.0
            p1_detail = f"Partial bearish 30m trend (E20 {e20:.1f}, E50 {e50:.1f})"
        else:
            p1_score = 0.0
            p1_detail = f"Bullish 30m EMA stack (E20 {e20:.1f} >= E50 {e50:.1f})"

    # Pillar 2: Session VWAP & 15m Opening Range ORH/ORL (max 25)
    vwap_series = compute_session_vwap_series(df_5m)
    vwap_val = float(vwap_series.iloc[-1]) if not vwap_series.empty else close_5m
    orh, orl = _compute_15m_opening_range(df_5m)

    p2_score = 0.0
    if direction == "LONG":
        above_vwap = close_5m > vwap_val
        above_orh = orh is not None and close_5m > orh
        if above_vwap:
            p2_score += 12.0
        if above_orh:
            p2_score += 13.0
        p2_detail = (
            f"Close {close_5m:.1f} vs VWAP {vwap_val:.1f}, "
            f"15m ORH {orh if orh is not None else 'N/A'}"
        )
    else:
        below_vwap = close_5m < vwap_val
        below_orl = orl is not None and close_5m < orl
        if below_vwap:
            p2_score += 12.0
        if below_orl:
            p2_score += 13.0
        p2_detail = (
            f"Close {close_5m:.1f} vs VWAP {vwap_val:.1f}, "
            f"15m ORL {orl if orl is not None else 'N/A'}"
        )

    # Pillar 3: 5m RSI(14) + programmatic RSI divergence (max 25)
    rsi_series = ta.rsi(df_5m["close"], length=14) if len(df_5m) >= 15 else None
    rsi_val = (
        float(rsi_series.iloc[-1])
        if rsi_series is not None and pd.notna(rsi_series.iloc[-1])
        else 50.0
    )
    div = (
        detect_rsi_divergence(df_5m["close"], rsi_series)
        if rsi_series is not None
        else "NONE"
    )

    p3_score = 0.0
    if direction == "LONG":
        if 52.0 <= rsi_val <= 72.0:
            p3_score += 18.0
        elif 45.0 <= rsi_val < 52.0:
            p3_score += 10.0
        elif rsi_val > 72.0:
            p3_score += 8.0
        if div == "BULLISH":
            p3_score = min(25.0, p3_score + 12.0)
        p3_detail = f"RSI(14)={rsi_val:.1f}, divergence={div}"
    else:
        if 28.0 <= rsi_val <= 48.0:
            p3_score += 18.0
        elif 48.0 < rsi_val <= 55.0:
            p3_score += 10.0
        elif rsi_val < 28.0:
            p3_score += 8.0
        if div == "BEARISH":
            p3_score = min(25.0, p3_score + 12.0)
        p3_detail = f"RSI(14)={rsi_val:.1f}, divergence={div}"

    # Pillar 4: Relative Volume (RVOL > 1.8x) + Qwen3 8B news catalyst (max 25)
    latest_vol = float(df_5m["volume"].iloc[-1])
    hist_vols = df_5m["volume"].iloc[-21:-1]
    hist_pos = hist_vols[hist_vols > 0]
    avg_vol = float(hist_pos.mean()) if not hist_pos.empty else max(latest_vol, 1.0)
    rvol = round(latest_vol / avg_vol, 2) if avg_vol > 0 else 1.0

    p4_score = 0.0
    if rvol >= 1.8:
        p4_score += 18.0
    elif rvol >= 1.4:
        p4_score += 12.0
    elif rvol >= 1.1:
        p4_score += 6.0

    catalyst_aligned = (
        news_materiality is not None
        and news_materiality >= 6
        and (
            (direction == "LONG" and news_direction == "BULLISH")
            or (direction == "SHORT" and news_direction == "BEARISH")
        )
    )
    if catalyst_aligned:
        p4_score = min(25.0, p4_score + 7.0)

    p4_detail = (
        f"RVOL={rvol:.2f}x"
        + (
            f" + Qwen3 catalyst ({news_materiality}/10)"
            if catalyst_aligned
            else ""
        )
    )

    raw_total = p1_score + p2_score + p3_score + p4_score - exhaustion_penalty
    total_score = round(max(0.0, min(100.0, raw_total)), 2)

    breakdown = PillarScoreBreakdown(
        trend_30m_score=p1_score,
        trend_30m_detail=p1_detail,
        vwap_orh_score=p2_score,
        vwap_orh_detail=p2_detail,
        rsi_momentum_score=p3_score,
        rsi_momentum_detail=p3_detail,
        rvol_catalyst_score=p4_score,
        rvol_catalyst_detail=p4_detail,
        exhaustion_penalty=exhaustion_penalty,
        total_score=total_score,
    )
    features = {
        "ema20_30m": round(e20, 2),
        "ema50_30m": round(e50, 2),
        "vwap": round(vwap_val, 2),
        "orh": orh,
        "orl": orl,
        "rsi14": round(rsi_val, 2),
        "rsi_divergence": div,
        "rvol": rvol,
    }
    return breakdown, features


class IntradayFourPillarAnalyzer:
    """Closed-candle Intraday 4-Pillar Analyzer with full safety-filter orchestration."""

    def __init__(
        self,
        *,
        settings: Settings,
        adapter: MarketDataAdapter,
        surveillance: SurveillanceRegistry,
        outcome_tracker: VirtualSignalOutcomeTracker,
        notifier: TelegramNotifier | None = None,
        broadcaster: WebSocketBroadcaster | None = None,
        session_factory: async_sessionmaker[AsyncSession] | None = None,
        news_memory_store: InMemoryNewsStore | None = None,
        meta_scorer: MetaLabelScorer | None = None,
        score_threshold: float = 75.0,
        bypass_time_window: bool = False,
        bars_5m_maxlen: int = 200,
        bars_1d_ttl_seconds: float = 1800.0,
        chart_rest_ttl_seconds: float = CHART_REST_CACHE_TTL_SECONDS,
    ) -> None:
        self.settings = settings
        self.adapter = adapter
        self.surveillance = surveillance
        self.outcome_tracker = outcome_tracker
        self.notifier = notifier
        self.broadcaster = broadcaster
        self.session_factory = session_factory
        self.news_memory_store = news_memory_store
        self.meta_scorer = meta_scorer
        self.score_threshold = score_threshold
        self.bypass_time_window = bypass_time_window
        self._bars_5m_maxlen = max(100, int(bars_5m_maxlen))
        self._bars_1d_ttl_seconds = max(0.0, float(bars_1d_ttl_seconds))
        self._chart_rest_ttl_seconds = max(0.0, float(chart_rest_ttl_seconds))

        # Rolling in-memory closed candle caches keyed by (symbol, timeframe)
        self._candles: dict[tuple[str, str], deque[Candle]] = defaultdict(
            lambda: deque(maxlen=self._bars_5m_maxlen)
        )
        self._bars_5m_fetched: set[str] = set()
        self._bars_30m_fetched: set[str] = set()
        self._bars_1d_fetched_at: dict[str, float] = {}
        self._chart_rest_fetched_at: dict[tuple[str, str], float] = {}
        self._last_rest_fetch: dict[tuple[str, str], float] = {}
        self._last_evaluated_candle_ts: dict[str, datetime] = {}
        self._inflight_candle_ts: dict[str, datetime] = {}
        self._sector_map: dict[str, str] = {}
        self._alerted_sectors_by_date: dict[str, dict[str, list[str]]] = defaultdict(
            lambda: defaultdict(list)
        )
        self.latest_regime: MarketRegimeSnapshot | None = None
        self.latest_signals: dict[str, IntradaySignalEvaluation] = {}
        self.evaluation_history: deque[IntradaySignalEvaluation] = deque(maxlen=200)

    def _should_fetch_rest(
        self,
        symbol: str,
        timeframe: str,
        cached_count: int,
        min_bars: int,
        cooldown_seconds: float,
        latest_bar_ts: datetime | None = None,
        max_db_age_seconds: float | None = None,
        reference_ts: datetime | None = None,
    ) -> bool:
        if cached_count >= min_bars:
            if hasattr(self.adapter, "is_rate_limited") and self.adapter.is_rate_limited():
                return False
            if latest_bar_ts is not None and max_db_age_seconds is not None:
                ts_utc = (
                    latest_bar_ts.replace(tzinfo=UTC)
                    if latest_bar_ts.tzinfo is None
                    else latest_bar_ts.astimezone(UTC)
                )
                ref_utc = (
                    datetime.now(UTC)
                    if reference_ts is None
                    else (
                        reference_ts.replace(tzinfo=UTC)
                        if reference_ts.tzinfo is None
                        else reference_ts.astimezone(UTC)
                    )
                )
                age_seconds = (ref_utc - ts_utc).total_seconds()
                if age_seconds <= max_db_age_seconds:
                    return False
            last_ts = self._last_rest_fetch.get((symbol, timeframe), 0.0)
            if (time_mod.monotonic() - last_ts) < cooldown_seconds:
                return False
        return True

    def _buffer_candles(self, candles: list[Candle]) -> None:
        grouped: dict[tuple[str, str], dict[datetime, Candle]] = {}
        for candle in candles:
            key = (candle.symbol, candle.timeframe)
            if key not in grouped:
                existing = self._candles[key]
                grouped[key] = {ensure_utc(c.timestamp): c for c in existing}
            ts = ensure_utc(candle.timestamp)
            grouped[key][ts] = candle.model_copy(update={"timestamp": ts})

        for key, by_ts in grouped.items():
            cap = self._bars_5m_maxlen if key[1] == "FIVE_MINUTE" else 400
            ordered = [by_ts[ts] for ts in sorted(by_ts)][-cap:]
            self._candles[key] = deque(ordered, maxlen=cap)

    async def preload_warmup_candles(self, symbols: list[str]) -> int:
        """Preload warm-up candles prior to 09:15 IST open without failing on rate limits."""
        to_dt = datetime.now(UTC)
        total = 0
        for sym in symbols:
            try:
                bars_5m = await self.adapter.get_historical_candles(
                    sym, "FIVE_MINUTE", to_dt - timedelta(days=10), to_dt
                )
                bars_30m = await self.adapter.get_historical_candles(
                    sym,
                    "THIRTY_MINUTE",
                    to_dt - timedelta(days=THIRTY_MINUTE_LOOKBACK_DAYS),
                    to_dt,
                )
                bars_1d = await self.adapter.get_historical_candles(
                    sym, "ONE_DAY", to_dt - timedelta(days=15), to_dt
                )
            except DataException as exc:
                logger.warning(
                    "SmartAPI DataException during warmup preload for %s; skipping: %s",
                    sym,
                    exc,
                    extra={"event": "warmup_rate_limited", "symbol": sym},
                )
                continue
            self._buffer_candles(bars_5m)
            self._buffer_candles(bars_30m)
            self._buffer_candles(bars_1d)
            if self.session_factory is not None:
                async with self.session_factory() as session:
                    if hasattr(session, "execute"):
                        await upsert_candles(session, [*bars_5m, *bars_30m, *bars_1d])
            self._bars_5m_fetched.add(sym)
            self._bars_30m_fetched.add(sym)
            self._bars_1d_fetched_at[sym] = time_mod.monotonic()
            total += len(bars_5m) + len(bars_30m)
        return total

    async def refresh_regime(self) -> MarketRegimeSnapshot:
        """Compute deterministic Market Regime from Nifty 50 (99926000) & India VIX (99926017)."""
        self.latest_regime = await evaluate_live_regime(
            self.adapter,
            session_factory=self.session_factory,
        )
        if self.broadcaster is not None:
            await self.broadcaster.broadcast_json(
                {"type": "regime", "data": self.latest_regime.model_dump(mode="json")}
            )
        return self.latest_regime

    async def _get_symbol_sector(self, symbol: str) -> str:
        if symbol in self._sector_map:
            return self._sector_map[symbol]
        if self.session_factory is not None:
            async with self.session_factory() as session:
                row = await session.get(CompanyFundamental, symbol)
                if row is not None:
                    self._sector_map[symbol] = row.sector
                    return row.sector
        return "UNKNOWN"

    async def _get_latest_news_context(
        self, symbol: str, as_of_utc: datetime
    ) -> tuple[str | None, int | None, str | None]:
        cutoff = ensure_utc(as_of_utc) - timedelta(hours=24)
        if self.session_factory is not None:
            async with self.session_factory() as session:
                stmt = (
                    select(NewsEvent)
                    .where(
                        NewsEvent.symbol == symbol,
                        NewsEvent.published_at >= cutoff,
                        NewsEvent.materiality_score.is_not(None),
                    )
                    .order_by(desc(NewsEvent.published_at))
                    .limit(1)
                )
                row = (await session.execute(stmt)).scalar_one_or_none()
                if row is not None:
                    return row.intent_direction, row.materiality_score, row.summary

        if self.news_memory_store is not None:
            for ev in self.news_memory_store.events:
                if (
                    ev.symbol == symbol
                    and ensure_utc(ev.published_at) >= cutoff
                    and ev.materiality_score is not None
                ):
                    return ev.intent_direction, ev.materiality_score, ev.summary

        return None, None, None

    async def on_candle_closed(self, candle: Candle) -> IntradaySignalEvaluation | None:
        """Handle a completed candle close from CandleAggregator (zero mid-candle repainting)."""
        try:
            self._buffer_candles([candle])

            # First evaluate open virtual signal outcomes against completed bar.
            if candle.timeframe == "FIVE_MINUTE":
                await self.outcome_tracker.evaluate_candle(candle)

            # Ignore index spot feeds or non-5m bars for stock trade signal generation.
            if candle.symbol in {"NIFTY", "INDIAVIX", "BANKNIFTY"}:
                return None
            if candle.timeframe != "FIVE_MINUTE":
                return None

            if not self.bypass_time_window and not is_intraday_signal_window(candle.timestamp):
                return None

            candle_ts = (
                candle.timestamp.replace(tzinfo=UTC)
                if candle.timestamp.tzinfo is None
                else candle.timestamp.astimezone(UTC)
            )
            last_ts = self._last_evaluated_candle_ts.get(candle.symbol)
            if last_ts is not None and candle_ts <= last_ts:
                logger.info(
                    "Skipping duplicate closed-candle evaluation for %s at %s",
                    candle.symbol,
                    candle_ts.isoformat(),
                    extra={
                        "event": "intraday_duplicate_candle_skipped",
                        "symbol": candle.symbol,
                    },
                )
                return None
            if self._inflight_candle_ts.get(candle.symbol) == candle_ts:
                return None
            self._inflight_candle_ts[candle.symbol] = candle_ts
            try:
                result = await self.evaluate_symbol(
                    candle.symbol, candle_timestamp=candle.timestamp
                )
                if result is not None:
                    self._last_evaluated_candle_ts[candle.symbol] = candle_ts
                return result
            finally:
                if self._inflight_candle_ts.get(candle.symbol) == candle_ts:
                    self._inflight_candle_ts.pop(candle.symbol, None)
        except DataException as exc:
            logger.warning(
                "SmartAPI DataException on %s candle close for %s; skipping: %s",
                candle.timeframe,
                candle.symbol,
                exc,
                extra={
                    "event": "intraday_candle_rate_limited",
                    "symbol": candle.symbol,
                    "timeframe": candle.timeframe,
                },
            )
            return None

    async def evaluate_symbol(
        self,
        symbol: str,
        *,
        candle_timestamp: datetime | None = None,
        regime_override: MarketRegimeSnapshot | None = None,
        bars_5m_override: list[Candle] | None = None,
        bars_30m_override: list[Candle] | None = None,
        bars_1d_override: list[Candle] | None = None,
        persist_state: bool = True,
    ) -> IntradaySignalEvaluation | None:
        """Run full deterministic 4-pillar scoring + safety gate chain for one symbol."""
        try:
            return await self._evaluate_symbol_impl(
                symbol,
                candle_timestamp=candle_timestamp,
                regime_override=regime_override,
                bars_5m_override=bars_5m_override,
                bars_30m_override=bars_30m_override,
                bars_1d_override=bars_1d_override,
                persist_state=persist_state,
            )
        except (DataException, RuntimeError, OSError, KeyError) as exc:
            logger.warning(
                "Skipping intraday evaluation for %s due to SmartAPI %s: %s",
                symbol,
                type(exc).__name__,
                exc,
                extra={"event": "intraday_eval_degraded", "symbol": symbol},
            )
            return None

    async def _evaluate_symbol_impl(
        self,
        symbol: str,
        *,
        candle_timestamp: datetime | None = None,
        regime_override: MarketRegimeSnapshot | None = None,
        bars_5m_override: list[Candle] | None = None,
        bars_30m_override: list[Candle] | None = None,
        bars_1d_override: list[Candle] | None = None,
        persist_state: bool = True,
    ) -> IntradaySignalEvaluation | None:
        if bars_5m_override is not None:
            bars_5m = list(bars_5m_override)
        else:
            mem_5m = list(self._candles[(symbol, "FIVE_MINUTE")])
            db_5m: list[Candle] = []
            if persist_state and self.session_factory is not None:
                async with self.session_factory() as session:
                    if hasattr(session, "execute"):
                        db_5m = await load_candles(session, symbol, "FIVE_MINUTE", limit=200)
            if db_5m:
                self._buffer_candles(db_5m)
                self._buffer_candles(mem_5m)
            bars_5m = list(self._candles[(symbol, "FIVE_MINUTE")])
            if persist_state and self._should_fetch_rest(
                symbol,
                "FIVE_MINUTE",
                len(bars_5m),
                min_bars=40,
                cooldown_seconds=600.0,
                latest_bar_ts=(bars_5m[-1].timestamp if bars_5m else None),
                max_db_age_seconds=86400.0,
                reference_ts=candle_timestamp,
            ):
                to_dt = ensure_utc(candle_timestamp or datetime.now(UTC))
                try:
                    fetched_5m = await self.adapter.get_historical_candles(
                        symbol, "FIVE_MINUTE", to_dt - timedelta(days=10), to_dt
                    )
                    self._last_rest_fetch[(symbol, "FIVE_MINUTE")] = time_mod.monotonic()
                    if fetched_5m and self.session_factory is not None:
                        async with self.session_factory() as session:
                            if hasattr(session, "execute"):
                                await upsert_candles(session, fetched_5m)
                    if fetched_5m:
                        # Buffer fetched history first, then overlay live closed WS candles.
                        self._buffer_candles(fetched_5m)
                        self._buffer_candles(bars_5m)
                        self._bars_5m_fetched.add(symbol)
                except Exception as exc:  # noqa: BLE001
                    self._last_rest_fetch[(symbol, "FIVE_MINUTE")] = time_mod.monotonic()
                    logger.warning(
                        "Using cached TimescaleDB candles for %s %s after broker REST error: %s",
                        symbol,
                        "FIVE_MINUTE",
                        f"{type(exc).__name__}: {exc}",
                    )
                bars_5m = list(self._candles[(symbol, "FIVE_MINUTE")])

        if len(bars_5m) < 20:
            logger.warning(
                "Skipping %s evaluation: insufficient 5m candles (%d < 20)",
                symbol,
                len(bars_5m),
            )
            return None

        if bars_30m_override is not None:
            bars_30m = list(bars_30m_override)
        else:
            mem_30m = list(self._candles[(symbol, "THIRTY_MINUTE")])
            db_30m: list[Candle] = []
            if persist_state and self.session_factory is not None:
                async with self.session_factory() as session:
                    if hasattr(session, "execute"):
                        db_30m = await load_candles(session, symbol, "THIRTY_MINUTE", limit=400)
            if db_30m:
                self._buffer_candles(db_30m)
                self._buffer_candles(mem_30m)
            bars_30m = list(self._candles[(symbol, "THIRTY_MINUTE")])
            if persist_state and self._should_fetch_rest(
                symbol,
                "THIRTY_MINUTE",
                len(bars_30m),
                min_bars=55,
                cooldown_seconds=1800.0,
                latest_bar_ts=(bars_30m[-1].timestamp if bars_30m else None),
                max_db_age_seconds=86400.0,
                reference_ts=candle_timestamp,
            ):
                to_dt = ensure_utc(candle_timestamp or datetime.now(UTC))
                try:
                    fetched_30m = await self.adapter.get_historical_candles(
                        symbol,
                        "THIRTY_MINUTE",
                        to_dt - timedelta(days=THIRTY_MINUTE_LOOKBACK_DAYS),
                        to_dt,
                    )
                    self._last_rest_fetch[(symbol, "THIRTY_MINUTE")] = time_mod.monotonic()
                    if fetched_30m and self.session_factory is not None:
                        async with self.session_factory() as session:
                            if hasattr(session, "execute"):
                                await upsert_candles(session, fetched_30m)
                    if fetched_30m:
                        self._buffer_candles(fetched_30m)
                        self._buffer_candles(bars_30m)
                        self._bars_30m_fetched.add(symbol)
                except Exception as exc:  # noqa: BLE001
                    self._last_rest_fetch[(symbol, "THIRTY_MINUTE")] = time_mod.monotonic()
                    logger.warning(
                        "Using cached TimescaleDB candles for %s %s after broker REST error: %s",
                        symbol,
                        "THIRTY_MINUTE",
                        f"{type(exc).__name__}: {exc}",
                    )
                bars_30m = list(self._candles[(symbol, "THIRTY_MINUTE")])

            if len(bars_30m) < 55 and len(bars_5m) >= 6:
                df_5m = candles_to_dataframe(bars_5m)
                resampled = (
                    df_5m.set_index("timestamp")
                    .sort_index()
                    .resample("30min", origin="start_day", offset="15min")
                    .agg(
                        {
                            "open": "first",
                            "high": "max",
                            "low": "min",
                            "close": "last",
                            "volume": "sum",
                        }
                    )
                    .dropna(subset=["open", "high", "low", "close"])
                )
                symbol_token = bars_5m[-1].symbol_token
                bars_30m = [
                    Candle(
                        symbol=symbol,
                        symbol_token=symbol_token,
                        timeframe="THIRTY_MINUTE",
                        timestamp=ensure_utc(ts.to_pydatetime()),
                        open=float(row["open"]),
                        high=float(row["high"]),
                        low=float(row["low"]),
                        close=float(row["close"]),
                        volume=int(row["volume"]),
                    )
                    for ts, row in resampled.iterrows()
                ]

        if bars_1d_override is not None:
            bars_1d = list(bars_1d_override)
        elif not persist_state:
            bars_1d = list(self._candles[(symbol, "ONE_DAY")])
        else:
            mem_1d = list(self._candles[(symbol, "ONE_DAY")])
            db_1d: list[Candle] = []
            if self.session_factory is not None:
                async with self.session_factory() as session:
                    if hasattr(session, "execute"):
                        db_1d = await load_candles(session, symbol, "ONE_DAY", limit=200)
            if db_1d:
                self._buffer_candles(db_1d)
                self._buffer_candles(mem_1d)
            bars_1d = list(self._candles[(symbol, "ONE_DAY")])
            if self._should_fetch_rest(
                symbol,
                "ONE_DAY",
                len(bars_1d),
                min_bars=20,
                cooldown_seconds=3600.0,
                latest_bar_ts=(bars_1d[-1].timestamp if bars_1d else None),
                max_db_age_seconds=4 * 86400.0,
                reference_ts=candle_timestamp,
            ):
                to_dt = ensure_utc(candle_timestamp or datetime.now(UTC))
                try:
                    fetched_1d = await self.adapter.get_historical_candles(
                        symbol, "ONE_DAY", to_dt - timedelta(days=35), to_dt
                    )
                    now_mono = time_mod.monotonic()
                    self._last_rest_fetch[(symbol, "ONE_DAY")] = now_mono
                    self._bars_1d_fetched_at[symbol] = now_mono
                    if fetched_1d and self.session_factory is not None:
                        async with self.session_factory() as session:
                            if hasattr(session, "execute"):
                                await upsert_candles(session, fetched_1d)
                    if fetched_1d:
                        self._buffer_candles(fetched_1d)
                        self._buffer_candles(bars_1d)
                except Exception as exc:  # noqa: BLE001
                    now_mono = time_mod.monotonic()
                    self._last_rest_fetch[(symbol, "ONE_DAY")] = now_mono
                    self._bars_1d_fetched_at[symbol] = now_mono
                    logger.warning(
                        "Using cached TimescaleDB candles for %s %s after broker REST error: %s",
                        symbol,
                        "ONE_DAY",
                        f"{type(exc).__name__}: {exc}",
                    )
                bars_1d = list(self._candles[(symbol, "ONE_DAY")])

        latest_bar = bars_5m[-1]
        eval_ts = ensure_utc(candle_timestamp or latest_bar.timestamp)
        if regime_override is not None:
            regime = regime_override
        elif self.latest_regime is not None:
            regime = self.latest_regime
        elif persist_state:
            regime = await self.refresh_regime()
        else:
            regime = await evaluate_live_regime(self.adapter, session_factory=self.session_factory)
        sector = await self._get_symbol_sector(symbol)
        news_dir, news_mat, news_summary = await self._get_latest_news_context(symbol, eval_ts)

        exhaustion = check_five_day_exhaustion(symbol, bars_1d)

        long_pillars, long_feats = score_four_pillars(
            candles_5m=bars_5m,
            candles_30m=bars_30m,
            direction="LONG",
            news_direction=news_dir,
            news_materiality=news_mat,
            exhaustion_penalty=exhaustion.downgrade_points if news_mat else 0.0,
        )
        short_pillars, short_feats = score_four_pillars(
            candles_5m=bars_5m,
            candles_30m=bars_30m,
            direction="SHORT",
            news_direction=news_dir,
            news_materiality=news_mat,
            exhaustion_penalty=exhaustion.downgrade_points if news_mat else 0.0,
        )

        if long_pillars.total_score >= short_pillars.total_score:
            direction: Literal["LONG", "SHORT"] = "LONG"
            pillars = long_pillars
            feats = long_feats
        else:
            direction = "SHORT"
            pillars = short_pillars
            feats = short_feats

        ltp = latest_bar.close
        atr14 = calculate_atr14(bars_5m)
        trade_plan = calculate_trade_plan(
            symbol=symbol,
            ltp=ltp,
            atr14=atr14,
            direction=direction,
            capital_inr=self.settings.account_capital_inr,
            risk_per_trade_pct=self.settings.risk_per_trade_pct,
        )

        calendar_res = evaluate_event_calendar(eval_ts)
        is_blacklisted, surv_cats = self.surveillance.is_blacklisted(symbol)
        depth_snapshot = await self.adapter.get_market_depth(symbol)
        depth_check = evaluate_depth_safety(
            depth_snapshot,
            suggested_qty=trade_plan.suggested_qty,
        )

        ist_day_key = eval_ts.astimezone(IST).date().isoformat()
        sector_overlap_warning = check_sector_overlap(
            sector,
            self._alerted_sectors_by_date[ist_day_key],
            current_symbol=symbol,
        )

        suppression_reasons: list[str] = []
        if is_blacklisted:
            suppression_reasons.append(
                f"Surveillance Blacklist ({'/'.join(surv_cats)}) excludes intraday alerts"
            )
        if regime.suppress_breakouts:
            vix_txt = f"{regime.india_vix:.2f}" if regime.india_vix is not None else "N/A"
            suppression_reasons.append(
                f"Market Regime {regime.regime} (VIX {vix_txt}) suppresses breakouts"
            )
        if calendar_res.block_new_breakouts:
            suppression_reasons.append(
                f"High-impact calendar event gate: {calendar_res.tag}"
            )
        if not depth_check.passed:
            suppression_reasons.extend(depth_check.reasons)

        catalyst_summary: str | None = news_summary
        if catalyst_summary and exhaustion.warning:
            catalyst_summary = f"{catalyst_summary} · {exhaustion.warning}"
        if catalyst_summary and calendar_res.tag:
            catalyst_summary = f"{catalyst_summary} · Event: {calendar_res.tag}"

        features_snapshot = {
            **feats,
            "atr14": atr14,
            "regime": regime.regime,
            "india_vix": regime.india_vix,
            "ist_hour": eval_ts.astimezone(IST).hour,
            "ist_minute": eval_ts.astimezone(IST).minute,
            "news_materiality": news_mat or 0,
            "spread_pct": depth_check.spread_pct,
            "return_5d_pct": exhaustion.return_5d_pct,
        }

        if self.meta_scorer is not None:
            meta_decision = self.meta_scorer.score(features_snapshot)
            features_snapshot["meta_mode"] = meta_decision.mode
            if meta_decision.win_probability is not None:
                features_snapshot["meta_win_prob"] = meta_decision.win_probability
            if not meta_decision.allow_alert:
                suppression_reasons.append(meta_decision.reason)

        status: Literal["ALERT_SENT", "SUPPRESSED", "BELOW_THRESHOLD"]
        alert_id: int | None = None

        if pillars.total_score < self.score_threshold:
            status = "BELOW_THRESHOLD"
        elif suppression_reasons:
            status = "SUPPRESSED"
            logger.info(
                "Intraday setup suppressed by deterministic safety filters",
                extra={
                    "event": "filter_suppression",
                    "strategy": "INTRADAY",
                    "symbol": symbol,
                    "score": round(pillars.total_score, 2),
                    "reasons": suppression_reasons,
                },
            )
        else:
            status = "ALERT_SENT"
            regime_label = (
                f"{regime.regime} ({regime.warning_badge})"
                if regime.warning_badge
                else regime.regime
            )
            if persist_state and self.notifier is not None:
                delivery = await self.notifier.send_trade_setup_card(
                    TradeSetupCardData(
                        strategy="INTRADAY",
                        symbol=symbol,
                        direction=direction,
                        confluence_score=pillars.total_score,
                        regime=regime_label,
                        pillars={
                            "1. 30m EMA 20/50": pillars.trend_30m_detail,
                            "2. VWAP & 15m ORH/ORL": pillars.vwap_orh_detail,
                            "3. 5m RSI & Div": pillars.rsi_momentum_detail,
                            "4. RVOL & Catalyst": pillars.rvol_catalyst_detail,
                        },
                        catalyst_summary=catalyst_summary,
                        liquidity_status=depth_check.summary_label,
                        sector_overlap_warning=sector_overlap_warning,
                        entry_zone_low=trade_plan.entry_zone_low,
                        entry_zone_high=trade_plan.entry_zone_high,
                        stop_loss=trade_plan.stop_loss,
                        target_price=trade_plan.target_price,
                        suggested_qty=trade_plan.suggested_qty,
                        risk_inr=trade_plan.risk_inr,
                    ),
                    now_utc=eval_ts,
                )
                alert_id = delivery.alert_id
                if delivery.status == "SUPPRESSED_COOLDOWN":
                    status = "SUPPRESSED"
                    suppression_reasons.append("Per-ticker 45m Telegram cooldown active")

            if persist_state and status == "ALERT_SENT":
                self._alerted_sectors_by_date[ist_day_key][sector].append(symbol)
                await self.outcome_tracker.record_signal(
                    alert_id=alert_id or 0,
                    symbol=symbol,
                    strategy_type="INTRADAY",
                    direction=direction,
                    entry_price=ltp,
                    stop_loss=trade_plan.stop_loss,
                    target_price=trade_plan.target_price,
                    features_snapshot=features_snapshot,
                    created_at=eval_ts,
                )

        evaluation = IntradaySignalEvaluation(
            symbol=symbol,
            sector=sector,
            direction=direction,
            candle_timestamp=eval_ts,
            ltp=round(ltp, 2),
            confluence_score=pillars.total_score,
            threshold=self.score_threshold,
            pillars=pillars,
            regime=regime,
            depth_check=depth_check,
            trade_plan=trade_plan,
            surveillance_flags=surv_cats,
            calendar_tag=calendar_res.tag,
            sector_overlap_warning=sector_overlap_warning,
            exhaustion_warning=exhaustion.warning,
            catalyst_summary=catalyst_summary,
            news_materiality_score=news_mat,
            status=status,
            suppression_reasons=suppression_reasons,
            alert_id=alert_id,
            features_snapshot=features_snapshot,
        )
        if persist_state:
            self.latest_signals[symbol] = evaluation
            self.evaluation_history.appendleft(evaluation)

            if self.broadcaster is not None:
                await self.broadcaster.broadcast_json(
                    {"type": "intraday_signal", "data": evaluation.model_dump(mode="json")}
                )
        return evaluation

    async def get_chart_bundle(
        self,
        symbol: str,
        *,
        timeframe: Literal["FIVE_MINUTE", "THIRTY_MINUTE"] = "FIVE_MINUTE",
        limit: int = 120,
    ) -> IntradayChartBundle:
        """Return OHLCV + overlays from memory/TimescaleDB first, 60s TTL REST fallback."""
        candles = list(self._candles[(symbol, timeframe)])
        fetched_set = (
            self._bars_5m_fetched if timeframe == "FIVE_MINUTE" else self._bars_30m_fetched
        )
        if len(candles) < 60 and self.session_factory is not None:
            try:
                async with self.session_factory() as session:
                    if hasattr(session, "execute"):
                        db_candles = await load_candles(
                            session,
                            symbol,
                            timeframe,
                            limit=max(limit, 120),
                        )
                        if db_candles:
                            self._buffer_candles(db_candles)
                            self._buffer_candles(candles)
                            candles = list(self._candles[(symbol, timeframe)])
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "Chart TimescaleDB lookup failed for %s (%s): %s",
                    symbol,
                    timeframe,
                    exc,
                )

        if len(candles) < 60 and symbol not in fetched_set:
            key = (symbol, timeframe)
            now_mono = time_mod.monotonic()
            last_rest = self._chart_rest_fetched_at.get(key)
            ttl_active = (
                last_rest is not None
                and (now_mono - last_rest) < self._chart_rest_ttl_seconds
            )
            if not ttl_active:
                self._chart_rest_fetched_at[key] = now_mono
                to_dt = datetime.now(UTC)
                days = 10 if timeframe == "FIVE_MINUTE" else THIRTY_MINUTE_LOOKBACK_DAYS
                try:
                    fetched = await self.adapter.get_historical_candles(
                        symbol, timeframe, to_dt - timedelta(days=days), to_dt
                    )
                    if fetched and self.session_factory is not None:
                        async with self.session_factory() as session:
                            if hasattr(session, "execute"):
                                await upsert_candles(session, fetched)
                    self._buffer_candles(fetched)
                    self._buffer_candles(candles)
                    fetched_set.add(symbol)
                    candles = list(self._candles[(symbol, timeframe)])
                except (DataException, RuntimeError, OSError, KeyError) as exc:
                    logger.warning(
                        "Broker unavailable loading chart candles for %s (%s); "
                        "serving persisted DB/cache: %s",
                        symbol,
                        timeframe,
                        exc,
                    )

        bars, orh, orl = compute_intraday_overlays(candles, limit=limit)
        latest_sig = self.latest_signals.get(symbol)
        return IntradayChartBundle(
            symbol=symbol,
            timeframe=timeframe,
            orh=orh,
            orl=orl,
            bars=bars,
            latest_signal=latest_sig,
        )
