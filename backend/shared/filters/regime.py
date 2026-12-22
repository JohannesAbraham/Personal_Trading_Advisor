"""Deterministic Market Regime classification (Nifty 50 99926000 + India VIX 99926017)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Literal
from zoneinfo import ZoneInfo

import pandas as pd
import pandas_ta_classic as ta
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from backend.shared.market_data.base import Candle, MarketDataAdapter
from backend.shared.market_data.persistence import load_candles, upsert_candles

IST = ZoneInfo("Asia/Kolkata")
RegimeLabel = Literal["Trending Bull", "Sideways Chop", "High-VIX Shock"]


class MarketRegimeSnapshot(BaseModel):
    """Deterministic market regime evaluation output."""

    regime: RegimeLabel
    nifty_ltp: float | None = None
    nifty_vwap: float | None = None
    nifty_ema20: float | None = None
    nifty_ema50: float | None = None
    nifty_adx14: float | None = None
    india_vix: float | None = None
    suppress_breakouts: bool
    warning_badge: str | None = None
    evaluated_at: datetime
    stale: bool = False


def candles_to_dataframe(candles: list[Candle]) -> pd.DataFrame:
    """Convert normalized UTC Candle objects into a chronologically sorted DataFrame."""
    if not candles:
        return pd.DataFrame(columns=["timestamp", "open", "high", "low", "close", "volume"])
    sorted_candles = sorted(candles, key=lambda c: c.timestamp)
    df = pd.DataFrame(
        [
            {
                "timestamp": c.timestamp,
                "open": c.open,
                "high": c.high,
                "low": c.low,
                "close": c.close,
                "volume": c.volume,
            }
            for c in sorted_candles
        ]
    )
    df["ist_date"] = df["timestamp"].dt.tz_convert(IST).dt.date
    return df


def compute_session_vwap_series(df: pd.DataFrame) -> pd.Series:
    """Compute IST-session-anchored VWAP (falls back to typical-price mean on zero-volume)."""
    if df.empty:
        return pd.Series(dtype=float)

    tp = (df["high"] + df["low"] + df["close"]) / 3.0
    vol = df["volume"].astype(float)

    vwap_values = pd.Series(index=df.index, dtype=float)
    for _, grp in df.groupby("ist_date", sort=False):
        idx = grp.index
        grp_tp = tp.loc[idx]
        grp_vol = vol.loc[idx]
        cum_vol = grp_vol.cumsum()
        if float(cum_vol.iloc[-1]) > 0.0:
            vwap_values.loc[idx] = (grp_tp * grp_vol).cumsum() / cum_vol.replace(0.0, pd.NA)
            vwap_values.loc[idx] = vwap_values.loc[idx].ffill().fillna(grp_tp)
        else:
            # Index spot series often report volume=0 -> session typical-price average
            vwap_values.loc[idx] = grp_tp.expanding().mean()
    return vwap_values


def classify_market_regime(
    nifty_candles: list[Candle],
    india_vix: float | None,
    *,
    vix_shock_threshold: float = 22.0,
    adx_trend_threshold: float = 20.0,
    stale: bool = False,
) -> MarketRegimeSnapshot:
    """Classify market regime deterministically from Nifty 50 candles and India VIX."""
    now = datetime.now(UTC)
    vix_rounded = round(india_vix, 2) if india_vix is not None else None
    if not nifty_candles:
        regime: RegimeLabel = (
            "High-VIX Shock"
            if india_vix is not None and india_vix >= vix_shock_threshold
            else "Sideways Chop"
        )
        return MarketRegimeSnapshot(
            regime=regime,
            nifty_ltp=None,
            india_vix=vix_rounded,
            suppress_breakouts=(regime == "High-VIX Shock"),
            warning_badge=(
                "High-VIX Shock: Breakouts suppressed"
                if regime == "High-VIX Shock"
                else "Regime awaiting live or persisted Nifty 50 & India VIX candles"
            ),
            evaluated_at=now,
            stale=stale or india_vix is None,
        )

    df = candles_to_dataframe(nifty_candles)
    nifty_ltp = float(df["close"].iloc[-1])
    vwap_series = compute_session_vwap_series(df)
    nifty_vwap = float(vwap_series.iloc[-1]) if not vwap_series.empty else None

    ema20_series = ta.ema(df["close"], length=20)
    ema50_series = ta.ema(df["close"], length=50)
    adx_df = ta.adx(df["high"], df["low"], df["close"], length=14)

    nifty_ema20 = (
        float(ema20_series.iloc[-1])
        if ema20_series is not None and pd.notna(ema20_series.iloc[-1])
        else None
    )
    nifty_ema50 = (
        float(ema50_series.iloc[-1])
        if ema50_series is not None and pd.notna(ema50_series.iloc[-1])
        else None
    )

    nifty_adx14: float | None = None
    if adx_df is not None and not adx_df.empty:
        adx_cols = [c for c in adx_df.columns if str(c).startswith("ADX_")]
        if adx_cols and pd.notna(adx_df[adx_cols[0]].iloc[-1]):
            nifty_adx14 = float(adx_df[adx_cols[0]].iloc[-1])

    is_high_vix = (
        india_vix is not None
        and (
            india_vix >= vix_shock_threshold
            or (
                india_vix >= 19.0
                and nifty_ema50 is not None
                and nifty_ltp < nifty_ema50
                and nifty_adx14 is not None
                and nifty_adx14 >= 25.0
            )
        )
    )

    if is_high_vix:
        regime = "High-VIX Shock"
        suppress = True
        warning = f"High-VIX Shock (VIX {india_vix:.2f}): Breakout alerts suppressed"
    elif (
        nifty_adx14 is not None
        and nifty_adx14 >= adx_trend_threshold
        and nifty_vwap is not None
        and nifty_ltp >= nifty_vwap
        and (nifty_ema20 is None or nifty_ema50 is None or nifty_ema20 >= nifty_ema50)
    ):
        regime = "Trending Bull"
        suppress = False
        warning = None
    else:
        regime = "Sideways Chop"
        suppress = False
        warning = "Sideways Chop: Range-bound tape, prefer mean-reversion caution"

    return MarketRegimeSnapshot(
        regime=regime,
        nifty_ltp=round(nifty_ltp, 2),
        nifty_vwap=round(nifty_vwap, 2) if nifty_vwap is not None else None,
        nifty_ema20=round(nifty_ema20, 2) if nifty_ema20 is not None else None,
        nifty_ema50=round(nifty_ema50, 2) if nifty_ema50 is not None else None,
        nifty_adx14=round(nifty_adx14, 2) if nifty_adx14 is not None else None,
        india_vix=vix_rounded,
        suppress_breakouts=suppress,
        warning_badge=warning,
        evaluated_at=now,
        stale=stale or india_vix is None,
    )


def _is_fresh_db_series(
    candles: list[Candle],
    min_bars: int,
    max_age_seconds: float,
    adapter: object,
) -> bool:
    if len(candles) < min_bars:
        return False
    if hasattr(adapter, "is_rate_limited") and adapter.is_rate_limited():
        return True
    latest_ts = candles[-1].timestamp
    ts_utc = (
        latest_ts.replace(tzinfo=UTC)
        if latest_ts.tzinfo is None
        else latest_ts.astimezone(UTC)
    )
    return (datetime.now(UTC) - ts_utc).total_seconds() <= max_age_seconds


async def evaluate_live_regime(
    adapter: MarketDataAdapter,
    *,
    vix_shock_threshold: float = 22.0,
    session_factory: async_sessionmaker[AsyncSession] | None = None,
) -> MarketRegimeSnapshot:
    """Pull Nifty 50 (99926000) & India VIX (99926017) with real TimescaleDB fallback only."""
    to_dt = datetime.now(UTC)
    from_dt = to_dt - timedelta(days=10)
    db_nifty: list[Candle] = []
    db_vix: list[Candle] = []
    nifty_candles: list[Candle] = []
    vix_candles: list[Candle] = []
    used_db_fallback = False

    if session_factory is not None:
        async with session_factory() as session:
            db_nifty = await load_candles(session, "NIFTY", "FIVE_MINUTE", limit=200)

    if _is_fresh_db_series(db_nifty, min_bars=55, max_age_seconds=900.0, adapter=adapter):
        nifty_candles = db_nifty
    else:
        try:
            nifty_candles = await adapter.get_historical_candles(
                "NIFTY", "FIVE_MINUTE", from_dt, to_dt
            )
            if session_factory is not None and nifty_candles:
                async with session_factory() as session:
                    await upsert_candles(session, nifty_candles)
        except Exception:  # noqa: BLE001
            nifty_candles = db_nifty
            used_db_fallback = True
        if not nifty_candles and db_nifty:
            nifty_candles = db_nifty
            used_db_fallback = True

    if session_factory is not None:
        async with session_factory() as session:
            db_vix = await load_candles(session, "INDIAVIX", "FIVE_MINUTE", limit=50)

    if _is_fresh_db_series(db_vix, min_bars=1, max_age_seconds=900.0, adapter=adapter):
        vix_candles = db_vix
    else:
        try:
            vix_candles = await adapter.get_historical_candles(
                "INDIAVIX", "FIVE_MINUTE", to_dt - timedelta(days=2), to_dt
            )
            if session_factory is not None and vix_candles:
                async with session_factory() as session:
                    await upsert_candles(session, vix_candles)
        except Exception:  # noqa: BLE001
            vix_candles = db_vix
            used_db_fallback = True
        if not vix_candles and db_vix:
            vix_candles = db_vix
            used_db_fallback = True

    india_vix = float(vix_candles[-1].close) if vix_candles else None
    return classify_market_regime(
        nifty_candles,
        india_vix,
        vix_shock_threshold=vix_shock_threshold,
        stale=used_db_fallback or india_vix is None or not nifty_candles,
    )
