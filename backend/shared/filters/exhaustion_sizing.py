"""Deterministic 5-day exhaustion check, ATR(14) trade-plan sizing, and sector overlap."""

from __future__ import annotations

import math
from typing import Literal

import pandas as pd
import pandas_ta_classic as ta
from pydantic import BaseModel

from backend.shared.market_data.base import Candle


class ExhaustionCheckResult(BaseModel):
    symbol: str
    return_5d_pct: float | None
    is_exhausted: bool
    downgrade_points: float
    warning: str | None = None


class TradePlanResult(BaseModel):
    symbol: str
    direction: Literal["LONG", "SHORT"]
    ltp: float
    atr14: float
    entry_zone_low: float
    entry_zone_high: float
    stop_loss: float
    target_price: float
    risk_per_share: float
    reward_per_share: float
    risk_reward_ratio: float
    suggested_qty: int
    risk_inr: float


def check_five_day_exhaustion(
    symbol: str,
    daily_candles: list[Candle],
    *,
    threshold_pct: float = 7.5,
    downgrade_points: float = 15.0,
) -> ExhaustionCheckResult:
    """Downgrade news breakout setups if trailing 5-day return exceeds 7.5%."""
    if len(daily_candles) < 6:
        return ExhaustionCheckResult(
            symbol=symbol,
            return_5d_pct=None,
            is_exhausted=False,
            downgrade_points=0.0,
        )

    ordered = sorted(daily_candles, key=lambda c: c.timestamp)
    base_close = ordered[-6].close
    latest_close = ordered[-1].close
    if base_close <= 0:
        return ExhaustionCheckResult(
            symbol=symbol,
            return_5d_pct=None,
            is_exhausted=False,
            downgrade_points=0.0,
        )

    ret_pct = round(((latest_close - base_close) / base_close) * 100.0, 2)
    if ret_pct > threshold_pct:
        return ExhaustionCheckResult(
            symbol=symbol,
            return_5d_pct=ret_pct,
            is_exhausted=True,
            downgrade_points=downgrade_points,
            warning=f"5-day run-up +{ret_pct:.2f}% > {threshold_pct:.1f}% (exhaustion downgrade)",
        )

    return ExhaustionCheckResult(
        symbol=symbol,
        return_5d_pct=ret_pct,
        is_exhausted=False,
        downgrade_points=0.0,
    )


def calculate_atr14(candles: list[Candle], *, length: int = 14) -> float:
    """Calculate deterministic ATR(14) via pandas-ta-classic with safe short-series fallback."""
    if not candles:
        raise ValueError("Cannot compute ATR(14) on empty candle list")

    ordered = sorted(candles, key=lambda c: c.timestamp)
    df = pd.DataFrame(
        [
            {"high": c.high, "low": c.low, "close": c.close}
            for c in ordered
        ]
    )

    atr_series = ta.atr(df["high"], df["low"], df["close"], length=length)
    if atr_series is not None and not atr_series.empty and pd.notna(atr_series.iloc[-1]):
        val = float(atr_series.iloc[-1])
        if val > 0:
            return round(val, 4)

    # Fallback when fewer than length+1 candles exist: mean true range.
    prev_close = df["close"].shift(1).fillna(df["close"])
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    mean_tr = float(tr.mean())
    return round(max(mean_tr, df["close"].iloc[-1] * 0.005), 4)


def calculate_trade_plan(
    *,
    symbol: str,
    ltp: float,
    atr14: float,
    direction: Literal["LONG", "SHORT"],
    capital_inr: float,
    risk_per_trade_pct: float = 0.75,
    atr_stop_multiplier: float = 1.5,
    risk_reward_target: float = 2.0,
) -> TradePlanResult:
    """Compute Entry Zone, 1.5 * ATR Stop-Loss, 1:2 Target, and Share Quantity (0.5%-1.0% risk)."""
    if ltp <= 0 or atr14 <= 0 or capital_inr <= 0:
        raise ValueError("ltp, atr14, and capital_inr must all be positive")

    effective_risk_pct = min(max(risk_per_trade_pct, 0.5), 1.0)
    risk_inr = round(capital_inr * (effective_risk_pct / 100.0), 2)
    stop_dist = atr_stop_multiplier * atr14
    target_dist = risk_reward_target * stop_dist

    if direction == "LONG":
        entry_low = round(ltp - 0.15 * atr14, 2)
        entry_high = round(ltp + 0.10 * atr14, 2)
        stop_loss = round(max(0.05, ltp - stop_dist), 2)
        target_price = round(ltp + target_dist, 2)
        actual_risk = max(0.05, round(ltp - stop_loss, 4))
        actual_reward = round(target_price - ltp, 4)
    else:
        entry_low = round(ltp - 0.10 * atr14, 2)
        entry_high = round(ltp + 0.15 * atr14, 2)
        stop_loss = round(ltp + stop_dist, 2)
        target_price = round(max(0.05, ltp - target_dist), 2)
        actual_risk = max(0.05, round(stop_loss - ltp, 4))
        actual_reward = round(ltp - target_price, 4)

    raw_qty = math.floor(risk_inr / actual_risk)
    max_cash_qty = math.floor(capital_inr / ltp)
    suggested_qty = max(1, min(raw_qty, max_cash_qty if max_cash_qty >= 1 else 1))

    return TradePlanResult(
        symbol=symbol,
        direction=direction,
        ltp=round(ltp, 2),
        atr14=round(atr14, 4),
        entry_zone_low=entry_low,
        entry_zone_high=entry_high,
        stop_loss=stop_loss,
        target_price=target_price,
        risk_per_share=round(actual_risk, 2),
        reward_per_share=round(actual_reward, 2),
        risk_reward_ratio=round(actual_reward / actual_risk, 2),
        suggested_qty=suggested_qty,
        risk_inr=round(suggested_qty * actual_risk, 2),
    )


def check_sector_overlap(
    sector: str | None,
    alerted_sectors_today: dict[str, list[str]],
    *,
    current_symbol: str,
) -> str | None:
    """Return Sector-Overlap Warning if another symbol in the same NSE sector already alerted."""
    if not sector or sector in {"UNKNOWN", "INDEX", "VOLATILITY"}:
        return None
    prior = [s for s in alerted_sectors_today.get(sector, []) if s != current_symbol]
    if not prior:
        return None
    return (
        f"Sector Overlap ({sector}): {len(prior)} prior alert(s) today "
        f"({', '.join(prior[:3])})"
    )
