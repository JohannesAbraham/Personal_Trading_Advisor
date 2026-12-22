"""Standalone zero-lookahead ATR SL/TP PnL Simulator & Signal Upgrade Lab.

Read-only against existing production code and TimescaleDB.
Compares 7 setups across 3 realistic intraday exit policies (APP_PLAN,
ATR_1.0SL_1.5TP, BE_TRAIL_2.0TP) with Time-of-Day RVOL, VWAP Extension Guard,
and patched RSI divergence / directional exhaustion scoring.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import math
import os
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Any, Literal
from zoneinfo import ZoneInfo

import pandas as pd
import pandas_ta_classic as ta

from backend.scripts.chart_structure_lab import (
    _filter_real_sessions,
    _load_timeframe_readonly,
    _resample_5m_to_30m,
    _safe_atr14,
    _to_utc,
    build_sr_zones,
    detect_trendline_breakout,
    find_confirmed_swings,
)
from backend.shared.config import Settings
from backend.shared.filters.exhaustion_sizing import (
    calculate_trade_plan,
    check_five_day_exhaustion,
)
from backend.shared.filters.regime import candles_to_dataframe, compute_session_vwap_series
from backend.shared.market_data.base import Candle
from backend.short_term.analyzer import (
    PillarScoreBreakdown,
    _compute_15m_opening_range,
    score_four_pillars,
)

IST = ZoneInfo("Asia/Kolkata")
MIS_SQUAREOFF_IST = time(15, 15)
EXIT_COOLDOWN_MINUTES = 30
EXIT_POLICIES: tuple[Literal["APP_PLAN", "ATR_1.0SL_1.5TP", "BE_TRAIL_2.0TP"], ...] = (
    "APP_PLAN",
    "ATR_1.0SL_1.5TP",
    "BE_TRAIL_2.0TP",
)
SETUP_NAMES: tuple[str, ...] = (
    "1_ORIG_4P>=75",
    "2_ORIG_4P>=65+ROOM",
    "3_FIXED_4P>=65+ROOM",
    "4_FIXED_4P>=65+ROOM+TOD",
    "5_FIXED_4P>=65+ROOM+VWAP",
    "6_ALL_UPGRADES",
    "7_TRENDLINE+TOD+ROOM",
)


@dataclass(frozen=True)
class SimulatedTrade:
    policy: str
    setup_name: str
    symbol: str
    direction: Literal["LONG", "SHORT"]
    date_ist: str
    entry_time_ist: str
    exit_time_ist: str
    entry_ts: datetime
    exit_ts: datetime
    entry_price: float
    exit_price: float
    initial_sl: float
    final_sl: float
    target_price: float
    exit_reason: Literal["TP", "SL", "TRAIL", "EOD"]
    bars_held: int
    gross_pct: float
    net_pct: float
    r_multiple: float
    score: float
    rvol: float
    tod_rvol: float
    vwap_ext_atr: float | None
    room_atr: float | None


@dataclass(frozen=True)
class BarSignalSnapshot:
    idx: int
    symbol: str
    bar: Candle
    atr14: float
    orig_dir: Literal["LONG", "SHORT"]
    orig_score: float
    orig_room: float | None
    fixed_dir: Literal["LONG", "SHORT"]
    fixed_score: float
    fixed_room: float | None
    tod_dir: Literal["LONG", "SHORT"]
    tod_score: float
    tod_room: float | None
    rvol_flat: float
    tod_rvol: float
    vwap_ext_fixed: float | None
    vwap_ext_tod: float | None
    tl_signal: Literal["TRENDLINE_LONG", "TRENDLINE_SHORT", "NONE"]
    tl_long_room: float | None
    tl_short_room: float | None


def compute_tod_rvol(bars: list[Candle]) -> float:
    """Compute strictly causal Time-of-Day RVOL matching prior IST (hour, minute) slots."""
    if not bars:
        return 1.0
    current = bars[-1]
    cur_vol = float(current.volume)
    cur_ist = _to_utc(current.timestamp).astimezone(IST)
    cur_date = cur_ist.date()
    cur_slot = (cur_ist.hour, cur_ist.minute)

    prior_slot_vols: list[float] = []
    for b in bars[:-1]:
        b_ist = _to_utc(b.timestamp).astimezone(IST)
        if (
            b_ist.date() < cur_date
            and (b_ist.hour, b_ist.minute) == cur_slot
            and b.volume > 0
        ):
            prior_slot_vols.append(float(b.volume))

    if len(prior_slot_vols) >= 2:
        mean_slot = sum(prior_slot_vols) / len(prior_slot_vols)
        return round(cur_vol / mean_slot, 2) if mean_slot > 0.0 else 1.0

    # Fallback: rolling 20-bar positive-volume average from bars[:-1]
    hist_pos = [float(b.volume) for b in bars[-21:-1] if b.volume > 0]
    if hist_pos:
        mean_roll = sum(hist_pos) / len(hist_pos)
        return round(cur_vol / mean_roll, 2) if mean_roll > 0.0 else 1.0
    return 1.0


def compute_vwap_extension_atr(
    bars: list[Candle],
    direction: Literal["LONG", "SHORT"],
    *,
    atr14: float | None = None,
) -> float | None:
    """Return distance from session VWAP in ATR(14) units in the trade direction."""
    if not bars:
        return None
    atr = atr14 if atr14 is not None else _safe_atr14(bars)
    if atr <= 0.0:
        return None
    df = candles_to_dataframe(bars)
    vwap_s = compute_session_vwap_series(df)
    if vwap_s.empty or pd.isna(vwap_s.iloc[-1]):
        return None
    close = float(df["close"].iloc[-1])
    vwap = float(vwap_s.iloc[-1])
    ext = (close - vwap) / atr if direction == "LONG" else (vwap - close) / atr
    return round(ext, 4) if math.isfinite(ext) else None


def passes_vwap_guard(ext_atr: float | None, max_atr: float = 2.0) -> bool:
    """Allow entry only when not stretched beyond `max_atr` ATR from session VWAP."""
    return ext_atr is None or ext_atr <= max_atr


def detect_rsi_divergence_fixed(
    close_series: pd.Series,
    rsi_series: pd.Series,
    *,
    lookback: int = 30,
    k: int = 2,
    max_age: int = 6,
    min_sep: int = 4,
) -> tuple[bool, bool]:
    """Causal swing-pivot RSI divergence returning (is_bullish_div, is_bearish_div)."""
    if len(close_series) < lookback or len(rsi_series) < lookback:
        return False, False

    closes = close_series.iloc[-lookback:].reset_index(drop=True)
    rsis = rsi_series.iloc[-lookback:].reset_index(drop=True)
    if closes.isna().any() or rsis.isna().any():
        return False, False

    n = len(closes)
    if n < (2 * k + 1):
        return False, False

    last_idx = n - 1
    swing_lows: list[int] = []
    swing_highs: list[int] = []
    for p in range(k, n - k):
        c_p = float(closes.iloc[p])
        if all(c_p <= float(closes.iloc[j]) for j in range(p - k, p)) and all(
            c_p < float(closes.iloc[j]) for j in range(p + 1, p + k + 1)
        ):
            swing_lows.append(p)
        if all(c_p >= float(closes.iloc[j]) for j in range(p - k, p)) and all(
            c_p > float(closes.iloc[j]) for j in range(p + 1, p + k + 1)
        ):
            swing_highs.append(p)

    is_bull = False
    fresh_lows = [p for p in swing_lows if (last_idx - p) <= max_age]
    if fresh_lows:
        p2 = fresh_lows[-1]
        prior_lows = [p for p in swing_lows if (p2 - p) >= min_sep]
        if prior_lows:
            p1 = prior_lows[-1]
            if (
                float(closes.iloc[p2]) <= float(closes.iloc[p1]) * 1.001
                and float(rsis.iloc[p2]) > float(rsis.iloc[p1]) + 3.0
            ):
                is_bull = True

    is_bear = False
    fresh_highs = [p for p in swing_highs if (last_idx - p) <= max_age]
    if fresh_highs:
        p2 = fresh_highs[-1]
        prior_highs = [p for p in swing_highs if (p2 - p) >= min_sep]
        if prior_highs:
            p1 = prior_highs[-1]
            if (
                float(closes.iloc[p2]) >= float(closes.iloc[p1]) * 0.999
                and float(rsis.iloc[p2]) < float(rsis.iloc[p1]) - 3.0
            ):
                is_bear = True

    return is_bull, is_bear


def _resolve_prior_return_5d(
    symbol: str,
    daily_bars: list[Candle],
    current_ist_date: date,
) -> tuple[float | None, float]:
    prior_daily = [
        b for b in daily_bars if _to_utc(b.timestamp).astimezone(IST).date() < current_ist_date
    ]
    if len(prior_daily) < 6:
        return None, 0.0
    ex = check_five_day_exhaustion(symbol, prior_daily, threshold_pct=7.5, downgrade_points=15.0)
    ret_pct = ex.return_5d_pct
    if ret_pct is None:
        return None, 0.0
    penalty = 15.0 if abs(ret_pct) > 7.5 else 0.0
    return ret_pct, penalty


def score_four_pillars_patched(
    *,
    candles_5m: list[Candle],
    candles_30m: list[Candle],
    direction: Literal["LONG", "SHORT"],
    use_tod_rvol: bool = False,
    fix_bugs: bool = True,
    news_direction: str | None = None,
    news_materiality: int | None = None,
    exhaustion_penalty: float = 0.0,
    return_5d_pct: float | None = None,
) -> tuple[PillarScoreBreakdown, dict[str, Any]]:
    """Patched experimental 4-pillar scorer preserving exact analyzer.py structure."""
    if not fix_bugs and not use_tod_rvol:
        return score_four_pillars(
            candles_5m=candles_5m,
            candles_30m=candles_30m,
            direction=direction,
            news_direction=news_direction,
            news_materiality=news_materiality,
            exhaustion_penalty=exhaustion_penalty if news_materiality else 0.0,
        )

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
            p1_score, p1_detail = 25.0, f"Bullish 30m stack (C {c30:.1f} > E20 > E50)"
        elif e20 > e50 or c30 > e20:
            p1_score, p1_detail = 12.0, f"Partial bullish 30m (E20 {e20:.1f}, E50 {e50:.1f})"
        else:
            p1_score, p1_detail = 0.0, f"Bearish 30m stack (E20 {e20:.1f} <= E50 {e50:.1f})"
    else:
        if c30 < e20 < e50:
            p1_score, p1_detail = 25.0, f"Bearish 30m stack (C {c30:.1f} < E20 < E50)"
        elif e20 < e50 or c30 < e20:
            p1_score, p1_detail = 12.0, f"Partial bearish 30m (E20 {e20:.1f}, E50 {e50:.1f})"
        else:
            p1_score, p1_detail = 0.0, f"Bullish 30m stack (E20 {e20:.1f} >= E50 {e50:.1f})"

    # Pillar 2: Session VWAP & 15m Opening Range ORH/ORL (max 25)
    vwap_series = compute_session_vwap_series(df_5m)
    vwap_val = float(vwap_series.iloc[-1]) if not vwap_series.empty else close_5m
    orh, orl = _compute_15m_opening_range(df_5m)
    p2_score = 0.0
    if direction == "LONG":
        if close_5m > vwap_val:
            p2_score += 12.0
        if orh is not None and close_5m > orh:
            p2_score += 13.0
        p2_detail = f"Close {close_5m:.1f} vs VWAP {vwap_val:.1f}, 15m ORH {orh}"
    else:
        if close_5m < vwap_val:
            p2_score += 12.0
        if orl is not None and close_5m < orl:
            p2_score += 13.0
        p2_detail = f"Close {close_5m:.1f} vs VWAP {vwap_val:.1f}, 15m ORL {orl}"

    # Pillar 3: 5m RSI(14) + fixed causal divergence (Bug Fixes 1 & 2)
    rsi_series = ta.rsi(df_5m["close"], length=14) if len(df_5m) >= 15 else None
    rsi_val = (
        float(rsi_series.iloc[-1])
        if rsi_series is not None and pd.notna(rsi_series.iloc[-1])
        else 50.0
    )
    is_bull_div, is_bear_div = (
        detect_rsi_divergence_fixed(df_5m["close"], rsi_series)
        if (fix_bugs and rsi_series is not None)
        else (False, False)
    )
    p3_score = 0.0
    if direction == "LONG":
        if 52.0 <= rsi_val <= 72.0:
            p3_score += 18.0
        elif 45.0 <= rsi_val < 52.0:
            p3_score += 10.0
        elif rsi_val > 72.0:
            p3_score += 8.0
        if is_bull_div:
            p3_score = min(25.0, max(p3_score + 12.0, 20.0))
        p3_detail = f"RSI(14)={rsi_val:.1f}, bull_div={is_bull_div}"
    else:
        if 28.0 <= rsi_val <= 48.0:
            p3_score += 18.0
        elif 48.0 < rsi_val <= 55.0:
            p3_score += 10.0
        elif rsi_val < 28.0:
            p3_score += 8.0
        if is_bear_div:
            p3_score = min(25.0, max(p3_score + 12.0, 20.0))
        p3_detail = f"RSI(14)={rsi_val:.1f}, bear_div={is_bear_div}"

    # Pillar 4: RVOL (TOD or flat 20-bar) + news catalyst (max 25)
    latest_vol = float(df_5m["volume"].iloc[-1])
    hist_vols = df_5m["volume"].iloc[-21:-1]
    hist_pos = hist_vols[hist_vols > 0]
    avg_vol = float(hist_pos.mean()) if not hist_pos.empty else max(latest_vol, 1.0)
    flat_rvol = round(latest_vol / avg_vol, 2) if avg_vol > 0 else 1.0
    tod_rvol = compute_tod_rvol(candles_5m)
    active_rvol = tod_rvol if use_tod_rvol else flat_rvol

    p4_score = 0.0
    if active_rvol >= 1.8:
        p4_score += 18.0
    elif active_rvol >= 1.4:
        p4_score += 12.0
    elif active_rvol >= 1.1:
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
    p4_detail = f"{'TOD-' if use_tod_rvol else ''}RVOL={active_rvol:.2f}x"

    # Bug Fix 3: Directional exhaustion penalty independent of news
    if fix_bugs:
        if return_5d_pct is None:
            effective_penalty = 0.0
        elif direction == "LONG" and return_5d_pct > 0.0:
            effective_penalty = (
                exhaustion_penalty
                if exhaustion_penalty > 0.0
                else (15.0 if return_5d_pct > 7.5 else 0.0)
            )
        elif direction == "SHORT" and return_5d_pct < 0.0:
            effective_penalty = (
                exhaustion_penalty
                if exhaustion_penalty > 0.0
                else (15.0 if return_5d_pct < -7.5 else 0.0)
            )
        else:
            effective_penalty = 0.0
    else:
        effective_penalty = exhaustion_penalty if news_materiality else 0.0

    raw_total = p1_score + p2_score + p3_score + p4_score - effective_penalty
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
        exhaustion_penalty=effective_penalty,
        total_score=total_score,
    )
    div_label = (
        "BOTH"
        if (is_bull_div and is_bear_div)
        else ("BULLISH" if is_bull_div else ("BEARISH" if is_bear_div else "NONE"))
    )
    features = {
        "ema20_30m": round(e20, 2),
        "ema50_30m": round(e50, 2),
        "vwap": round(vwap_val, 2),
        "orh": orh,
        "orl": orl,
        "rsi14": round(rsi_val, 2),
        "rsi_divergence": div_label,
        "is_bullish_div": is_bull_div,
        "is_bearish_div": is_bear_div,
        "rvol": active_rvol,
        "tod_rvol": tod_rvol,
    }
    return breakdown, features


def simulate_trade_exit(
    *,
    bars: list[Candle],
    entry_idx: int,
    atr14: float,
    direction: Literal["LONG", "SHORT"],
    policy: Literal["APP_PLAN", "ATR_1.0SL_1.5TP", "BE_TRAIL_2.0TP"],
    setup_name: str,
    cost_pct: float = 0.08,
    score: float = 0.0,
    rvol: float = 1.0,
    tod_rvol: float = 1.0,
    vwap_ext_atr: float | None = None,
    room_atr: float | None = None,
) -> SimulatedTrade | None:
    """Walk forward strictly inside the entry IST day with conservative SL-first tie-breaking."""
    if entry_idx < 0 or entry_idx >= len(bars) - 1 or atr14 <= 0.0:
        return None
    entry_bar = bars[entry_idx]
    entry_price = float(entry_bar.close)
    if entry_price <= 0.0:
        return None
    entry_ts = _to_utc(entry_bar.timestamp)
    entry_ist = entry_ts.astimezone(IST)
    entry_date = entry_ist.date()

    if policy == "APP_PLAN":
        plan = calculate_trade_plan(
            symbol=entry_bar.symbol,
            ltp=entry_price,
            atr14=atr14,
            direction=direction,
            capital_inr=500_000.0,
            risk_per_trade_pct=0.75,
        )
        stop_loss = float(plan.stop_loss)
        target_price = float(plan.target_price)
    elif policy == "ATR_1.0SL_1.5TP":
        if direction == "LONG":
            stop_loss = round(max(0.05, entry_price - atr14), 2)
            target_price = round(entry_price + 1.5 * atr14, 2)
        else:
            stop_loss = round(entry_price + atr14, 2)
            target_price = round(max(0.05, entry_price - 1.5 * atr14), 2)
    else:
        if direction == "LONG":
            stop_loss = round(max(0.05, entry_price - atr14), 2)
            target_price = round(entry_price + 2.0 * atr14, 2)
        else:
            stop_loss = round(entry_price + atr14, 2)
            target_price = round(max(0.05, entry_price - 2.0 * atr14), 2)

    initial_sl = stop_loss
    sl_pct = max(abs(entry_price - initial_sl) / entry_price * 100.0, 1e-6)
    trail_active = False
    best_close = entry_price

    exit_price: float | None = None
    exit_reason: Literal["TP", "SL", "TRAIL", "EOD"] = "EOD"
    exit_bar: Candle | None = None
    exit_idx = entry_idx
    last_same_day: tuple[int, Candle] | None = None

    for j in range(entry_idx + 1, len(bars)):
        b = bars[j]
        b_ts = _to_utc(b.timestamp)
        b_ist = b_ts.astimezone(IST)
        if b_ist.date() != entry_date:
            break
        last_same_day = (j, b)

        # Check existing SL / TP first; conservative SL-first on simultaneous intra-bar touch.
        if direction == "LONG":
            sl_hit = float(b.low) <= stop_loss
            tp_hit = float(b.high) >= target_price
        else:
            sl_hit = float(b.high) >= stop_loss
            tp_hit = float(b.low) <= target_price

        if sl_hit:
            moved_favorable = (
                (stop_loss > initial_sl) if direction == "LONG" else (stop_loss < initial_sl)
            )
            exit_reason = "TRAIL" if (trail_active and moved_favorable) else "SL"
            exit_price = stop_loss
            exit_bar = b
            exit_idx = j
            break
        if tp_hit:
            exit_reason = "TP"
            exit_price = target_price
            exit_bar = b
            exit_idx = j
            break

        if b_ist.time() >= MIS_SQUAREOFF_IST:
            exit_reason = "EOD"
            exit_price = float(b.close)
            exit_bar = b
            exit_idx = j
            break

        if policy == "BE_TRAIL_2.0TP":
            if direction == "LONG":
                if not trail_active and float(b.high) >= entry_price + atr14:
                    trail_active = True
                    be_sl = round(entry_price * (1.0 + cost_pct / 100.0), 2)
                    stop_loss = max(stop_loss, be_sl)
                if trail_active:
                    best_close = max(best_close, float(b.close))
                    stop_loss = max(stop_loss, round(best_close - atr14, 2))
            else:
                if not trail_active and float(b.low) <= entry_price - atr14:
                    trail_active = True
                    be_sl = round(entry_price * (1.0 - cost_pct / 100.0), 2)
                    stop_loss = min(stop_loss, be_sl)
                if trail_active:
                    best_close = min(best_close, float(b.close))
                    stop_loss = min(stop_loss, round(best_close + atr14, 2))

    if exit_bar is None or exit_price is None:
        if last_same_day is None:
            return None
        exit_idx, exit_bar = last_same_day
        exit_price = float(exit_bar.close)
        exit_reason = "EOD"

    exit_ts = _to_utc(exit_bar.timestamp)
    exit_ist = exit_ts.astimezone(IST)
    gross_pct = (
        (exit_price - entry_price) / entry_price * 100.0
        if direction == "LONG"
        else (entry_price - exit_price) / entry_price * 100.0
    )
    net_pct = gross_pct - cost_pct
    r_mult = net_pct / sl_pct

    return SimulatedTrade(
        policy=policy,
        setup_name=setup_name,
        symbol=entry_bar.symbol,
        direction=direction,
        date_ist=entry_ist.strftime("%Y-%m-%d"),
        entry_time_ist=entry_ist.strftime("%H:%M"),
        exit_time_ist=exit_ist.strftime("%H:%M"),
        entry_ts=entry_ts,
        exit_ts=exit_ts,
        entry_price=round(entry_price, 2),
        exit_price=round(exit_price, 2),
        initial_sl=round(initial_sl, 2),
        final_sl=round(stop_loss, 2),
        target_price=round(target_price, 2),
        exit_reason=exit_reason,
        bars_held=exit_idx - entry_idx,
        gross_pct=round(gross_pct, 4),
        net_pct=round(net_pct, 4),
        r_multiple=round(r_mult, 4),
        score=round(score, 2),
        rvol=round(rvol, 2),
        tod_rvol=round(tod_rvol, 2),
        vwap_ext_atr=vwap_ext_atr,
        room_atr=room_atr,
    )


def _compute_symbol_snapshots(
    bars_5m: list[Candle],
    bars_30m_db: list[Candle],
    bars_1d_db: list[Candle],
) -> list[BarSignalSnapshot]:
    snapshots: list[BarSignalSnapshot] = []
    if len(bars_5m) <= 40:
        return snapshots

    first_5m_ts = bars_5m[0].timestamp
    prior_30m = [
        b for b in bars_30m_db if (b.timestamp + timedelta(minutes=30)) <= first_5m_ts
    ]

    for i in range(40, len(bars_5m)):
        slice_5m = bars_5m[: i + 1]
        bar = slice_5m[-1]
        cur_ist_date = _to_utc(bar.timestamp).astimezone(IST).date()
        atr14 = _safe_atr14(slice_5m)
        sh, sl = find_confirmed_swings(slice_5m, k=3)
        sr = build_sr_zones(slice_5m, atr14=atr14, swing_highs=sh, swing_lows=sl)
        tl = detect_trendline_breakout(slice_5m, atr14=atr14, swing_highs=sh, swing_lows=sl)

        cur_cutoff = bar.timestamp + timedelta(minutes=5)
        resampled_30m = [
            b for b in _resample_5m_to_30m(slice_5m) if b.timestamp < cur_cutoff
        ]
        bars_30m_causal = prior_30m + resampled_30m or slice_5m
        ret_5d, ex_pen = _resolve_prior_return_5d(bar.symbol, bars_1d_db, cur_ist_date)

        def _best_side(
            *,
            fix_bugs: bool,
            use_tod_rvol: bool,
            _s5: list[Candle] = slice_5m,
            _s30: list[Candle] = bars_30m_causal,
            _ret: float | None = ret_5d,
            _pen: float = ex_pen,
        ) -> tuple[Literal["LONG", "SHORT"], float, float, float]:
            lp, lf = score_four_pillars_patched(
                candles_5m=_s5,
                candles_30m=_s30,
                direction="LONG",
                use_tod_rvol=use_tod_rvol,
                fix_bugs=fix_bugs,
                return_5d_pct=_ret,
                exhaustion_penalty=_pen,
            )
            sp, sf = score_four_pillars_patched(
                candles_5m=_s5,
                candles_30m=_s30,
                direction="SHORT",
                use_tod_rvol=use_tod_rvol,
                fix_bugs=fix_bugs,
                return_5d_pct=_ret,
                exhaustion_penalty=_pen,
            )
            if lp.total_score >= sp.total_score:
                return "LONG", lp.total_score, float(lf["rvol"]), float(lf.get("tod_rvol", 1.0))
            return "SHORT", sp.total_score, float(sf["rvol"]), float(sf.get("tod_rvol", 1.0))

        orig_dir, orig_score, rvol_flat, _ = _best_side(fix_bugs=False, use_tod_rvol=False)
        fixed_dir, fixed_score, _, tod_rvol = _best_side(fix_bugs=True, use_tod_rvol=False)
        tod_dir, tod_score, _, _ = _best_side(fix_bugs=True, use_tod_rvol=True)

        orig_room = sr.overhead_room_atr if orig_dir == "LONG" else sr.downside_room_atr
        fixed_room = sr.overhead_room_atr if fixed_dir == "LONG" else sr.downside_room_atr
        tod_room = sr.overhead_room_atr if tod_dir == "LONG" else sr.downside_room_atr
        vwap_ext_fixed = compute_vwap_extension_atr(slice_5m, fixed_dir, atr14=atr14)
        vwap_ext_tod = compute_vwap_extension_atr(slice_5m, tod_dir, atr14=atr14)

        snapshots.append(
            BarSignalSnapshot(
                idx=i,
                symbol=bar.symbol,
                bar=bar,
                atr14=atr14,
                orig_dir=orig_dir,
                orig_score=orig_score,
                orig_room=orig_room,
                fixed_dir=fixed_dir,
                fixed_score=fixed_score,
                fixed_room=fixed_room,
                tod_dir=tod_dir,
                tod_score=tod_score,
                tod_room=tod_room,
                rvol_flat=rvol_flat,
                tod_rvol=tod_rvol,
                vwap_ext_fixed=vwap_ext_fixed,
                vwap_ext_tod=vwap_ext_tod,
                tl_signal=tl.signal,
                tl_long_room=sr.overhead_room_atr,
                tl_short_room=sr.downside_room_atr,
            )
        )
    return snapshots


def _match_setup(
    snap: BarSignalSnapshot,
    setup_name: str,
) -> tuple[Literal["LONG", "SHORT"], float, float | None, float | None] | None:
    def _room_ok(room: float | None) -> bool:
        return room is None or room >= 1.0

    if setup_name == "1_ORIG_4P>=75":
        if snap.orig_score >= 75.0:
            return snap.orig_dir, snap.orig_score, snap.orig_room, None
    elif setup_name == "2_ORIG_4P>=65+ROOM":
        if snap.orig_score >= 65.0 and _room_ok(snap.orig_room):
            return snap.orig_dir, snap.orig_score, snap.orig_room, None
    elif setup_name == "3_FIXED_4P>=65+ROOM":
        if snap.fixed_score >= 65.0 and _room_ok(snap.fixed_room):
            return snap.fixed_dir, snap.fixed_score, snap.fixed_room, snap.vwap_ext_fixed
    elif setup_name == "4_FIXED_4P>=65+ROOM+TOD":
        if snap.tod_score >= 65.0 and _room_ok(snap.tod_room):
            return snap.tod_dir, snap.tod_score, snap.tod_room, snap.vwap_ext_tod
    elif setup_name == "5_FIXED_4P>=65+ROOM+VWAP":
        if (
            snap.fixed_score >= 65.0
            and _room_ok(snap.fixed_room)
            and passes_vwap_guard(snap.vwap_ext_fixed, max_atr=2.0)
        ):
            return snap.fixed_dir, snap.fixed_score, snap.fixed_room, snap.vwap_ext_fixed
    elif setup_name == "6_ALL_UPGRADES":
        if (
            snap.tod_score >= 65.0
            and _room_ok(snap.tod_room)
            and passes_vwap_guard(snap.vwap_ext_tod, max_atr=2.0)
        ):
            return snap.tod_dir, snap.tod_score, snap.tod_room, snap.vwap_ext_tod
    elif setup_name == "7_TRENDLINE+TOD+ROOM":
        if (
            snap.tl_signal == "TRENDLINE_LONG"
            and snap.tod_rvol >= 1.2
            and _room_ok(snap.tl_long_room)
        ):
            return "LONG", snap.tod_score, snap.tl_long_room, None
        if (
            snap.tl_signal == "TRENDLINE_SHORT"
            and snap.tod_rvol >= 1.2
            and _room_ok(snap.tl_short_room)
        ):
            return "SHORT", snap.tod_score, snap.tl_short_room, None
    return None


def _compute_metrics(trades: list[SimulatedTrade]) -> dict[str, Any]:
    if not trades:
        return {
            "count": 0,
            "win_pct": 0.0,
            "avg_net": 0.0,
            "total_net": 0.0,
            "pf": 0.0,
            "avg_r": 0.0,
            "max_dd": 0.0,
            "counts": "0/0/0/0",
        }
    ordered = sorted(trades, key=lambda t: (t.exit_ts, t.symbol))
    n = len(ordered)
    wins = sum(1 for t in ordered if t.net_pct > 0.0)
    gross_win = sum(t.net_pct for t in ordered if t.net_pct > 0.0)
    gross_loss = abs(sum(t.net_pct for t in ordered if t.net_pct < 0.0))
    pf = gross_win / gross_loss if gross_loss > 0.0 else (99.99 if gross_win > 0.0 else 0.0)
    total_net = sum(t.net_pct for t in ordered)
    avg_net = total_net / n
    avg_r = sum(t.r_multiple for t in ordered) / n

    eq = 0.0
    peak = 0.0
    max_dd = 0.0
    for t in ordered:
        eq += t.net_pct
        peak = max(peak, eq)
        max_dd = max(max_dd, peak - eq)

    tp_c = sum(1 for t in ordered if t.exit_reason == "TP")
    sl_c = sum(1 for t in ordered if t.exit_reason == "SL")
    tr_c = sum(1 for t in ordered if t.exit_reason == "TRAIL")
    eod_c = sum(1 for t in ordered if t.exit_reason == "EOD")
    return {
        "count": n,
        "win_pct": wins / n * 100.0,
        "avg_net": avg_net,
        "total_net": total_net,
        "pf": pf,
        "avg_r": avg_r,
        "max_dd": max_dd,
        "counts": f"{tp_c}/{sl_c}/{tr_c}/{eod_c}",
    }


def _print_policy_table(trades: list[SimulatedTrade], policy: str) -> None:
    print(f"\n=== EXIT POLICY: {policy} ===")
    hdr = (
        f"{'Setup':<24} | {'Dir':<5} | {'Trd':>4} | {'Win%':>6} | {'NetAvg%':>8} | "
        f"{'TotNet%':>8} | {'PF':>5} | {'AvgR':>6} | {'MaxDD%':>7} | {'TP/SL/TR/EOD':<12}"
    )
    print(hdr)
    print("-" * len(hdr))
    for setup_name in SETUP_NAMES:
        subset = [t for t in trades if t.policy == policy and t.setup_name == setup_name]
        for label, group in (
            ("ALL", subset),
            ("LONG", [t for t in subset if t.direction == "LONG"]),
            ("SHORT", [t for t in subset if t.direction == "SHORT"]),
        ):
            if label != "ALL" and not group:
                continue
            m = _compute_metrics(group)
            pf_txt = "INF" if m["pf"] >= 99.9 else f"{m['pf']:.2f}"
            print(
                f"{setup_name if label == 'ALL' else '':<24} | {label:<5} | "
                f"{m['count']:>4} | {m['win_pct']:>5.1f}% | {m['avg_net']:>+7.3f}% | "
                f"{m['total_net']:>+7.2f}% | {pf_txt:>5} | {m['avg_r']:>+5.2f} | "
                f"{m['max_dd']:>6.2f}% | {m['counts']:<12}"
            )


def _write_csv(trades: list[SimulatedTrade], csv_path: Path) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "policy",
        "setup_name",
        "symbol",
        "direction",
        "date_ist",
        "entry_time_ist",
        "exit_time_ist",
        "entry_price",
        "exit_price",
        "initial_sl",
        "final_sl",
        "target_price",
        "exit_reason",
        "bars_held",
        "gross_pct",
        "net_pct",
        "r_multiple",
        "score",
        "rvol",
        "tod_rvol",
        "vwap_ext_atr",
        "room_atr",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for t in trades:
            writer.writerow(
                {
                    "policy": t.policy,
                    "setup_name": t.setup_name,
                    "symbol": t.symbol,
                    "direction": t.direction,
                    "date_ist": t.date_ist,
                    "entry_time_ist": t.entry_time_ist,
                    "exit_time_ist": t.exit_time_ist,
                    "entry_price": f"{t.entry_price:.2f}",
                    "exit_price": f"{t.exit_price:.2f}",
                    "initial_sl": f"{t.initial_sl:.2f}",
                    "final_sl": f"{t.final_sl:.2f}",
                    "target_price": f"{t.target_price:.2f}",
                    "exit_reason": t.exit_reason,
                    "bars_held": t.bars_held,
                    "gross_pct": f"{t.gross_pct:.4f}",
                    "net_pct": f"{t.net_pct:.4f}",
                    "r_multiple": f"{t.r_multiple:.4f}",
                    "score": f"{t.score:.2f}",
                    "rvol": f"{t.rvol:.2f}",
                    "tod_rvol": f"{t.tod_rvol:.2f}",
                    "vwap_ext_atr": "" if t.vwap_ext_atr is None else f"{t.vwap_ext_atr:.4f}",
                    "room_atr": "" if t.room_atr is None else f"{t.room_atr:.4f}",
                }
            )


async def _main_async(args: argparse.Namespace) -> None:
    min_date = date.fromisoformat(args.min_date)
    db_url = os.environ.get("DATABASE_URL") or Settings().database_url

    raw_5m = await _load_timeframe_readonly(db_url, "FIVE_MINUTE")
    raw_30m = await _load_timeframe_readonly(db_url, "THIRTY_MINUTE")
    raw_1d = await _load_timeframe_readonly(db_url, "ONE_DAY")
    grouped_5m, excluded_5m = _filter_real_sessions(raw_5m, min_date)
    grouped_30m, _ = _filter_real_sessions(raw_30m, min_date)
    grouped_1d: dict[str, list[Candle]] = defaultdict(list)
    for c in raw_1d:
        grouped_1d[c.symbol].append(c)

    print("=" * 102)
    print("ATR STOP-LOSS / TARGET PnL SIMULATOR & SIGNAL UPGRADE LAB (READ-ONLY)")
    print("=" * 102)
    print(f"Min IST date     : {min_date.isoformat()} | Cost hurdle: {args.cost_pct:.2f}%")
    kept_5m = sum(len(v) for v in grouped_5m.values())
    print(f"5m bars kept     : {kept_5m} | Excluded: {excluded_5m}")
    print(f"Symbols replayed : {', '.join(sorted(grouped_5m))}")

    all_trades: list[SimulatedTrade] = []
    for sym in sorted(grouped_5m):
        bars_5m = grouped_5m[sym]
        snaps = _compute_symbol_snapshots(
            bars_5m,
            grouped_30m.get(sym, []),
            grouped_1d.get(sym, []),
        )
        for policy in EXIT_POLICIES:
            for setup_name in SETUP_NAMES:
                blocked_until: datetime | None = None
                for snap in snaps:
                    if blocked_until is not None and snap.bar.timestamp < blocked_until:
                        continue
                    matched = _match_setup(snap, setup_name)
                    if matched is None:
                        continue
                    direction, sc, room_val, vwap_ext = matched
                    trade = simulate_trade_exit(
                        bars=bars_5m,
                        entry_idx=snap.idx,
                        atr14=snap.atr14,
                        direction=direction,
                        policy=policy,
                        setup_name=setup_name,
                        cost_pct=args.cost_pct,
                        score=sc,
                        rvol=snap.rvol_flat,
                        tod_rvol=snap.tod_rvol,
                        vwap_ext_atr=vwap_ext,
                        room_atr=room_val,
                    )
                    if trade is not None:
                        all_trades.append(trade)
                        blocked_until = trade.exit_ts + timedelta(minutes=EXIT_COOLDOWN_MINUTES)

    for policy in EXIT_POLICIES:
        _print_policy_table(all_trades, policy)

    # Identify best (setup, policy) with at least 1 trade by Total Net% then PF.
    candidates: list[tuple[str, str, dict[str, Any]]] = []
    for policy in EXIT_POLICIES:
        for setup_name in SETUP_NAMES:
            grp = [t for t in all_trades if t.policy == policy and t.setup_name == setup_name]
            m = _compute_metrics(grp)
            if m["count"] > 0:
                candidates.append((policy, setup_name, m))

    if candidates:
        candidates.sort(key=lambda item: (item[2]["total_net"], item[2]["pf"]), reverse=True)
        win_policy, win_setup, win_m = candidates[0]
        print(
            f"\n=== WINNER PER-SYMBOL BREAKDOWN: {win_setup} | {win_policy} "
            f"(Total Net {win_m['total_net']:+.2f}%, {win_m['count']} trades) ==="
        )
        print(
            f"{'Symbol':<14} | {'Trd':>4} | {'Win%':>6} | {'TotNet%':>8} | "
            f"{'AvgR':>6} | {'TP/SL/TR/EOD':<12}"
        )
        print("-" * 64)
        win_trades = [
            t for t in all_trades if t.policy == win_policy and t.setup_name == win_setup
        ]
        by_sym: dict[str, list[SimulatedTrade]] = defaultdict(list)
        for t in win_trades:
            by_sym[t.symbol].append(t)
        for sym, sym_trades in sorted(by_sym.items()):
            sm = _compute_metrics(sym_trades)
            print(
                f"{sym:<14} | {sm['count']:>4} | {sm['win_pct']:>5.1f}% | "
                f"{sm['total_net']:>+7.2f}% | {sm['avg_r']:>+5.2f} | {sm['counts']:<12}"
            )

    csv_path = Path(args.csv_out)
    _write_csv(all_trades, csv_path)
    print(f"\nCSV exported to: {csv_path} ({len(all_trades)} simulated trades)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Standalone read-only ATR PnL & RVOL Lab.")
    parser.add_argument("--min-date", default="2026-12-09")
    parser.add_argument("--cost-pct", type=float, default=0.08)
    parser.add_argument("--csv-out", default="reports/atr_pnl_experiments.csv")
    args = parser.parse_args()
    asyncio.run(_main_async(args))


if __name__ == "__main__":
    main()
