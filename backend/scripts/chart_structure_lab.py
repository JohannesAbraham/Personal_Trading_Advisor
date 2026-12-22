"""Standalone zero-lookahead Chart Structure Lab & read-only A/B time-machine replay.

Pure math functions inspect strictly `bars[:i + 1]` (never future candles).
Reads TimescaleDB strictly in READ ONLY mode and never modifies production tables.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import math
import os
from collections import defaultdict
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from typing import Literal
from zoneinfo import ZoneInfo

from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine

from backend.shared.config import Settings
from backend.shared.filters.exhaustion_sizing import calculate_atr14
from backend.shared.filters.regime import candles_to_dataframe
from backend.shared.market_data.base import Candle
from backend.short_term.analyzer import score_four_pillars

IST = ZoneInfo("Asia/Kolkata")
EXCLUDED_SYMBOLS = frozenset({"NIFTY", "BANKNIFTY", "INDIAVIX", "TATAMOTORS-EQ"})
SESSION_START_IST = time(9, 15)
SESSION_END_IST = time(15, 25)
COOLDOWN_SECONDS = 1800.0


@dataclass(frozen=True)
class SwingPivot:
    index: int
    timestamp: datetime
    price: float
    kind: Literal["HIGH", "LOW"]


@dataclass(frozen=True)
class SRZone:
    zone_price: float
    touch_count: int
    sources: tuple[str, ...]


@dataclass(frozen=True)
class SRContext:
    zones: list[SRZone]
    pdh: float | None
    pdl: float | None
    overhead_room_atr: float | None
    downside_room_atr: float | None


@dataclass(frozen=True)
class MarketStructureResult:
    trend: Literal["UPTREND", "DOWNTREND", "CHOP"]
    bos: Literal["BOS_LONG", "BOS_SHORT", "NONE"]
    latest_sh: float | None
    latest_sl: float | None


@dataclass(frozen=True)
class TrendlineResult:
    signal: Literal["TRENDLINE_LONG", "TRENDLINE_SHORT", "NONE"]
    trend_r2: float
    line_now: float | None
    line_prev: float | None
    slope: float | None


@dataclass(frozen=True)
class ExperimentRow:
    horizon_bars: int
    setup_name: str
    symbol: str
    date_ist: str
    time_ist: str
    timestamp_utc: datetime
    direction: Literal["LONG", "SHORT"]
    entry: float
    close_after: float
    move_pct: float
    best_move_pct: float
    worst_drop_pct: float
    raw_win: bool
    net_win: bool
    score: float
    rvol: float
    candle_quality: bool
    room_atr: float | None
    structure_trend: str
    trend_r2: float


def _to_utc(ts: datetime) -> datetime:
    return ts.replace(tzinfo=UTC) if ts.tzinfo is None else ts.astimezone(UTC)


def _safe_atr14(bars: list[Candle]) -> float:
    if not bars:
        return 0.0
    val = calculate_atr14(bars)
    return float(val) if math.isfinite(val) and val > 0.0 else 0.0


def find_confirmed_swings(
    bars: list[Candle],
    *,
    k: int = 3,
) -> tuple[list[SwingPivot], list[SwingPivot]]:
    """Return confirmed (swing_highs, swing_lows) using strictly p in [k, len(bars)-1-k]."""
    highs: list[SwingPivot] = []
    lows: list[SwingPivot] = []
    if k < 1 or len(bars) < (2 * k + 1):
        return highs, lows

    max_p = len(bars) - 1 - k
    for p in range(k, max_p + 1):
        bar_p = bars[p]
        left_hi = all(bar_p.high >= bars[j].high for j in range(p - k, p))
        right_hi = all(bar_p.high > bars[j].high for j in range(p + 1, p + k + 1))
        if left_hi and right_hi:
            highs.append(
                SwingPivot(
                    index=p,
                    timestamp=_to_utc(bar_p.timestamp),
                    price=float(bar_p.high),
                    kind="HIGH",
                )
            )

        left_lo = all(bar_p.low <= bars[j].low for j in range(p - k, p))
        right_lo = all(bar_p.low < bars[j].low for j in range(p + 1, p + k + 1))
        if left_lo and right_lo:
            lows.append(
                SwingPivot(
                    index=p,
                    timestamp=_to_utc(bar_p.timestamp),
                    price=float(bar_p.low),
                    kind="LOW",
                )
            )

    return highs, lows


def compute_prev_day_levels(bars: list[Candle]) -> tuple[float | None, float | None]:
    """Return (PDH, PDL) from the most recent completed prior IST date in bars."""
    if not bars:
        return None, None
    current_date = _to_utc(bars[-1].timestamp).astimezone(IST).date()
    by_date: dict[date, list[Candle]] = defaultdict(list)
    for b in bars:
        d = _to_utc(b.timestamp).astimezone(IST).date()
        if d < current_date:
            by_date[d].append(b)
    if not by_date:
        return None, None
    prev_date = max(by_date)
    prev_bars = by_date[prev_date]
    return max(float(b.high) for b in prev_bars), min(float(b.low) for b in prev_bars)


def build_sr_zones(
    bars: list[Candle],
    *,
    atr14: float | None = None,
    k: int = 3,
    swing_highs: list[SwingPivot] | None = None,
    swing_lows: list[SwingPivot] | None = None,
) -> SRContext:
    """Cluster confirmed swing highs/lows and PDH/PDL within 0.5*ATR14 into S/R zones."""
    if not bars:
        return SRContext([], None, None, None, None)

    atr = atr14 if atr14 is not None else _safe_atr14(bars)
    if swing_highs is None or swing_lows is None:
        sh, sl = find_confirmed_swings(bars, k=k)
    else:
        sh, sl = swing_highs, swing_lows

    pdh, pdl = compute_prev_day_levels(bars)
    levels: list[tuple[float, str]] = [(s.price, "SH") for s in sh]
    levels.extend((s.price, "SL") for s in sl)
    if pdh is not None:
        levels.append((pdh, "PDH"))
    if pdl is not None:
        levels.append((pdl, "PDL"))

    if not levels:
        return SRContext([], pdh, pdl, None, None)

    levels.sort(key=lambda item: item[0])
    tol = 0.5 * atr if atr > 0.0 else 0.0
    clusters: list[list[tuple[float, str]]] = [[levels[0]]]
    for price, src in levels[1:]:
        cur = clusters[-1]
        mean_price = sum(p for p, _ in cur) / len(cur)
        if price - mean_price <= tol:
            cur.append((price, src))
        else:
            clusters.append([(price, src)])

    zones = [
        SRZone(
            zone_price=round(sum(p for p, _ in grp) / len(grp), 4),
            touch_count=len(grp),
            sources=tuple(sorted({s for _, s in grp})),
        )
        for grp in clusters
    ]

    close = float(bars[-1].close)
    overhead_room: float | None = None
    downside_room: float | None = None
    if atr > 0.0:
        res_above = [z.zone_price for z in zones if z.zone_price > close]
        sup_below = [z.zone_price for z in zones if z.zone_price < close]
        if res_above:
            overhead_room = round((min(res_above) - close) / atr, 4)
        if sup_below:
            downside_room = round((close - max(sup_below)) / atr, 4)

    return SRContext(
        zones=zones,
        pdh=pdh,
        pdl=pdl,
        overhead_room_atr=overhead_room,
        downside_room_atr=downside_room,
    )


def evaluate_market_structure(
    bars: list[Candle],
    *,
    k: int = 3,
    swing_highs: list[SwingPivot] | None = None,
    swing_lows: list[SwingPivot] | None = None,
) -> MarketStructureResult:
    """Classify HH/HL vs LH/LL trend and detect fresh Break of Structure on last closed bar."""
    if swing_highs is None or swing_lows is None:
        sh, sl = find_confirmed_swings(bars, k=k)
    else:
        sh, sl = swing_highs, swing_lows

    trend: Literal["UPTREND", "DOWNTREND", "CHOP"] = "CHOP"
    if len(sh) >= 2 and len(sl) >= 2:
        sh1, sh2 = sh[-2].price, sh[-1].price
        sl1, sl2 = sl[-2].price, sl[-1].price
        if sh2 > sh1 and sl2 > sl1:
            trend = "UPTREND"
        elif sh2 < sh1 and sl2 < sl1:
            trend = "DOWNTREND"

    latest_sh = sh[-1].price if sh else None
    latest_sl = sl[-1].price if sl else None
    bos: Literal["BOS_LONG", "BOS_SHORT", "NONE"] = "NONE"
    if len(bars) >= 2:
        prev_close = float(bars[-2].close)
        curr_close = float(bars[-1].close)
        if latest_sh is not None and prev_close <= latest_sh and curr_close > latest_sh:
            bos = "BOS_LONG"
        elif latest_sl is not None and prev_close >= latest_sl and curr_close < latest_sl:
            bos = "BOS_SHORT"

    return MarketStructureResult(
        trend=trend,
        bos=bos,
        latest_sh=latest_sh,
        latest_sl=latest_sl,
    )


def compute_linear_regression_r2(closes: list[float], window: int = 20) -> float:
    """Return rolling linear regression R^2 in [0.0, 1.0] over the last `window` closes."""
    vals = closes[-window:] if window > 0 else closes
    n = len(vals)
    if n < 2:
        return 0.0
    mean_x = (n - 1) / 2.0
    mean_y = sum(vals) / n
    ss_xx = sum((x - mean_x) ** 2 for x in range(n))
    ss_yy = sum((y - mean_y) ** 2 for y in vals)
    if ss_xx <= 0.0 or ss_yy <= 0.0:
        return 0.0
    ss_xy = sum((x - mean_x) * (vals[x] - mean_y) for x in range(n))
    r2 = (ss_xy * ss_xy) / (ss_xx * ss_yy)
    if not math.isfinite(r2):
        return 0.0
    return round(max(0.0, min(1.0, r2)), 4)


def detect_trendline_breakout(
    bars: list[Candle],
    *,
    atr14: float | None = None,
    k: int = 3,
    lookback_bars: int = 40,
    swing_highs: list[SwingPivot] | None = None,
    swing_lows: list[SwingPivot] | None = None,
) -> TrendlineResult:
    """Detect objective diagonal resistance/support breakouts using confirmed swings."""
    trend_r2 = compute_linear_regression_r2([float(b.close) for b in bars], window=20)
    if len(bars) < 2:
        return TrendlineResult("NONE", trend_r2, None, None, None)

    atr = atr14 if atr14 is not None else _safe_atr14(bars)
    if swing_highs is None or swing_lows is None:
        sh_all, sl_all = find_confirmed_swings(bars, k=k)
    else:
        sh_all, sl_all = swing_highs, swing_lows

    i = len(bars) - 1
    start_idx = max(0, len(bars) - lookback_bars)
    recent_sh = [s for s in sh_all if s.index >= start_idx]
    recent_sl = [s for s in sl_all if s.index >= start_idx]
    prev_close = float(bars[i - 1].close)
    curr_close = float(bars[i].close)

    # Descending resistance line -> LONG breakout
    if len(recent_sh) >= 2:
        p1, p2 = recent_sh[-2], recent_sh[-1]
        if (p2.index - p1.index) >= 4 and p2.price < p1.price:
            slope = (p2.price - p1.price) / (p2.index - p1.index)
            line_now = p2.price + slope * (i - p2.index)
            line_prev = p2.price + slope * ((i - 1) - p2.index)
            clean_line = all(
                float(bars[j].close)
                <= (p2.price + slope * (j - p2.index)) + 0.25 * atr
                for j in range(p2.index + 1, i)
            )
            if clean_line and prev_close <= line_prev and curr_close > line_now:
                return TrendlineResult(
                    "TRENDLINE_LONG",
                    trend_r2,
                    round(line_now, 4),
                    round(line_prev, 4),
                    round(slope, 6),
                )

    # Ascending support line -> SHORT breakdown
    if len(recent_sl) >= 2:
        p1, p2 = recent_sl[-2], recent_sl[-1]
        if (p2.index - p1.index) >= 4 and p2.price > p1.price:
            slope = (p2.price - p1.price) / (p2.index - p1.index)
            line_now = p2.price + slope * (i - p2.index)
            line_prev = p2.price + slope * ((i - 1) - p2.index)
            clean_line = all(
                float(bars[j].close)
                >= (p2.price + slope * (j - p2.index)) - 0.25 * atr
                for j in range(p2.index + 1, i)
            )
            if clean_line and prev_close >= line_prev and curr_close < line_now:
                return TrendlineResult(
                    "TRENDLINE_SHORT",
                    trend_r2,
                    round(line_now, 4),
                    round(line_prev, 4),
                    round(slope, 6),
                )

    return TrendlineResult("NONE", trend_r2, None, None, None)


def check_candle_quality(bar: Candle, direction: Literal["LONG", "SHORT"]) -> bool:
    """Return True if candle body and close position confirm the requested direction."""
    bar_range = float(bar.high) - float(bar.low)
    close_pos = (float(bar.close) - float(bar.low)) / bar_range if bar_range > 0.0 else 0.5
    if direction == "LONG":
        return float(bar.close) > float(bar.open) and close_pos >= 0.65
    return float(bar.close) < float(bar.open) and close_pos <= 0.35


def _resample_5m_to_30m(bars_5m: list[Candle]) -> list[Candle]:
    if not bars_5m:
        return []
    df = candles_to_dataframe(bars_5m)
    resampled = (
        df.set_index("timestamp")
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
    sym = bars_5m[-1].symbol
    tok = bars_5m[-1].symbol_token
    return [
        Candle(
            symbol=sym,
            symbol_token=tok,
            timeframe="THIRTY_MINUTE",
            timestamp=_to_utc(ts.to_pydatetime()),
            open=float(row["open"]),
            high=float(row["high"]),
            low=float(row["low"]),
            close=float(row["close"]),
            volume=int(row["volume"]),
        )
        for ts, row in resampled.iterrows()
    ]


async def _load_timeframe_readonly(
    database_url: str,
    timeframe: str,
) -> list[Candle]:
    engine = create_async_engine(database_url, echo=False, pool_pre_ping=True)
    rows_out: list[Candle] = []
    try:
        async with engine.connect() as conn:
            await conn.execute(text("SET TRANSACTION READ ONLY"))
            stmt = text(
                "SELECT symbol, symbol_token, timeframe, timestamp, "
                "open, high, low, close, volume "
                "FROM candles WHERE timeframe = :tf "
                "ORDER BY symbol ASC, timestamp ASC"
            )
            result = await conn.execute(stmt, {"tf": timeframe})
            for row in result.mappings():
                rows_out.append(
                    Candle(
                        symbol=str(row["symbol"]).strip().upper(),
                        symbol_token=str(row["symbol_token"]),
                        timeframe=str(row["timeframe"]),  # type: ignore[arg-type]
                        timestamp=_to_utc(row["timestamp"]),
                        open=float(row["open"]),
                        high=float(row["high"]),
                        low=float(row["low"]),
                        close=float(row["close"]),
                        volume=int(row["volume"]),
                    )
                )
    finally:
        await engine.dispose()
    return rows_out


def _filter_real_sessions(
    candles: list[Candle],
    min_date: date,
) -> tuple[dict[str, list[Candle]], int]:
    grouped: dict[str, list[Candle]] = defaultdict(list)
    excluded = 0
    for c in candles:
        if c.symbol in EXCLUDED_SYMBOLS:
            excluded += 1
            continue
        ts_ist = c.timestamp.astimezone(IST)
        if ts_ist.date() < min_date:
            excluded += 1
            continue
        if ts_ist.weekday() >= 5:
            excluded += 1
            continue
        t = ts_ist.time()
        if t < SESSION_START_IST or t > SESSION_END_IST:
            excluded += 1
            continue
        grouped[c.symbol].append(c)
    return dict(grouped), excluded


def _score_horizon(
    *,
    bars: list[Candle],
    idx: int,
    horizon: int,
    cost_pct: float,
    setup_name: str,
    direction: Literal["LONG", "SHORT"],
    score: float,
    rvol: float,
    candle_quality: bool,
    room_atr: float | None,
    structure_trend: str,
    trend_r2: float,
) -> ExperimentRow | None:
    if idx + horizon >= len(bars):
        return None
    bar = bars[idx]
    future = bars[idx + 1 : idx + 1 + horizon]
    bar_ist = bar.timestamp.astimezone(IST)
    end_ist = future[-1].timestamp.astimezone(IST)
    if end_ist.date() != bar_ist.date():
        return None
    entry = float(bar.close)
    if entry <= 0.0:
        return None

    close_after = float(future[-1].close)
    high_max = max(float(b.high) for b in future)
    low_min = min(float(b.low) for b in future)
    if direction == "LONG":
        move_pct = (close_after - entry) / entry * 100.0
        best_move_pct = (high_max - entry) / entry * 100.0
        worst_drop_pct = (low_min - entry) / entry * 100.0
    else:
        move_pct = (entry - close_after) / entry * 100.0
        best_move_pct = (entry - low_min) / entry * 100.0
        worst_drop_pct = (entry - high_max) / entry * 100.0

    return ExperimentRow(
        horizon_bars=horizon,
        setup_name=setup_name,
        symbol=bar.symbol,
        date_ist=bar_ist.strftime("%Y-%m-%d"),
        time_ist=bar_ist.strftime("%H:%M"),
        timestamp_utc=bar.timestamp,
        direction=direction,
        entry=round(entry, 2),
        close_after=round(close_after, 2),
        move_pct=round(move_pct, 4),
        best_move_pct=round(best_move_pct, 4),
        worst_drop_pct=round(worst_drop_pct, 4),
        raw_win=(move_pct > 0.0),
        net_win=(move_pct > cost_pct),
        score=round(score, 2),
        rvol=round(rvol, 2),
        candle_quality=candle_quality,
        room_atr=room_atr,
        structure_trend=structure_trend,
        trend_r2=trend_r2,
    )


def _replay_symbol(
    symbol: str,
    bars_5m: list[Candle],
    bars_30m_db: list[Candle],
    horizons: tuple[int, ...],
    cost_pct: float,
) -> list[ExperimentRow]:
    results: list[ExperimentRow] = []
    last_fired: dict[tuple[str, str], datetime] = {}

    if len(bars_5m) <= 40:
        return results

    first_5m_ts = bars_5m[0].timestamp
    prior_30m = [
        b for b in bars_30m_db if (b.timestamp + timedelta(minutes=30)) <= first_5m_ts
    ]

    for i in range(40, len(bars_5m)):
        bars_slice = bars_5m[: i + 1]
        bar = bars_slice[-1]
        atr14 = _safe_atr14(bars_slice)
        sh, sl = find_confirmed_swings(bars_slice, k=3)
        sr = build_sr_zones(bars_slice, atr14=atr14, swing_highs=sh, swing_lows=sl)
        ms = evaluate_market_structure(bars_slice, swing_highs=sh, swing_lows=sl)
        tl = detect_trendline_breakout(
            bars_slice,
            atr14=atr14,
            swing_highs=sh,
            swing_lows=sl,
        )

        # Strictly causal 30m bars (prior completed DB 30m + resampled live 5m[:i+1]).
        cur_cutoff = bar.timestamp + timedelta(minutes=5)
        resampled_30m = [
            b for b in _resample_5m_to_30m(bars_slice) if b.timestamp < cur_cutoff
        ]
        bars_30m_causal = prior_30m + resampled_30m
        if not bars_30m_causal:
            bars_30m_causal = bars_slice

        long_p, long_f = score_four_pillars(
            candles_5m=bars_slice,
            candles_30m=bars_30m_causal,
            direction="LONG",
        )
        short_p, short_f = score_four_pillars(
            candles_5m=bars_slice,
            candles_30m=bars_30m_causal,
            direction="SHORT",
        )
        if long_p.total_score >= short_p.total_score:
            best_dir: Literal["LONG", "SHORT"] = "LONG"
            best_score = long_p.total_score
            rvol = float(long_f["rvol"])
        else:
            best_dir = "SHORT"
            best_score = short_p.total_score
            rvol = float(short_f["rvol"])

        cq_long = check_candle_quality(bar, "LONG")
        cq_short = check_candle_quality(bar, "SHORT")
        best_cq = cq_long if best_dir == "LONG" else cq_short
        best_room = sr.overhead_room_atr if best_dir == "LONG" else sr.downside_room_atr
        room_ok = best_room is None or best_room >= 1.0
        struct_agrees = (
            best_dir == "LONG"
            and (
                ms.trend == "UPTREND"
                or ms.bos == "BOS_LONG"
                or tl.signal == "TRENDLINE_LONG"
            )
        ) or (
            best_dir == "SHORT"
            and (
                ms.trend == "DOWNTREND"
                or ms.bos == "BOS_SHORT"
                or tl.signal == "TRENDLINE_SHORT"
            )
        )

        candidates: list[tuple[str, Literal["LONG", "SHORT"], float, bool, float | None]] = []
        if tl.signal == "TRENDLINE_LONG":
            candidates.append(("TRENDLINE", "LONG", best_score, cq_long, sr.overhead_room_atr))
            if rvol >= 1.2 and cq_long:
                candidates.append(
                    ("TRENDLINE+RVOL+CQ", "LONG", best_score, True, sr.overhead_room_atr)
                )
        elif tl.signal == "TRENDLINE_SHORT":
            candidates.append(("TRENDLINE", "SHORT", best_score, cq_short, sr.downside_room_atr))
            if rvol >= 1.2 and cq_short:
                candidates.append(
                    ("TRENDLINE+RVOL+CQ", "SHORT", best_score, True, sr.downside_room_atr)
                )

        if ms.bos == "BOS_LONG":
            candidates.append(("BOS", "LONG", best_score, cq_long, sr.overhead_room_atr))
            if rvol >= 1.2 and cq_long:
                candidates.append(("BOS+RVOL+CQ", "LONG", best_score, True, sr.overhead_room_atr))
        elif ms.bos == "BOS_SHORT":
            candidates.append(("BOS", "SHORT", best_score, cq_short, sr.downside_room_atr))
            if rvol >= 1.2 and cq_short:
                candidates.append(
                    ("BOS+RVOL+CQ", "SHORT", best_score, True, sr.downside_room_atr)
                )

        if best_score >= 65.0:
            candidates.append(("A_4P>=65", best_dir, best_score, best_cq, best_room))
            if best_cq:
                candidates.append(("B_4P>=65+CQ", best_dir, best_score, True, best_room))
            if room_ok:
                candidates.append(("C_4P>=65+ROOM", best_dir, best_score, best_cq, best_room))
            if best_cq and room_ok:
                candidates.append(("D_4P>=65+CQ+ROOM", best_dir, best_score, True, best_room))
            if struct_agrees:
                candidates.append(("E_4P>=65+STRUCT", best_dir, best_score, best_cq, best_room))
        if best_score >= 75.0:
            candidates.append(("A_4P>=75", best_dir, best_score, best_cq, best_room))
            if best_cq:
                candidates.append(("B_4P>=75+CQ", best_dir, best_score, True, best_room))

        for setup_name, direction, sc, cq_flag, room_val in candidates:
            cd_key = (symbol, f"{setup_name}:{direction}")
            prev_ts = last_fired.get(cd_key)
            if prev_ts is not None and (bar.timestamp - prev_ts).total_seconds() < COOLDOWN_SECONDS:
                continue
            last_fired[cd_key] = bar.timestamp
            for hz in horizons:
                row = _score_horizon(
                    bars=bars_5m,
                    idx=i,
                    horizon=hz,
                    cost_pct=cost_pct,
                    setup_name=setup_name,
                    direction=direction,
                    score=sc,
                    rvol=rvol,
                    candle_quality=cq_flag,
                    room_atr=room_val,
                    structure_trend=ms.trend,
                    trend_r2=tl.trend_r2,
                )
                if row is not None:
                    results.append(row)

    return results


def _print_summary_table(
    rows: list[ExperimentRow],
    horizon: int,
    cost_pct: float,
) -> None:
    filtered = [r for r in rows if r.horizon_bars == horizon]
    print(
        f"\n=== REPORT CARD: {horizon} BARS ({horizon * 5} MIN) | "
        f"COST HURDLE {cost_pct:.2f}% ==="
    )
    header = (
        f"{'Setup':<19} | {'Dir':<5} | {'Count':>5} | {'Raw Win%':>8} | "
        f"{'Net Win%':>8} | {'Avg Move%':>9} | {'Avg Best%':>9} | {'Avg Worst%':>10}"
    )
    print(header)
    print("-" * len(header))
    if not filtered:
        print("(No scored detections)")
        return

    grouped: dict[tuple[str, str], list[ExperimentRow]] = defaultdict(list)
    for r in filtered:
        grouped[(r.setup_name, r.direction)].append(r)

    for (setup_name, direction), items in sorted(grouped.items()):
        n = len(items)
        raw_wr = sum(1 for x in items if x.raw_win) / n * 100.0
        net_wr = sum(1 for x in items if x.net_win) / n * 100.0
        avg_move = sum(x.move_pct for x in items) / n
        avg_best = sum(x.best_move_pct for x in items) / n
        avg_worst = sum(x.worst_drop_pct for x in items) / n
        print(
            f"{setup_name:<19} | {direction:<5} | {n:>5} | {raw_wr:>7.1f}% | "
            f"{net_wr:>7.1f}% | {avg_move:>+8.3f}% | {avg_best:>+8.3f}% | {avg_worst:>+9.3f}%"
        )


def _pick_spot_checks(
    rows: list[ExperimentRow],
    horizon: int,
    limit: int = 15,
) -> list[ExperimentRow]:
    pool = [r for r in rows if r.horizon_bars == horizon]
    buckets: dict[str, list[ExperimentRow]] = {
        "TRENDLINE": [r for r in pool if r.setup_name.startswith("TRENDLINE")],
        "BOS": [r for r in pool if r.setup_name.startswith("BOS")],
        "4PILLAR": [r for r in pool if r.setup_name.startswith(("A_", "B_", "C_", "D_", "E_"))],
    }
    picked: list[ExperimentRow] = []
    keys = ["TRENDLINE", "BOS", "4PILLAR"]
    while len(picked) < limit and any(buckets[k] for k in keys):
        for k in keys:
            if buckets[k] and len(picked) < limit:
                picked.append(buckets[k].pop(0))
    return picked


def _write_csv(rows: list[ExperimentRow], csv_path: Path) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "horizon_bars",
        "setup_name",
        "symbol",
        "date_ist",
        "time_ist",
        "timestamp_utc",
        "direction",
        "entry",
        "close_after",
        "move_pct",
        "best_move_pct",
        "worst_drop_pct",
        "raw_win",
        "net_win",
        "score",
        "rvol",
        "candle_quality",
        "room_atr",
        "structure_trend",
        "trend_r2",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow(
                {
                    "horizon_bars": r.horizon_bars,
                    "setup_name": r.setup_name,
                    "symbol": r.symbol,
                    "date_ist": r.date_ist,
                    "time_ist": r.time_ist,
                    "timestamp_utc": r.timestamp_utc.isoformat(),
                    "direction": r.direction,
                    "entry": f"{r.entry:.2f}",
                    "close_after": f"{r.close_after:.2f}",
                    "move_pct": f"{r.move_pct:.4f}",
                    "best_move_pct": f"{r.best_move_pct:.4f}",
                    "worst_drop_pct": f"{r.worst_drop_pct:.4f}",
                    "raw_win": r.raw_win,
                    "net_win": r.net_win,
                    "score": f"{r.score:.2f}",
                    "rvol": f"{r.rvol:.2f}",
                    "candle_quality": r.candle_quality,
                    "room_atr": "" if r.room_atr is None else f"{r.room_atr:.4f}",
                    "structure_trend": r.structure_trend,
                    "trend_r2": f"{r.trend_r2:.4f}",
                }
            )


async def _main_async(args: argparse.Namespace) -> None:
    min_date = date.fromisoformat(args.min_date)
    horizons = tuple(dict.fromkeys([args.horizon, 12]))
    db_url = os.environ.get("DATABASE_URL") or Settings().database_url

    raw_5m = await _load_timeframe_readonly(db_url, "FIVE_MINUTE")
    raw_30m = await _load_timeframe_readonly(db_url, "THIRTY_MINUTE")
    grouped_5m, excluded_5m = _filter_real_sessions(raw_5m, min_date)
    grouped_30m, excluded_30m = _filter_real_sessions(raw_30m, min_date)

    print("=" * 98)
    print("CHART STRUCTURE & TIME-MACHINE A/B LAB (STRICTLY READ-ONLY)")
    print("=" * 98)
    print(f"Min IST date       : {min_date.isoformat()}")
    print(f"Raw 5m rows        : {len(raw_5m)} | Kept: {sum(len(v) for v in grouped_5m.values())}")
    print(f"Excluded 5m rows   : {excluded_5m} (mock/off-hours/weekend/index/TATAMOTORS-EQ)")
    print(f"Excluded 30m rows  : {excluded_30m}")
    print(f"Symbols replayed   : {', '.join(sorted(grouped_5m))}")
    print(f"Cost hurdle (%)    : {args.cost_pct:.2f}%")

    all_rows: list[ExperimentRow] = []
    for sym in sorted(grouped_5m):
        all_rows.extend(
            _replay_symbol(
                sym,
                grouped_5m[sym],
                grouped_30m.get(sym, []),
                horizons,
                args.cost_pct,
            )
        )

    csv_path = Path(args.csv_out)
    _write_csv(all_rows, csv_path)
    for hz in horizons:
        _print_summary_table(all_rows, hz, args.cost_pct)

    print(f"\n=== IST SPOT-CHECK SAMPLES ({args.horizon} BARS / {args.horizon * 5} MIN) ===")
    s_head = (
        f"{'Symbol':<13} | {'Date (IST)':<10} | {'Time':<5} | {'Setup':<18} | "
        f"{'Dir':<5} | {'Entry':>8} | {'Close+H':>8} | {'Move%':>8} | {'NetWin':<6}"
    )
    print(s_head)
    print("-" * len(s_head))
    for s in _pick_spot_checks(all_rows, args.horizon, limit=15):
        print(
            f"{s.symbol:<13} | {s.date_ist:<10} | {s.time_ist:<5} | {s.setup_name:<18} | "
            f"{s.direction:<5} | {s.entry:>8.2f} | {s.close_after:>8.2f} | "
            f"{s.move_pct:>+7.3f}% | {str(s.net_win):<6}"
        )
    print(f"\nCSV exported to: {csv_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Standalone read-only Chart Structure Lab.")
    parser.add_argument("--min-date", default="2026-12-09")
    parser.add_argument("--horizon", type=int, default=6)
    parser.add_argument("--cost-pct", type=float, default=0.08)
    parser.add_argument("--csv-out", default="reports/chart_structure_experiments.csv")
    args = parser.parse_args()
    asyncio.run(_main_async(args))


if __name__ == "__main__":
    main()
