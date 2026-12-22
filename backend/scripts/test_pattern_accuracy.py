"""Offline read-only replay accuracy tester for the real pattern recognisers.

Connects to TimescaleDB strictly in READ ONLY mode, replays bars one by one with zero
lookahead, judges outcomes within the same IST trading day, prints a report card and
15-row spot-check table, and exports all scored detections to CSV.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import os
from collections import defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import pandas_ta_classic as ta
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine

from backend.long_term.analyzer import detect_swing_setup
from backend.shared.config import Settings
from backend.shared.market_data.base import Candle
from backend.short_term.analyzer import detect_rsi_divergence

IST = ZoneInfo("Asia/Kolkata")
INDEX_SYMBOLS = frozenset({"NIFTY", "BANKNIFTY", "INDIAVIX"})
RSI_MIN_WARMUP = 39  # 14 bars RSI warmup + 24 lookback
SWING_MIN_WARMUP = 30


@dataclass(frozen=True)
class PatternDetection:
    symbol: str
    bar_idx: int
    timestamp_utc: datetime
    date_ist: str
    time_ist: str
    pattern_name: str
    direction: str
    entry: float
    close_after: float
    move_pct: float
    best_move_pct: float
    worst_drop_pct: float
    result: str
    zero_volume: bool


def _to_utc(ts: datetime) -> datetime:
    return ts.replace(tzinfo=UTC) if ts.tzinfo is None else ts.astimezone(UTC)


async def _load_candles_readonly(
    database_url: str,
    timeframe: str,
    symbols_filter: set[str] | None,
) -> dict[str, list[Candle]]:
    engine = create_async_engine(database_url, echo=False, pool_pre_ping=True)
    grouped: dict[str, list[Candle]] = defaultdict(list)
    try:
        async with engine.connect() as conn:
            await conn.execute(text("SET TRANSACTION READ ONLY"))
            if symbols_filter:
                stmt = text(
                    "SELECT symbol, symbol_token, timeframe, timestamp, "
                    "open, high, low, close, volume "
                    "FROM candles "
                    "WHERE timeframe = :tf AND symbol = ANY(:syms) "
                    "ORDER BY symbol ASC, timestamp ASC"
                )
                result = await conn.execute(
                    stmt,
                    {"tf": timeframe, "syms": sorted(symbols_filter)},
                )
            else:
                stmt = text(
                    "SELECT symbol, symbol_token, timeframe, timestamp, "
                    "open, high, low, close, volume "
                    "FROM candles "
                    "WHERE timeframe = :tf "
                    "ORDER BY symbol ASC, timestamp ASC"
                )
                result = await conn.execute(stmt, {"tf": timeframe})

            for row in result.mappings():
                sym = str(row["symbol"]).strip().upper()
                if not symbols_filter and sym in INDEX_SYMBOLS:
                    continue
                grouped[sym].append(
                    Candle(
                        symbol=sym,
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
    return dict(grouped)


def _score_detection(
    *,
    symbol: str,
    bars: list[Candle],
    idx: int,
    horizon: int,
    pattern_name: str,
    direction: str,
) -> tuple[PatternDetection | None, bool]:
    """Judge one detection strictly inside the same IST calendar date."""
    if idx + horizon >= len(bars):
        return None, True

    bar = bars[idx]
    future = bars[idx + 1 : idx + 1 + horizon]
    bar_ist = bar.timestamp.astimezone(IST)
    end_ist = future[-1].timestamp.astimezone(IST)
    if end_ist.date() != bar_ist.date():
        return None, True

    entry = float(bar.close)
    if entry <= 0.0:
        return None, True

    close_after = float(future[-1].close)
    high_max = max(float(b.high) for b in future)
    low_min = min(float(b.low) for b in future)

    if direction in {"BULLISH", "LONG"}:
        move_pct = (close_after - entry) / entry * 100.0
        best_move_pct = (high_max - entry) / entry * 100.0
        worst_drop_pct = (low_min - entry) / entry * 100.0
    else:
        move_pct = (entry - close_after) / entry * 100.0
        best_move_pct = (entry - low_min) / entry * 100.0
        worst_drop_pct = (entry - high_max) / entry * 100.0

    det = PatternDetection(
        symbol=symbol,
        bar_idx=idx,
        timestamp_utc=bar.timestamp,
        date_ist=bar_ist.strftime("%Y-%m-%d"),
        time_ist=bar_ist.strftime("%H:%M"),
        pattern_name=pattern_name,
        direction=direction,
        entry=round(entry, 2),
        close_after=round(close_after, 2),
        move_pct=round(move_pct, 4),
        best_move_pct=round(best_move_pct, 4),
        worst_drop_pct=round(worst_drop_pct, 4),
        result="WIN" if move_pct > 0.0 else "LOSS",
        zero_volume=(bar.volume == 0),
    )
    return det, False


def _replay_symbol(
    symbol: str,
    bars: list[Candle],
    horizon: int,
) -> tuple[list[PatternDetection], int, int]:
    """Replay a single symbol strictly bar-by-bar with zero lookahead."""
    if not bars:
        return [], 0, 0

    closes = pd.Series([b.close for b in bars], dtype=float)
    # pandas_ta RSI is strictly causal: value at index i depends only on bars[0..i].
    full_rsi = ta.rsi(closes, length=14)
    if full_rsi is None:
        full_rsi = pd.Series(dtype=float)

    detections: list[PatternDetection] = []
    skipped_eod = 0
    total_raw_detections = 0

    prev_div = "NONE"
    prev_swing = "NO_SETUP"
    start_idx = min(RSI_MIN_WARMUP, SWING_MIN_WARMUP)

    for i in range(start_idx, len(bars)):
        # 1. RSI Divergence (only bars[0..i] visible)
        if i + 1 >= 24 and not full_rsi.empty:
            div = detect_rsi_divergence(
                closes.iloc[: i + 1],
                full_rsi.iloc[: i + 1],
                lookback=24,
            )
            if div != "NONE" and div != prev_div:
                total_raw_detections += 1
                scored, was_eod = _score_detection(
                    symbol=symbol,
                    bars=bars,
                    idx=i,
                    horizon=horizon,
                    pattern_name="RSI_DIVERGENCE",
                    direction=div,
                )
                if was_eod:
                    skipped_eod += 1
                elif scored is not None:
                    detections.append(scored)
            prev_div = div

        # 2. Swing Setup (only bars[0..i] visible)
        if i + 1 >= SWING_MIN_WARMUP:
            setup_type, _, _ = detect_swing_setup(bars[: i + 1])
            if setup_type != "NO_SETUP" and setup_type != prev_swing:
                total_raw_detections += 1
                scored, was_eod = _score_detection(
                    symbol=symbol,
                    bars=bars,
                    idx=i,
                    horizon=horizon,
                    pattern_name=setup_type,
                    direction="LONG",
                )
                if was_eod:
                    skipped_eod += 1
                elif scored is not None:
                    detections.append(scored)
            prev_swing = setup_type

    return detections, total_raw_detections, skipped_eod


def _pick_spot_check_samples(
    detections: list[PatternDetection],
    limit: int = 15,
) -> list[PatternDetection]:
    """Select up to `limit` samples spread across (pattern_name, direction) and symbols."""
    if len(detections) <= limit:
        return list(detections)

    buckets: dict[tuple[str, str], list[PatternDetection]] = defaultdict(list)
    for det in detections:
        buckets[(det.pattern_name, det.direction)].append(det)

    # Order within each bucket to spread across distinct symbols before repeating.
    ordered_buckets: dict[tuple[str, str], list[PatternDetection]] = {}
    for key, items in sorted(buckets.items()):
        by_sym: dict[str, list[PatternDetection]] = defaultdict(list)
        for item in items:
            by_sym[item.symbol].append(item)
        interleaved: list[PatternDetection] = []
        sym_keys = sorted(by_sym)
        while any(by_sym[s] for s in sym_keys):
            for s in sym_keys:
                if by_sym[s]:
                    interleaved.append(by_sym[s].pop(0))
        ordered_buckets[key] = interleaved

    picked: list[PatternDetection] = []
    bucket_keys = sorted(ordered_buckets)
    while len(picked) < limit and any(ordered_buckets[k] for k in bucket_keys):
        for k in bucket_keys:
            if ordered_buckets[k] and len(picked) < limit:
                picked.append(ordered_buckets[k].pop(0))
    return picked


def _write_csv(detections: list[PatternDetection], csv_path: Path) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "symbol",
        "date_ist",
        "time_ist",
        "timestamp_utc",
        "pattern_name",
        "direction",
        "entry",
        "close_after",
        "move_pct",
        "best_move_pct",
        "worst_drop_pct",
        "result",
        "zero_volume",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for det in detections:
            writer.writerow(
                {
                    "symbol": det.symbol,
                    "date_ist": det.date_ist,
                    "time_ist": det.time_ist,
                    "timestamp_utc": det.timestamp_utc.isoformat(),
                    "pattern_name": det.pattern_name,
                    "direction": det.direction,
                    "entry": f"{det.entry:.2f}",
                    "close_after": f"{det.close_after:.2f}",
                    "move_pct": f"{det.move_pct:.4f}",
                    "best_move_pct": f"{det.best_move_pct:.4f}",
                    "worst_drop_pct": f"{det.worst_drop_pct:.4f}",
                    "result": det.result,
                    "zero_volume": det.zero_volume,
                }
            )


def _print_report(
    *,
    timeframe: str,
    horizon: int,
    total_candles: int,
    min_ist: datetime | None,
    max_ist: datetime | None,
    total_raw: int,
    skipped_eod: int,
    detections: list[PatternDetection],
    csv_path: Path,
) -> None:
    zero_vol_count = sum(1 for d in detections if d.zero_volume)
    date_range = (
        f"{min_ist.strftime('%Y-%m-%d %H:%M IST')} to {max_ist.strftime('%Y-%m-%d %H:%M IST')}"
        if min_ist and max_ist
        else "N/A"
    )
    print("=" * 98)
    print("PATTERN ACCURACY REPORT CARD (READ-ONLY TIME-MACHINE REPLAY)")
    print("=" * 98)
    print(f"Timeframe          : {timeframe}")
    print(f"Horizon            : {horizon} bars ({horizon * 5}m on 5m bars)")
    print(f"Total candles      : {total_candles}")
    print(f"Date range (IST)   : {date_range}")
    print(f"Total detections   : {total_raw}")
    print(f"Scored detections  : {len(detections)}")
    print(f"Skipped (EOD/tail) : {skipped_eod}")
    print(f"Zero-volume bars   : {zero_vol_count}")
    print()

    print(
        f"{'Pattern':<18} | {'Direction':<9} | {'Found':>5} | {'Wins':>4} | "
        f"{'Win Rate %':>10} | {'Avg Move %':>10} | {'Avg Best %':>10} | {'Avg Worst %':>11}"
    )
    print("-" * 98)
    by_pattern: dict[tuple[str, str], list[PatternDetection]] = defaultdict(list)
    for det in detections:
        by_pattern[(det.pattern_name, det.direction)].append(det)
    if not by_pattern:
        print("(No scored detections)")
    for (pname, direction), rows in sorted(by_pattern.items()):
        n = len(rows)
        wins = sum(1 for r in rows if r.result == "WIN")
        win_rate = wins / n * 100.0
        avg_move = sum(r.move_pct for r in rows) / n
        avg_best = sum(r.best_move_pct for r in rows) / n
        avg_worst = sum(r.worst_drop_pct for r in rows) / n
        print(
            f"{pname:<18} | {direction:<9} | {n:>5} | {wins:>4} | "
            f"{win_rate:>9.1f}% | {avg_move:>+9.3f}% | {avg_best:>+9.3f}% | {avg_worst:>+10.3f}%"
        )
    print()

    print(f"{'Symbol':<14} | {'Found':>5} | {'Wins':>4} | {'Win Rate %':>10} | {'Zero-Vol':>8}")
    print("-" * 52)
    by_symbol: dict[str, list[PatternDetection]] = defaultdict(list)
    for det in detections:
        by_symbol[det.symbol].append(det)
    for sym, rows in sorted(by_symbol.items()):
        n = len(rows)
        wins = sum(1 for r in rows if r.result == "WIN")
        zvol = sum(1 for r in rows if r.zero_volume)
        print(f"{sym:<14} | {n:>5} | {wins:>4} | {wins / n * 100.0:>9.1f}% | {zvol:>8}")
    print()

    print("EYEBALL SPOT-CHECK LIST (up to 15 spread samples)")
    print(
        f"{'Symbol':<13} | {'Date (IST)':<10} | {'Time':<5} | {'Pattern':<16} | "
        f"{'Direction':<9} | {'Entry':>8} | {'Close+H':>8} | {'Move %':>8} | {'Result':<6}"
    )
    print("-" * 98)
    for sample in _pick_spot_check_samples(detections, limit=15):
        print(
            f"{sample.symbol:<13} | {sample.date_ist:<10} | {sample.time_ist:<5} | "
            f"{sample.pattern_name:<16} | {sample.direction:<9} | "
            f"{sample.entry:>8.2f} | {sample.close_after:>8.2f} | "
            f"{sample.move_pct:>+7.3f}% | {sample.result:<6}"
        )
    print()
    print(f"CSV exported to: {csv_path}")


async def _main_async(args: argparse.Namespace) -> None:
    symbols_filter: set[str] | None = None
    if args.symbols:
        symbols_filter = {s.strip().upper() for s in args.symbols.split(",") if s.strip()}

    db_url = os.environ.get("DATABASE_URL") or Settings().database_url
    grouped = await _load_candles_readonly(db_url, args.timeframe, symbols_filter)

    all_detections: list[PatternDetection] = []
    total_candles = 0
    total_raw = 0
    skipped_eod = 0
    min_ts: datetime | None = None
    max_ts: datetime | None = None

    for sym in sorted(grouped):
        bars = grouped[sym]
        total_candles += len(bars)
        if bars:
            first_ist = bars[0].timestamp.astimezone(IST)
            last_ist = bars[-1].timestamp.astimezone(IST)
            min_ts = first_ist if min_ts is None else min(min_ts, first_ist)
            max_ts = last_ist if max_ts is None else max(max_ts, last_ist)
        dets, raw_cnt, eod_cnt = _replay_symbol(sym, bars, args.horizon)
        all_detections.extend(dets)
        total_raw += raw_cnt
        skipped_eod += eod_cnt

    csv_path = Path(args.csv_out)
    _write_csv(all_detections, csv_path)
    _print_report(
        timeframe=args.timeframe,
        horizon=args.horizon,
        total_candles=total_candles,
        min_ist=min_ts,
        max_ist=max_ts,
        total_raw=total_raw,
        skipped_eod=skipped_eod,
        detections=all_detections,
        csv_path=csv_path,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline read-only pattern accuracy replay.")
    parser.add_argument("--timeframe", default="FIVE_MINUTE")
    parser.add_argument("--horizon", type=int, default=6)
    parser.add_argument("--symbols", default=None)
    parser.add_argument("--csv-out", default="reports/pattern_accuracy_samples.csv")
    args = parser.parse_args()
    asyncio.run(_main_async(args))


if __name__ == "__main__":
    main()
