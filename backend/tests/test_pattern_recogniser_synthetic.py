"""Synthetic textbook unit tests for real pattern recognisers (read-only against prod code)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pandas as pd
import pandas_ta_classic as ta
import pytest

from backend.long_term.analyzer import detect_swing_setup
from backend.shared.market_data.base import Candle
from backend.short_term.analyzer import detect_rsi_divergence, score_four_pillars


def _make_bars(
    rows: list[tuple[float, float, float, float, int]],
    *,
    symbol: str = "SYNTH-EQ",
    timeframe: str = "ONE_DAY",
    step_minutes: int = 1440,
) -> list[Candle]:
    start = datetime(2026, 1, 1, 3, 45, tzinfo=UTC)
    return [
        Candle(
            symbol=symbol,
            symbol_token="9999",
            timeframe=timeframe,  # type: ignore[arg-type]
            timestamp=start + timedelta(minutes=step_minutes * idx),
            open=round(o, 2),
            high=round(h, 2),
            low=round(lo, 2),
            close=round(c, 2),
            volume=vol,
        )
        for idx, (o, h, lo, c, vol) in enumerate(rows)
    ]


def test_rsi_divergence_textbook_bullish() -> None:
    # First half trough at 95.0 (RSI 28.0); second half lower low at 92.0 (RSI 36.0 > 28 + 3)
    closes = pd.Series(
        [
            104.0, 102.0, 100.0, 98.0, 96.0, 95.0,
            97.0, 99.0, 101.0, 102.0, 100.0, 98.0,
            97.0, 96.0, 95.0, 94.0, 93.0, 92.0,
            94.0, 96.0, 97.0, 98.0, 99.0, 100.0,
        ]
    )
    rsis = pd.Series(
        [
            50.0, 45.0, 40.0, 35.0, 31.0, 28.0,
            34.0, 40.0, 46.0, 50.0, 48.0, 45.0,
            43.0, 41.0, 39.0, 38.0, 37.0, 36.0,
            41.0, 45.0, 48.0, 50.0, 52.0, 54.0,
        ]
    )
    assert detect_rsi_divergence(closes, rsis, lookback=24) == "BULLISH"


def test_rsi_divergence_textbook_bearish() -> None:
    # First half peak at 110.0 (RSI 74.0); second half higher high at 113.0 (RSI 64.0 < 74 - 3)
    closes = pd.Series(
        [
            101.0, 103.0, 105.0, 107.0, 109.0, 110.0,
            108.0, 106.0, 104.0, 103.0, 105.0, 107.0,
            108.0, 109.0, 110.0, 111.0, 112.0, 113.0,
            111.0, 109.0, 107.0, 106.0, 105.0, 104.0,
        ]
    )
    rsis = pd.Series(
        [
            52.0, 57.0, 62.0, 67.0, 71.0, 74.0,
            68.0, 62.0, 56.0, 52.0, 55.0, 58.0,
            59.0, 60.0, 61.0, 62.0, 63.0, 64.0,
            58.0, 54.0, 50.0, 48.0, 46.0, 44.0,
        ]
    )
    assert detect_rsi_divergence(closes, rsis, lookback=24) == "BEARISH"


def test_rsi_divergence_end_to_end_with_pandas_ta_rsi() -> None:
    # Build OHLCV prices whose computed RSI(14) makes a higher low on a lower price low.
    closes_list = [
        # Warmup uptrend + gentle drift
        *[120.0 - i * 0.2 for i in range(16)],
        # First sharp sell-off trough (deep RSI drop)
        112.0, 108.0, 104.0, 100.0, 96.0, 94.0, 93.0,
        # Rebound rally
        96.0, 100.0, 104.0, 106.0, 105.0, 103.0, 101.0,
        # Slower grind to slightly lower close (92.5 < 93.0) with milder RSI
        99.5, 98.0, 96.5, 95.0, 93.5, 92.5,
        # Small bounce at end
        94.0, 95.5, 96.0, 96.5,
    ]
    close_s = pd.Series(closes_list, dtype=float)
    rsi_s = ta.rsi(close_s, length=14)
    assert rsi_s is not None
    assert detect_rsi_divergence(close_s, rsi_s, lookback=24) == "BULLISH"


def test_swing_textbook_low_atr_breakout() -> None:
    # 210 bars uptrend -> 25 bars tight low-ATR base -> high-volume breakout above 15-bar high
    rows: list[tuple[float, float, float, float, int]] = []
    for i in range(210):
        px = 100.0 + i * 0.4
        rows.append((px - 0.8, px + 1.5, px - 1.5, px, 100_000))
    base_px = rows[-1][3]
    for i in range(25):
        px = base_px + (0.15 if i % 2 == 0 else -0.15)
        rows.append((px - 0.1, px + 0.35, px - 0.35, px, 90_000))
    # Breakout bar clears base resistance with >1.25x average volume
    rows.append((base_px + 0.2, base_px + 4.5, base_px, base_px + 4.0, 220_000))

    daily = _make_bars(rows, timeframe="ONE_DAY", step_minutes=1440)
    setup_type, score, metrics = detect_swing_setup(daily)
    assert setup_type == "LOW_ATR_BREAKOUT"
    assert score >= 84.0
    assert metrics["ema20"] > metrics["ema50"]
    assert metrics["atr_compression_ratio"] is not None
    assert metrics["atr_compression_ratio"] <= 1.05


def test_swing_textbook_trend_pullback() -> None:
    # 225 bars steady uptrend -> 6-bar pullback near EMA20 -> bullish bounce close above EMA20
    rows: list[tuple[float, float, float, float, int]] = []
    for i in range(225):
        px = 100.0 + i * 0.45
        rows.append((px - 0.4, px + 0.9, px - 0.9, px, 100_000))
    peak = rows[-1][3]
    for i in range(6):
        px = peak - (i + 1) * 0.65
        rows.append((px + 0.3, px + 0.7, px - 0.7, px, 95_000))
    # Bullish bounce candle touching near EMA20 and closing higher
    bounce_low = rows[-1][3] - 1.0
    bounce_open = rows[-1][3] - 0.2
    bounce_close = bounce_open + 1.8
    rows.append((bounce_open, bounce_close + 0.4, bounce_low, bounce_close, 105_000))

    daily = _make_bars(rows, timeframe="ONE_DAY", step_minutes=1440)
    setup_type, score, metrics = detect_swing_setup(daily)
    assert setup_type == "TREND_PULLBACK"
    assert score >= 80.0
    assert metrics["ema20"] > metrics["ema50"] > metrics["ema200"]
    assert 42.0 <= metrics["rsi14"] <= 66.0


def test_baseline_flat_boring_candles_no_false_detections() -> None:
    # Tiny alternating bodies, steady volume -> zero divergence, NO_SETUP, below intraday threshold
    rows: list[tuple[float, float, float, float, int]] = []
    for i in range(240):
        px = 500.0 + (0.05 if i % 2 == 0 else -0.05)
        rows.append((px, px + 0.1, px - 0.1, px, 50_000))

    bars_1d = _make_bars(rows, timeframe="ONE_DAY", step_minutes=1440)
    close_s = pd.Series([b.close for b in bars_1d], dtype=float)
    rsi_s = ta.rsi(close_s, length=14)
    assert rsi_s is not None
    assert detect_rsi_divergence(close_s, rsi_s, lookback=24) == "NONE"

    setup_type, score, _ = detect_swing_setup(bars_1d)
    assert setup_type == "NO_SETUP"
    assert score < 75.0

    bars_5m = _make_bars(rows[-60:], timeframe="FIVE_MINUTE", step_minutes=5)
    breakdown_long, _ = score_four_pillars(
        candles_5m=bars_5m,
        candles_30m=bars_5m,
        direction="LONG",
    )
    breakdown_short, _ = score_four_pillars(
        candles_5m=bars_5m,
        candles_30m=bars_5m,
        direction="SHORT",
    )
    assert breakdown_long.total_score < 75.0
    assert breakdown_short.total_score < 75.0


@pytest.mark.parametrize(
    "case_name",
    ["empty", "three_bars", "zero_volume", "flat_ohlc"],
)
def test_edge_cases_do_not_crash(case_name: str) -> None:
    if case_name == "empty":
        assert (
            detect_rsi_divergence(pd.Series(dtype=float), pd.Series(dtype=float))
            == "NONE"
        )
        setup_type, score, metrics = detect_swing_setup([])
        assert setup_type == "NO_SETUP"
        assert score == 0.0
        assert metrics == {}
        return

    if case_name == "three_bars":
        bars = _make_bars(
            [(100.0, 101.0, 99.0, 100.5, 1000)] * 3,
            timeframe="FIVE_MINUTE",
            step_minutes=5,
        )
    elif case_name == "zero_volume":
        bars = _make_bars(
            [(100.0 + i * 0.1, 100.5 + i * 0.1, 99.5 + i * 0.1, 100.2 + i * 0.1, 0)
             for i in range(40)],
            timeframe="FIVE_MINUTE",
            step_minutes=5,
        )
    else:
        bars = _make_bars(
            [(100.0, 100.0, 100.0, 100.0, 1000)] * 40,
            timeframe="FIVE_MINUTE",
            step_minutes=5,
        )

    close_s = pd.Series([b.close for b in bars], dtype=float)
    rsi_s = ta.rsi(close_s, length=14) if len(bars) >= 15 else pd.Series(dtype=float)
    if rsi_s is None:
        rsi_s = pd.Series(dtype=float)
    div = detect_rsi_divergence(close_s, rsi_s, lookback=24)
    assert div in {"BULLISH", "BEARISH", "NONE"}

    setup_type, swing_score, _ = detect_swing_setup(bars)
    assert setup_type in {"LOW_ATR_BREAKOUT", "TREND_PULLBACK", "NO_SETUP"}
    assert swing_score == swing_score  # not NaN

    breakdown, feats = score_four_pillars(
        candles_5m=bars,
        candles_30m=bars,
        direction="LONG",
    )
    assert breakdown.total_score == breakdown.total_score  # not NaN
    assert feats["rvol"] == feats["rvol"]  # not NaN
    assert feats["rsi14"] == feats["rsi14"]  # not NaN
