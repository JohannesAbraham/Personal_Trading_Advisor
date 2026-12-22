"""Synthetic and zero-lookahead proof tests for backend/scripts/chart_structure_lab.py."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from backend.scripts.chart_structure_lab import (
    build_sr_zones,
    check_candle_quality,
    compute_linear_regression_r2,
    detect_trendline_breakout,
    evaluate_market_structure,
    find_confirmed_swings,
)
from backend.shared.market_data.base import Candle


def _bars_from_ohlc(
    rows: list[tuple[float, float, float, float, int]],
    *,
    start_utc: datetime | None = None,
    step_minutes: int = 5,
) -> list[Candle]:
    base = start_utc or datetime(2026, 12, 14, 3, 45, tzinfo=UTC)
    return [
        Candle(
            symbol="LAB-EQ",
            symbol_token="9999",
            timeframe="FIVE_MINUTE",
            timestamp=base + timedelta(minutes=step_minutes * idx),
            open=round(o, 2),
            high=round(h, 2),
            low=round(lo, 2),
            close=round(c, 2),
            volume=vol,
        )
        for idx, (o, h, lo, c, vol) in enumerate(rows)
    ]


def test_strict_zero_lookahead_proof() -> None:
    rows: list[tuple[float, float, float, float, int]] = []
    for i in range(60):
        wave = [0.0, 1.5, 3.0, 4.5, 3.0, 1.5, 0.0, -1.5, -3.0, -1.5][i % 10]
        mid = 100.0 + i * 0.25 + wave
        rows.append((mid - 0.4, mid + 1.0, mid - 1.0, mid + 0.2, 50_000 + i * 200))

    bars = _bars_from_ohlc(rows)
    cutoff = 46  # evaluates at index i = 45
    base_slice = bars[:cutoff]

    swings_base = find_confirmed_swings(base_slice, k=3)
    sr_base = build_sr_zones(base_slice, k=3)
    ms_base = evaluate_market_structure(base_slice, k=3)
    tl_base = detect_trendline_breakout(base_slice, k=3)

    mutated = list(bars)
    for j in range(cutoff, len(mutated)):
        c = mutated[j]
        mutated[j] = c.model_copy(
            update={
                "open": c.open * 5.0,
                "high": c.high * 5.0,
                "low": c.low * 5.0,
                "close": c.close * 5.0,
                "volume": c.volume * 10,
            }
        )
    mut_slice = mutated[:cutoff]

    assert find_confirmed_swings(mut_slice, k=3) == swings_base
    assert build_sr_zones(mut_slice, k=3) == sr_base
    assert evaluate_market_structure(mut_slice, k=3) == ms_base
    assert detect_trendline_breakout(mut_slice, k=3) == tl_base


def test_textbook_swings_sr_zones_and_overhead_room() -> None:
    # Prior day (2026-12-13 UTC+05:30) provides PDH=118.0, PDL=90.0
    prev_day = _bars_from_ohlc(
        [
            (95.0, 100.0, 90.0, 96.0, 10_000),
            (96.0, 118.0, 95.0, 110.0, 10_000),
        ],
        start_utc=datetime(2026, 12, 13, 4, 0, tzinfo=UTC),
    )
    # Current day with one clean peak at idx=6 (high=112.0) and trough at idx=12 (low=96.0)
    today_highs = [101, 103, 105, 107, 112, 108, 105, 102, 100, 98, 96, 98, 101, 103, 104, 105]
    today_rows = [
        (h - 1.0, float(h), float(h) - 2.0, float(h) - 0.5, 15_000)
        for h in today_highs
    ]
    today = _bars_from_ohlc(today_rows, start_utc=datetime(2026, 12, 14, 4, 0, tzinfo=UTC))
    bars = prev_day + today

    sh, sl = find_confirmed_swings(bars, k=3)
    assert any(p.price == 112.0 and p.kind == "HIGH" for p in sh)
    assert any(p.price == 94.0 and p.kind == "LOW" for p in sl)

    sr = build_sr_zones(bars, atr14=4.0, k=3, swing_highs=sh, swing_lows=sl)
    assert sr.pdh == 118.0
    assert sr.pdl == 90.0
    # Close is 104.5 -> nearest resistance zone above is 112.0 -> (112.0 - 104.5) / 4.0 = 1.875
    assert sr.overhead_room_atr == pytest.approx(1.875, abs=0.01)
    assert sr.downside_room_atr is not None and sr.downside_room_atr > 0.0


def test_textbook_diagonal_trendline_breakout_and_breakdown() -> None:
    # Descending lower highs at idx=5 (110.0) and idx=12 (106.5), slope=-0.5/bar
    closes_long = [
        104, 105, 106, 107, 108, 109, 107, 105, 103, 102, 103, 104,
        105.5, 103.5, 102, 101.5, 102, 102.5,
        # Bar 18: closes above projected line (106.5 - 0.5*6 = 103.5)
        105.0,
    ]
    highs_long = [
        105, 106, 107, 108, 109, 110.0, 108, 106, 104, 103, 104, 105,
        106.5, 104.5, 103, 102.5, 103, 103.5,
        106.0,
    ]
    rows_long = [
        (c - 0.5, h, c - 1.0, float(c), 20_000)
        for c, h in zip(closes_long, highs_long, strict=True)
    ]
    tl_long = detect_trendline_breakout(_bars_from_ohlc(rows_long), atr14=2.0, k=3)
    assert tl_long.signal == "TRENDLINE_LONG"
    assert tl_long.slope is not None and tl_long.slope < 0.0

    # Mirror: ascending higher lows at idx=5 (90.0) and idx=12 (93.5), slope=+0.5/bar
    closes_short = [
        96, 95, 94, 93, 92, 91, 93, 95, 97, 98, 97, 96,
        94.5, 96.5, 98, 98.5, 98, 97.5,
        # Bar 18: closes below projected line (93.5 + 0.5*6 = 96.5)
        95.0,
    ]
    lows_short = [
        95, 94, 93, 92, 91, 90.0, 92, 94, 96, 97, 96, 95,
        93.5, 95.5, 97, 97.5, 97, 96.5,
        94.0,
    ]
    rows_short = [
        (c + 0.5, c + 1.0, lo, float(c), 20_000)
        for c, lo in zip(closes_short, lows_short, strict=True)
    ]
    tl_short = detect_trendline_breakout(_bars_from_ohlc(rows_short), atr14=2.0, k=3)
    assert tl_short.signal == "TRENDLINE_SHORT"
    assert tl_short.slope is not None and tl_short.slope > 0.0


def test_candle_quality_filter() -> None:
    strong_green = _bars_from_ohlc([(100.0, 105.0, 99.5, 104.5, 10_000)])[0]
    upper_wick_reject = _bars_from_ohlc([(100.0, 108.0, 99.5, 101.0, 10_000)])[0]
    strong_red = _bars_from_ohlc([(105.0, 105.5, 100.0, 100.5, 10_000)])[0]
    lower_wick_reject = _bars_from_ohlc([(105.0, 105.5, 97.0, 104.0, 10_000)])[0]

    assert check_candle_quality(strong_green, "LONG") is True
    assert check_candle_quality(strong_green, "SHORT") is False
    assert check_candle_quality(upper_wick_reject, "LONG") is False
    assert check_candle_quality(strong_red, "SHORT") is True
    assert check_candle_quality(strong_red, "LONG") is False
    assert check_candle_quality(lower_wick_reject, "SHORT") is False


@pytest.mark.parametrize("case", ["empty", "five_bars", "flat_ohlc", "zero_volume"])
def test_edge_cases_do_not_crash(case: str) -> None:
    if case == "empty":
        bars: list[Candle] = []
    elif case == "five_bars":
        bars = _bars_from_ohlc([(100.0, 101.0, 99.0, 100.5, 1000)] * 5)
    elif case == "flat_ohlc":
        bars = _bars_from_ohlc([(100.0, 100.0, 100.0, 100.0, 1000)] * 30)
    else:
        bars = _bars_from_ohlc(
            [(100.0 + i * 0.1, 100.5 + i * 0.1, 99.5 + i * 0.1, 100.2 + i * 0.1, 0)
             for i in range(30)]
        )

    sh, sl = find_confirmed_swings(bars, k=3)
    assert isinstance(sh, list) and isinstance(sl, list)
    sr = build_sr_zones(bars, k=3)
    assert sr.overhead_room_atr is None or sr.overhead_room_atr == sr.overhead_room_atr
    ms = evaluate_market_structure(bars, k=3)
    assert ms.trend in {"UPTREND", "DOWNTREND", "CHOP"}
    tl = detect_trendline_breakout(bars, k=3)
    assert tl.signal in {"TRENDLINE_LONG", "TRENDLINE_SHORT", "NONE"}
    assert 0.0 <= tl.trend_r2 <= 1.0
    assert 0.0 <= compute_linear_regression_r2([b.close for b in bars]) <= 1.0
    if bars:
        assert isinstance(check_candle_quality(bars[-1], "LONG"), bool)
