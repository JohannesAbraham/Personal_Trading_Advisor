"""Unit and zero-lookahead proof tests for backend/scripts/atr_pnl_and_rvol_lab.py."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from backend.scripts.atr_pnl_and_rvol_lab import (
    compute_tod_rvol,
    compute_vwap_extension_atr,
    detect_rsi_divergence_fixed,
    passes_vwap_guard,
    score_four_pillars_patched,
    simulate_trade_exit,
)
from backend.shared.market_data.base import Candle

IST = ZoneInfo("Asia/Kolkata")


def _mk_bar(
    ts_utc: datetime,
    o: float,
    h: float,
    lo: float,
    c: float,
    vol: int = 10_000,
    symbol: str = "LAB-EQ",
) -> Candle:
    return Candle(
        symbol=symbol,
        symbol_token="9999",
        timeframe="FIVE_MINUTE",
        timestamp=ts_utc,
        open=o,
        high=h,
        low=lo,
        close=c,
        volume=vol,
    )


def _mk_series(
    rows: list[tuple[float, float, float, float, int]],
    *,
    start_ist: tuple[int, int, int, int, int] = (2026, 12, 14, 9, 15),
    step_minutes: int = 5,
) -> list[Candle]:
    base = datetime(*start_ist, tzinfo=IST).astimezone(UTC)
    return [
        _mk_bar(base + timedelta(minutes=step_minutes * i), o, h, lo, c, vol)
        for i, (o, h, lo, c, vol) in enumerate(rows)
    ]


def test_strict_zero_lookahead_proof() -> None:
    rows: list[tuple[float, float, float, float, int]] = []
    for i in range(60):
        wave = [0.0, 1.2, 2.4, 3.6, 2.0, 0.5, -1.0, -2.5, -1.2, 0.2][i % 10]
        mid = 200.0 + i * 0.3 + wave
        rows.append((mid - 0.3, mid + 0.9, mid - 0.9, mid + 0.2, 20_000 + i * 300))

    bars = _mk_series(rows)
    cutoff = 46  # bar i = 45
    base_slice = bars[:cutoff]
    closes_base = pd.Series([b.close for b in base_slice], dtype=float)
    rsis_base = pd.Series([45.0 + (i % 15) * 1.2 for i in range(cutoff)], dtype=float)

    tod_base = compute_tod_rvol(base_slice)
    ext_base = compute_vwap_extension_atr(base_slice, "LONG")
    div_base = detect_rsi_divergence_fixed(closes_base, rsis_base)
    p_base = score_four_pillars_patched(
        candles_5m=base_slice,
        candles_30m=base_slice,
        direction="LONG",
        use_tod_rvol=True,
        fix_bugs=True,
    )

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
    closes_mut = pd.Series([b.close for b in mut_slice], dtype=float)
    rsis_mut = pd.Series([45.0 + (i % 15) * 1.2 for i in range(cutoff)], dtype=float)

    assert compute_tod_rvol(mut_slice) == tod_base
    assert compute_vwap_extension_atr(mut_slice, "LONG") == ext_base
    assert detect_rsi_divergence_fixed(closes_mut, rsis_mut) == div_base
    assert (
        score_four_pillars_patched(
            candles_5m=mut_slice,
            candles_30m=mut_slice,
            direction="LONG",
            use_tod_rvol=True,
            fix_bugs=True,
        )
        == p_base
    )


def test_conservative_intrabartie_breaker_prefers_sl() -> None:
    bars = _mk_series(
        [
            # Bar 0: entry at 100.0 (atr=2.0 -> SL=98.0, TP=103.0)
            (99.5, 100.5, 99.0, 100.0, 10_000),
            # Bar 1: wide candle touches BOTH 97.5 (<= SL 98.0) and 104.0 (>= TP 103.0)
            (100.0, 104.0, 97.5, 103.5, 25_000),
        ]
    )
    trade = simulate_trade_exit(
        bars=bars,
        entry_idx=0,
        atr14=2.0,
        direction="LONG",
        policy="ATR_1.0SL_1.5TP",
        setup_name="TEST",
        cost_pct=0.08,
    )
    assert trade is not None
    assert trade.exit_reason == "SL"
    assert trade.exit_price == 98.0
    assert trade.net_pct < 0.0


def test_breakeven_and_trailing_stop_ratchet() -> None:
    # LONG entry 100.0, ATR=2.0 -> initial SL=98.0, TP=104.0
    bars = _mk_series(
        [
            (99.5, 100.5, 99.0, 100.0, 10_000),
            # Bar 1: high 102.2 reaches +1.0 ATR -> activates BE (100.08), best_close 101.8
            (100.0, 102.2, 99.8, 101.8, 12_000),
            # Bar 2: closes 103.0 -> SL ratchets up to 101.0 (103.0 - 2.0)
            (101.8, 103.2, 101.5, 103.0, 12_000),
            # Bar 3: pullback low 101.5 (does NOT hit 101.0), close 102.0 (SL must NOT drop!)
            (103.0, 103.1, 101.5, 102.0, 11_000),
            # Bar 4: dips to 100.9 -> hits ratcheted TRAIL stop at 101.0
            (102.0, 102.1, 100.9, 101.1, 15_000),
        ]
    )
    trade = simulate_trade_exit(
        bars=bars,
        entry_idx=0,
        atr14=2.0,
        direction="LONG",
        policy="BE_TRAIL_2.0TP",
        setup_name="TEST",
        cost_pct=0.08,
    )
    assert trade is not None
    assert trade.exit_reason == "TRAIL"
    assert trade.exit_price == pytest.approx(101.0, abs=0.01)
    assert trade.final_sl == pytest.approx(101.0, abs=0.01)
    assert trade.gross_pct == pytest.approx(1.0, abs=0.01)


def test_eod_1515_ist_square_off() -> None:
    d1_1505 = datetime(2026, 12, 14, 15, 5, tzinfo=IST).astimezone(UTC)
    d1_1510 = datetime(2026, 12, 14, 15, 10, tzinfo=IST).astimezone(UTC)
    d1_1515 = datetime(2026, 12, 14, 15, 15, tzinfo=IST).astimezone(UTC)
    d2_0915 = datetime(2026, 12, 15, 9, 15, tzinfo=IST).astimezone(UTC)

    bars = [
        _mk_bar(d1_1505, 100.0, 100.5, 99.8, 100.0),
        _mk_bar(d1_1510, 100.0, 100.8, 99.7, 100.4),
        _mk_bar(d1_1515, 100.4, 101.0, 100.1, 100.9),
        # Wild next-day bar must never be reached.
        _mk_bar(d2_0915, 120.0, 125.0, 119.0, 124.0),
    ]
    trade = simulate_trade_exit(
        bars=bars,
        entry_idx=0,
        atr14=5.0,
        direction="LONG",
        policy="ATR_1.0SL_1.5TP",
        setup_name="TEST",
        cost_pct=0.08,
    )
    assert trade is not None
    assert trade.exit_reason == "EOD"
    assert trade.exit_time_ist == "15:15"
    assert trade.exit_price == 100.9


def test_fixed_rsi_divergence_and_scoring() -> None:
    # 1. Stale divergence (latest pivot at idx 15, age 14 > max_age 6) -> (False, False)
    stale_c = pd.Series(
        [105, 103, 101, 100, 99, 95.0, 98, 100, 102, 104, 103, 101, 99, 97, 95, 92.0]
        + [96.0 + i * 0.5 for i in range(14)],
        dtype=float,
    )
    stale_r = pd.Series(
        [50, 45, 40, 38, 35, 25.0, 32, 38, 44, 48, 46, 44, 42, 40, 38, 35.0]
        + [42.0 + i * 0.5 for i in range(14)],
        dtype=float,
    )
    assert detect_rsi_divergence_fixed(stale_c, stale_r) == (False, False)

    # 2. Adjacent pivots (< 4 bars apart: low at idx 22 and idx 25 -> sep 3) -> (False, False)
    adj_c = pd.Series([105.0] * 20 + [100, 98, 95.0, 97, 96, 94.0, 96, 97, 98, 99], dtype=float)
    adj_r = pd.Series([50.0] * 20 + [40, 35, 25.0, 32, 30, 32.0, 36, 38, 40, 42], dtype=float)
    assert detect_rsi_divergence_fixed(adj_c, adj_r) == (False, False)

    # 3. Simultaneous fresh bullish & bearish divergence (expanding megaphone range)
    sim_c = pd.Series(
        [100, 101, 102, 103, 104, 105, 104, 103, 102, 101, 100, 99, 98, 97,
         # Earlier high at idx 16 (108), earlier low at idx 20 (95)
         101, 104, 108.0, 104, 100, 97, 95.0, 99, 104,
         # Fresh higher high at idx 24 (110, RSI 60 < 72), fresh lower low at idx 27 (93)
         107, 110.0, 103, 98, 93.0, 98, 102],
        dtype=float,
    )
    sim_r = pd.Series(
        [50, 52, 54, 56, 58, 60, 58, 56, 54, 52, 50, 48, 46, 44,
         52, 62, 72.0, 60, 50, 38, 28.0, 40, 52,
         56, 60.0, 48, 39, 36.0, 44, 50],
        dtype=float,
    )
    assert sim_c.size == 30 and sim_r.size == 30
    assert detect_rsi_divergence_fixed(sim_c, sim_r) == (True, True)

    # 4. Oversold bullish divergence (RSI < 45) scores >= 20 in Pillar 3
    bars_div = [
        _mk_bar(
            datetime(2026, 12, 14, 3, 45, tzinfo=UTC) + timedelta(minutes=5 * i),
            px,
            px + 0.5,
            px - 0.5,
            px,
            20_000,
        )
        for i, px in enumerate(
            [120.0 - i * 0.25 for i in range(18)]
            + [112, 108, 104, 100, 95, 92, 95, 99, 103, 105, 104, 102, 100, 98, 95, 91.5]
            + [93.5, 95.0]
        )
    ]
    from unittest.mock import patch

    with patch(
        "backend.scripts.atr_pnl_and_rvol_lab.detect_rsi_divergence_fixed",
        return_value=(True, False),
    ):
        brk, feats = score_four_pillars_patched(
            candles_5m=bars_div,
            candles_30m=bars_div,
            direction="LONG",
            fix_bugs=True,
        )
    assert feats["rsi14"] < 45.0
    assert brk.rsi_momentum_score >= 20.0


def test_tod_rvol_and_vwap_extension_guard() -> None:
    d1_1000 = datetime(2026, 12, 11, 10, 0, tzinfo=IST).astimezone(UTC)
    d2_1000 = datetime(2026, 12, 14, 10, 0, tzinfo=IST).astimezone(UTC)
    d3_0955 = datetime(2026, 12, 15, 9, 55, tzinfo=IST).astimezone(UTC)
    d3_1000 = datetime(2026, 12, 15, 10, 0, tzinfo=IST).astimezone(UTC)

    bars = [
        _mk_bar(d1_1000, 100, 101, 99, 100, vol=10_000),
        _mk_bar(d2_1000, 101, 102, 100, 101, vol=30_000),
        # Different time slot must be ignored by same-slot TOD mean (mean = 20_000)
        _mk_bar(d3_0955, 102, 103, 101, 102, vol=900_000),
        _mk_bar(d3_1000, 102, 104, 101, 103, vol=40_000),
    ]
    assert compute_tod_rvol(bars) == 2.0

    # VWAP extension guard (> 2.0 ATR blocked)
    vwap_bars = _mk_series(
        [
            (100.0, 100.5, 99.5, 100.0, 50_000),
            (100.0, 100.5, 99.5, 100.0, 50_000),
            (105.0, 106.0, 104.5, 105.5, 1_000),
        ]
    )
    ext = compute_vwap_extension_atr(vwap_bars, "LONG", atr14=1.5)
    assert ext is not None and ext > 2.0
    assert passes_vwap_guard(ext, max_atr=2.0) is False
    assert passes_vwap_guard(1.5, max_atr=2.0) is True
    assert passes_vwap_guard(None, max_atr=2.0) is True
