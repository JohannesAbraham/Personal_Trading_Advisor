"""Tests for pure-Python safety filters: Regime, ASM/T2T, Calendar, Depth, Exhaustion, ATR."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from zoneinfo import ZoneInfo

import pytest

from backend.shared.filters import (
    SurveillanceEntry,
    SurveillanceRegistry,
    calculate_atr14,
    calculate_trade_plan,
    check_five_day_exhaustion,
    check_sector_overlap,
    classify_market_regime,
    evaluate_depth_safety,
    evaluate_event_calendar,
)
from backend.shared.market_data.base import Candle
from backend.shared.market_data.mock_adapter import MockMarketDataAdapter

IST = ZoneInfo("Asia/Kolkata")


def _trending_nifty_candles(count: int = 80, *, step: float = 4.0) -> list[Candle]:
    start = datetime(2026, 12, 3, 9, 15, tzinfo=IST)
    candles: list[Candle] = []
    px = 24100.0
    for i in range(count):
        ts = (start + timedelta(minutes=5 * i)).astimezone(UTC)
        px += step
        candles.append(
            Candle(
                symbol="NIFTY",
                symbol_token="99926000",
                timeframe="FIVE_MINUTE",
                timestamp=ts,
                open=px - step,
                high=px + 5.0,
                low=px - step - 3.0,
                close=px,
                volume=0,
            )
        )
    return candles


def test_market_regime_classification_and_high_vix_suppression() -> None:
    bull_candles = _trending_nifty_candles(80, step=4.0)
    bull_regime = classify_market_regime(bull_candles, india_vix=13.5)
    assert bull_regime.regime == "Trending Bull"
    assert bull_regime.suppress_breakouts is False
    assert bull_regime.warning_badge is None

    shock_regime = classify_market_regime(bull_candles, india_vix=24.2)
    assert shock_regime.regime == "High-VIX Shock"
    assert shock_regime.suppress_breakouts is True
    assert shock_regime.warning_badge is not None

    chop_candles = _trending_nifty_candles(80, step=0.0)
    # Oscillate flat candles so ADX stays low -> Sideways Chop
    for idx, c in enumerate(chop_candles):
        offset = 12.0 if idx % 2 == 0 else -12.0
        c.high = 24120.0 + abs(offset)
        c.low = 24080.0 - abs(offset)
        c.close = 24100.0 + offset
    chop_regime = classify_market_regime(chop_candles, india_vix=14.8)
    assert chop_regime.regime == "Sideways Chop"
    assert chop_regime.suppress_breakouts is False
    assert chop_regime.warning_badge is not None


def test_surveillance_blacklist_and_unavailable_global_pulse() -> None:
    registry = SurveillanceRegistry()
    # Starts empty cleanly with zero fake hardcoded fixture stocks
    assert registry.is_blacklisted("YESBANK-EQ") == (False, [])

    registry.set_entries(
        [
            SurveillanceEntry(symbol="YESBANK-EQ", categories=["ASM"]),
            SurveillanceEntry(symbol="VODAFONEIDEA-EQ", categories=["ASM", "T2T"]),
        ]
    )
    blocked, cats = registry.is_blacklisted("YESBANK-EQ")
    assert blocked is True
    assert "ASM" in cats

    blocked_t2t, cats_t2t = registry.is_blacklisted("VODAFONEIDEA")
    assert blocked_t2t is True
    assert set(cats_t2t) == {"ASM", "T2T"}

    clean_blocked, clean_cats = registry.is_blacklisted("RELIANCE-EQ")
    assert clean_blocked is False
    assert clean_cats == []

    registry.set_entries([SurveillanceEntry(symbol="TESTSTOCK-EQ", categories=["ESM"])])
    assert registry.is_blacklisted("TESTSTOCK-EQ") == (True, ["ESM"])


@pytest.mark.asyncio
async def test_snap_quote_depth_suppresses_wide_spread_and_near_circuit() -> None:
    adapter = MockMarketDataAdapter(
        wide_spread_symbols={"INFY-EQ"},
        near_circuit_symbols={"SBIN-EQ"},
    )
    ok_depth = await adapter.get_market_depth("RELIANCE-EQ")
    ok_res = evaluate_depth_safety(ok_depth, suggested_qty=50)
    assert ok_res.passed is True
    assert ok_res.action == "PASS"

    wide_depth = await adapter.get_market_depth("INFY-EQ")
    wide_res = evaluate_depth_safety(wide_depth, suggested_qty=50)
    assert wide_res.passed is False
    assert wide_res.action == "SUPPRESS"
    assert any("spread" in r.lower() for r in wide_res.reasons)

    circuit_depth = await adapter.get_market_depth("SBIN-EQ")
    circuit_res = evaluate_depth_safety(circuit_depth, suggested_qty=50)
    assert circuit_res.passed is False
    assert circuit_res.action == "SUPPRESS"
    assert any("circuit" in r.lower() for r in circuit_res.reasons)


def test_five_day_exhaustion_atr_sizing_and_sector_overlap() -> None:
    base_dt = datetime(2026, 11, 20, 9, 15, tzinfo=IST).astimezone(UTC)
    daily_bars = [
        Candle(
            symbol="LT-EQ",
            symbol_token="11483",
            timeframe="ONE_DAY",
            timestamp=base_dt + timedelta(days=i),
            open=1000.0 + i * 16.0,
            high=1010.0 + i * 16.0,
            low=995.0 + i * 16.0,
            close=1000.0 + i * 16.0,
            volume=500_000,
        )
        for i in range(7)
    ]
    # (-6 close = 1016.0, -1 close = 1096.0 -> +7.87% > 7.5%)
    ex = check_five_day_exhaustion("LT-EQ", daily_bars)
    assert ex.return_5d_pct == 7.87
    assert ex.is_exhausted is True
    assert ex.downgrade_points == 15.0

    # ATR sizing exact math: ltp=1000, atr=10 -> SL = 1000 - 15 = 985, target = 1030 (1:2)
    plan = calculate_trade_plan(
        symbol="LT-EQ",
        ltp=1000.0,
        atr14=10.0,
        direction="LONG",
        capital_inr=500_000.0,
        risk_per_trade_pct=0.75,
    )
    assert plan.stop_loss == 985.0
    assert plan.target_price == 1030.0
    assert plan.risk_reward_ratio == 2.0
    assert plan.suggested_qty == 250  # (500000 * 0.0075 = 3750) / 15 = 250
    assert plan.risk_inr == 3750.0

    atr_val = calculate_atr14(daily_bars)
    assert atr_val > 0

    warn = check_sector_overlap(
        "BANKING",
        {"BANKING": ["HDFCBANK-EQ"]},
        current_symbol="ICICIBANK-EQ",
    )
    assert warn is not None and "BANKING" in warn


def test_event_calendar_tuesday_afternoon_expiry_window() -> None:
    # 2026-12-01 is a Tuesday; 14:00 IST is inside 13:30-15:30 expiry window.
    tuesday_expiry_utc = datetime(2026, 12, 1, 14, 0, tzinfo=IST).astimezone(UTC)
    cal = evaluate_event_calendar(tuesday_expiry_utc)
    assert cal.in_high_volatility_window is True
    assert cal.tag is not None and "Tuesday" in cal.tag

    # Scheduled RBI MPC Policy Decision blocks new breakouts
    rbi_mpc_utc = datetime(2026, 12, 8, 10, 0, tzinfo=IST).astimezone(UTC)
    cal_rbi = evaluate_event_calendar(rbi_mpc_utc)
    assert cal_rbi.block_new_breakouts is True
    assert cal_rbi.tag is not None and "RBI MPC" in cal_rbi.tag
