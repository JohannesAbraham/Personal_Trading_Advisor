"""VectorBT walk-forward backtester querying TimescaleDB candles directly with Indian costs."""

from __future__ import annotations

import math
from datetime import UTC, datetime, timedelta
from typing import Any, Literal

import numpy as np
import pandas as pd
import pandas_ta_classic as ta
import vectorbt as vbt
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from backend.shared.market_data.base import Candle, MarketDataAdapter, Timeframe
from backend.shared.market_data.persistence import load_candles, upsert_candles


class IndianCostConfig(BaseModel):
    """Realistic NSE/BSE transaction cost assumptions."""

    strategy_mode: Literal["SWING_DELIVERY", "INTRADAY_MIS"] = "SWING_DELIVERY"
    brokerage_pct: float = 0.0003
    stt_pct: float = 0.001  # 0.1% delivery STT (0.025% intraday sell side)
    exchange_stamp_sebi_pct: float = 0.00025
    slippage_pct: float = 0.0005
    fixed_fee_per_order_inr: float = 20.0

    @property
    def combined_pct_fee(self) -> float:
        stt = self.stt_pct if self.strategy_mode == "SWING_DELIVERY" else 0.000125
        return round(self.brokerage_pct + stt + self.exchange_stamp_sebi_pct, 6)


class WalkForwardFoldResult(BaseModel):
    fold_index: int
    start_date: str
    end_date: str
    bars_count: int
    trades: int
    return_pct: float
    win_rate_pct: float
    max_drawdown_pct: float
    sharpe_ratio: float


class BacktestSummary(BaseModel):
    """Walk-forward VectorBT backtest result after Indian STT, brokerage, and slippage."""

    symbol: str
    timeframe: Timeframe
    strategy_name: str
    data_source: Literal["timescaledb", "adapter_backfill"]
    bars_evaluated: int
    lookback_days: int
    initial_capital_inr: float
    final_equity_inr: float
    net_return_pct: float
    win_rate_pct: float
    max_drawdown_pct: float
    sharpe_ratio: float
    total_trades: int
    total_fees_inr: float
    cost_config: IndianCostConfig
    walk_forward_folds: list[WalkForwardFoldResult] = Field(default_factory=list)
    equity_curve: list[dict[str, Any]] = Field(default_factory=list)


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        f = float(val)
        return round(f, 4) if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def _build_strategy_signals(
    df: pd.DataFrame,
    strategy_name: Literal["SWING_EMA_PULLBACK", "INTRADAY_MOMENTUM"],
) -> tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
    """Generate deterministic boolean entry/exit arrays + fractional SL/TP stops."""
    close = df["close"]
    ema20 = ta.ema(close, length=20).bfill()
    ema50 = ta.ema(close, length=50).bfill()
    rsi14 = ta.rsi(close, length=14).fillna(50.0)
    atr14 = ta.atr(df["high"], df["low"], close, length=14).bfill().fillna(close * 0.015)

    if strategy_name == "SWING_EMA_PULLBACK":
        entries = (
            (ema20 > ema50)
            & (df["low"] <= ema20 * 1.01)
            & (close > ema20)
            & (rsi14 >= 45.0)
            & (rsi14 <= 68.0)
        )
        exits = (close < ema50) | (rsi14 > 76.0)
    else:
        vol = df["volume"].replace(0, np.nan).ffill().fillna(1.0)
        rvol = vol / vol.rolling(20, min_periods=1).mean()
        entries = (close > ema20) & (ema20 > ema50) & (rsi14 >= 52.0) & (rvol >= 1.2)
        exits = (close < ema20) | (rsi14 > 78.0)

    # Enforce 1.5x ATR stop and 1:2 RR take profit
    sl_stop = ((1.5 * atr14) / close).clip(lower=0.005, upper=0.12)
    tp_stop = (2.0 * sl_stop).clip(lower=0.01, upper=0.25)
    return entries.fillna(False), exits.fillna(False), sl_stop, tp_stop


def _run_portfolio_slice(
    df_slice: pd.DataFrame,
    *,
    strategy_name: Literal["SWING_EMA_PULLBACK", "INTRADAY_MOMENTUM"],
    initial_capital: float,
    costs: IndianCostConfig,
    freq: str,
) -> vbt.Portfolio:
    entries, exits, sl_stop, tp_stop = _build_strategy_signals(df_slice, strategy_name)
    return vbt.Portfolio.from_signals(
        close=df_slice["close"],
        entries=entries,
        exits=exits,
        high=df_slice["high"],
        low=df_slice["low"],
        sl_stop=sl_stop,
        tp_stop=tp_stop,
        fees=costs.combined_pct_fee,
        fixed_fees=costs.fixed_fee_per_order_inr,
        slippage=costs.slippage_pct,
        init_cash=initial_capital,
        freq=freq,
    )


def _extract_portfolio_metrics(pf: vbt.Portfolio, initial_capital: float) -> dict[str, float | int]:
    trades_count = int(pf.trades.count())
    win_rate = _safe_float(pf.trades.win_rate() * 100.0) if trades_count > 0 else 0.0
    total_ret = _safe_float(pf.total_return() * 100.0)
    max_dd = _safe_float(abs(pf.max_drawdown()) * 100.0)
    sharpe = _safe_float(pf.sharpe_ratio()) if trades_count > 0 else 0.0
    final_val = _safe_float(pf.final_value(), default=initial_capital)
    total_fees = _safe_float(pf.orders.fees.sum()) if trades_count > 0 else 0.0
    return {
        "trades": trades_count,
        "win_rate_pct": round(win_rate, 2),
        "return_pct": round(total_ret, 2),
        "max_drawdown_pct": round(max_dd, 2),
        "sharpe_ratio": round(sharpe, 2),
        "final_equity_inr": round(final_val, 2),
        "total_fees_inr": round(total_fees, 2),
    }


async def run_walk_forward_backtest(
    *,
    symbol: str,
    timeframe: Timeframe = "ONE_DAY",
    lookback_days: int = 450,
    strategy_name: Literal["SWING_EMA_PULLBACK", "INTRADAY_MOMENTUM"] = "SWING_EMA_PULLBACK",
    initial_capital_inr: float = 500_000.0,
    n_folds: int = 3,
    auto_backfill: bool = True,
    session_factory: async_sessionmaker[AsyncSession] | None = None,
    adapter: MarketDataAdapter | None = None,
) -> BacktestSummary:
    """Query candles directly from TimescaleDB and run VectorBT walk-forward simulation."""
    to_dt = datetime.now(UTC)
    from_dt = to_dt - timedelta(days=lookback_days)
    candles: list[Candle] = []
    data_source: Literal["timescaledb", "adapter_backfill"] = "adapter_backfill"

    if session_factory is not None:
        async with session_factory() as session:
            candles = await load_candles(
                session, symbol, timeframe, from_dt=from_dt, to_dt=to_dt, limit=5000
            )
            if candles:
                data_source = "timescaledb"

    if len(candles) < 60 and auto_backfill and adapter is not None:
        candles = await adapter.backfill_historical_candles(
            symbol=symbol,
            timeframe=timeframe,
            from_dt=from_dt,
            to_dt=to_dt,
            chunk_days=90,
            max_requests_per_second=2.0,
        )
        if session_factory is not None and candles:
            async with session_factory() as session:
                await upsert_candles(session, candles)
            data_source = "timescaledb"

    if len(candles) < 30:
        raise ValueError(
            f"Insufficient historical candles ({len(candles)}) to run VectorBT for {symbol}"
        )

    ordered = sorted(candles, key=lambda c: c.timestamp)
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
            for c in ordered
        ]
    ).set_index("timestamp")

    costs = IndianCostConfig(
        strategy_mode="SWING_DELIVERY" if timeframe in {"ONE_DAY", "ONE_HOUR"} else "INTRADAY_MIS"
    )
    freq = "1D" if timeframe == "ONE_DAY" else "1h" if timeframe == "ONE_HOUR" else "5min"

    full_pf = _run_portfolio_slice(
        df,
        strategy_name=strategy_name,
        initial_capital=initial_capital_inr,
        costs=costs,
        freq=freq,
    )
    overall = _extract_portfolio_metrics(full_pf, initial_capital_inr)

    # Walk-forward out-of-sample split across n_folds
    fold_results: list[WalkForwardFoldResult] = []
    usable_folds = max(1, min(n_folds, len(df) // 30))
    fold_size = len(df) // (usable_folds + 1)
    if fold_size >= 25:
        for fold_idx in range(usable_folds):
            oos_start = (fold_idx + 1) * fold_size
            oos_end = min(len(df), (fold_idx + 2) * fold_size)
            oos_df = df.iloc[oos_start:oos_end]
            if len(oos_df) < 15:
                continue
            fold_pf = _run_portfolio_slice(
                oos_df,
                strategy_name=strategy_name,
                initial_capital=initial_capital_inr,
                costs=costs,
                freq=freq,
            )
            m = _extract_portfolio_metrics(fold_pf, initial_capital_inr)
            fold_results.append(
                WalkForwardFoldResult(
                    fold_index=fold_idx + 1,
                    start_date=oos_df.index[0].strftime("%Y-%m-%d"),
                    end_date=oos_df.index[-1].strftime("%Y-%m-%d"),
                    bars_count=len(oos_df),
                    trades=int(m["trades"]),
                    return_pct=float(m["return_pct"]),
                    win_rate_pct=float(m["win_rate_pct"]),
                    max_drawdown_pct=float(m["max_drawdown_pct"]),
                    sharpe_ratio=float(m["sharpe_ratio"]),
                )
            )

    equity_series = full_pf.value()
    step = max(1, len(equity_series) // 60)
    equity_curve = [
        {"date": ts.strftime("%Y-%m-%d"), "equity": round(float(val), 2)}
        for ts, val in equity_series.iloc[::step].items()
    ]

    return BacktestSummary(
        symbol=symbol,
        timeframe=timeframe,
        strategy_name=strategy_name,
        data_source=data_source,
        bars_evaluated=len(df),
        lookback_days=lookback_days,
        initial_capital_inr=initial_capital_inr,
        final_equity_inr=float(overall["final_equity_inr"]),
        net_return_pct=float(overall["return_pct"]),
        win_rate_pct=float(overall["win_rate_pct"]),
        max_drawdown_pct=float(overall["max_drawdown_pct"]),
        sharpe_ratio=float(overall["sharpe_ratio"]),
        total_trades=int(overall["trades"]),
        total_fees_inr=float(overall["total_fees_inr"]),
        cost_config=costs,
        walk_forward_folds=fold_results,
        equity_curve=equity_curve,
    )
