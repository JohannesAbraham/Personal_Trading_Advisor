"""CLI tool for 12-18 month SmartAPI historical backfill into TimescaleDB & VectorBT runner."""

from __future__ import annotations

import argparse
import asyncio
import sys
from datetime import UTC, datetime, timedelta
from typing import Literal

from pydantic import BaseModel

from backend.backtest.vectorbt_runner import BacktestSummary, run_walk_forward_backtest
from backend.shared.config import Settings, get_settings
from backend.shared.db import create_engine_and_sessionmaker, run_migrations
from backend.shared.logging_config import configure_structured_logging
from backend.shared.market_data import (
    MarketDataAdapter,
    Timeframe,
    create_market_data_adapter,
    upsert_candles,
)
from backend.shared.notifications.telegram import load_watchlist_symbols

BACKFILL_TIMEFRAMES: tuple[Timeframe, ...] = ("FIVE_MINUTE", "THIRTY_MINUTE", "ONE_DAY")
NON_TRADEABLE_INDICES = frozenset({"NIFTY", "INDIAVIX", "BANKNIFTY"})


class BackfillRecord(BaseModel):
    """Per-(symbol, timeframe) backfill summary."""

    symbol: str
    timeframe: Timeframe
    candles_fetched: int
    candles_persisted: int


class BackfillRunReport(BaseModel):
    """Aggregate report for a CLI backfill + optional walk-forward backtest run."""

    months: int
    symbols: list[str]
    backfill_records: list[BackfillRecord]
    backtest_results: list[BacktestSummary]


def format_backfill_table(records: list[BackfillRecord]) -> str:
    """Render clean tabular backfill summary."""
    lines = [
        "=" * 72,
        f"{'SYMBOL':<16s} | {'TIMEFRAME':<14s} | {'FETCHED':>10s} | {'UPSERTED':>10s}",
        "-" * 72,
    ]
    for r in records:
        lines.append(
            f"{r.symbol:<16s} | {r.timeframe:<14s} | "
            f"{r.candles_fetched:>10d} | {r.candles_persisted:>10d}"
        )
    lines.append("=" * 72)
    return "\n".join(lines)


def format_backtest_summary_table(results: list[BacktestSummary]) -> str:
    """Render clean per-ticker VectorBT walk-forward summary table."""
    lines = [
        "=" * 92,
        f"{'SYMBOL':<14s} | {'BARS':>5s} | {'TRADES':>6s} | {'RETURN %':>9s} | "
        f"{'WIN %':>7s} | {'MAX DD %':>8s} | {'SHARPE':>7s} | {'FEES INR':>9s}",
        "-" * 92,
    ]
    for res in results:
        lines.append(
            f"{res.symbol:<14s} | {res.bars_evaluated:>5d} | {res.total_trades:>6d} | "
            f"{res.net_return_pct:>9.2f} | {res.win_rate_pct:>7.2f} | "
            f"{res.max_drawdown_pct:>8.2f} | {res.sharpe_ratio:>7.2f} | "
            f"{res.total_fees_inr:>9.2f}"
        )
    lines.append("=" * 92)
    return "\n".join(lines)


async def execute_backfill_and_backtest(
    *,
    settings: Settings | None = None,
    adapter: MarketDataAdapter | None = None,
    months: int = 15,
    symbols: list[str] | None = None,
    timeframes: tuple[Timeframe, ...] = BACKFILL_TIMEFRAMES,
    run_backtest: bool = False,
    backtest_timeframe: Timeframe = "ONE_DAY",
    strategy_name: Literal["SWING_EMA_PULLBACK", "INTRADAY_MOMENTUM"] = "SWING_EMA_PULLBACK",
    skip_db: bool = False,
) -> BackfillRunReport:
    """Backfill historical candles in <=90d chunks (<=2 req/s) and optionally run VectorBT."""
    if not 1 <= months <= 24:
        raise ValueError("months must be between 1 and 24")

    cfg = settings or get_settings()
    configure_structured_logging(cfg)

    engine = None
    session_factory = None
    if not skip_db:
        engine, session_factory = create_engine_and_sessionmaker(cfg.database_url, echo=False)
        if cfg.auto_migrate_on_startup:
            await run_migrations(engine)

    active_adapter = adapter or create_market_data_adapter(cfg)

    try:
        await active_adapter.connect()
        await active_adapter.sync_scrip_master()

        target_symbols = (
            [s.strip().upper() for s in symbols if s.strip()]
            if symbols
            else await load_watchlist_symbols(session_factory)
        )

        to_dt = datetime.now(UTC)
        lookback_days = int(months * 30.5)
        from_dt = to_dt - timedelta(days=lookback_days)

        backfill_records: list[BackfillRecord] = []
        for idx_sym, sym in enumerate(target_symbols):
            for idx_tf, tf in enumerate(timeframes):
                if (idx_sym > 0 or idx_tf > 0) and cfg.market_data_provider == "angelone":
                    await asyncio.sleep(0.5)

                candles = await active_adapter.backfill_historical_candles(
                    sym,
                    tf,
                    from_dt,
                    to_dt,
                    chunk_days=90,
                    max_requests_per_second=2.0,
                )
                persisted = 0
                if session_factory is not None and candles:
                    async with session_factory() as session:
                        persisted = await upsert_candles(session, candles)

                backfill_records.append(
                    BackfillRecord(
                        symbol=sym,
                        timeframe=tf,
                        candles_fetched=len(candles),
                        candles_persisted=persisted,
                    )
                )

        backtest_results: list[BacktestSummary] = []
        if run_backtest:
            equity_symbols = [s for s in target_symbols if s not in NON_TRADEABLE_INDICES]
            if not equity_symbols:
                equity_symbols = list(target_symbols)

            for sym in equity_symbols:
                summary = await run_walk_forward_backtest(
                    symbol=sym,
                    timeframe=backtest_timeframe,
                    lookback_days=lookback_days,
                    strategy_name=strategy_name,
                    initial_capital_inr=cfg.account_capital_inr,
                    n_folds=3,
                    auto_backfill=True,
                    session_factory=session_factory,
                    adapter=active_adapter,
                )
                backtest_results.append(summary)

        return BackfillRunReport(
            months=months,
            symbols=target_symbols,
            backfill_records=backfill_records,
            backtest_results=backtest_results,
        )
    finally:
        if engine is not None:
            await engine.dispose()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Backfill 12-18 months of NSE OHLCV candles into TimescaleDB "
            "and optionally run VectorBT walk-forward backtests."
        )
    )
    parser.add_argument(
        "--months",
        type=int,
        default=15,
        help="Lookback window in months (default: 15, supports 12-18 months).",
    )
    parser.add_argument(
        "--symbols",
        nargs="*",
        default=None,
        help="Optional list of symbols (defaults to active DB watchlist).",
    )
    parser.add_argument(
        "--run-backtest",
        action="store_true",
        help="Immediately run VectorBT walk-forward backtests after backfill completes.",
    )
    parser.add_argument(
        "--backtest-timeframe",
        choices=["FIVE_MINUTE", "THIRTY_MINUTE", "ONE_HOUR", "ONE_DAY"],
        default="ONE_DAY",
        help="Timeframe used when --run-backtest is passed (default: ONE_DAY).",
    )
    parser.add_argument(
        "--strategy",
        choices=["SWING_EMA_PULLBACK", "INTRADAY_MOMENTUM"],
        default="SWING_EMA_PULLBACK",
        help="VectorBT strategy preset (default: SWING_EMA_PULLBACK).",
    )
    parser.add_argument(
        "--skip-db",
        action="store_true",
        help="Run adapter backfill without connecting to PostgreSQL.",
    )
    args = parser.parse_args(argv)

    report = asyncio.run(
        execute_backfill_and_backtest(
            months=args.months,
            symbols=args.symbols,
            run_backtest=args.run_backtest,
            backtest_timeframe=args.backtest_timeframe,
            strategy_name=args.strategy,
            skip_db=args.skip_db,
        )
    )
    print(format_backfill_table(report.backfill_records))
    if report.backtest_results:
        print()
        print(format_backtest_summary_table(report.backtest_results))
    return 0


if __name__ == "__main__":
    sys.exit(main())
