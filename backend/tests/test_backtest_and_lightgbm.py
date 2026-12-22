"""Tests for VectorBT walk-forward backtester and Phase-2 LightGBM meta-labeler."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest

from backend.backtest.lgbm_meta_labeler import MetaLabelScorer
from backend.backtest.train_meta_model import train_lightgbm_meta_model
from backend.backtest.vectorbt_runner import IndianCostConfig, run_walk_forward_backtest
from backend.shared.db.outcome_tracker import SignalOutcomeView
from backend.shared.market_data.mock_adapter import MockMarketDataAdapter


@pytest.mark.asyncio
async def test_vectorbt_walk_forward_backtest_with_indian_costs() -> None:
    adapter = MockMarketDataAdapter()
    summary = await run_walk_forward_backtest(
        symbol="RELIANCE-EQ",
        timeframe="ONE_DAY",
        lookback_days=450,
        strategy_name="SWING_EMA_PULLBACK",
        initial_capital_inr=500_000.0,
        n_folds=3,
        adapter=adapter,
    )
    assert summary.symbol == "RELIANCE-EQ"
    assert summary.bars_evaluated >= 400
    assert summary.cost_config.combined_pct_fee > 0
    assert isinstance(summary.net_return_pct, float)
    assert isinstance(summary.max_drawdown_pct, float)
    assert len(summary.walk_forward_folds) >= 1
    assert len(summary.equity_curve) > 0

    costs = IndianCostConfig(strategy_mode="SWING_DELIVERY")
    assert costs.combined_pct_fee == round(0.0003 + 0.001 + 0.00025, 6)


def test_lightgbm_phase1_passthrough_and_phase2_training(tmp_path: Path) -> None:
    model_file = tmp_path / "lightgbm_model.txt"
    scorer = MetaLabelScorer(model_path=model_file, min_samples=30, min_probability=0.55)

    # Phase 1: model absent -> pass-through
    p1_decision = scorer.score({"rsi14": 60.0, "rvol": 2.1}, labeled_sample_count=5)
    assert p1_decision.mode == "PHASE_1_PASSTHROUGH"
    assert p1_decision.allow_alert is True

    # Below threshold -> refuses training cleanly
    few_outcomes = [
        SignalOutcomeView(
            id=i + 1,
            alert_id=i + 1,
            symbol="RELIANCE-EQ",
            strategy_type="INTRADAY",
            direction="LONG",
            entry_price=1300.0,
            stop_loss=1285.0,
            target_price=1330.0,
            status="TARGET_HIT" if i % 2 == 0 else "STOP_HIT",
            features_snapshot={"rsi14": 62.0, "rvol": 2.0, "regime": "Trending Bull"},
            created_at=datetime.now(UTC),
        )
        for i in range(10)
    ]
    report_small = train_lightgbm_meta_model(
        few_outcomes, model_path=model_file, min_samples=30
    )
    assert report_small.trained is False
    assert report_small.labeled_samples == 10

    # Train Phase-2 model with >=30 cleanly separable win/loss outcomes
    labeled_outcomes: list[SignalOutcomeView] = []
    for i in range(40):
        is_win = i < 20
        labeled_outcomes.append(
            SignalOutcomeView(
                id=i + 1,
                alert_id=i + 1,
                symbol="RELIANCE-EQ",
                strategy_type="INTRADAY",
                direction="LONG",
                entry_price=1300.0,
                stop_loss=1285.0,
                target_price=1330.0,
                status="TARGET_HIT" if is_win else "STOP_HIT",
                features_snapshot={
                    "rsi14": 60.0 if is_win else 82.0,
                    "rvol": 2.5 if is_win else 0.7,
                    "atr14": 10.0,
                    "india_vix": 13.0 if is_win else 23.0,
                    "ist_hour": 10,
                    "ist_minute": 30,
                    "news_materiality": 8 if is_win else 0,
                    "spread_pct": 0.03,
                    "return_5d_pct": 2.0 if is_win else 9.0,
                    "regime": "Trending Bull" if is_win else "High-VIX Shock",
                },
                created_at=datetime.now(UTC),
            )
        )

    report = train_lightgbm_meta_model(
        labeled_outcomes, model_path=model_file, min_samples=30
    )
    assert report.trained is True
    assert model_file.exists()
    assert report.train_accuracy is not None and report.train_accuracy >= 0.85

    # Reload into MetaLabelScorer -> Phase 2 active
    assert scorer.reload() is True
    good = scorer.score(
        {
            "rsi14": 60.0,
            "rvol": 2.5,
            "india_vix": 13.0,
            "news_materiality": 8,
            "return_5d_pct": 2.0,
            "regime": "Trending Bull",
        },
        labeled_sample_count=40,
    )
    bad = scorer.score(
        {
            "rsi14": 82.0,
            "rvol": 0.7,
            "india_vix": 23.0,
            "news_materiality": 0,
            "return_5d_pct": 9.0,
            "regime": "High-VIX Shock",
        },
        labeled_sample_count=40,
    )
    assert good.mode == "PHASE_2_ACTIVE"
    assert good.allow_alert is True
    assert bad.allow_alert is False
