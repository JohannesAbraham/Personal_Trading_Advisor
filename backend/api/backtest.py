"""FastAPI routes for VectorBT walk-forward backtests and Phase-2 LightGBM readiness."""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from backend.backtest.lgbm_meta_labeler import MetaLabelScorer, MetaModelReadiness
from backend.backtest.train_meta_model import (
    MetaModelTrainingReport,
    train_lightgbm_meta_model,
)
from backend.backtest.vectorbt_runner import BacktestSummary, run_walk_forward_backtest
from backend.shared.config import Settings
from backend.shared.db.outcome_tracker import VirtualSignalOutcomeTracker
from backend.shared.market_data.base import Timeframe

router = APIRouter(prefix="/api/backtest", tags=["backtest-and-ml"])


class RunBacktestRequest(BaseModel):
    symbol: str = "RELIANCE-EQ"
    timeframe: Timeframe = "ONE_DAY"
    lookback_days: int = Field(default=450, ge=90, le=730)
    strategy_name: Literal["SWING_EMA_PULLBACK", "INTRADAY_MOMENTUM"] = "SWING_EMA_PULLBACK"
    initial_capital_inr: float = Field(default=500_000.0, gt=0)
    n_folds: int = Field(default=3, ge=1, le=6)


@router.post("/run", response_model=BacktestSummary)
async def trigger_vectorbt_backtest(
    request: Request,
    body: RunBacktestRequest,
) -> BacktestSummary:
    """Query TimescaleDB candles (backfilling 90d chunks if needed) and run VectorBT."""
    try:
        summary = await run_walk_forward_backtest(
            symbol=body.symbol.strip().upper(),
            timeframe=body.timeframe,
            lookback_days=body.lookback_days,
            strategy_name=body.strategy_name,
            initial_capital_inr=body.initial_capital_inr,
            n_folds=body.n_folds,
            session_factory=getattr(request.app.state, "session_factory", None),
            adapter=getattr(request.app.state, "market_data_adapter", None),
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    request.app.state.latest_backtest = summary
    return summary


@router.get("/latest", response_model=BacktestSummary | None)
async def get_latest_backtest(request: Request) -> BacktestSummary | None:
    """Return latest completed VectorBT walk-forward summary."""
    return getattr(request.app.state, "latest_backtest", None)


@router.get("/meta-model/status", response_model=MetaModelReadiness)
async def get_meta_model_status(request: Request) -> MetaModelReadiness:
    """Return Phase-2 LightGBM readiness (collected TARGET_HIT/STOP_HIT count vs threshold)."""
    scorer: MetaLabelScorer = request.app.state.meta_scorer
    tracker: VirtualSignalOutcomeTracker = request.app.state.outcome_tracker
    outcomes = await tracker.list_outcomes(limit=5000)
    labeled = sum(1 for o in outcomes if o.status in {"TARGET_HIT", "STOP_HIT"})
    return scorer.get_readiness(labeled)


@router.post("/meta-model/train", response_model=MetaModelTrainingReport)
async def trigger_meta_model_training(request: Request) -> MetaModelTrainingReport:
    """Train LightGBM meta-model from resolved signal_outcomes when samples suffice."""
    settings: Settings = request.app.state.settings
    scorer: MetaLabelScorer = request.app.state.meta_scorer
    tracker: VirtualSignalOutcomeTracker = request.app.state.outcome_tracker
    outcomes = await tracker.list_outcomes(limit=5000)
    report = train_lightgbm_meta_model(
        outcomes,
        model_path=settings.lightgbm_model_path,
        min_samples=settings.lightgbm_min_samples,
    )
    if report.trained:
        scorer.reload()
    return report
