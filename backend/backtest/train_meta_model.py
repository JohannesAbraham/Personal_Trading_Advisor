"""Offline LightGBM meta-model trainer reading resolved signal_outcomes."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
from pydantic import BaseModel, Field

from backend.backtest.lgbm_meta_labeler import FEATURE_COLUMNS, extract_feature_vector
from backend.shared.config import get_settings
from backend.shared.db import create_engine_and_sessionmaker
from backend.shared.db.outcome_tracker import SignalOutcomeView, VirtualSignalOutcomeTracker


class MetaModelTrainingReport(BaseModel):
    """Training readiness and evaluation metrics for Phase-2 LightGBM."""

    trained: bool
    active: bool
    labeled_samples: int
    min_required: int
    wins: int
    losses: int
    train_accuracy: float | None = None
    model_path: str
    feature_importances: dict[str, int] = Field(default_factory=dict)
    message: str


def build_labeled_dataset(
    outcomes: list[SignalOutcomeView],
) -> tuple[np.ndarray, np.ndarray]:
    """Extract X (feature matrix) and y (1=TARGET_HIT, 0=STOP_HIT) from resolved outcomes."""
    x_rows: list[list[float]] = []
    y_rows: list[int] = []
    for item in outcomes:
        if item.status == "TARGET_HIT":
            x_rows.append(extract_feature_vector(item.features_snapshot))
            y_rows.append(1)
        elif item.status == "STOP_HIT":
            x_rows.append(extract_feature_vector(item.features_snapshot))
            y_rows.append(0)
    if not x_rows:
        return np.empty((0, len(FEATURE_COLUMNS)), dtype=np.float64), np.empty((0,), dtype=np.int32)
    return np.asarray(x_rows, dtype=np.float64), np.asarray(y_rows, dtype=np.int32)


def train_lightgbm_meta_model(
    outcomes: list[SignalOutcomeView],
    *,
    model_path: str | Path = "backend/backtest/artifacts/lightgbm_model.txt",
    min_samples: int = 50,
) -> MetaModelTrainingReport:
    """Train LightGBM binary classifier on resolved signal_outcomes and save model file."""
    X, y = build_labeled_dataset(outcomes)
    total = int(len(y))
    wins = int(np.sum(y == 1)) if total else 0
    losses = int(np.sum(y == 0)) if total else 0
    dest = Path(model_path)

    if total < min_samples:
        return MetaModelTrainingReport(
            trained=False,
            active=dest.exists(),
            labeled_samples=total,
            min_required=min_samples,
            wins=wins,
            losses=losses,
            model_path=str(dest),
            message=(
                f"Need at least {min_samples} resolved TARGET_HIT/STOP_HIT outcomes "
                f"(currently {total}); staying in Phase 1 pass-through."
            ),
        )

    if wins == 0 or losses == 0:
        return MetaModelTrainingReport(
            trained=False,
            active=dest.exists(),
            labeled_samples=total,
            min_required=min_samples,
            wins=wins,
            losses=losses,
            model_path=str(dest),
            message="Both winning and losing outcomes are required to fit binary LightGBM.",
        )

    clf = lgb.LGBMClassifier(
        n_estimators=60,
        learning_rate=0.05,
        max_depth=4,
        num_leaves=15,
        min_child_samples=max(2, total // 10),
        random_state=42,
        verbose=-1,
    )
    clf.fit(X, y)
    preds = clf.predict(X)
    acc = round(float(np.mean(preds == y)), 4)

    dest.parent.mkdir(parents=True, exist_ok=True)
    clf.booster_.save_model(str(dest))

    importances = {
        col: int(imp)
        for col, imp in zip(FEATURE_COLUMNS, clf.feature_importances_, strict=True)
    }
    return MetaModelTrainingReport(
        trained=True,
        active=True,
        labeled_samples=total,
        min_required=min_samples,
        wins=wins,
        losses=losses,
        train_accuracy=acc,
        model_path=str(dest),
        feature_importances=importances,
        message=f"Trained LightGBM meta-labeler on {total} labeled outcomes (acc={acc:.2%}).",
    )


async def _cli_main() -> dict[str, Any]:
    settings = get_settings()
    engine, sf = create_engine_and_sessionmaker(settings.database_url)
    try:
        tracker = VirtualSignalOutcomeTracker(session_factory=sf)
        outcomes = await tracker.list_outcomes(limit=5000)
        report = train_lightgbm_meta_model(
            outcomes,
            model_path=settings.lightgbm_model_path,
            min_samples=settings.lightgbm_min_samples,
        )
        print(report.model_dump_json(indent=2))
        return report.model_dump()
    finally:
        await engine.dispose()


if __name__ == "__main__":
    asyncio.run(_cli_main())
