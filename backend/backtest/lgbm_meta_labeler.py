"""Phase-2 LightGBM Meta-Labeling plug-in slot (Phase 1 pass-through -> Phase 2 P(Win) gate)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import lightgbm as lgb
import numpy as np
from pydantic import BaseModel

FEATURE_COLUMNS: tuple[str, ...] = (
    "rsi14",
    "rvol",
    "atr14",
    "india_vix",
    "ist_hour",
    "ist_minute",
    "news_materiality",
    "spread_pct",
    "return_5d_pct",
    "regime_code",
)

REGIME_TO_CODE: dict[str, float] = {
    "High-VIX Shock": 0.0,
    "Sideways Chop": 1.0,
    "Trending Bull": 2.0,
}


class MetaLabelDecision(BaseModel):
    """Output of evaluating a setup through the Phase-2 Meta-Labeling plug-in."""

    mode: Literal["PHASE_1_PASSTHROUGH", "PHASE_2_ACTIVE"]
    allow_alert: bool
    win_probability: float | None = None
    threshold: float
    reason: str


class MetaModelReadiness(BaseModel):
    """Status summary surfaced to the UI Tracker / Backtest panel."""

    mode: Literal["PHASE_1_PASSTHROUGH", "PHASE_2_ACTIVE"]
    model_exists: bool
    model_path: str
    labeled_samples: int
    min_samples_required: int
    min_probability: float
    ready_for_phase_2: bool


def extract_feature_vector(features_snapshot: dict[str, Any] | None) -> list[float]:
    """Convert heterogeneous signal_outcomes.features_snapshot into fixed numeric vector."""
    snap = features_snapshot or {}
    regime_raw = str(snap.get("regime", "Sideways Chop"))
    regime_code = REGIME_TO_CODE.get(regime_raw, 1.0)
    return [
        float(snap.get("rsi14") or 50.0),
        float(snap.get("rvol") or 1.0),
        float(snap.get("atr14") or 10.0),
        float(snap.get("india_vix") or 14.0),
        float(snap.get("ist_hour") or 11.0),
        float(snap.get("ist_minute") or 0.0),
        float(snap.get("news_materiality") or 0.0),
        float(snap.get("spread_pct") or 0.05),
        float(snap.get("return_5d_pct") or 0.0),
        regime_code,
    ]


class MetaLabelScorer:
    """Plug-in meta-labeler: pass-through in Phase 1, P(Win) gate once trained in Phase 2."""

    def __init__(
        self,
        *,
        model_path: str | Path = "backend/backtest/artifacts/lightgbm_model.txt",
        min_samples: int = 50,
        min_probability: float = 0.55,
    ) -> None:
        self.model_path = Path(model_path)
        self.min_samples = min_samples
        self.min_probability = min_probability
        self._booster: lgb.Booster | None = None
        self.reload()

    def reload(self) -> bool:
        """Load trained LightGBM booster if present on disk."""
        if self.model_path.exists():
            self._booster = lgb.Booster(model_file=str(self.model_path))
            return True
        self._booster = None
        return False

    @property
    def is_active(self) -> bool:
        return self._booster is not None

    def score(
        self,
        features_snapshot: dict[str, Any] | None,
        *,
        labeled_sample_count: int = 0,
    ) -> MetaLabelDecision:
        """Evaluate signal probability; acts as pass-through until Phase-2 model is active."""
        if self._booster is None or (
            labeled_sample_count > 0 and labeled_sample_count < self.min_samples
        ):
            return MetaLabelDecision(
                mode="PHASE_1_PASSTHROUGH",
                allow_alert=True,
                win_probability=None,
                threshold=self.min_probability,
                reason=(
                    f"Phase 1 pass-through ({labeled_sample_count}/{self.min_samples} "
                    "labeled outcomes collected)"
                ),
            )

        row = np.asarray([extract_feature_vector(features_snapshot)], dtype=np.float64)
        pred = self._booster.predict(row)
        prob = round(float(pred[0]), 4)
        allowed = prob >= self.min_probability
        return MetaLabelDecision(
            mode="PHASE_2_ACTIVE",
            allow_alert=allowed,
            win_probability=prob,
            threshold=self.min_probability,
            reason=(
                f"LightGBM P(Win)={prob:.2%} >= {self.min_probability:.0%}"
                if allowed
                else (
                    f"Suppressed by LightGBM meta-filter: "
                    f"P(Win)={prob:.2%} < {self.min_probability:.0%}"
                )
            ),
        )

    def get_readiness(self, labeled_samples: int) -> MetaModelReadiness:
        exists = self.model_path.exists()
        ready = labeled_samples >= self.min_samples
        active = exists and ready and self._booster is not None
        return MetaModelReadiness(
            mode="PHASE_2_ACTIVE" if active else "PHASE_1_PASSTHROUGH",
            model_exists=exists,
            model_path=str(self.model_path),
            labeled_samples=labeled_samples,
            min_samples_required=self.min_samples,
            min_probability=self.min_probability,
            ready_for_phase_2=ready,
        )
