"""Virtual signal outcome tracker for accuracy auditing and Phase-2 LightGBM training."""

from __future__ import annotations

from collections import deque
from datetime import UTC, datetime
from typing import Any, Literal
from zoneinfo import ZoneInfo

from pydantic import BaseModel
from sqlalchemy import desc, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from backend.shared.db.models import SignalOutcome
from backend.shared.market_data.base import Candle, ensure_utc

IST = ZoneInfo("Asia/Kolkata")
OutcomeStatus = Literal["OPEN", "TARGET_HIT", "STOP_HIT", "EXPIRED"]


class SignalOutcomeView(BaseModel):
    """Serializable view of a tracked alert signal outcome."""

    id: int
    alert_id: int
    symbol: str
    strategy_type: str
    direction: Literal["LONG", "SHORT"]
    entry_price: float
    stop_loss: float
    target_price: float
    status: OutcomeStatus
    exit_price: float | None = None
    pnl_r_multiple: float | None = None
    evaluated_at: datetime | None = None
    features_snapshot: dict[str, Any] | None = None
    created_at: datetime


class OutcomeKpis(BaseModel):
    """Rolling signal performance summary metrics."""

    total_signals: int
    open_count: int
    target_hit_count: int
    stop_hit_count: int
    expired_count: int
    resolved_count: int
    win_rate_pct: float
    avg_r_multiple: float
    total_r_multiple: float


def compute_outcome_kpis(outcomes: list[SignalOutcomeView]) -> OutcomeKpis:
    """Compute win rate and R-multiple KPIs from tracked signal outcomes."""
    total = len(outcomes)
    open_cnt = sum(1 for o in outcomes if o.status == "OPEN")
    target_cnt = sum(1 for o in outcomes if o.status == "TARGET_HIT")
    stop_cnt = sum(1 for o in outcomes if o.status == "STOP_HIT")
    expired_cnt = sum(1 for o in outcomes if o.status == "EXPIRED")
    resolved_cnt = target_cnt + stop_cnt + expired_cnt

    win_den = target_cnt + stop_cnt
    win_rate = round((target_cnt / win_den) * 100.0, 2) if win_den > 0 else 0.0

    r_vals = [o.pnl_r_multiple for o in outcomes if o.pnl_r_multiple is not None]
    total_r = round(sum(r_vals), 2) if r_vals else 0.0
    avg_r = round(total_r / len(r_vals), 2) if r_vals else 0.0

    return OutcomeKpis(
        total_signals=total,
        open_count=open_cnt,
        target_hit_count=target_cnt,
        stop_hit_count=stop_cnt,
        expired_count=expired_cnt,
        resolved_count=resolved_cnt,
        win_rate_pct=win_rate,
        avg_r_multiple=avg_r,
        total_r_multiple=total_r,
    )


def evaluate_bar_resolution(
    *,
    direction: Literal["LONG", "SHORT"],
    entry_price: float,
    stop_loss: float,
    target_price: float,
    candle: Candle,
) -> tuple[OutcomeStatus, float | None, float | None]:
    """Check deterministically whether a closed candle hit stop-loss or target.

    Checks stop-loss first when both high and low breach within the same bar.
    """
    risk_per_share = max(0.01, abs(entry_price - stop_loss))

    if direction == "LONG":
        if candle.low <= stop_loss:
            return "STOP_HIT", stop_loss, -1.0
        if candle.high >= target_price:
            r_mult = round((target_price - entry_price) / risk_per_share, 2)
            return "TARGET_HIT", target_price, r_mult
    else:
        if candle.high >= stop_loss:
            return "STOP_HIT", stop_loss, -1.0
        if candle.low <= target_price:
            r_mult = round((entry_price - target_price) / risk_per_share, 2)
            return "TARGET_HIT", target_price, r_mult

    return "OPEN", None, None


class VirtualSignalOutcomeTracker:
    """Persists alerted signals and resolves OPEN setups on closed candles."""

    def __init__(
        self,
        *,
        session_factory: async_sessionmaker[AsyncSession] | None = None,
    ) -> None:
        self.session_factory = session_factory
        self._memory_outcomes: deque[SignalOutcomeView] = deque(maxlen=1000)
        self._seq = 0

    async def record_signal(
        self,
        *,
        alert_id: int,
        symbol: str,
        strategy_type: Literal["INTRADAY", "SWING"],
        direction: Literal["LONG", "SHORT"],
        entry_price: float,
        stop_loss: float,
        target_price: float,
        features_snapshot: dict[str, Any],
        created_at: datetime | None = None,
    ) -> SignalOutcomeView:
        """Create an OPEN outcome record linked to an alerts_history entry."""
        now = ensure_utc(created_at or datetime.now(UTC))

        if self.session_factory is None:
            self._seq += 1
            view = SignalOutcomeView(
                id=self._seq,
                alert_id=alert_id,
                symbol=symbol,
                strategy_type=strategy_type,
                direction=direction,
                entry_price=round(entry_price, 2),
                stop_loss=round(stop_loss, 2),
                target_price=round(target_price, 2),
                status="OPEN",
                features_snapshot=features_snapshot,
                created_at=now,
            )
            self._memory_outcomes.appendleft(view)
            return view

        async with self.session_factory() as session:
            row = SignalOutcome(
                alert_id=alert_id,
                symbol=symbol,
                strategy_type=strategy_type,
                direction=direction,
                entry_price=round(entry_price, 2),
                stop_loss=round(stop_loss, 2),
                target_price=round(target_price, 2),
                status="OPEN",
                features_snapshot=features_snapshot,
                created_at=now,
            )
            session.add(row)
            await session.commit()
            await session.refresh(row)
            return self._row_to_view(row)

    async def evaluate_candle(self, candle: Candle) -> list[SignalOutcomeView]:
        """Resolve any OPEN signals matching candle.symbol strictly after creation time."""
        candle_ts = ensure_utc(candle.timestamp)
        resolved: list[SignalOutcomeView] = []

        if self.session_factory is None:
            updated_items: list[SignalOutcomeView] = []
            for item in self._memory_outcomes:
                if (
                    item.status == "OPEN"
                    and item.symbol == candle.symbol
                    and candle_ts > ensure_utc(item.created_at)
                ):
                    new_status, exit_px, r_mult = evaluate_bar_resolution(
                        direction=item.direction,
                        entry_price=item.entry_price,
                        stop_loss=item.stop_loss,
                        target_price=item.target_price,
                        candle=candle,
                    )
                    if new_status != "OPEN":
                        item = item.model_copy(
                            update={
                                "status": new_status,
                                "exit_price": exit_px,
                                "pnl_r_multiple": r_mult,
                                "evaluated_at": candle_ts,
                            }
                        )
                        resolved.append(item)
                updated_items.append(item)
            self._memory_outcomes = deque(updated_items, maxlen=1000)
            return resolved

        async with self.session_factory() as session:
            stmt = select(SignalOutcome).where(
                SignalOutcome.status == "OPEN",
                SignalOutcome.symbol == candle.symbol,
                SignalOutcome.created_at < candle_ts,
            )
            rows = list((await session.execute(stmt)).scalars().all())
            for row in rows:
                direction: Literal["LONG", "SHORT"] = (
                    "LONG" if row.direction == "LONG" else "SHORT"
                )
                new_status, exit_px, r_mult = evaluate_bar_resolution(
                    direction=direction,
                    entry_price=row.entry_price,
                    stop_loss=row.stop_loss,
                    target_price=row.target_price,
                    candle=candle,
                )
                if new_status != "OPEN":
                    row.status = new_status
                    row.exit_price = exit_px
                    row.pnl_r_multiple = r_mult
                    row.evaluated_at = candle_ts
                    resolved.append(self._row_to_view(row))
            if resolved:
                await session.commit()
        return resolved

    async def expire_eod_intraday(
        self,
        closing_prices: dict[str, float] | None = None,
        *,
        as_of_utc: datetime | None = None,
    ) -> list[SignalOutcomeView]:
        """Expire remaining OPEN intraday outcomes at market close and compute mark-to-market R."""
        now = ensure_utc(as_of_utc or datetime.now(UTC))
        prices = closing_prices or {}
        expired: list[SignalOutcomeView] = []

        if self.session_factory is None:
            updated_items: list[SignalOutcomeView] = []
            for item in self._memory_outcomes:
                if item.status == "OPEN" and item.strategy_type == "INTRADAY":
                    exit_px = round(prices.get(item.symbol, item.entry_price), 2)
                    risk = max(0.01, abs(item.entry_price - item.stop_loss))
                    diff = (
                        (exit_px - item.entry_price)
                        if item.direction == "LONG"
                        else (item.entry_price - exit_px)
                    )
                    item = item.model_copy(
                        update={
                            "status": "EXPIRED",
                            "exit_price": exit_px,
                            "pnl_r_multiple": round(diff / risk, 2),
                            "evaluated_at": now,
                        }
                    )
                    expired.append(item)
                updated_items.append(item)
            self._memory_outcomes = deque(updated_items, maxlen=1000)
            return expired

        async with self.session_factory() as session:
            stmt = select(SignalOutcome).where(
                SignalOutcome.status == "OPEN",
                SignalOutcome.strategy_type == "INTRADAY",
            )
            rows = list((await session.execute(stmt)).scalars().all())
            for row in rows:
                exit_px = round(prices.get(row.symbol, row.entry_price), 2)
                risk = max(0.01, abs(row.entry_price - row.stop_loss))
                diff = (
                    (exit_px - row.entry_price)
                    if row.direction == "LONG"
                    else (row.entry_price - exit_px)
                )
                row.status = "EXPIRED"
                row.exit_price = exit_px
                row.pnl_r_multiple = round(diff / risk, 2)
                row.evaluated_at = now
                expired.append(self._row_to_view(row))
            if expired:
                await session.commit()
        return expired

    async def list_outcomes(self, limit: int = 100) -> list[SignalOutcomeView]:
        if self.session_factory is None:
            return list(self._memory_outcomes)[:limit]

        async with self.session_factory() as session:
            stmt = select(SignalOutcome).order_by(desc(SignalOutcome.created_at)).limit(limit)
            rows = list((await session.execute(stmt)).scalars().all())
            return [self._row_to_view(r) for r in rows]

    @staticmethod
    def _row_to_view(row: SignalOutcome) -> SignalOutcomeView:
        direction: Literal["LONG", "SHORT"] = "LONG" if row.direction == "LONG" else "SHORT"
        status: OutcomeStatus = row.status  # type: ignore[assignment]
        return SignalOutcomeView(
            id=int(row.id),
            alert_id=int(row.alert_id),
            symbol=row.symbol,
            strategy_type=row.strategy_type,
            direction=direction,
            entry_price=row.entry_price,
            stop_loss=row.stop_loss,
            target_price=row.target_price,
            status=status,
            exit_price=row.exit_price,
            pnl_r_multiple=row.pnl_r_multiple,
            evaluated_at=row.evaluated_at,
            features_snapshot=row.features_snapshot,
            created_at=row.created_at,
        )
