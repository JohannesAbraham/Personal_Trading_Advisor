"""Deterministic 5-level Snap Quote order-book spread, liquidity, and circuit check."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from backend.shared.market_data.base import MarketDepthSnapshot


class DepthCheckResult(BaseModel):
    """Order-book and circuit-limit safety assessment."""

    symbol: str
    passed: bool
    action: Literal["PASS", "WARN", "SUPPRESS"]
    spread_pct: float
    upper_circuit_distance_pct: float
    lower_circuit_distance_pct: float
    top5_buy_qty: int
    top5_sell_qty: int
    reasons: list[str] = Field(default_factory=list)

    @property
    def summary_label(self) -> str:
        if self.action == "PASS":
            min_qty = min(self.top5_buy_qty, self.top5_sell_qty)
            return f"Spread {self.spread_pct:.3f}% OK · Depth {min_qty:,}"
        return f"{self.action}: " + "; ".join(self.reasons)


def evaluate_depth_safety(
    depth: MarketDepthSnapshot,
    *,
    suggested_qty: int = 0,
    max_spread_pct: float = 0.15,
    min_circuit_buffer_pct: float = 1.5,
    min_depth_qty: int = 200,
) -> DepthCheckResult:
    """Suppress or warn if spread > 0.15%, near circuit (< 1.5%), or top-5 depth is thin."""
    ltp = depth.ltp
    upper_dist_pct = (
        ((depth.upper_circuit - ltp) / ltp) * 100.0
        if ltp > 0 and depth.upper_circuit > 0
        else 100.0
    )
    lower_dist_pct = (
        ((ltp - depth.lower_circuit) / ltp) * 100.0
        if ltp > 0 and depth.lower_circuit > 0
        else 100.0
    )

    top5_buy_qty = sum(lvl.quantity for lvl in depth.top5_buy)
    top5_sell_qty = sum(lvl.quantity for lvl in depth.top5_sell)
    min_side_qty = min(top5_buy_qty, top5_sell_qty)

    reasons: list[str] = []
    suppress = False
    warn = False

    if depth.spread_pct > max_spread_pct:
        suppress = True
        reasons.append(f"Wide bid-ask spread {depth.spread_pct:.3f}% > {max_spread_pct:.2f}%")

    if upper_dist_pct < min_circuit_buffer_pct or lower_dist_pct < min_circuit_buffer_pct:
        suppress = True
        nearest = min(upper_dist_pct, lower_dist_pct)
        reasons.append(
            f"Price within {nearest:.2f}% of circuit limit (< {min_circuit_buffer_pct:.1f}%)"
        )

    required_qty = max(min_depth_qty, suggested_qty * 2)
    if min_side_qty < 50:
        suppress = True
        reasons.append(f"Critically thin top-5 book ({min_side_qty} shares)")
    elif min_side_qty < required_qty:
        warn = True
        reasons.append(
            f"Thin top-5 depth ({min_side_qty} vs {required_qty} needed)"
        )

    action: Literal["PASS", "WARN", "SUPPRESS"]
    if suppress:
        action = "SUPPRESS"
    elif warn:
        action = "WARN"
    else:
        action = "PASS"

    return DepthCheckResult(
        symbol=depth.symbol,
        passed=not suppress,
        action=action,
        spread_pct=round(depth.spread_pct, 4),
        upper_circuit_distance_pct=round(upper_dist_pct, 2),
        lower_circuit_distance_pct=round(lower_dist_pct, 2),
        top5_buy_qty=top5_buy_qty,
        top5_sell_qty=top5_sell_qty,
        reasons=reasons,
    )
