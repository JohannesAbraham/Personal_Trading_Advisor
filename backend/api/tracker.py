"""FastAPI routes for Signal Outcomes KPIs, ASM/T2T Surveillance Blacklist, and Event Calendar."""

from __future__ import annotations

from datetime import datetime

from fastapi import APIRouter, Query, Request
from pydantic import BaseModel

from backend.shared.db.outcome_tracker import (
    OutcomeKpis,
    SignalOutcomeView,
    VirtualSignalOutcomeTracker,
    compute_outcome_kpis,
)
from backend.shared.filters import (
    CalendarCheckResult,
    GlobalPulseSnapshot,
    SurveillanceEntry,
    SurveillanceRegistry,
    evaluate_event_calendar,
    fetch_global_pulse,
    load_event_calendar,
)
from backend.shared.filters.calendar_pulse import EventCalendarData

router = APIRouter(prefix="/api/tracker", tags=["signal-tracker"])


class OutcomesResponse(BaseModel):
    kpis: OutcomeKpis
    outcomes: list[SignalOutcomeView]


class SurveillanceResponse(BaseModel):
    last_synced_at: datetime | None
    count: int
    entries: list[SurveillanceEntry]


class CalendarResponse(BaseModel):
    calendar: EventCalendarData
    today: CalendarCheckResult
    global_pulse: GlobalPulseSnapshot


@router.get("/outcomes", response_model=OutcomesResponse)
async def get_signal_outcomes(
    request: Request,
    limit: int = Query(100, ge=1, le=500),
) -> OutcomesResponse:
    """Return tracked virtual signal outcomes and rolling win-rate / R-multiple KPIs."""
    tracker: VirtualSignalOutcomeTracker = request.app.state.outcome_tracker
    outcomes = await tracker.list_outcomes(limit=limit)
    kpis = compute_outcome_kpis(outcomes)
    return OutcomesResponse(kpis=kpis, outcomes=outcomes)


@router.get("/surveillance", response_model=SurveillanceResponse)
async def get_surveillance_blacklist(request: Request) -> SurveillanceResponse:
    """Return active ASM, GSM, ESM, and Trade-to-Trade (T2T) exclusions."""
    registry: SurveillanceRegistry = request.app.state.surveillance_registry
    entries = registry.list_entries()
    return SurveillanceResponse(
        last_synced_at=registry.last_synced_at,
        count=len(entries),
        entries=entries,
    )


@router.post("/surveillance/sync", response_model=SurveillanceResponse)
async def sync_surveillance_blacklist(request: Request) -> SurveillanceResponse:
    """Manually trigger ASM/GSM/ESM/T2T sync."""
    registry: SurveillanceRegistry = request.app.state.surveillance_registry
    settings = request.app.state.settings
    await registry.sync(
        use_live=(settings.market_data_provider == "angelone"),
        session_factory=getattr(request.app.state, "session_factory", None),
    )
    entries = registry.list_entries()
    return SurveillanceResponse(
        last_synced_at=registry.last_synced_at,
        count=len(entries),
        entries=entries,
    )


@router.get("/calendar", response_model=CalendarResponse)
async def get_calendar_and_pulse(request: Request) -> CalendarResponse:
    """Return scheduled macro/expiry events, today's risk gate state, and Global Pulse."""
    settings = request.app.state.settings
    cal = load_event_calendar()
    today = evaluate_event_calendar()
    pulse = await fetch_global_pulse(use_live=not settings.use_mock_ai)
    return CalendarResponse(calendar=cal, today=today, global_pulse=pulse)
