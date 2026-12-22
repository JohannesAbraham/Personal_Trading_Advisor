"""Database session management, ORM models, idempotent migrations, and seeds."""

from backend.shared.db.migrations import run_migrations
from backend.shared.db.models import (
    AlertHistory,
    Base,
    CandleRecord,
    CompanyFundamental,
    FundamentalVector,
    NewsEvent,
    NewsVector,
    RagIngestionJob,
    SignalOutcome,
    SwingRagScorecard,
)
from backend.shared.db.seeds import DEFAULT_INDEX_INSTRUMENTS
from backend.shared.db.session import create_engine_and_sessionmaker, get_db_session

__all__ = [
    "AlertHistory",
    "Base",
    "CandleRecord",
    "CompanyFundamental",
    "DEFAULT_INDEX_INSTRUMENTS",
    "FundamentalVector",
    "NewsEvent",
    "NewsVector",
    "RagIngestionJob",
    "SignalOutcome",
    "SwingRagScorecard",
    "create_engine_and_sessionmaker",
    "get_db_session",
    "run_migrations",
]
