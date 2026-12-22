"""Idempotent TimescaleDB + pgvector DDL migrations."""

from __future__ import annotations

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from backend.shared.db.models import Base

EXTENSION_STATEMENTS: tuple[str, ...] = (
    "CREATE EXTENSION IF NOT EXISTS timescaledb;",
    "CREATE EXTENSION IF NOT EXISTS vector;",
)

TIMESCALE_POLICY_STATEMENTS: tuple[str, ...] = (
    "SELECT create_hypertable('candles', by_range('timestamp'), if_not_exists => true);",
    """ALTER TABLE candles SET (
    timescaledb.enable_columnstore = true,
    timescaledb.segmentby = 'symbol, timeframe',
    timescaledb.orderby = 'timestamp DESC'
);""",
    "CALL add_columnstore_policy('candles', after => INTERVAL '7 days', if_not_exists => true);",
    "SELECT create_hypertable('news_vectors', by_range('created_at'), if_not_exists => true);",
    "SELECT add_retention_policy('news_vectors', INTERVAL '7 days', if_not_exists => true);",
)

SCHEMA_UPGRADE_STATEMENTS: tuple[str, ...] = (
    "ALTER TABLE alerts_history ALTER COLUMN regime TYPE TEXT;",
    "ALTER TABLE alerts_history ALTER COLUMN spread_status TYPE TEXT;",
    "ALTER TABLE alerts_history ALTER COLUMN sector_overlap_warning TYPE TEXT;",
    "ALTER TABLE alerts_history ALTER COLUMN catalyst_summary TYPE TEXT;",
)


def get_idempotent_ddl_statements() -> list[str]:
    """Return all idempotent extension and TimescaleDB policy DDL statements."""
    return [
        *EXTENSION_STATEMENTS,
        *TIMESCALE_POLICY_STATEMENTS,
        *SCHEMA_UPGRADE_STATEMENTS,
    ]


async def run_migrations(engine: AsyncEngine) -> None:
    """Create tables and apply idempotent TimescaleDB & pgvector policies."""
    async with engine.begin() as conn:
        for stmt in EXTENSION_STATEMENTS:
            await conn.execute(text(stmt))

    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    async with engine.begin() as conn:
        for stmt in (*TIMESCALE_POLICY_STATEMENTS, *SCHEMA_UPGRADE_STATEMENTS):
            await conn.execute(text(stmt))
