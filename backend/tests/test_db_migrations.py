"""Database schema, idempotent TimescaleDB DDL, and seed token tests."""

from __future__ import annotations

from sqlalchemy import Text, inspect

from backend.shared.db.migrations import (
    SCHEMA_UPGRADE_STATEMENTS,
    TIMESCALE_POLICY_STATEMENTS,
    get_idempotent_ddl_statements,
)
from backend.shared.db.models import (
    AlertHistory,
    CandleRecord,
    FundamentalVector,
    NewsVector,
)
from backend.shared.db.seeds import DEFAULT_INDEX_INSTRUMENTS


def test_timescaledb_ddl_statements_are_idempotent() -> None:
    """All hypertable, columnstore, and retention policy statements must pass if_not_exists."""
    statements = get_idempotent_ddl_statements()
    joined = "\n".join(statements)

    assert "CREATE EXTENSION IF NOT EXISTS timescaledb;" in joined
    assert "CREATE EXTENSION IF NOT EXISTS vector;" in joined

    for stmt in TIMESCALE_POLICY_STATEMENTS:
        lowered = stmt.lower()
        if any(
            fn in lowered
            for fn in ("create_hypertable", "add_columnstore_policy", "add_retention_policy")
        ):
            assert "if_not_exists => true" in lowered, f"Missing if_not_exists => true in: {stmt}"

    assert "timescaledb.enable_columnstore = true" in joined
    assert "timescaledb.segmentby = 'symbol, timeframe'" in joined
    assert "timescaledb.orderby = 'timestamp DESC'" in joined
    assert (
        "add_retention_policy('news_vectors', INTERVAL '7 days', if_not_exists => true)"
        in joined
    )


def test_news_vectors_composite_primary_key_includes_created_at() -> None:
    """TimescaleDB hypertable requires partitioning column created_at in primary key."""
    mapper = inspect(NewsVector)
    pk_cols = [col.name for col in mapper.primary_key]
    assert "id" in pk_cols
    assert "created_at" in pk_cols


def test_candles_composite_primary_key_and_fundamental_indexes() -> None:
    """Verify candles PK and halfvec(512) + tsvector GIN indexes on fundamental_vectors."""
    candle_pk = [col.name for col in inspect(CandleRecord).primary_key]
    assert candle_pk == ["symbol", "timeframe", "timestamp"]

    index_names = {idx.name for idx in FundamentalVector.__table__.indexes}
    assert "ix_fundamental_vectors_sym_fy" in index_names
    assert "ix_fundamental_vectors_embedding_hnsw" in index_names
    assert "ix_fundamental_vectors_search_tsv_gin" in index_names


def test_updated_smartapi_index_tokens() -> None:
    """Ensure AMXIDX tokens 99926000, 99926017, 99926009 are used and legacy 26000 is absent."""
    by_symbol = {row["symbol"]: row for row in DEFAULT_INDEX_INSTRUMENTS}
    assert by_symbol["NIFTY"]["symboltoken"] == "99926000"
    assert by_symbol["INDIAVIX"]["symboltoken"] == "99926017"
    assert by_symbol["BANKNIFTY"]["symboltoken"] == "99926009"
    for row in DEFAULT_INDEX_INSTRUMENTS:
        assert row["instrumenttype"] == "AMXIDX"
        assert row["symboltoken"] != "26000"


def test_alerts_history_text_columns_and_idempotent_alter_migrations() -> None:
    """Ensure alerts_history string columns are unbounded Text + ALTER TABLE DDL exists."""
    table = AlertHistory.__table__
    for col_name in ("regime", "spread_status", "sector_overlap_warning", "catalyst_summary"):
        assert isinstance(table.c[col_name].type, Text), f"{col_name} must use Text"

    ddl_joined = "\n".join(get_idempotent_ddl_statements())
    for col_name in ("regime", "spread_status", "sector_overlap_warning", "catalyst_summary"):
        stmt = f"ALTER TABLE alerts_history ALTER COLUMN {col_name} TYPE TEXT;"
        assert stmt in SCHEMA_UPGRADE_STATEMENTS
        assert stmt in ddl_joined

    long_val = "High-VIX Shock (VIX 25.40) · Extended market stress warning " * 5
    long_row = AlertHistory(
        alert_type="INTRADAY_SETUP",
        symbol="RELIANCE-EQ",
        regime=long_val,
        spread_status=long_val,
        sector_overlap_warning=long_val,
        catalyst_summary=long_val,
    )
    assert len(long_row.regime or "") > 200
    assert len(long_row.spread_status or "") > 200
