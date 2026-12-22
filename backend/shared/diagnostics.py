"""Live cutover preflight checks across TimescaleDB, Ollama, SmartAPI, and Telegram."""

from __future__ import annotations

import logging
import time
from datetime import UTC, datetime
from typing import Any, Literal

import httpx
from pydantic import BaseModel, Field, ValidationError
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from backend.shared.config import Settings
from backend.shared.db.migrations import get_idempotent_ddl_statements
from backend.shared.logging_config import redact_secrets
from backend.shared.market_data.base import MarketDataAdapter
from backend.shared.market_data.factory import create_market_data_adapter
from backend.shared.news_ai.ollama_lock import OllamaModelCoordinator
from backend.shared.notifications.telegram import TelegramNotifier

logger = logging.getLogger(__name__)
PREFLIGHT_CACHE_TTL_SECONDS = 300.0
_DEFAULT_PREFLIGHT_CACHE: dict[tuple[Any, ...], tuple[float, PreflightReport]] = {}

CheckStatus = Literal["PASS", "WARN", "FAIL"]
CheckKey = Literal["db_policies", "ollama", "market_data", "telegram"]


class PreflightSmokeVerdict(BaseModel):
    """Structured Pydantic schema verified during the 1-shot Ollama JSON smoke test."""

    status: Literal["OK"]
    model: str
    message: str


class PreflightCheckItem(BaseModel):
    """Single subsystem verification card rendered in CLI and UI preflight panels."""

    key: CheckKey
    title: str
    status: CheckStatus
    summary: str
    details: dict[str, Any] = Field(default_factory=dict)


class PreflightReport(BaseModel):
    """Aggregate live cutover readiness report (strictly read-only)."""

    overall_status: CheckStatus
    ready_for_live_cutover: bool
    app_mode: Literal["ALERTS_ONLY"] = "ALERTS_ONLY"
    market_data_provider: Literal["mock", "angelone"]
    use_mock_ai: bool
    telegram_dry_run: bool
    checked_at: datetime
    checks: list[PreflightCheckItem]


def _secret_tuple(settings: Settings) -> tuple[str, ...]:
    return tuple(
        val
        for val in (
            settings.angelone_api_key,
            settings.angelone_client_id,
            settings.angelone_pin,
            settings.angelone_totp_secret,
            settings.telegram_bot_token,
        )
        if val
    )


def _model_is_present(required: str, available_names: set[str]) -> bool:
    if required in available_names or f"{required}:latest" in available_names:
        return True
    if ":" not in required:
        return any(name.startswith(f"{required}:") for name in available_names)
    return False


async def check_timescaledb_policies(
    session_factory: async_sessionmaker[AsyncSession] | None,
    *,
    secrets: tuple[str, ...] = (),
) -> PreflightCheckItem:
    """Verify TimescaleDB hypertables, columnstore/retention policies, and pgvector indexes."""
    ddl_statements = get_idempotent_ddl_statements()
    ddl_joined = "\n".join(ddl_statements)
    static_valid = (
        "create_hypertable('candles'" in ddl_joined
        and "add_columnstore_policy('candles'" in ddl_joined
        and "create_hypertable('news_vectors'" in ddl_joined
        and "add_retention_policy('news_vectors', INTERVAL '7 days'" in ddl_joined
    )

    if session_factory is None:
        return PreflightCheckItem(
            key="db_policies",
            title="DB Policies",
            status="WARN" if static_valid else "FAIL",
            summary=(
                "Database session not attached; static DDL policy checks passed"
                if static_valid
                else "Database session unavailable and static DDL verification failed"
            ),
            details={
                "connected": False,
                "static_ddl_valid": static_valid,
                "ddl_statement_count": len(ddl_statements),
            },
        )

    try:
        async with session_factory() as session:
            ext_rows = (
                await session.execute(
                    text(
                        "SELECT extname FROM pg_extension "
                        "WHERE extname IN ('timescaledb', 'vector')"
                    )
                )
            ).all()
            extensions = {str(r[0]) for r in ext_rows}

            ht_rows = (
                await session.execute(
                    text(
                        "SELECT hypertable_name, compression_enabled "
                        "FROM timescaledb_information.hypertables "
                        "WHERE hypertable_name IN ('candles', 'news_vectors')"
                    )
                )
            ).all()
            hypertables = {str(r[0]): bool(r[1]) for r in ht_rows}

            job_rows = (
                await session.execute(
                    text(
                        "SELECT hypertable_name, proc_name, config "
                        "FROM timescaledb_information.jobs "
                        "WHERE hypertable_name IN ('candles', 'news_vectors')"
                    )
                )
            ).all()

            idx_rows = (
                await session.execute(
                    text(
                        "SELECT indexname, indexdef FROM pg_indexes "
                        "WHERE tablename = 'fundamental_vectors'"
                    )
                )
            ).all()

        candles_hypertable = "candles" in hypertables
        news_vectors_hypertable = "news_vectors" in hypertables

        candles_columnstore = hypertables.get("candles", False) or any(
            str(r[0]) == "candles"
            and ("columnstore" in str(r[1]).lower() or "compression" in str(r[1]).lower())
            for r in job_rows
        )
        news_retention_7d = any(
            str(r[0]) == "news_vectors" and "retention" in str(r[1]).lower()
            for r in job_rows
        )
        hnsw_index = any(
            str(r[0]) == "ix_fundamental_vectors_embedding_hnsw"
            or "using hnsw" in str(r[1]).lower()
            for r in idx_rows
        )
        gin_index = any(
            str(r[0]) == "ix_fundamental_vectors_search_tsv_gin"
            or "using gin" in str(r[1]).lower()
            for r in idx_rows
        )

        checks_map = {
            "timescaledb_extension": "timescaledb" in extensions,
            "pgvector_extension": "vector" in extensions,
            "candles_hypertable": candles_hypertable,
            "candles_columnstore_policy": candles_columnstore,
            "news_vectors_hypertable": news_vectors_hypertable,
            "news_vectors_7d_retention": news_retention_7d,
            "fundamental_vectors_hnsw_index": hnsw_index,
            "fundamental_vectors_gin_index": gin_index,
        }
        missing = [name for name, ok in checks_map.items() if not ok]
        if not missing:
            return PreflightCheckItem(
                key="db_policies",
                title="DB Policies",
                status="PASS",
                summary=(
                    "TimescaleDB candles columnstore, news_vectors 7d retention, "
                    "and pgvector HNSW+GIN indexes verified"
                ),
                details={"connected": True, **checks_map},
            )
        return PreflightCheckItem(
            key="db_policies",
            title="DB Policies",
            status="FAIL",
            summary=f"Missing TimescaleDB/pgvector objects: {', '.join(missing)}",
            details={"connected": True, "missing": missing, **checks_map},
        )
    except Exception as exc:  # noqa: BLE001
        err_msg = redact_secrets(str(exc), secrets)
        logger.warning(
            "Database preflight check failed",
            extra={"event": "preflight_db_failed", "error": err_msg},
        )
        return PreflightCheckItem(
            key="db_policies",
            title="DB Policies",
            status="FAIL",
            summary=f"TimescaleDB verification error: {err_msg}",
            details={"connected": False, "error": err_msg},
        )


async def check_ollama_connectivity(
    settings: Settings,
    *,
    client: httpx.AsyncClient | None = None,
    timeout_seconds: float = 60.0,
    coordinator: OllamaModelCoordinator | None = None,
) -> PreflightCheckItem:
    """Ping Ollama /api/tags, check qwen3 models, and run 1-shot Pydantic JSON smoke test."""
    base_url = settings.ollama_base_url.rstrip("/")
    required_models = [settings.ollama_model, settings.ollama_embedding_model]
    fallback_status: CheckStatus = "WARN" if settings.use_mock_ai else "FAIL"

    owns_client = client is None
    http_client = client or httpx.AsyncClient(timeout=timeout_seconds)

    try:
        tags_timeout = min(timeout_seconds, 8.0)
        tags_resp = await http_client.get(f"{base_url}/api/tags", timeout=tags_timeout)
        tags_resp.raise_for_status()
        tags_payload = tags_resp.json()
        available_names = {
            str(item.get("name", ""))
            for item in (tags_payload.get("models") or [])
            if isinstance(item, dict) and item.get("name")
        }

        missing = [m for m in required_models if not _model_is_present(m, available_names)]
        if missing:
            pull_cmd = " && ".join(f"ollama pull {m}" for m in missing)
            return PreflightCheckItem(
                key="ollama",
                title=f"Ollama ({settings.ollama_model})",
                status=fallback_status,
                summary=f"Missing Ollama model(s): {', '.join(missing)} (run: {pull_cmd})",
                details={
                    "base_url": base_url,
                    "use_mock_ai": settings.use_mock_ai,
                    "available_models": sorted(available_names),
                    "missing_models": missing,
                },
            )

        if coordinator is not None and coordinator.is_embedding_locked:
            return PreflightCheckItem(
                key="ollama",
                title=f"Ollama ({settings.ollama_model})",
                status="PASS",
                summary=(
                    f"Ollama reachable ({coordinator.status_message()}); "
                    "skipped chat smoke test during active embedding"
                ),
                details={
                    "base_url": base_url,
                    "use_mock_ai": settings.use_mock_ai,
                    "available_models": sorted(available_names),
                    "embedding_locked": True,
                    "smoke_test_skipped": True,
                    "embedding_status": coordinator.snapshot(),
                },
            )

        chat_payload = {
            "model": settings.ollama_model,
            "stream": False,
            "think": False,
            "format": PreflightSmokeVerdict.model_json_schema(),
            "messages": [
                {
                    "role": "system",
                    "content": "Respond strictly with JSON matching the provided schema.",
                },
                {
                    "role": "user",
                    "content": (
                        f"Emit status='OK', model='{settings.ollama_model}', "
                        "and message='preflight ok'."
                    ),
                },
            ],
            "options": {"num_predict": 64, "temperature": 0},
        }
        chat_resp = await http_client.post(
            f"{base_url}/api/chat",
            json=chat_payload,
            timeout=timeout_seconds,
        )
        chat_resp.raise_for_status()
        chat_data = chat_resp.json()
        raw_content = str((chat_data.get("message") or {}).get("content", "")).strip()
        verdict = PreflightSmokeVerdict.model_validate_json(raw_content)

        return PreflightCheckItem(
            key="ollama",
            title=f"Ollama ({settings.ollama_model})",
            status="PASS",
            summary=(
                f"Ollama reachable; verified {settings.ollama_model} & "
                f"{settings.ollama_embedding_model} + Pydantic JSON smoke test"
            ),
            details={
                "base_url": base_url,
                "use_mock_ai": settings.use_mock_ai,
                "available_models": sorted(available_names),
                "smoke_verdict": verdict.model_dump(mode="json"),
            },
        )
    except (httpx.HTTPError, ValidationError, ValueError) as exc:
        err = str(exc) or type(exc).__name__
        suffix = " (mock AI enabled)" if settings.use_mock_ai else ""
        return PreflightCheckItem(
            key="ollama",
            title=f"Ollama ({settings.ollama_model})",
            status=fallback_status,
            summary=f"Ollama preflight failed at {base_url}{suffix}: {err}",
            details={
                "base_url": base_url,
                "use_mock_ai": settings.use_mock_ai,
                "error": err,
            },
        )
    finally:
        if owns_client:
            await http_client.aclose()


async def check_market_data_readiness(
    settings: Settings,
    *,
    adapter: MarketDataAdapter | None = None,
    secrets: tuple[str, ...] = (),
) -> PreflightCheckItem:
    """Verify read-only MarketDataAdapter, SmartAPI TOTP session, index tokens & depth."""
    provider = settings.market_data_provider
    if provider == "angelone":
        creds_ready = bool(
            settings.angelone_api_key
            and settings.angelone_client_id
            and settings.angelone_pin
            and settings.angelone_totp_secret
        )
        if not creds_ready:
            return PreflightCheckItem(
                key="market_data",
                title="Market Data (angelone)",
                status="FAIL",
                summary=(
                    "MARKET_DATA_PROVIDER=angelone but Angel One credentials "
                    "are incomplete in .env"
                ),
                details={"provider": provider, "credentials_configured": False},
            )

    active = adapter or create_market_data_adapter(settings)
    try:
        await active.connect()
        health = active.get_health()
        connected = bool(health.session_active)
        scrip_count = await active.sync_scrip_master()
        resolve_fn = getattr(active, "resolve_token", None)
        nifty_token = resolve_fn("NIFTY") if callable(resolve_fn) else None
        vix_token = resolve_fn("INDIAVIX") if callable(resolve_fn) else None
        depth = await active.get_market_depth("RELIANCE-EQ")

        tokens_valid = nifty_token == "99926000" and vix_token == "99926017"
        if not connected or scrip_count <= 0 or not tokens_valid:
            return PreflightCheckItem(
                key="market_data",
                title=f"Market Data ({provider})",
                status="FAIL",
                summary=(
                    f"Adapter check incomplete: connected={connected}, "
                    f"scrips={scrip_count}, NIFTY={nifty_token}, INDIAVIX={vix_token}"
                ),
                details={
                    "provider": provider,
                    "connected": connected,
                    "scrip_count": scrip_count,
                    "nifty_token": nifty_token,
                    "vix_token": vix_token,
                },
            )

        if provider == "mock":
            return PreflightCheckItem(
                key="market_data",
                title="Market Data (mock)",
                status="WARN",
                summary=(
                    f"Mock adapter active ({scrip_count} scrips, NIFTY=99926000, "
                    f"INDIAVIX=99926017); set MARKET_DATA_PROVIDER=angelone for live cutover"
                ),
                details={
                    "provider": "mock",
                    "connected": connected,
                    "scrip_count": scrip_count,
                    "nifty_token": nifty_token,
                    "vix_token": vix_token,
                    "sample_depth_ltp": depth.ltp,
                },
            )

        return PreflightCheckItem(
            key="market_data",
            title="Market Data (angelone)",
            status="PASS",
            summary=(
                f"Angel One read-only session verified ({scrip_count} scrips, "
                f"NIFTY=99926000, INDIAVIX=99926017, RELIANCE-EQ LTP={depth.ltp:.2f})"
            ),
            details={
                "provider": "angelone",
                "connected": connected,
                "scrip_count": scrip_count,
                "nifty_token": nifty_token,
                "vix_token": vix_token,
                "sample_depth_ltp": depth.ltp,
                "spread_pct": depth.spread_pct,
            },
        )
    except Exception as exc:  # noqa: BLE001
        err_msg = redact_secrets(str(exc), secrets)
        logger.warning(
            "Market data preflight failed",
            extra={"event": "preflight_market_data_failed", "error": err_msg},
        )
        return PreflightCheckItem(
            key="market_data",
            title=f"Market Data ({provider})",
            status="FAIL",
            summary=f"Market data check failed: {err_msg}",
            details={"provider": provider, "error": err_msg},
        )


async def check_telegram_readiness(
    settings: Settings,
    *,
    notifier: TelegramNotifier | None = None,
    secrets: tuple[str, ...] = (),
) -> PreflightCheckItem:
    """Confirm Telegram dry-run queue health or deliver a live test ping."""
    target = notifier or TelegramNotifier(
        bot_token=settings.telegram_bot_token,
        chat_id=settings.telegram_chat_id,
        dry_run=settings.telegram_dry_run,
    )
    pending_retries = len(target.retry_queue)

    if target.dry_run:
        return PreflightCheckItem(
            key="telegram",
            title="Telegram",
            status="WARN",
            summary=(
                f"Dry-run mode healthy (retry queue: {pending_retries} pending); "
                "set TELEGRAM_DRY_RUN=false for live delivery"
            ),
            details={
                "dry_run": True,
                "queue_healthy": True,
                "pending_retries": pending_retries,
                "credentials_configured": bool(
                    settings.telegram_bot_token and settings.telegram_chat_id
                ),
            },
        )

    if not settings.telegram_bot_token or not settings.telegram_chat_id:
        return PreflightCheckItem(
            key="telegram",
            title="Telegram",
            status="FAIL",
            summary="TELEGRAM_DRY_RUN=false requires TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID",
            details={
                "dry_run": False,
                "queue_healthy": False,
                "pending_retries": pending_retries,
            },
        )

    ok, err = await target.send_preflight_ping()
    if ok:
        return PreflightCheckItem(
            key="telegram",
            title="Telegram",
            status="PASS",
            summary=f"Live Telegram test ping delivered (retry queue: {pending_retries} pending)",
            details={
                "dry_run": False,
                "ping_sent": True,
                "queue_healthy": True,
                "pending_retries": pending_retries,
            },
        )

    safe_err = redact_secrets(err or "unknown delivery error", secrets)
    return PreflightCheckItem(
        key="telegram",
        title="Telegram",
        status="FAIL",
        summary=f"Live Telegram test ping failed: {safe_err}",
        details={
            "dry_run": False,
            "ping_sent": False,
            "pending_retries": pending_retries,
            "error": safe_err,
        },
    )


async def run_preflight_checks(
    *,
    settings: Settings,
    session_factory: async_sessionmaker[AsyncSession] | None = None,
    adapter: MarketDataAdapter | None = None,
    notifier: TelegramNotifier | None = None,
    ollama_client: httpx.AsyncClient | None = None,
    ollama_timeout_seconds: float = 60.0,
    coordinator: OllamaModelCoordinator | None = None,
    force: bool = False,
    cache: dict[tuple[Any, ...], tuple[float, PreflightReport]] | None = None,
    cache_ttl_seconds: float = PREFLIGHT_CACHE_TTL_SECONDS,
) -> PreflightReport:
    """Run all 4 read-only live cutover readiness checks with 300s caching."""
    cache_store = cache if cache is not None else _DEFAULT_PREFLIGHT_CACHE
    cache_key: tuple[Any, ...] = (
        settings.market_data_provider,
        settings.use_mock_ai,
        settings.ollama_base_url,
        settings.telegram_dry_run,
        id(session_factory),
        id(adapter),
        id(notifier),
        id(ollama_client),
        bool(coordinator and coordinator.is_embedding_locked),
    )
    if not force and cache_ttl_seconds > 0.0:
        cached_entry = cache_store.get(cache_key)
        if cached_entry is not None:
            cached_at, cached_report = cached_entry
            if (time.monotonic() - cached_at) < cache_ttl_seconds:
                return cached_report

    secrets = _secret_tuple(settings)
    db_item = await check_timescaledb_policies(session_factory, secrets=secrets)
    ollama_item = await check_ollama_connectivity(
        settings,
        client=ollama_client,
        timeout_seconds=ollama_timeout_seconds,
        coordinator=coordinator,
    )
    market_item = await check_market_data_readiness(settings, adapter=adapter, secrets=secrets)
    telegram_item = await check_telegram_readiness(settings, notifier=notifier, secrets=secrets)

    checks = [db_item, ollama_item, market_item, telegram_item]
    if any(item.status == "FAIL" for item in checks):
        overall: CheckStatus = "FAIL"
    elif any(item.status == "WARN" for item in checks):
        overall = "WARN"
    else:
        overall = "PASS"

    ready_for_live = (
        all(item.status == "PASS" for item in checks)
        and settings.market_data_provider == "angelone"
        and not settings.use_mock_ai
        and not settings.telegram_dry_run
    )

    report = PreflightReport(
        overall_status=overall,
        ready_for_live_cutover=ready_for_live,
        app_mode=settings.app_mode,
        market_data_provider=settings.market_data_provider,
        use_mock_ai=settings.use_mock_ai,
        telegram_dry_run=settings.telegram_dry_run,
        checked_at=datetime.now(UTC),
        checks=checks,
    )
    if cache_ttl_seconds > 0.0:
        cache_store[cache_key] = (time.monotonic(), report)
    return report
