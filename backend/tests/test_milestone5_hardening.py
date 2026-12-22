"""Milestone 5 tests: preflight diagnostics, backfill CLI, WS recovery, holidays & redaction."""

from __future__ import annotations

import asyncio
import json
import logging
import threading
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import pyotp
import pytest
from fastapi.testclient import TestClient

from backend.main import create_app
from backend.scripts.backfill_and_backtest import (
    execute_backfill_and_backtest,
    format_backfill_table,
    format_backtest_summary_table,
)
from backend.scripts.preflight_check import format_preflight_table, run_preflight_cli
from backend.shared.config import Settings
from backend.shared.diagnostics import (
    PreflightSmokeVerdict,
    check_ollama_connectivity,
    run_preflight_checks,
)
from backend.shared.filters.holidays import get_nse_holiday_name, is_nse_trading_day
from backend.shared.logging_config import (
    SecretRedactingJsonFormatter,
    configure_structured_logging,
    redact_secrets,
)
from backend.shared.market_data.angelone_adapter import AngelOneDataAdapter
from backend.shared.market_data.base import is_nse_market_hours
from backend.shared.notifications.telegram import TelegramNotifier
from backend.short_term.analyzer import is_intraday_signal_window


class _FakeResult:
    def __init__(self, rows: list[tuple[Any, ...]]) -> None:
        self._rows = rows

    def all(self) -> list[tuple[Any, ...]]:
        return list(self._rows)


class _FakeAsyncSession:
    def __init__(self, *, missing_retention: bool = False) -> None:
        self._missing_retention = missing_retention

    async def __aenter__(self) -> _FakeAsyncSession:
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        return None

    async def execute(self, stmt: Any) -> _FakeResult:
        sql = str(stmt)
        if "pg_extension" in sql:
            return _FakeResult([("timescaledb",), ("vector",)])
        if "timescaledb_information.hypertables" in sql:
            return _FakeResult([("candles", True), ("news_vectors", False)])
        if "timescaledb_information.jobs" in sql:
            jobs: list[tuple[Any, ...]] = [
                ("candles", "policy_compression", {"compress_after": "7 days"})
            ]
            if not self._missing_retention:
                jobs.append(("news_vectors", "policy_retention", {"drop_after": "7 days"}))
            return _FakeResult(jobs)
        if "pg_indexes" in sql:
            return _FakeResult(
                [
                    (
                        "ix_fundamental_vectors_embedding_hnsw",
                        "CREATE INDEX ix_fundamental_vectors_embedding_hnsw "
                        "ON fundamental_vectors USING hnsw (embedding halfvec_cosine_ops)",
                    ),
                    (
                        "ix_fundamental_vectors_search_tsv_gin",
                        "CREATE INDEX ix_fundamental_vectors_search_tsv_gin "
                        "ON fundamental_vectors USING gin (search_tsv)",
                    ),
                ]
            )
        return _FakeResult([])


class _FakeSessionFactory:
    def __init__(self, *, missing_retention: bool = False) -> None:
        self._missing_retention = missing_retention

    def __call__(self) -> _FakeAsyncSession:
        return _FakeAsyncSession(missing_retention=self._missing_retention)


class _FakeSmartConnect:
    def __init__(self, api_key: str) -> None:
        self.api_key = api_key

    def generateSession(self, client_id: str, pin: str, totp: str) -> dict[str, Any]:
        assert client_id
        assert pin
        assert len(totp) == 6
        return {"status": True, "data": {"jwtToken": "fake-jwt-token"}}

    def getfeedToken(self) -> str:
        return "fake-feed-token"

    def getMarketData(self, mode: str, payload: dict[str, Any]) -> dict[str, Any]:
        assert mode == "FULL"
        token = payload["NSE"][0]
        assert token
        return {
            "status": True,
            "data": {
                "fetched": [
                    {
                        "ltp": 2950.25,
                        "upperCircuit": 3245.0,
                        "lowerCircuit": 2655.0,
                        "depth": {
                            "buy": [{"price": 2950.0, "quantity": 120, "orders": 2}],
                            "sell": [{"price": 2950.5, "quantity": 110, "orders": 2}],
                        },
                    }
                ]
            },
        }


class _PreflightAngelAdapter(AngelOneDataAdapter):
    async def sync_scrip_master(self) -> int:
        # Offline deterministic sync verification keeping Angel One index tokens active
        return len(self._symbol_to_token)


def _mock_ollama_client(
    *,
    include_embedding: bool = True,
    valid_json: bool = True,
    recorded_timeouts: dict[str, dict[str, float] | None] | None = None,
    recorded_payloads: dict[str, Any] | None = None,
) -> httpx.AsyncClient:
    def handler(request: httpx.Request) -> httpx.Response:
        if recorded_timeouts is not None:
            recorded_timeouts[request.url.path] = request.extensions.get("timeout")
        if recorded_payloads is not None and request.content:
            recorded_payloads[request.url.path] = json.loads(request.content.decode("utf-8"))
        if request.url.path == "/api/tags":
            models = [{"name": "qwen3:8b"}]
            if include_embedding:
                models.append({"name": "qwen3-embedding:0.6b"})
            return httpx.Response(200, json={"models": models})
        if request.url.path == "/api/chat":
            content = (
                PreflightSmokeVerdict(
                    status="OK",
                    model="qwen3:8b",
                    message="preflight ok",
                ).model_dump_json()
                if valid_json
                else "not-json"
            )
            return httpx.Response(200, json={"message": {"content": content}})
        return httpx.Response(404)

    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


def _live_settings() -> Settings:
    secret = pyotp.random_base32()
    return Settings(
        market_data_provider="angelone",
        angelone_api_key="SECRET_ANGEL_KEY_123",
        angelone_client_id="CLIENT9999",
        angelone_pin="4321",
        angelone_totp_secret=secret,
        use_mock_ai=False,
        ollama_base_url="http://mock-ollama:11434",
        telegram_dry_run=False,
        telegram_bot_token="987654321:ABCDefGhIJklmnopQRstUVwxyz123456",
        telegram_chat_id="-100999888777",
    )


@pytest.mark.asyncio
async def test_preflight_all_pass_live_cutover() -> None:
    cfg = _live_settings()
    sent_pings: list[tuple[str, str]] = []

    async def _fake_sender(chat_id: str, html: str) -> None:
        sent_pings.append((chat_id, html))

    notifier = TelegramNotifier(
        bot_token=cfg.telegram_bot_token,
        chat_id=cfg.telegram_chat_id,
        dry_run=False,
        sender_fn=_fake_sender,
    )
    adapter = _PreflightAngelAdapter(
        api_key=cfg.angelone_api_key,
        client_id=cfg.angelone_client_id,
        pin=cfg.angelone_pin,
        totp_secret=cfg.angelone_totp_secret,
        symbol_tokens={"RELIANCE-EQ": "2885"},
        smart_connect_cls=_FakeSmartConnect,
    )

    async with _mock_ollama_client() as ollama_http:
        report = await run_preflight_checks(
            settings=cfg,
            session_factory=_FakeSessionFactory(),  # type: ignore[arg-type]
            adapter=adapter,
            notifier=notifier,
            ollama_client=ollama_http,
        )

    assert report.overall_status == "PASS"
    assert report.ready_for_live_cutover is True
    assert [c.status for c in report.checks] == ["PASS", "PASS", "PASS", "PASS"]
    assert len(sent_pings) == 1
    assert "[PREFLIGHT]" in sent_pings[0][1]

    serialized = report.model_dump_json()
    assert cfg.angelone_api_key not in serialized
    assert cfg.angelone_pin not in serialized
    assert cfg.angelone_totp_secret not in serialized
    assert cfg.telegram_bot_token not in serialized


@pytest.mark.asyncio
async def test_preflight_detects_missing_db_policy_and_missing_ollama_model() -> None:
    cfg = _live_settings()

    async def _fake_sender(chat_id: str, html: str) -> None:
        return None

    notifier = TelegramNotifier(
        bot_token=cfg.telegram_bot_token,
        chat_id=cfg.telegram_chat_id,
        dry_run=False,
        sender_fn=_fake_sender,
    )
    adapter = _PreflightAngelAdapter(
        api_key=cfg.angelone_api_key,
        client_id=cfg.angelone_client_id,
        pin=cfg.angelone_pin,
        totp_secret=cfg.angelone_totp_secret,
        symbol_tokens={"RELIANCE-EQ": "2885"},
        smart_connect_cls=_FakeSmartConnect,
    )

    async with _mock_ollama_client(include_embedding=False) as ollama_http:
        report = await run_preflight_checks(
            settings=cfg,
            session_factory=_FakeSessionFactory(missing_retention=True),  # type: ignore[arg-type]
            adapter=adapter,
            notifier=notifier,
            ollama_client=ollama_http,
        )

    by_key = {c.key: c for c in report.checks}
    assert by_key["db_policies"].status == "FAIL"
    assert "news_vectors_7d_retention" in by_key["db_policies"].summary
    assert by_key["ollama"].status == "FAIL"
    assert "qwen3-embedding:0.6b" in by_key["ollama"].summary
    assert report.overall_status == "FAIL"
    assert report.ready_for_live_cutover is False


@pytest.mark.asyncio
async def test_ollama_preflight_warn_in_mock_mode_when_smoke_json_invalid() -> None:
    cfg = Settings(use_mock_ai=True, ollama_base_url="http://mock-ollama:11434")
    async with _mock_ollama_client(valid_json=False) as ollama_http:
        res = await check_ollama_connectivity(cfg, client=ollama_http)
    assert res.status == "WARN"
    assert "mock AI enabled" in res.summary


def test_preflight_api_route_returns_report_without_secrets() -> None:
    cfg = Settings(
        market_data_provider="mock",
        use_mock_ai=True,
        telegram_dry_run=True,
        angelone_api_key="TOP_SECRET_API_KEY",
        angelone_pin="9876",
        telegram_bot_token="123456789:SECRET_TELEGRAM_TOKEN_XYZABCDEF",
    )
    from backend.shared.market_data.mock_adapter import MockMarketDataAdapter

    app = create_app(
        settings=cfg,
        adapter=MockMarketDataAdapter(),
        skip_db=True,
        start_stream=False,
    )
    recorded_timeouts: dict[str, dict[str, float] | None] = {}
    recorded_payloads: dict[str, Any] = {}
    with TestClient(app) as client:
        app.state.preflight_http_client = _mock_ollama_client(
            recorded_timeouts=recorded_timeouts,
            recorded_payloads=recorded_payloads,
        )
        resp = client.get("/api/system/preflight")
        assert resp.status_code == 200
        assert recorded_timeouts["/api/tags"] is not None
        assert recorded_timeouts["/api/tags"]["read"] == 8.0
        assert recorded_timeouts["/api/chat"] is not None
        assert recorded_timeouts["/api/chat"]["read"] == 60.0
        chat_body = recorded_payloads["/api/chat"]
        assert chat_body["think"] is False
        assert chat_body["options"] == {"num_predict": 64, "temperature": 0}
        body = resp.json()
        assert body["app_mode"] == "ALERTS_ONLY"
        assert body["market_data_provider"] == "mock"
        assert body["overall_status"] == "WARN"
        assert {c["key"] for c in body["checks"]} == {
            "db_policies",
            "ollama",
            "market_data",
            "telegram",
        }
        raw = resp.text
        assert "TOP_SECRET_API_KEY" not in raw
        assert "SECRET_TELEGRAM_TOKEN_XYZABCDEF" not in raw


def test_nse_holiday_and_trading_window_guards() -> None:
    # 2026-12-25 is Friday (Christmas) in nse_holidays.json; 11:00 AM IST == 05:30 UTC
    christmas_11am_ist = datetime(2026, 12, 25, 5, 30, tzinfo=UTC)
    assert get_nse_holiday_name(christmas_11am_ist) == "Christmas"
    assert is_nse_trading_day(christmas_11am_ist) is False
    assert is_nse_market_hours(christmas_11am_ist) is False
    assert is_intraday_signal_window(christmas_11am_ist) is False

    # 2026-11-09 is Monday (Diwali-Balipratipada) in nse_holidays.json
    diwali_11am_ist = datetime(2026, 11, 9, 5, 30, tzinfo=UTC)
    assert is_nse_trading_day(diwali_11am_ist) is False
    assert is_nse_market_hours(diwali_11am_ist) is False
    assert is_intraday_signal_window(diwali_11am_ist) is False

    # Saturday weekend check
    saturday_11am_ist = datetime(2026, 12, 5, 5, 30, tzinfo=UTC)
    assert is_nse_trading_day(saturday_11am_ist) is False

    # Normal trading weekday (2026-12-04 Friday) at 11:00 AM IST
    trading_day_11am_ist = datetime(2026, 12, 4, 5, 30, tzinfo=UTC)
    assert is_nse_trading_day(trading_day_11am_ist) is True
    assert is_nse_market_hours(trading_day_11am_ist) is True
    assert is_intraday_signal_window(trading_day_11am_ist) is True


@pytest.mark.asyncio
async def test_angelone_stream_ticks_reconnects_with_backoff_and_resets_stale() -> None:
    created_connections: list[dict[str, Any]] = []

    class _ReconnectingWS:
        def __init__(
            self,
            *,
            auth_token: str,
            api_key: str,
            client_code: str,
            feed_token: str,
        ) -> None:
            self.on_open: Any = None
            self.on_data: Any = None
            self.on_error: Any = None
            self.on_close: Any = None
            self.subscriptions: list[tuple[str, int, list[dict[str, Any]]]] = []
            self._idx = len(created_connections) + 1
            self._stop = threading.Event()
            created_connections.append(
                {
                    "attempt": self._idx,
                    "client_code": client_code,
                    "subscriptions": self.subscriptions,
                }
            )

        def subscribe(
            self,
            correlation_id: str,
            mode: int,
            token_list: list[dict[str, Any]],
        ) -> None:
            self.subscriptions.append((correlation_id, mode, token_list))

        def connect(self) -> None:
            if self.on_open:
                self.on_open(self)

            now_ms = int(time.time() * 1000)
            if self._idx == 1:
                # Session 1: emit 1 tick then drop
                self.on_data(
                    self,
                    {
                        "token": "2885",
                        "last_traded_price": 295000,
                        "last_traded_quantity": 10,
                        "volume_trade_for_the_day": 1000,
                        "exchange_timestamp": now_ms,
                    },
                )
                self.on_close(self)
                return

            if self._idx == 2:
                # Session 2: immediate drop before ticks -> verify exponential backoff increment
                self.on_error(self, "Simulated socket reset")
                self.on_close(self)
                return

            # Session 3: reconnects, recovers stream, emits fresh tick
            self.on_data(
                self,
                {
                    "token": "2885",
                    "last_traded_price": 295525,
                    "last_traded_quantity": 25,
                    "volume_trade_for_the_day": 1025,
                    "exchange_timestamp": now_ms + 1000,
                },
            )
            self._stop.wait(timeout=0.5)

        def close_connection(self) -> None:
            self._stop.set()

    sleep_delays: list[float] = []
    real_sleep = asyncio.sleep

    async def _recording_sleep(delay: float) -> None:
        sleep_delays.append(delay)
        await real_sleep(0.005)

    adapter = AngelOneDataAdapter(
        api_key="test-key",
        client_id="client-1",
        pin="1234",
        totp_secret=pyotp.random_base32(),
        symbol_tokens={"RELIANCE-EQ": "2885"},
        ws_reconnect_base_delay_seconds=0.05,
        ws_reconnect_max_delay_seconds=0.2,
        max_ws_reconnect_attempts=4,
        smart_connect_cls=_FakeSmartConnect,
        websocket_cls=_ReconnectingWS,
    )
    adapter.set_stale_alert_active(True)

    original_sleep = asyncio.sleep
    asyncio.sleep = _recording_sleep  # type: ignore[assignment]
    received_ltps: list[float] = []
    try:
        async for tick in adapter.stream_ticks(["NIFTY", "RELIANCE-EQ"]):
            received_ltps.append(tick.ltp)
            if len(received_ltps) == 1:
                # Simulate stale warning latched between drop & recovery
                adapter.set_stale_alert_active(True)
            if len(received_ltps) == 2:
                break
    finally:
        asyncio.sleep = original_sleep  # type: ignore[assignment]

    assert received_ltps == [2950.0, 2955.25]
    assert adapter.stale_alert_active is False
    assert adapter.reconnect_count >= 2
    assert len(created_connections) == 3
    for conn in created_connections:
        assert conn["subscriptions"][0][2] == [
            {"exchangeType": 1, "tokens": ["99926000", "2885"]}
        ]
    # First disconnect after tick used base 0.05, consecutive second drop doubled to 0.10
    assert sleep_delays[0] == pytest.approx(0.05, rel=0.05)
    assert sleep_delays[1] == pytest.approx(0.10, rel=0.05)


def test_structured_json_logging_redacts_secrets(tmp_path: Path) -> None:
    cfg = Settings(
        angelone_api_key="API_SECRET_XYZ",
        angelone_client_id="CID_SECRET_777",
        angelone_pin="9988",
        angelone_totp_secret="TOTP_BASE32_SECRET_ABC",
        telegram_bot_token="12345678:TelegramSuperSecretTokenValue99",
    )
    root = configure_structured_logging(cfg, log_dir=tmp_path)
    test_logger = logging.getLogger("milestone5.redaction.test")
    test_logger.warning(
        (
            "Auth failed for client_id=CID_SECRET_777 pin=9988 "
            "bot_token=12345678:TelegramSuperSecretTokenValue99"
        ),
        extra={
            "event": "telegram_delivery_failure",
            "api_key": "API_SECRET_XYZ",
            "totp": "TOTP_BASE32_SECRET_ABC",
        },
    )
    for h in list(root.handlers):
        h.flush()

    log_file = tmp_path / "trading_analyst.jsonl"
    assert log_file.exists()
    content = log_file.read_text(encoding="utf-8")
    for secret in (
        "API_SECRET_XYZ",
        "CID_SECRET_777",
        "9988",
        "TOTP_BASE32_SECRET_ABC",
        "12345678:TelegramSuperSecretTokenValue99",
    ):
        assert secret not in content

    lines = [line for line in content.splitlines() if line.strip()]
    parsed = json.loads(lines[-1])
    assert parsed["event"] == "telegram_delivery_failure"
    assert "***REDACTED***" in parsed["message"]
    assert parsed["api_key"] == "***REDACTED***"
    assert parsed["totp"] == "***REDACTED***"

    formatter = SecretRedactingJsonFormatter(("MY_SECRET_VAL",))
    record = logging.LogRecord(
        name="secret.test",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="Attempt with MY_SECRET_VAL",
        args=(),
        exc_info=None,
    )
    assert "MY_SECRET_VAL" not in formatter.format(record)
    masked_pairs = redact_secrets("password=foobar feedToken=abc", ("MY_SECRET_VAL",))
    assert masked_pairs.count("***REDACTED***") == 2

    # Clean up custom handlers attached during test
    for handler in list(root.handlers):
        if getattr(handler, "_trading_analyst_handler", False):
            root.removeHandler(handler)
            handler.close()


@pytest.mark.asyncio
async def test_cli_backfill_and_backtest_and_preflight_formatters() -> None:
    from backend.shared.market_data.mock_adapter import MockMarketDataAdapter

    cli_settings = Settings(
        market_data_provider="mock",
        use_mock_ai=True,
        telegram_dry_run=True,
    )
    report = await execute_backfill_and_backtest(
        months=15,
        symbols=["RELIANCE-EQ", "TCS-EQ"],
        timeframes=("ONE_DAY",),
        run_backtest=True,
        backtest_timeframe="ONE_DAY",
        skip_db=True,
        settings=cli_settings,
        adapter=MockMarketDataAdapter(),
    )
    assert len(report.backfill_records) == 2
    assert all(r.candles_fetched >= 400 for r in report.backfill_records)
    assert len(report.backtest_results) == 2

    backfill_table = format_backfill_table(report.backfill_records)
    assert "RELIANCE-EQ" in backfill_table
    assert "ONE_DAY" in backfill_table

    bt_table = format_backtest_summary_table(report.backtest_results)
    assert "TCS-EQ" in bt_table
    assert "SHARPE" in bt_table

    preflight_report = await run_preflight_cli(
        skip_db=True,
        settings=cli_settings,
        adapter=MockMarketDataAdapter(),
    )
    preflight_text = format_preflight_table(preflight_report)
    assert "PREFLIGHT REPORT (ALERTS_ONLY)" in preflight_text
    assert "Market Data (mock)" in preflight_text
