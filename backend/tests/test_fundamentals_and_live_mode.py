"""Tests for live safeguards, yfinance fundamentals sync, DB fallbacks, and BSE headers."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
import pandas as pd
import pyotp
import pytest
from fastapi.testclient import TestClient

from backend.main import create_app
from backend.shared.config import Settings
from backend.shared.db.models import CompanyFundamental
from backend.shared.fundamentals import sync_watchlist_fundamentals
from backend.shared.market_data.angelone_adapter import AngelOneDataAdapter
from backend.shared.market_data.base import Candle
from backend.shared.market_data.mock_adapter import MockMarketDataAdapter
from backend.shared.news_ai.scrapers import BseAnnouncementsScraper


class _FakeScalarResult:
    def __init__(self, rows: list[CompanyFundamental]) -> None:
        self._rows = rows

    def all(self) -> list[CompanyFundamental]:
        return list(self._rows)


class _FakeExecuteResult:
    def __init__(self, rows: list[CompanyFundamental]) -> None:
        self._rows = rows

    def scalars(self) -> _FakeScalarResult:
        return _FakeScalarResult(self._rows)


class _FakeAsyncSession:
    def __init__(self, store: dict[str, CompanyFundamental]) -> None:
        self._store = store
        self.commits = 0

    async def __aenter__(self) -> _FakeAsyncSession:
        return self

    async def __aexit__(self, *args: object) -> None:
        return None

    async def execute(self, stmt: Any) -> _FakeExecuteResult:
        rows = [
            row
            for row in self._store.values()
            if row.is_watchlist and row.instrumenttype != "AMXIDX"
        ]
        rows.sort(key=lambda r: r.symbol)
        return _FakeExecuteResult(rows)

    async def get(self, model: type[Any], key: str) -> CompanyFundamental | None:
        if model is CompanyFundamental:
            return self._store.get(key)
        return None

    async def commit(self) -> None:
        self.commits += 1


class _FakeTicker:
    def __init__(
        self,
        *,
        info: dict[str, Any],
        income_stmt: pd.DataFrame | None = None,
        balance_sheet: pd.DataFrame | None = None,
        cashflow: pd.DataFrame | None = None,
    ) -> None:
        self.info = info
        self.income_stmt = income_stmt if income_stmt is not None else pd.DataFrame()
        self.balance_sheet = balance_sheet if balance_sheet is not None else pd.DataFrame()
        self.cashflow = cashflow if cashflow is not None else pd.DataFrame()

    @property
    def earnings(self) -> Any:
        raise AssertionError("Deprecated yfinance .earnings attribute must never be accessed")


@pytest.mark.asyncio
async def test_sync_watchlist_fundamentals_uses_yfinance_preserves_nulls_and_throttles(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store: dict[str, CompanyFundamental] = {
        "RELIANCE-EQ": CompanyFundamental(
            symbol="RELIANCE-EQ",
            symboltoken="2885",
            name="RELIANCE INDUSTRIES LTD",
            instrumenttype="EQ",
            sector="UNKNOWN",
            is_watchlist=True,
        ),
        "INFY-EQ": CompanyFundamental(
            symbol="INFY-EQ",
            symboltoken="1594",
            name="INFOSYS LTD",
            instrumenttype="EQ",
            sector="UNKNOWN",
            is_watchlist=True,
        ),
        "TCS-EQ": CompanyFundamental(
            symbol="TCS-EQ",
            symboltoken="11536",
            name="TATA CONSULTANCY SERVICES LTD",
            instrumenttype="EQ",
            sector="UNKNOWN",
            is_watchlist=True,
        ),
        "NIFTY": CompanyFundamental(
            symbol="NIFTY",
            symboltoken="99926000",
            name="Nifty 50",
            instrumenttype="AMXIDX",
            sector="INDEX",
            is_watchlist=True,
        ),
    }

    sessions: list[_FakeAsyncSession] = []

    def _session_factory() -> _FakeAsyncSession:
        sess = _FakeAsyncSession(store)
        sessions.append(sess)
        return sess

    ticker_calls: list[str] = []

    def _fake_ticker_factory(yf_symbol: str) -> _FakeTicker:
        ticker_calls.append(yf_symbol)
        if yf_symbol == "RELIANCE.NS":
            return _FakeTicker(
                info={
                    "sector": "Energy",
                    "industry": "Oil & Gas Integrated",
                    "marketCap": 18_200_000_000_000.0,
                    "totalRevenue": 9_250_000_000_000.0,
                },
                income_stmt=pd.DataFrame(
                    {"2025-03-31": [715_000_000_000.0]},
                    index=["Net Income"],
                ),
                balance_sheet=pd.DataFrame(
                    {"2025-03-31": [3_240_000_000_000.0]},
                    index=["Total Debt"],
                ),
                cashflow=pd.DataFrame(
                    {"2025-03-31": [1_580_000_000_000.0]},
                    index=["Operating Cash Flow"],
                ),
            )
        if yf_symbol == "INFY.NS":
            # Debt and net profit genuinely unavailable -> must stay NULL (None), not 0.0
            return _FakeTicker(
                info={
                    "sector": "Technology",
                    "industry": "IT Services",
                    "marketCap": 6_500_000_000_000.0,
                }
            )
        return _FakeTicker(info={})

    sleeps: list[float] = []

    async def _fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)

    monkeypatch.setattr("backend.shared.fundamentals.yfinance_sync.asyncio.sleep", _fake_sleep)

    report = await sync_watchlist_fundamentals(
        _session_factory,  # type: ignore[arg-type]
        delay_seconds=1.0,
        ticker_factory=_fake_ticker_factory,
    )

    assert ticker_calls == ["INFY.NS", "RELIANCE.NS", "TCS.NS"]
    assert sleeps == [1.0, 1.0]
    assert report.total_watchlist == 3
    assert report.updated_count == 2
    assert report.skipped_count == 1

    rel = store["RELIANCE-EQ"]
    assert rel.sector == "ENERGY"
    assert rel.market_cap_cr == 1820000.0
    assert rel.ttm_revenue_cr == 925000.0
    assert rel.net_profit_cr == 71500.0
    assert rel.debt_cr == 324000.0
    assert rel.operating_cash_flow_cr == 158000.0

    infy = store["INFY-EQ"]
    assert infy.sector == "TECHNOLOGY"
    assert infy.market_cap_cr == 650000.0
    assert infy.ttm_revenue_cr is None
    assert infy.net_profit_cr is None
    assert infy.debt_cr is None

    tcs = store["TCS-EQ"]
    assert tcs.market_cap_cr is None
    assert tcs.sector == "UNKNOWN"
    tcs_item = next(item for item in report.items if item.symbol == "TCS-EQ")
    assert tcs_item.status == "SKIPPED_UNAVAILABLE"


def test_runtime_create_app_rejects_mock_provider_and_gates_dev_endpoints() -> None:
    cfg = Settings(
        market_data_provider="mock",
        use_mock_ai=True,
        telegram_dry_run=True,
        auto_migrate_on_startup=False,
    )
    runtime_app = create_app(settings=cfg, skip_db=True, start_stream=False)
    with (
        pytest.raises(
            RuntimeError,
            match="MockMarketDataAdapter cannot be used at application runtime",
        ),
        TestClient(runtime_app),
    ):
        pass

    app = create_app(
        settings=cfg,
        adapter=MockMarketDataAdapter(),
        skip_db=True,
        start_stream=False,
    )
    with TestClient(app) as client:
        assert (
            client.post(
                "/api/intraday/simulate",
                json={"symbol": "RELIANCE-EQ", "direction": "LONG"},
            ).status_code
            == 404
        )
        assert (
            client.post(
                "/api/swing/simulate",
                json={"symbol": "RELIANCE-EQ", "setup_type": "TREND_PULLBACK"},
            ).status_code
            == 404
        )
        assert client.post("/api/rag/ingest-fixtures", json={}).status_code == 404
        assert client.post("/api/news/ingest", json={"mode": "fixture"}).status_code == 404


def test_post_system_sync_fundamentals_endpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = Settings(
        market_data_provider="mock",
        use_mock_ai=True,
        telegram_dry_run=True,
        auto_migrate_on_startup=False,
    )
    app = create_app(
        settings=cfg,
        adapter=MockMarketDataAdapter(),
        skip_db=True,
        start_stream=False,
    )

    store = {
        "RELIANCE-EQ": CompanyFundamental(
            symbol="RELIANCE-EQ",
            symboltoken="2885",
            name="RELIANCE INDUSTRIES LTD",
            instrumenttype="EQ",
            sector="UNKNOWN",
            is_watchlist=True,
        )
    }

    with TestClient(app) as client:
        assert client.post("/api/system/sync-fundamentals").status_code == 503

        app.state.session_factory = lambda: _FakeAsyncSession(store)
        monkeypatch.setattr(
            "backend.shared.fundamentals.yfinance_sync.yf.Ticker",
            lambda _sym: _FakeTicker(
                info={
                    "sector": "Energy",
                    "marketCap": 18_200_000_000_000.0,
                    "totalRevenue": 9_250_000_000_000.0,
                }
            ),
        )
        resp = client.post("/api/system/sync-fundamentals")
        assert resp.status_code == 200
        body = resp.json()
        assert body["total_watchlist"] == 1
        assert body["updated_count"] == 1
        assert body["items"][0]["yf_symbol"] == "RELIANCE.NS"
        assert body["items"][0]["debt_cr"] is None


@pytest.mark.asyncio
async def test_angelone_degraded_health_and_candles_db_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _FailingSmartConnect:
        def __init__(self, api_key: str) -> None:
            self.api_key = api_key

        def generateSession(self, client_id: str, pin: str, totp: str) -> dict[str, Any]:
            raise ConnectionError("SmartAPI login unreachable")

    adapter = AngelOneDataAdapter(
        api_key="key",
        client_id="client",
        pin="SECRET_PIN_999",
        totp_secret=pyotp.random_base32(),
        rest_max_retries=0,
        smart_connect_cls=_FailingSmartConnect,
    )
    with pytest.raises(ConnectionError):
        await adapter.connect()

    health = adapter.get_health()
    assert health.provider == "angelone"
    assert health.session_active is False
    assert health.degraded is True
    assert health.degraded_reason is not None
    assert "SECRET_PIN_999" not in health.degraded_reason

    # Verify /api/market-data/candles serves persisted DB rows and NEVER synthetic fallback on error
    cfg = Settings(
        market_data_provider="mock",
        use_mock_ai=True,
        telegram_dry_run=True,
        auto_migrate_on_startup=False,
    )
    mock_adapter = MockMarketDataAdapter()

    async def _failing_candles(*args: object, **kwargs: object) -> list[Candle]:
        raise RuntimeError("Broker REST offline")

    app = create_app(
        settings=cfg,
        adapter=mock_adapter,
        skip_db=True,
        start_stream=False,
    )
    with TestClient(app) as client:
        monkeypatch.setattr(mock_adapter, "get_historical_candles", _failing_candles)
        empty_resp = client.get(
            "/api/market-data/candles",
            params={"symbol": "RELIANCE-EQ", "timeframe": "FIVE_MINUTE"},
        )
        assert empty_resp.status_code == 200
        assert empty_resp.json() == []

        persisted = [
            Candle(
                symbol="RELIANCE-EQ",
                symbol_token="2885",
                timeframe="FIVE_MINUTE",
                timestamp=datetime.now(UTC) - timedelta(minutes=5),
                open=1300.0,
                high=1305.0,
                low=1298.0,
                close=1304.0,
                volume=10000,
            )
        ]

        async def _fake_load_candles(
            session: Any,
            symbol: str,
            timeframe: str,
            *,
            limit: int = 200,
        ) -> list[Candle]:
            return persisted[:limit]

        app.state.session_factory = lambda: _FakeAsyncSession({})
        monkeypatch.setattr("backend.api.market_data.load_candles", _fake_load_candles)
        db_resp = client.get(
            "/api/market-data/candles",
            params={"symbol": "RELIANCE-EQ", "timeframe": "FIVE_MINUTE"},
        )
        assert db_resp.status_code == 200
        data = db_resp.json()
        assert len(data) == 1
        assert data[0]["close"] == 1304.0


@pytest.mark.asyncio
async def test_bse_scraper_warmup_headers_and_403_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen_requests: list[tuple[str, dict[str, str]]] = []
    api_attempts = 0

    def _handler(request: httpx.Request) -> httpx.Response:
        nonlocal api_attempts
        url = str(request.url)
        seen_requests.append((url, dict(request.headers)))
        if url.startswith(BseAnnouncementsScraper.ANN_PAGE_URL) or url == (
            BseAnnouncementsScraper.BASE_URL
        ):
            return httpx.Response(200, text="<html>BSE Corporate Announcements</html>")
        if url.startswith(BseAnnouncementsScraper.API_URL):
            api_attempts += 1
            assert request.headers.get("referer") == BseAnnouncementsScraper.ANN_PAGE_URL
            assert request.headers.get("origin") == "https://www.bseindia.com"
            assert "Chrome/" in request.headers.get("user-agent", "")
            if api_attempts == 1:
                return httpx.Response(403, text="Forbidden")
            return httpx.Response(
                200,
                json={
                    "Table": [
                        {
                            "NEWSID": "999001",
                            "NSESYM": "RELIANCE",
                            "SLONGNAME": "Reliance Industries Ltd",
                            "HEADLINE": "Reliance commissions 10 GW solar module facility",
                            "NEWSSUB": "Commissioning update",
                            "ATTACHMENTNAME": "rel_solar.pdf",
                            "NEWS_DT": "18-12-2026 09:30:00",
                            "CATEGORYNAME": "Company Update",
                        }
                    ]
                },
            )
        return httpx.Response(404)

    real_async_client = httpx.AsyncClient

    def _client_factory(*args: Any, **kwargs: Any) -> httpx.AsyncClient:
        kwargs["transport"] = httpx.MockTransport(_handler)
        return real_async_client(*args, **kwargs)

    monkeypatch.setattr("backend.shared.news_ai.scrapers.httpx.AsyncClient", _client_factory)

    items = await BseAnnouncementsScraper().fetch(known_symbols={"RELIANCE-EQ"})
    assert api_attempts == 2
    assert seen_requests[0][0].startswith(BseAnnouncementsScraper.ANN_PAGE_URL)
    assert len(items) == 1
    assert items[0].source == "BSE"
    assert items[0].symbol == "RELIANCE-EQ"
    assert "solar module" in items[0].title.lower()
