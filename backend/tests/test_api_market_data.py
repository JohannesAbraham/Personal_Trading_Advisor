"""FastAPI read-only market data and WebSocket endpoint tests."""

from __future__ import annotations

from fastapi.testclient import TestClient

from backend.main import create_app
from backend.shared.config import Settings
from backend.shared.market_data.mock_adapter import MockMarketDataAdapter


def _build_client() -> TestClient:
    from backend.tests.conftest import TEST_WATCHLIST_INSTRUMENTS

    settings = Settings(
        market_data_provider="mock",
        use_mock_ai=True,
        telegram_dry_run=True,
        auto_migrate_on_startup=False,
    )
    adapter = MockMarketDataAdapter(tick_interval_seconds=0.1)
    app = create_app(settings=settings, adapter=adapter, skip_db=True, start_stream=False)
    app.state.test_watchlist = list(TEST_WATCHLIST_INSTRUMENTS)
    return TestClient(app)


def test_market_data_rest_endpoints_and_status() -> None:
    with _build_client() as client:
        status_resp = client.get("/api/system/status")
        assert status_resp.status_code == 200
        status_json = status_resp.json()
        assert status_json["app_mode"] == "ALERTS_ONLY"
        assert status_json["feed_health"]["provider"] == "mock"

        health_resp = client.get("/api/market-data/health")
        assert health_resp.status_code == 200
        assert health_resp.json()["session_active"] is True

        reconnect_resp = client.post("/api/market-data/reconnect")
        assert reconnect_resp.status_code == 200
        assert reconnect_resp.json()["session_active"] is True

        sync_resp = client.post("/api/market-data/sync-scrips")
        assert sync_resp.status_code == 200
        assert sync_resp.json()["synced_count"] >= 11

        watchlist_resp = client.get("/api/market-data/watchlist")
        assert watchlist_resp.status_code == 200
        tokens = {item["symbol"]: item["symboltoken"] for item in watchlist_resp.json()}
        assert tokens["NIFTY"] == "99926000"
        assert tokens["INDIAVIX"] == "99926017"
        assert tokens["BANKNIFTY"] == "99926009"

        candles_resp = client.get(
            "/api/market-data/candles",
            params={"symbol": "RELIANCE-EQ", "timeframe": "FIVE_MINUTE", "limit": 50},
        )
        assert candles_resp.status_code == 200
        assert len(candles_resp.json()) == 50

        depth_resp = client.get("/api/market-data/depth/RELIANCE-EQ")
        assert depth_resp.status_code == 200
        assert len(depth_resp.json()["top5_buy"]) == 5

        backfill_resp = client.post(
            "/api/market-data/backfill",
            json={"symbol": "RELIANCE-EQ", "timeframe": "ONE_DAY", "days": 200},
        )
        assert backfill_resp.status_code == 200
        assert backfill_resp.json()["candle_count"] > 0


def test_websocket_stream_snapshot_and_ping_pong() -> None:
    with _build_client() as client, client.websocket_connect("/ws/stream") as ws:
        initial = ws.receive_json()
        assert initial["type"] == "snapshot"
        assert initial["data"]["health"]["provider"] == "mock"
        ws.send_text("ping")
        pong = ws.receive_json()
        assert pong["type"] == "pong"
