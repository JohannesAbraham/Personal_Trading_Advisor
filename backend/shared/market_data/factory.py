"""Factory for selecting the configured read-only MarketDataAdapter."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from backend.shared.config import Settings
from backend.shared.market_data.angelone_adapter import AngelOneDataAdapter
from backend.shared.market_data.base import MarketDataAdapter


def create_market_data_adapter(
    settings: Settings,
    *,
    scrip_master_persister: Callable[[list[dict[str, Any]]], Any] | None = None,
    allow_mock: bool = False,
) -> MarketDataAdapter:
    """Instantiate read-only AngelOneDataAdapter (Mock is restricted strictly to unit tests)."""
    if settings.market_data_provider == "angelone":
        return AngelOneDataAdapter(
            api_key=settings.angelone_api_key,
            client_id=settings.angelone_client_id,
            pin=settings.angelone_pin,
            totp_secret=settings.angelone_totp_secret,
            stale_threshold_seconds=settings.stale_tick_threshold_seconds,
            scrip_master_persister=scrip_master_persister,
        )
    if allow_mock:
        from backend.shared.market_data.mock_adapter import MockMarketDataAdapter

        return MockMarketDataAdapter(
            stale_threshold_seconds=settings.stale_tick_threshold_seconds,
        )
    raise RuntimeError(
        "MockMarketDataAdapter cannot be used at application runtime; "
        "set MARKET_DATA_PROVIDER=angelone or inject MockMarketDataAdapter in unit tests."
    )
