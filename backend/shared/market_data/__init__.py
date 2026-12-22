"""Read-only market data layer: ABC, Mock/AngelOne adapters, aggregator, and persistence."""

from backend.shared.market_data.angelone_adapter import AngelOneDataAdapter, filter_nse_scrip_master
from backend.shared.market_data.base import (
    INDEX_SYMBOL_TO_TOKEN,
    TIMEFRAME_MINUTES,
    Candle,
    DepthLevel,
    FeedHealth,
    MarketDataAdapter,
    MarketDepthSnapshot,
    Tick,
    Timeframe,
    is_nse_market_hours,
)
from backend.shared.market_data.candle_aggregator import CandleAggregator
from backend.shared.market_data.factory import create_market_data_adapter
from backend.shared.market_data.mock_adapter import MockMarketDataAdapter
from backend.shared.market_data.persistence import (
    backfill_and_store_candles,
    load_candles,
    upsert_candles,
    upsert_scrip_master_entries,
)

__all__ = [
    "AngelOneDataAdapter",
    "Candle",
    "CandleAggregator",
    "DepthLevel",
    "FeedHealth",
    "INDEX_SYMBOL_TO_TOKEN",
    "MarketDataAdapter",
    "MarketDepthSnapshot",
    "MockMarketDataAdapter",
    "TIMEFRAME_MINUTES",
    "Tick",
    "Timeframe",
    "backfill_and_store_candles",
    "create_market_data_adapter",
    "filter_nse_scrip_master",
    "is_nse_market_hours",
    "load_candles",
    "upsert_candles",
    "upsert_scrip_master_entries",
]
