"""Official SmartAPI AMXIDX index instrument token constants (zero fake financial seeds)."""

from __future__ import annotations

from typing import Any

# Updated SmartAPI NSE index tokens (AMXIDX) — never use legacy 26000.
DEFAULT_INDEX_INSTRUMENTS: list[dict[str, Any]] = [
    {
        "symbol": "NIFTY",
        "symboltoken": "99926000",
        "name": "Nifty 50",
        "isin": None,
        "instrumenttype": "AMXIDX",
        "sector": "INDEX",
        "is_watchlist": True,
        "split_adjusted": True,
    },
    {
        "symbol": "INDIAVIX",
        "symboltoken": "99926017",
        "name": "India VIX",
        "isin": None,
        "instrumenttype": "AMXIDX",
        "sector": "VOLATILITY",
        "is_watchlist": True,
        "split_adjusted": True,
    },
    {
        "symbol": "BANKNIFTY",
        "symboltoken": "99926009",
        "name": "Nifty Bank",
        "isin": None,
        "instrumenttype": "AMXIDX",
        "sector": "INDEX",
        "is_watchlist": True,
        "split_adjusted": True,
    },
]

