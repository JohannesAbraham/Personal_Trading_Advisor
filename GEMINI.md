# Project Rules: Personal Indian Equity AI Trading Analyst (NSE/BSE — Alerts Only)

## Core Engineering Philosophy
- **Analysis & Notifications ONLY:** This application NEVER places, modifies, or cancels broker orders. Do NOT import or call any SmartAPI order placement, modification, cancellation, or GTT endpoints.
- **100% Open-Source AI & Data Stack:** Zero paid LLM APIs and zero paid news APIs.
- **Strict AI Boundary:** AI ONLY handles unstructured text (BSE/NSE filings, financial RSS, multi-year annual reports) and Phase-2 tabular probability scoring (LightGBM). Pure deterministic Python controls ALL chart math, technical indicators, market-regime checks, sizing calculations, and alert gating.
- **Execution-Ready Modularity:** Keep market data (`MarketDataAdapter`) and notifications cleanly separated so an order-execution module could be added in a future version without rewriting strategies, but do NOT implement order execution now.

## Tech Stack
- **Frontend:** React 18+, TypeScript (strict mode), Vite, Tailwind CSS, TradingView `lightweight-charts`, TanStack Query, WebSocket client.
- **Backend:** Python 3.11+, FastAPI, Uvicorn, Pydantic v2, SQLAlchemy 2.0 (async), APScheduler.
- **Database (Single Unified Server):** PostgreSQL 17 via Docker image `timescale/timescaledb-ha:pg17` (bundles TimescaleDB Community + `pgvector`; mount volume at `/home/postgres/pgdata`).
  - Use **TimescaleDB hypertables + native columnstore** for `candles` (no separate ClickHouse or DuckDB needed).
  - Use **TimescaleDB retention policy** for auto-expiring 7-day short-term news vectors.
  - Use **`pgvector` (`halfvec`) + PostgreSQL `tsvector` GIN indexes** for persistent multi-year annual report Hybrid RAG.
- **Market Data (Read-Only):** Angel One SmartAPI (`smartapi-python` v1.5.5, imported as `SmartApi`, with `pyotp`, `logzero`, `websocket-client`, `pycryptodome`) abstracted behind `MarketDataAdapter`, selected at runtime via `MARKET_DATA_PROVIDER=mock|angelone`.
- **Local AI Runtime (16 GB RAM Friendly):**
  - **Reasoning / Analyst LLM:** Ollama or `llama.cpp` server running **`qwen3:8b`** (`temperature=0`, `think=false` during market hours, strict Pydantic JSON decoding). Never downgrade the analyst/generator LLM to a 0.6B model.
  - **Live News Triage & Dedup:** `FastEmbed` (`BAAI/bge-small-en-v1.5`, 384d) + `Semantic Router` (fast CPU path).
  - **Annual Report RAG Retriever & Reranker:** **`Qwen3-Embedding-0.6B`** (32K context, Matryoshka/MRL truncated to 512 dims stored as `halfvec(512)` in `pgvector`, with task-specific query instructions) + **`Qwen3-Reranker-0.6B`** (reranks top-20 hybrid hits down to top 5–8 chunks).
- **PDF Parsing:** Two-speed pipeline: `PyMuPDF4LLM` (+ `RapidOCR` fallback) for fast intraday BSE/NSE filings; IBM `Docling` (`TableFormer` + `HybridChunker`) for overnight multi-year annual reports.
- **Technicals & Backtesting:** `pandas-ta` (or `TA-Lib`), `LightGBM` (Phase-2 meta-labeling scaffold), `VectorBT` (queries historical candles directly from TimescaleDB).
- **Notifications:** `python-telegram-bot` (one-way rich analysis notifications + read-only status commands `/status`, `/regime`, `/watchlist`).

## Angel One SmartAPI Interface Contract (`backend/shared/market_data/`)
- Every strategy, filter, and API route MUST depend only on the `MarketDataAdapter` ABC—never directly on `SmartApi`.
- Implement BOTH `MockMarketDataAdapter` (for offline dev, weekend UI testing, and `pytest`) AND the full read-only `AngelOneDataAdapter` using these exact Pydantic schemas and methods:

```python
from abc import ABC, abstractmethod
from datetime import datetime
from typing import AsyncIterator, Literal
from pydantic import BaseModel

Timeframe = Literal[
    "ONE_MINUTE", "FIVE_MINUTE", "FIFTEEN_MINUTE",
    "THIRTY_MINUTE", "ONE_HOUR", "ONE_DAY"
]

class Candle(BaseModel):
    symbol: str
    symbol_token: str
    timeframe: Timeframe
    timestamp: datetime          # Timezone-aware UTC datetime
    open: float
    high: float
    low: float
    close: float
    volume: int

class Tick(BaseModel):
    symbol: str
    symbol_token: str
    ltp: float                   # Converted from paise -> rupees (/ 100)
    volume: int
    exchange_timestamp: datetime

class DepthLevel(BaseModel):
    price: float
    quantity: int
    orders: int

class MarketDepthSnapshot(BaseModel):
    symbol: str
    symbol_token: str
    ltp: float
    upper_circuit: float
    lower_circuit: float
    best_bid: float
    best_ask: float
    spread_pct: float
    top5_buy: list[DepthLevel]
    top5_sell: list[DepthLevel]

class FeedHealth(BaseModel):
    provider: Literal["angelone", "mock"]
    session_active: bool
    websocket_connected: bool
    subscribed_count: int
    last_tick_at: datetime | None
    is_stale: bool               # True if >10s without tick during market hours

class MarketDataAdapter(ABC):
    @abstractmethod
    async def connect(self) -> None: ...
    @abstractmethod
    async def sync_scrip_master(self) -> int: ...
    @abstractmethod
    async def get_historical_candles(
        self, symbol: str, timeframe: Timeframe, from_dt: datetime, to_dt: datetime
    ) -> list[Candle]: ...
    @abstractmethod
    async def get_market_depth(self, symbol: str) -> MarketDepthSnapshot: ...
    @abstractmethod
    async def stream_ticks(self, symbols: list[str]) -> AsyncIterator[Tick]: ...
    @abstractmethod
    def get_health(self) -> FeedHealth: ...
```

- **`AngelOneDataAdapter` SDK Mappings:**
  - `connect()`: `SmartConnect(api_key)` -> `generateSession(client_id, pin, pyotp.TOTP(secret).now())` + `getfeedToken()`. Auto-run daily at 8:45 AM IST (sessions expire at midnight IST).
  - `sync_scrip_master()`: Download `https://margincalculator.angelone.in/OpenAPI_File/files/OpenAPIScripMaster.json`, filter `exch_seg == "NSE"` `-EQ` equities plus required index tokens (e.g., `26000` for Nifty 50), and upsert into `company_fundamentals`.
  - `get_historical_candles()`: `smartApi.getCandleData(...)` wrapped in `asyncio.to_thread()` with a rate-limit semaphore so FastAPI never blocks.
  - `get_market_depth()`: `smartApi.getMarketData("FULL", {"NSE": [token]})` returning `ltp`, `upperCircuit`, `lowerCircuit`, and 5-level buy/sell depth.
  - `stream_ticks()`: Run `SmartWebSocketV2` (`exchangeType=1` NSE Cash, `mode=2` Quote or `mode=3` SnapQuote, max 1,000 tokens/session) in a dedicated background thread pushing normalized rupee ticks (`price / 100`, timezone-aware UTC timestamps) into an `asyncio.Queue`.
- **Backend `.env` Credentials (NEVER expose to frontend):**
  ```env
  MARKET_DATA_PROVIDER=mock        # Switch to "angelone" for live NSE data
  ANGELONE_API_KEY=
  ANGELONE_CLIENT_ID=
  ANGELONE_PIN=
  ANGELONE_TOTP_SECRET=
  ```
- **Frontend Connection Panel APIs (Read-Only):**
  - Expose `GET /api/market-data/health`, `POST /api/market-data/reconnect`, and `POST /api/market-data/sync-scrips`.
  - Display active provider (`mock` vs `angelone`), session status, WebSocket status, subscribed count, and last-tick timestamp in the React Top Status Bar with manual Reconnect and Sync Scrip Master buttons.

## Directory Structure
```text
trading_system/
├── GEMINI.md
├── .env.example
├── docker-compose.yml              # Postgres (timescale/timescaledb-ha:pg17), Backend, Frontend
├── backend/
│   ├── shared/
│   │   ├── config.py               # Pydantic Settings (.env, configurable capital & risk % for sizing math)
│   │   ├── market_data/            # MarketDataAdapter, AngelOneDataAdapter (read-only), MockMarketDataAdapter, WebSocketV2 worker
│   │   ├── news_ai/                # BSE/NSE scrapers, RSS, PyMuPDF4LLM, Docling Hybrid RAG (Qwen3-Embed + Reranker + Qwen3 8B), Semantic Router
│   │   ├── filters/                # Regime filter, ASM/T2T blacklist, event_calendar, 9:05 AM global pulse, Snap Quote depth check, ATR sizing calculator
│   │   ├── db/                     # TimescaleDB (columnstore) + pgvector models, migrations, virtual signal-outcome tracker
│   │   └── notifications/          # Telegram notifier (formatted trade cards, cooldowns, morning brief, EOD recap) + UI WebSocket broadcaster
│   ├── short_term/                 # Intraday analyzer (5m/30m, 9:25 AM–2:30 PM IST)
│   ├── long_term/                  # Swing analyzer (1H/Daily, multi-year annual report RAG scorer)
│   ├── backtest/                   # VectorBT walk-forward simulator (reads TimescaleDB; includes Indian STT, brokerage, slippage)
│   ├── api/                        # FastAPI routers + WebSocket endpoints
│   └── tests/                      # pytest unit & integration tests
└── frontend/
    └── src/
        ├── pages/                  # Dashboard, Intraday Signals, Swing Signals, News & Filings, Annual Report RAG, Signal Tracker & Logs
        ├── components/             # Candlestick charts, Signal Trade Card, Regime & Connection Status Bar
        ├── hooks/                  # WebSocket + TanStack Query hooks
        └── types/                  # Strict TypeScript interfaces mirroring Pydantic schemas
```

## Non-Negotiable Domain & Analysis Constraints (NEVER Violate)
1. **STRICTLY NO TRADE EXECUTION:** No broker order placement, no GTT creation, no auto-square-off execution. Output suggested Entry Zone, ATR Stop-Loss, Target(s), and Suggested Quantity as analysis text only.
2. **NO FinBERT as a filtering gate:** Never filter out news based on sentiment polarity (`positive` vs `negative`). Stage 1 uses watchlist filter + SEBI Reg 30 routine noise blocklist + `FastEmbed` semantic deduplication (cosine > 0.85) + fail-open `Semantic Router` (uncertain items go straight to `Qwen3 8B`).
3. **NO LLM chart reading:** Never pass raw candlestick arrays or chart screenshots to an LLM for setup detection.
4. **Angel One SmartAPI Read-Only Specifics:**
   - Always divide `SmartWebSocketV2` binary prices by `100` (paise to rupees).
   - Run WebSocket ingestion in an isolated worker/queue so indicator math never blocks ticks.
   - Preload 200+ warm-up candles via `getCandleData` before 9:15 AM IST.
   - Evaluate chart setups ONLY on completed candle closes (zero mid-candle repainting).
   - Emit a Telegram system warning if live ticks go stale for more than 10 seconds during market hours.
5. **TimescaleDB Columnstore Storage:**
   - Make `candles` a TimescaleDB hypertable and enable native columnstore compression segmented by ticker and timeframe:
     ```sql
     ALTER TABLE candles SET (
         timescaledb.enable_columnstore = true,
         timescaledb.segmentby = 'symbol, timeframe',
         timescaledb.orderby = 'timestamp DESC'
     );
     CALL add_columnstore_policy('candles', after => INTERVAL '7 days');
     ```
6. **Mandatory Pre-Alert Quality & Safety Filters (Pure Python):**
   - **Market Regime Filter:** Nifty 50 vs VWAP/EMA + ADX(14) + India VIX (`Trending Bull`, `Sideways Chop`, `High-VIX Shock`). Suppress breakout alerts during `High-VIX Shock` and tag alerts with regime warnings during `Sideways Chop`.
   - **Surveillance Blacklist:** Daily 8:50 AM fetch of NSE/BSE ASM, GSM, ESM, and Trade-to-Trade (T2T) lists—exclude them from intraday alerts (and visibly flag them in UI).
   - **Event Calendar & Global Pulse:** `event_calendar.json` (RBI MPC, Union Budget, MSCI/Nifty rejigs, NSE Tuesday afternoon expiry) + 9:05 AM Global Pulse (GIFT Nifty, US close, Brent crude, USD/INR).
   - **Order-Book & Circuit Check:** SmartAPI 5-level Snap Quote—suppress or warn if bid-ask spread > 0.15%, price is within 1.5% of daily circuit limit, or top-5 depth is thin.
   - **Exhaustion & Sector Warnings:** Downgrade news breakout alerts if 5-day return > 7.5%; calculate ATR(14) stop-loss (`1.5 * ATR`), 1:2 target, and suggested quantity for 0.5%–1.0% risk of configured account capital; include a sector-overlap warning if multiple alerts fired in the same NSE sector today.
7. **Telegram Anti-Spam Rules:**
   - Enforce a configurable per-ticker cooldown (default: 45 minutes for intraday, 24 hours for swing) so the same stock never spams repeated notifications.
   - Never crash the analyzer if Telegram API is temporarily unreachable; queue and retry with exponential backoff.
8. **Dual Vector Lifecycle & High-Precision Financial RAG Rules:**
   - `news_vectors` (TimescaleDB hypertable, `bge-small` 384d): auto-drop via 7-day retention policy (`add_retention_policy`). Keep structured `Qwen3 8B` JSON scores permanently.
   - `fundamental_vectors` (`pgvector`, `Qwen3-Embedding-0.6B` stored as `halfvec(512)` via MRL + `tsvector` column): keep permanently for 3–5 fiscal years of annual reports/concalls. Never mix embeddings from different models in the same table.
   - **Hybrid Retrieval + Reranking:** Always combine `pgvector` cosine search (with custom task-specific query instructions prepended) AND PostgreSQL full-text search (`tsvector`/BM25) using Reciprocal Rank Fusion (RRF) to pull the top 20 chunks filtered by `symbol` and `fiscal_year`, then pass those 20 through **`Qwen3-Reranker-0.6B`** to select the final top 5–8 chunks for **`Qwen3 8B`**.
   - **RAM Discipline:** Run overnight RAG stages sequentially (or unload embedding/reranker models after retrieval) so peak memory stays comfortable on a 16 GB RAM machine.
   - **SQL for Math:** Store hard financial numbers (Market Cap, TTM Revenue, Net Profit, Total Debt, Operating Cash Flow) in normal SQL columns—never ask RAG to do basic arithmetic.

## Verification Standards
- After every backend change: run `pytest` and `ruff check .` (fix all failures before reporting done).
- After every frontend change: run `npm run typecheck` and `npm run build`.
- Provide `.env.example` and mock fixtures so all tests and local UI previews work without live Angel One, Ollama, or Telegram credentials.