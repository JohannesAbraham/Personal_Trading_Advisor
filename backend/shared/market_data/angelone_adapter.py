"""Read-only Angel One SmartAPI market data adapter.

Strictly enforces analysis-only operation: NEVER imports or calls any order
placement, modification, cancellation, or GTT endpoints.
"""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import logging
import threading
import time
from collections import defaultdict
from collections.abc import AsyncIterator, Callable
from datetime import UTC, datetime
from typing import Any

import httpx
import pyotp
from SmartApi import SmartConnect
from SmartApi.smartExceptions import DataException
from SmartApi.smartWebSocketV2 import SmartWebSocketV2

from backend.shared.db.seeds import DEFAULT_INDEX_INSTRUMENTS
from backend.shared.logging_config import redact_secrets
from backend.shared.market_data.base import (
    INDEX_SYMBOL_TO_TOKEN,
    IST,
    Candle,
    DepthLevel,
    FeedHealth,
    MarketDataAdapter,
    MarketDepthSnapshot,
    Tick,
    Timeframe,
    ensure_utc,
    is_nse_market_hours,
)

logger = logging.getLogger(__name__)


def _silence_smartapi_loggers() -> None:
    logging.getLogger("logzero_default").setLevel(logging.CRITICAL)
    logging.getLogger("smartConnect").setLevel(logging.CRITICAL)
    try:
        import logzero

        logzero.loglevel(logging.CRITICAL)
    except Exception:
        pass


_silence_smartapi_loggers()

SCRIP_MASTER_URL = (
    "https://margincalculator.angelone.in/OpenAPI_File/files/OpenAPIScripMaster.json"
)
MAX_WS_TOKENS_PER_SESSION = 1000
ALLOWED_INDEX_TOKENS = {"99926000", "99926017", "99926009"}


def _is_rate_limit_message(text: str) -> bool:
    """Return True when an exception/message indicates SmartAPI REST/WS rate limiting."""
    lower = text.lower()
    return (
        "exceeding access rate" in lower
        or "rate limit" in lower
        or "too many requests" in lower
        or "ab1021" in lower
        or "429" in lower
    )


def _is_rate_limit_response(result: Any) -> bool:
    """Return True when a SmartAPI dict response signals rate limiting (e.g. AB1021)."""
    if not isinstance(result, dict) or result.get("status") is not False:
        return False
    error_code = str(result.get("errorcode", "")).strip().upper()
    if error_code in {"AB1021", "429"}:
        return True
    return _is_rate_limit_message(str(result.get("message", "")))


def _is_auth_error_message(text: str) -> bool:
    """Return True when an error indicates an expired or invalid SmartAPI token."""
    lower = text.lower()
    return any(
        marker in lower
        for marker in ("401", "403", "unauthorized", "invalid token", "token expired")
    )


def _close_ws_client(ws_client: Any | None) -> None:
    """Best-effort clean teardown of a SmartWebSocketV2 instance."""
    if ws_client is None:
        return
    close_fn = getattr(ws_client, "close_connection", None)
    if callable(close_fn):
        with contextlib.suppress(Exception):
            close_fn()
    wsapp = getattr(ws_client, "wsapp", None)
    if wsapp is not None:
        with contextlib.suppress(Exception):
            wsapp.close()


def enqueue_queue_item_safely(
    queue: asyncio.Queue[tuple[str, Any]],
    item: tuple[str, Any],
    *,
    last_warn_ref: list[float | None] | None = None,
    warn_interval_seconds: float = 30.0,
) -> bool:
    """Insert event into bounded asyncio.Queue without logging repr(queue) on overflow."""
    dropped = False
    if queue.full():
        with contextlib.suppress(asyncio.QueueEmpty):
            queue.get_nowait()
            dropped = True
    try:
        queue.put_nowait(item)
    except asyncio.QueueFull:
        dropped = True

    if dropped:
        now_mono = time.monotonic()
        prev_warn = last_warn_ref[0] if last_warn_ref is not None else None
        if prev_warn is None or (now_mono - prev_warn) >= warn_interval_seconds:
            if last_warn_ref is not None:
                last_warn_ref[0] = now_mono
            logger.warning(
                "SmartAPI tick queue full (maxsize=%d); dropped oldest item to keep latest",
                queue.maxsize,
                extra={
                    "event": "angelone_ws_queue_overflow",
                    "maxsize": queue.maxsize,
                },
            )
    return dropped


def _build_ws_client(
    websocket_cls: type[Any],
    *,
    auth_token: str,
    api_key: str,
    client_code: str,
    feed_token: str,
) -> Any:
    """Instantiate SmartWebSocketV2 with internal reconnect disabled when supported."""
    ws_kwargs: dict[str, Any] = {
        "auth_token": auth_token,
        "api_key": api_key,
        "client_code": client_code,
        "feed_token": feed_token,
    }
    try:
        sig = inspect.signature(websocket_cls)
    except (TypeError, ValueError):
        sig = None
    if sig is not None:
        params = sig.parameters
        accepts_kwargs = any(
            param.kind == inspect.Parameter.VAR_KEYWORD for param in params.values()
        )
        if "max_retry_attempt" in params or accepts_kwargs:
            # Let AngelOneDataAdapter.stream_ticks own reconnects so SmartWebSocketV2
            # cannot spawn competing retry loops and trigger HTTP 429 storms.
            ws_kwargs["max_retry_attempt"] = 0
    return websocket_cls(**ws_kwargs)


def filter_nse_scrip_master(raw_entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Filter NSE -EQ equities and AMXIDX index entries (99926000/99926017/99926009)."""
    filtered: list[dict[str, Any]] = []
    seen_symbols: set[str] = set()

    for entry in raw_entries:
        if entry.get("exch_seg") != "NSE":
            continue

        symbol = str(entry.get("symbol", "")).strip()
        token = str(entry.get("token", "")).strip()
        instrumenttype = str(entry.get("instrumenttype", "")).strip()

        is_nse_eq = symbol.endswith("-EQ")
        is_nse_index = instrumenttype == "AMXIDX" and (
            token in ALLOWED_INDEX_TOKENS or bool(symbol)
        )

        if not (is_nse_eq or is_nse_index) or not symbol or not token:
            continue

        # Normalize key index symbol names if token matches our updated SmartAPI index IDs.
        canonical_symbol = symbol
        if token == "99926000":
            canonical_symbol = "NIFTY"
        elif token == "99926017":
            canonical_symbol = "INDIAVIX"
        elif token == "99926009":
            canonical_symbol = "BANKNIFTY"

        if canonical_symbol in seen_symbols:
            continue
        seen_symbols.add(canonical_symbol)

        filtered.append(
            {
                "symbol": canonical_symbol,
                "symboltoken": token,
                "name": str(entry.get("name", canonical_symbol)).strip() or canonical_symbol,
                "isin": entry.get("isin") or None,
                "instrumenttype": "AMXIDX" if is_nse_index else "EQ",
            }
        )

    return filtered


class AngelOneDataAdapter(MarketDataAdapter):
    """Read-only SmartAPI adapter supporting TOTP login, historical candles, depth, and ticks."""

    def __init__(
        self,
        *,
        api_key: str,
        client_id: str,
        pin: str,
        totp_secret: str,
        stale_threshold_seconds: int = 10,
        ws_reconnect_base_delay_seconds: float = 1.0,
        ws_reconnect_max_delay_seconds: float = 30.0,
        max_ws_reconnect_attempts: int | None = None,
        rest_min_interval_seconds: float = 0.5,
        candle_min_interval_seconds: float = 2.0,
        rest_max_retries: int = 1,
        rest_retry_base_delay_seconds: float = 1.0,
        rate_limit_cooldown_seconds: float = 30.0,
        depth_cache_ttl_seconds: float = 5.0,
        symbol_tokens: dict[str, str] | None = None,
        scrip_master_persister: Callable[[list[dict[str, Any]]], Any] | None = None,
        smart_connect_cls: type[Any] = SmartConnect,
        websocket_cls: type[Any] = SmartWebSocketV2,
    ) -> None:
        self._api_key = api_key
        self._client_id = client_id
        self._pin = pin
        self._totp_secret = totp_secret
        self._stale_threshold_seconds = stale_threshold_seconds
        self._ws_reconnect_base_delay_seconds = max(0.01, float(ws_reconnect_base_delay_seconds))
        self._ws_reconnect_max_delay_seconds = max(
            self._ws_reconnect_base_delay_seconds,
            float(ws_reconnect_max_delay_seconds),
        )
        self._max_ws_reconnect_attempts = max_ws_reconnect_attempts
        self._rest_min_interval_seconds = max(0.0, float(rest_min_interval_seconds))
        self._candle_rest_min_interval_seconds = max(0.0, float(candle_min_interval_seconds))
        self._rest_max_retries = max(0, int(rest_max_retries))
        self._rest_retry_base_delay_seconds = max(0.01, float(rest_retry_base_delay_seconds))
        self._rate_limit_cooldown_seconds = max(0.0, float(rate_limit_cooldown_seconds))
        self._depth_cache_ttl_seconds = max(0.0, float(depth_cache_ttl_seconds))
        self._scrip_master_persister = scrip_master_persister
        self._smart_connect_cls = smart_connect_cls
        self._websocket_cls = websocket_cls

        self._smart_api: Any | None = None
        self._jwt_token: str | None = None
        self._feed_token: str | None = None
        self._session_active = False
        self._websocket_connected = False
        self._subscribed_tokens: list[str] = []
        self._last_tick_at: datetime | None = None
        self._stale_alert_active = False
        self._reconnect_count = 0
        self._ws_client: Any | None = None
        self._ws_thread: threading.Thread | None = None
        self._last_error: str | None = None

        # Guards against concurrent login bursts, SmartAPI REST rate limits, and depth bursts.
        self._connect_lock = asyncio.Lock()
        self._rate_lock = asyncio.Lock()
        self._last_rest_call: float | None = None
        self._rate_limit_until: float = 0.0
        self._depth_cache: dict[str, tuple[float, MarketDepthSnapshot]] = {}
        self._depth_locks: dict[str, asyncio.Lock] = defaultdict(asyncio.Lock)

        self._symbol_to_token: dict[str, str] = {
            **INDEX_SYMBOL_TO_TOKEN,
            **{row["symbol"]: row["symboltoken"] for row in DEFAULT_INDEX_INSTRUMENTS},
        }
        self._token_to_symbol: dict[str, str] = {
            "99926000": "NIFTY",
            "99926017": "INDIAVIX",
            "99926009": "BANKNIFTY",
        }
        if symbol_tokens:
            self.register_symbol_tokens(symbol_tokens)

    def _record_error(self, exc_or_msg: object) -> None:
        secrets = (self._api_key, self._client_id, self._pin, self._totp_secret)
        raw = redact_secrets(str(exc_or_msg), secrets).strip()
        self._last_error = raw[:240] if raw else "Unknown Angel One error"

    def register_symbol_tokens(self, mapping: dict[str, str]) -> None:
        """Populate symbol <-> SmartAPI token mappings from persisted DB scrips or tests."""
        for raw_sym, raw_tok in mapping.items():
            sym = raw_sym.strip().upper()
            tok = str(raw_tok).strip()
            if sym and tok:
                self._symbol_to_token[sym] = tok
                self._token_to_symbol[tok] = sym

    def resolve_token(self, symbol: str) -> str:
        """Resolve an NSE equity or index symbol to its SmartAPI symboltoken."""
        upper = symbol.strip().upper()
        if upper in self._symbol_to_token:
            return self._symbol_to_token[upper]
        if f"{upper}-EQ" in self._symbol_to_token:
            return self._symbol_to_token[f"{upper}-EQ"]
        raise KeyError(f"Unknown symbol token for '{symbol}'. Run sync_scrip_master() first.")

    def is_rate_limited(self) -> bool:
        return time.monotonic() < self._rate_limit_until

    async def _rate_limited_rest(self, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        """Serialize SmartAPI REST calls (1s candle / 0.5s general) with shared cooldown."""
        fn_name = getattr(fn, "__name__", "")
        min_interval = (
            self._candle_rest_min_interval_seconds
            if fn_name == "getCandleData"
            else self._rest_min_interval_seconds
        )
        async with self._rate_lock:
            max_attempts = max(1, 1 + self._rest_max_retries)
            last_exc: Exception | None = None
            for attempt in range(max_attempts):
                now = time.monotonic()
                cooldown_wait = (
                    self._rate_limit_until - now
                    if attempt == 0 and self._rate_limit_until > now
                    else 0.0
                )
                interval_wait = 0.0
                if self._last_rest_call is not None:
                    elapsed = now - self._last_rest_call
                    if elapsed < min_interval:
                        interval_wait = min_interval - elapsed
                pre_wait = max(cooldown_wait, interval_wait)
                if pre_wait > 0.0:
                    await asyncio.sleep(pre_wait)

                self._last_rest_call = time.monotonic()
                try:
                    result = await asyncio.to_thread(fn, *args, **kwargs)
                    self._last_rest_call = time.monotonic()
                except Exception as exc:
                    self._last_rest_call = time.monotonic()
                    exc_msg = str(exc)
                    if not _is_rate_limit_message(exc_msg):
                        raise
                    last_exc = exc
                    self._rate_limit_until = max(
                        self._rate_limit_until,
                        time.monotonic() + self._rate_limit_cooldown_seconds,
                    )
                    if attempt >= max_attempts - 1:
                        raise
                    backoff = self._rest_retry_base_delay_seconds * (2**attempt)
                    cooldown_remaining = max(0.0, self._rate_limit_until - time.monotonic())
                    delay = max(backoff, cooldown_remaining)
                    logger.warning(
                        "Angel One REST rate limit exceeded; pausing queued REST callers",
                        extra={
                            "event": "angelone_rest_rate_limited",
                            "attempt": attempt + 1,
                            "max_attempts": max_attempts,
                            "backoff_seconds": round(delay, 3),
                        },
                    )
                    await asyncio.sleep(delay)
                    continue

                if _is_rate_limit_response(result):
                    self._rate_limit_until = max(
                        self._rate_limit_until,
                        time.monotonic() + self._rate_limit_cooldown_seconds,
                    )
                    if attempt < max_attempts - 1:
                        backoff = self._rest_retry_base_delay_seconds * (2**attempt)
                        cooldown_remaining = max(
                            0.0, self._rate_limit_until - time.monotonic()
                        )
                        delay = max(backoff, cooldown_remaining)
                        logger.warning(
                            "Angel One REST rate-limit response received; pausing callers",
                            extra={
                                "event": "angelone_rest_rate_limited",
                                "attempt": attempt + 1,
                                "max_attempts": max_attempts,
                                "backoff_seconds": round(delay, 3),
                            },
                        )
                        await asyncio.sleep(delay)
                        continue

                return result

            if last_exc is not None:  # pragma: no cover - defensive fallback
                raise last_exc
            raise RuntimeError("Angel One REST call failed after retries")  # pragma: no cover

    async def connect(self, *, force: bool = False) -> None:
        if not all([self._api_key, self._client_id, self._pin, self._totp_secret]):
            raise RuntimeError(
                "Angel One credentials missing. Set ANGELONE_API_KEY, ANGELONE_CLIENT_ID, "
                "ANGELONE_PIN, and ANGELONE_TOTP_SECRET in backend .env."
            )

        async with self._connect_lock:
            if (
                not force
                and self._session_active
                and self._smart_api is not None
                and self._jwt_token
                and self._feed_token
            ):
                return

            def _login() -> tuple[Any, str, str]:
                client = self._smart_connect_cls(api_key=self._api_key)
                _silence_smartapi_loggers()
                totp_code = pyotp.TOTP(self._totp_secret).now()
                session_resp = client.generateSession(self._client_id, self._pin, totp_code)
                if not session_resp or not session_resp.get("status"):
                    msg = (
                        session_resp.get("message")
                        if isinstance(session_resp, dict)
                        else "Unknown"
                    )
                    if _is_rate_limit_response(session_resp):
                        raise DataException(str(msg or "AB1021 Rate Limit"))
                    if isinstance(msg, str) and _is_rate_limit_message(msg):
                        raise DataException(msg)
                    raise RuntimeError(f"Angel One generateSession failed: {msg}")
                data = session_resp.get("data", {})
                jwt_token = str(data.get("jwtToken", ""))
                feed_token = str(client.getfeedToken() or "")
                if not jwt_token or not feed_token:
                    raise RuntimeError(
                        "Angel One session succeeded without jwtToken or feedToken"
                    )
                return client, jwt_token, feed_token

            try:
                client, jwt_token, feed_token = await self._rate_limited_rest(_login)
            except Exception as exc:
                self._session_active = False
                self._record_error(exc)
                raise
            self._smart_api = client
            self._jwt_token = jwt_token
            self._feed_token = feed_token
            self._session_active = True
            self._last_error = None

    async def sync_scrip_master(self) -> int:
        try:
            async with httpx.AsyncClient(timeout=45.0) as client:
                resp = await client.get(SCRIP_MASTER_URL)
                resp.raise_for_status()
                raw_entries = resp.json()
        except Exception as exc:
            self._record_error(f"Scrip master sync failed: {exc}")
            raise

        filtered = filter_nse_scrip_master(raw_entries)
        for item in filtered:
            self._symbol_to_token[item["symbol"]] = item["symboltoken"]
            self._token_to_symbol[item["symboltoken"]] = item["symbol"]

        if self._scrip_master_persister is not None:
            result = self._scrip_master_persister(filtered)
            if asyncio.iscoroutine(result):
                await result

        return len(filtered)

    async def get_historical_candles(
        self,
        symbol: str,
        timeframe: Timeframe,
        from_dt: datetime,
        to_dt: datetime,
    ) -> list[Candle]:
        if not self._session_active or self._smart_api is None:
            await self.connect()

        token = self.resolve_token(symbol)
        from_ist = ensure_utc(from_dt).astimezone(IST).strftime("%Y-%m-%d %H:%M")
        to_ist = ensure_utc(to_dt).astimezone(IST).strftime("%Y-%m-%d %H:%M")

        payload = {
            "exchange": "NSE",
            "symboltoken": token,
            "interval": timeframe,
            "fromdate": from_ist,
            "todate": to_ist,
        }
        try:
            response = await self._rate_limited_rest(self._smart_api.getCandleData, payload)
        except Exception as exc:
            self._record_error(exc)
            raise
        if not isinstance(response, dict) or not response.get("status"):
            msg = response.get("message") if isinstance(response, dict) else "Invalid response"
            self._record_error(f"SmartAPI getCandleData failed for {symbol}: {msg}")
            raise RuntimeError(f"SmartAPI getCandleData failed for {symbol}: {msg}")
        self._last_error = None

        candles: list[Candle] = []
        for row in response.get("data") or []:
            ts_raw, o, h, low_px, c, vol = row[:6]
            parsed_dt = datetime.fromisoformat(str(ts_raw))
            if parsed_dt.tzinfo is None:
                parsed_dt = parsed_dt.replace(tzinfo=IST)
            candles.append(
                Candle(
                    symbol=symbol,
                    symbol_token=token,
                    timeframe=timeframe,
                    timestamp=parsed_dt.astimezone(UTC),
                    open=float(o),
                    high=float(h),
                    low=float(low_px),
                    close=float(c),
                    volume=int(vol),
                )
            )
        return candles

    async def get_market_depth(self, symbol: str) -> MarketDepthSnapshot:
        cache_key = symbol.strip().upper()
        cached = self._depth_cache.get(cache_key)
        if (
            cached is not None
            and (time.monotonic() - cached[0]) < self._depth_cache_ttl_seconds
        ):
            return cached[1].model_copy(deep=True)

        async with self._depth_locks[cache_key]:
            cached = self._depth_cache.get(cache_key)
            if (
                cached is not None
                and (time.monotonic() - cached[0]) < self._depth_cache_ttl_seconds
            ):
                return cached[1].model_copy(deep=True)

            if not self._session_active or self._smart_api is None:
                await self.connect()

            token = self.resolve_token(symbol)
            try:
                response = await self._rate_limited_rest(
                    self._smart_api.getMarketData, "FULL", {"NSE": [token]}
                )
            except Exception as exc:
                self._record_error(exc)
                raise
            if not isinstance(response, dict) or not response.get("status"):
                msg = response.get("message") if isinstance(response, dict) else "Invalid response"
                self._record_error(f"SmartAPI getMarketData failed for {symbol}: {msg}")
                raise RuntimeError(f"SmartAPI getMarketData failed for {symbol}: {msg}")

            fetched = (response.get("data") or {}).get("fetched") or []
            if not fetched:
                self._record_error(f"No market depth data returned for {symbol} ({token})")
                raise RuntimeError(f"No market depth data returned for {symbol} ({token})")
            self._last_error = None

            quote = fetched[0]
            ltp = float(quote.get("ltp", 0.0))
            upper_circuit = float(quote.get("upperCircuit", 0.0))
            lower_circuit = float(quote.get("lowerCircuit", 0.0))

            depth = quote.get("depth") or {}
            top5_buy = [
                DepthLevel(
                    price=float(level.get("price", 0.0)),
                    quantity=int(level.get("quantity", 0)),
                    orders=int(level.get("orders", 0)),
                )
                for level in (depth.get("buy") or [])[:5]
            ]
            top5_sell = [
                DepthLevel(
                    price=float(level.get("price", 0.0)),
                    quantity=int(level.get("quantity", 0)),
                    orders=int(level.get("orders", 0)),
                )
                for level in (depth.get("sell") or [])[:5]
            ]

            best_bid = top5_buy[0].price if top5_buy else 0.0
            best_ask = top5_sell[0].price if top5_sell else 0.0
            spread_pct = (
                ((best_ask - best_bid) / ltp) * 100.0
                if ltp > 0 and best_bid > 0 and best_ask > 0
                else 0.0
            )

            snapshot = MarketDepthSnapshot(
                symbol=symbol,
                symbol_token=token,
                ltp=ltp,
                upper_circuit=upper_circuit,
                lower_circuit=lower_circuit,
                best_bid=best_bid,
                best_ask=best_ask,
                spread_pct=round(spread_pct, 4),
                top5_buy=top5_buy,
                top5_sell=top5_sell,
            )
            if self._depth_cache_ttl_seconds > 0.0:
                self._depth_cache[cache_key] = (time.monotonic(), snapshot)
            return snapshot.model_copy(deep=True)

    @staticmethod
    def normalize_ws_tick(
        message: dict[str, Any],
        token_to_symbol: dict[str, str],
    ) -> Tick | None:
        """Convert SmartWebSocketV2 binary message (paise) into normalized UTC Tick (rupees)."""
        token = str(message.get("token", "")).strip()
        if not token:
            return None
        raw_ltp = message.get("last_traded_price")
        if raw_ltp is None:
            return None

        # SmartAPI SmartWebSocketV2 sends prices in paise -> divide by 100 for INR.
        ltp_rupees = float(raw_ltp) / 100.0
        volume = int(message.get("volume_trade_for_the_day") or message.get("vol_traded") or 0)

        raw_ts = message.get("exchange_timestamp")
        if raw_ts:
            ts_num = float(raw_ts)
            if ts_num > 1e12:
                ts_num /= 1000.0
            exchange_dt = datetime.fromtimestamp(ts_num, tz=UTC)
        else:
            exchange_dt = datetime.now(UTC)

        symbol = token_to_symbol.get(token, token)
        return Tick(
            symbol=symbol,
            symbol_token=token,
            ltp=ltp_rupees,
            volume=volume,
            exchange_timestamp=exchange_dt,
        )

    @property
    def stale_alert_active(self) -> bool:
        """Return whether a stale-tick alert is currently latched."""
        return self._stale_alert_active

    def set_stale_alert_active(self, active: bool) -> None:
        """Update stale-tick alert latch state (cleared automatically when ticks resume)."""
        self._stale_alert_active = active

    @property
    def reconnect_count(self) -> int:
        """Total number of SmartWebSocketV2 reconnect cycles initiated."""
        return self._reconnect_count

    async def stream_ticks(self, symbols: list[str]) -> AsyncIterator[Tick]:
        tokens = list(dict.fromkeys(self.resolve_token(sym) for sym in symbols))[
            :MAX_WS_TOKENS_PER_SESSION
        ]
        if len(symbols) > MAX_WS_TOKENS_PER_SESSION:
            logger.warning(
                "Truncated WebSocket subscription from %s to %s tokens",
                len(symbols),
                MAX_WS_TOKENS_PER_SESSION,
            )

        self._subscribed_tokens = list(tokens)
        loop = asyncio.get_running_loop()
        correlation_id = "trading_analyst_stream"
        token_groups = [{"exchangeType": 1, "tokens": list(tokens)}]

        backoff_seconds = self._ws_reconnect_base_delay_seconds
        consecutive_disconnects = 0
        consecutive_unopened = 0
        current_sws: Any | None = None
        overflow_warn_ref: list[float | None] = [None]

        try:
            while True:
                if not self._session_active or not self._jwt_token or not self._feed_token:
                    await self.connect()

                # Ensure strictly one SmartWebSocketV2 instance can exist at a time.
                if self._ws_client is not None:
                    _close_ws_client(self._ws_client)
                    self._ws_client = None
                if self._ws_thread is not None and self._ws_thread.is_alive():
                    await asyncio.to_thread(self._ws_thread.join, 2.0)
                if self._ws_thread is not None and not self._ws_thread.is_alive():
                    self._ws_thread = None

                event_queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue(maxsize=10_000)
                disconnect_signaled = threading.Event()
                session_opened = False
                last_ws_error = ""

                sws = _build_ws_client(
                    self._websocket_cls,
                    auth_token=str(self._jwt_token),
                    api_key=self._api_key,
                    client_code=self._client_id,
                    feed_token=str(self._feed_token),
                )
                current_sws = sws
                self._ws_client = sws

                def _enqueue_tick_safely(
                    queued_tick: Tick,
                    *,
                    q: asyncio.Queue[tuple[str, Any]] = event_queue,
                    warn_ref: list[float | None] = overflow_warn_ref,
                ) -> None:
                    enqueue_queue_item_safely(
                        q,
                        ("tick", queued_tick),
                        last_warn_ref=warn_ref,
                        warn_interval_seconds=30.0,
                    )

                def _enqueue_disconnect_safely(
                    reason: str,
                    *,
                    q: asyncio.Queue[tuple[str, Any]] = event_queue,
                    warn_ref: list[float | None] = overflow_warn_ref,
                ) -> None:
                    enqueue_queue_item_safely(
                        q,
                        ("disconnect", reason),
                        last_warn_ref=warn_ref,
                        warn_interval_seconds=30.0,
                    )

                def _signal_disconnect(
                    reason: str,
                    *,
                    ev: threading.Event = disconnect_signaled,
                ) -> None:
                    if ev.is_set():
                        return
                    ev.set()
                    with contextlib.suppress(RuntimeError):
                        loop.call_soon_threadsafe(_enqueue_disconnect_safely, reason)

                def on_open(
                    wsapp: Any,  # noqa: ARG001
                    *,
                    ws_client: Any = sws,
                    attempt: int = consecutive_disconnects,
                ) -> None:
                    nonlocal session_opened
                    session_opened = True
                    self._websocket_connected = True
                    ws_client.subscribe(correlation_id, 2, token_groups)
                    logger.info(
                        "Angel One SmartWebSocketV2 connected and subscribed",
                        extra={
                            "event": "angelone_ws_connected",
                            "token_count": len(tokens),
                            "reconnect_attempt": attempt,
                        },
                    )

                def on_data(
                    wsapp: Any,  # noqa: ARG001
                    message: dict[str, Any],
                ) -> None:
                    tick = self.normalize_ws_tick(message, self._token_to_symbol)
                    if tick is None:
                        return
                    self._last_tick_at = tick.exchange_timestamp
                    with contextlib.suppress(RuntimeError):
                        loop.call_soon_threadsafe(_enqueue_tick_safely, tick)

                def on_error(wsapp: Any, error: Any) -> None:  # noqa: ARG001
                    nonlocal last_ws_error
                    self._websocket_connected = False
                    last_ws_error = str(error)
                    self._record_error(f"WebSocket error: {last_ws_error}")
                    logger.warning(
                        "Angel One WebSocket error encountered",
                        extra={
                            "event": "angelone_ws_error",
                            "error": last_ws_error,
                        },
                    )

                def on_close(
                    wsapp: Any,  # noqa: ARG001
                    *args: Any,  # noqa: ARG001
                ) -> None:
                    self._websocket_connected = False
                    _signal_disconnect("on_close")

                sws.on_open = on_open
                sws.on_data = on_data
                sws.on_error = on_error
                sws.on_close = on_close
                # SmartWebSocketV2._on_close(self, wsapp) rejects WebSocketApp's 4-arg
                # (self, wsapp, close_status_code, close_msg) callback signature in v1.5.5.
                if hasattr(sws, "_on_close"):
                    def _safe_internal_on_close(
                        wsapp: Any,
                        *args: Any,
                        cb: Callable[..., None] = on_close,
                    ) -> None:
                        cb(wsapp, *args)

                    sws._on_close = _safe_internal_on_close

                def _run_ws(
                    *,
                    ws_client: Any = sws,
                    sig: Callable[[str], None] = _signal_disconnect,
                ) -> None:
                    nonlocal last_ws_error
                    disconnect_reason = "eof"
                    try:
                        ws_client.connect()
                    except Exception as exc:  # noqa: BLE001
                        disconnect_reason = f"exception:{type(exc).__name__}"
                        last_ws_error = str(exc)
                        logger.error(
                            "SmartWebSocketV2 exited with error",
                            extra={
                                "event": "angelone_ws_thread_error",
                                "error": str(exc),
                            },
                        )
                    finally:
                        self._websocket_connected = False
                        sig(disconnect_reason)

                self._ws_thread = threading.Thread(
                    target=_run_ws,
                    name="angelone-ws-v2",
                    daemon=True,
                )
                self._ws_thread.start()

                disconnect_reason = "unknown"
                got_fresh_tick = False
                while True:
                    kind, payload = await event_queue.get()
                    if kind == "tick":
                        got_fresh_tick = True
                        self._last_error = None
                        backoff_seconds = self._ws_reconnect_base_delay_seconds
                        consecutive_disconnects = 0
                        consecutive_unopened = 0
                        if self._stale_alert_active:
                            self._stale_alert_active = False
                            logger.info(
                                "Angel One tick stream recovered after stale state",
                                extra={
                                    "event": "angelone_tick_recovered",
                                    "symbol": payload.symbol,
                                },
                            )
                        yield payload
                    elif kind == "disconnect":
                        disconnect_reason = str(payload)
                        break

                _close_ws_client(sws)
                if self._ws_client is sws:
                    self._ws_client = None
                if self._ws_thread is not None and self._ws_thread.is_alive():
                    await asyncio.to_thread(self._ws_thread.join, 2.0)
                if self._ws_thread is not None and not self._ws_thread.is_alive():
                    self._ws_thread = None

                consecutive_disconnects += 1
                if session_opened:
                    consecutive_unopened = 0
                else:
                    consecutive_unopened += 1
                self._reconnect_count += 1
                if (
                    self._max_ws_reconnect_attempts is not None
                    and consecutive_disconnects > self._max_ws_reconnect_attempts
                ):
                    logger.error(
                        "Angel One WebSocket exceeded max reconnect attempts",
                        extra={
                            "event": "angelone_ws_reconnect_exhausted",
                            "attempts": consecutive_disconnects - 1,
                            "reason": disconnect_reason,
                        },
                    )
                    break

                delay = min(backoff_seconds, self._ws_reconnect_max_delay_seconds)
                logger.warning(
                    "Angel One WebSocket disconnected; scheduling exponential-backoff reconnect",
                    extra={
                        "event": "angelone_ws_disconnected",
                        "reason": disconnect_reason,
                        "attempt": consecutive_disconnects,
                        "backoff_seconds": round(delay, 3),
                        "session_opened": session_opened,
                        "got_fresh_tick": got_fresh_tick,
                    },
                )
                # Preserve valid JWT/feed tokens across transient WS drops or 429 throttles;
                # only force re-login on auth errors or repeated failed handshakes.
                if not session_opened and (
                    _is_auth_error_message(disconnect_reason)
                    or _is_auth_error_message(last_ws_error)
                    or consecutive_unopened >= 3
                ):
                    self._session_active = False

                self._record_error(
                    f"WebSocket disconnected ({last_ws_error or disconnect_reason})"
                )
                await asyncio.sleep(delay)
                backoff_seconds = min(backoff_seconds * 2.0, self._ws_reconnect_max_delay_seconds)
        finally:
            self._websocket_connected = False
            _close_ws_client(current_sws)
            if self._ws_client is current_sws:
                self._ws_client = None
            elif self._ws_client is not None:
                _close_ws_client(self._ws_client)
                self._ws_client = None

    def get_health(self) -> FeedHealth:
        now = datetime.now(UTC)
        in_market = is_nse_market_hours(now)
        is_stale = in_market and (
            self._last_tick_at is None
            or (now - self._last_tick_at).total_seconds() > self._stale_threshold_seconds
        )
        reasons: list[str] = []
        if not self._session_active:
            reasons.append("Angel One session inactive")
        if self._rate_limit_until > time.monotonic():
            reasons.append("SmartAPI rate-limit cooldown active")
        if is_stale:
            reasons.append("Stale tick feed during market hours")
        if in_market and not self._websocket_connected:
            reasons.append("WebSocket disconnected")
        if self._last_error:
            reasons.append(self._last_error)

        return FeedHealth(
            provider="angelone",
            session_active=self._session_active,
            websocket_connected=self._websocket_connected,
            subscribed_count=len(self._subscribed_tokens),
            last_tick_at=self._last_tick_at,
            is_stale=is_stale,
            degraded=bool(reasons),
            degraded_reason=" · ".join(dict.fromkeys(reasons[:2])) if reasons else None,
        )
