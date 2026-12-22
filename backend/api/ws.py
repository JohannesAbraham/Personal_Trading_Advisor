"""WebSocket broadcaster and /ws/stream endpoint for live UI ticks and alerts."""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from backend.shared.market_data.base import FeedHealth, Tick

logger = logging.getLogger(__name__)
router = APIRouter(tags=["websocket"])


class WebSocketBroadcaster:
    """Manages connected React dashboard WebSocket clients and recent tick state."""

    def __init__(self) -> None:
        self._connections: set[WebSocket] = set()
        self._lock = asyncio.Lock()
        self.latest_ticks: dict[str, dict[str, Any]] = {}

    async def connect(self, websocket: WebSocket) -> None:
        await websocket.accept()
        async with self._lock:
            self._connections.add(websocket)

    async def disconnect(self, websocket: WebSocket) -> None:
        async with self._lock:
            self._connections.discard(websocket)

    async def broadcast_json(self, payload: dict[str, Any]) -> None:
        async with self._lock:
            clients = list(self._connections)

        if not clients:
            return

        stale_clients: list[WebSocket] = []
        for ws in clients:
            try:
                await ws.send_json(payload)
            except Exception:  # noqa: BLE001
                stale_clients.append(ws)

        if stale_clients:
            async with self._lock:
                for ws in stale_clients:
                    self._connections.discard(ws)

    async def publish_tick(self, tick: Tick) -> None:
        serialized = tick.model_dump(mode="json")
        self.latest_ticks[tick.symbol] = serialized
        await self.broadcast_json({"type": "tick", "data": serialized})

    async def publish_health(self, health: FeedHealth) -> None:
        await self.broadcast_json({"type": "health", "data": health.model_dump(mode="json")})


@router.websocket("/ws/stream")
async def stream_market_events(websocket: WebSocket) -> None:
    """Stream live market ticks, closed candles, and health updates to the React UI."""
    broadcaster: WebSocketBroadcaster = websocket.app.state.broadcaster
    adapter = websocket.app.state.market_data_adapter
    await broadcaster.connect(websocket)

    try:
        health: FeedHealth = adapter.get_health()
        await websocket.send_json(
            {
                "type": "snapshot",
                "data": {
                    "health": health.model_dump(mode="json"),
                    "ticks": list(broadcaster.latest_ticks.values()),
                },
            }
        )
        while True:
            # Keep socket alive and respond to optional client ping frames.
            message = await websocket.receive_text()
            if message.strip().lower() == "ping":
                await websocket.send_json({"type": "pong"})
    except WebSocketDisconnect:
        await broadcaster.disconnect(websocket)
    except Exception as exc:  # noqa: BLE001
        logger.debug("WebSocket connection closed: %s", exc)
        await broadcaster.disconnect(websocket)
