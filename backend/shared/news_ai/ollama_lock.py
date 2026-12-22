"""Shared Ollama model lock coordinator preventing model thrashing under 1-model RAM limit."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime


class OllamaModelCoordinator:
    """Coordinates exclusive Ollama usage while heavy RAG embedding jobs are running.

    Under OLLAMA_MAX_LOADED_MODELS=1, concurrent qwen3:8b calls (chat/news/preflight)
    would evict qwen3-embedding:0.6b mid-PDF and cause severe reload thrashing/timeouts.
    """

    def __init__(self) -> None:
        self._lock = asyncio.Lock()
        self._is_embedding_locked = False
        self._active_document: str | None = None
        self._active_symbol: str | None = None
        self._active_fiscal_year: str | None = None
        self._current_batch = 0
        self._total_batches = 0
        self._locked_since: datetime | None = None

    @property
    def is_embedding_locked(self) -> bool:
        """Return True while an active RAG embedding job holds Ollama."""
        return self._is_embedding_locked

    @property
    def active_document(self) -> str | None:
        return self._active_document

    @property
    def active_symbol(self) -> str | None:
        return self._active_symbol

    @property
    def active_fiscal_year(self) -> str | None:
        return self._active_fiscal_year

    @property
    def current_batch(self) -> int:
        return self._current_batch

    @property
    def total_batches(self) -> int:
        return self._total_batches

    @property
    def locked_since(self) -> datetime | None:
        return self._locked_since

    async def acquire_embedding(
        self,
        *,
        document_name: str,
        symbol: str | None = None,
        fiscal_year: str | None = None,
        total_batches: int = 0,
    ) -> None:
        """Acquire exclusive Ollama embedding lock and record active job metadata."""
        await self._lock.acquire()
        self._is_embedding_locked = True
        self._active_document = document_name
        self._active_symbol = symbol
        self._active_fiscal_year = fiscal_year
        self._current_batch = 0
        self._total_batches = max(0, int(total_batches))
        self._locked_since = datetime.now(UTC)

    def update_progress(self, current_batch: int, total_batches: int | None = None) -> None:
        """Update live batch progress for diagnostics and 503 responses."""
        self._current_batch = max(0, int(current_batch))
        if total_batches is not None:
            self._total_batches = max(0, int(total_batches))

    def release_embedding(self) -> None:
        """Release the Ollama embedding lock and reset active document state."""
        self._is_embedding_locked = False
        self._active_document = None
        self._active_symbol = None
        self._active_fiscal_year = None
        self._current_batch = 0
        self._total_batches = 0
        self._locked_since = None
        if self._lock.locked():
            self._lock.release()

    @asynccontextmanager
    async def embedding_session(
        self,
        *,
        document_name: str,
        symbol: str | None = None,
        fiscal_year: str | None = None,
        total_batches: int = 0,
    ) -> AsyncIterator[OllamaModelCoordinator]:
        """Context-managed acquire/release helper guaranteeing cleanup in finally."""
        await self.acquire_embedding(
            document_name=document_name,
            symbol=symbol,
            fiscal_year=fiscal_year,
            total_batches=total_batches,
        )
        try:
            yield self
        finally:
            self.release_embedding()

    def status_message(self) -> str:
        """Return human-readable lock status including document name and batch progress."""
        if not self._is_embedding_locked:
            return "Ollama idle (not locked for embedding)"
        doc_label = self._active_document or "active PDF"
        if self._total_batches > 0:
            progress = f"batch {self._current_batch}/{self._total_batches}"
        else:
            progress = "parsing / preparing batches"
        return (
            f"Ollama is busy embedding '{doc_label}' ({progress}); "
            "please retry after embedding completes."
        )

    def snapshot(self) -> dict[str, object]:
        """Return structured status dictionary without secrets."""
        return {
            "is_embedding_locked": self._is_embedding_locked,
            "active_document": self._active_document,
            "active_symbol": self._active_symbol,
            "active_fiscal_year": self._active_fiscal_year,
            "current_batch": self._current_batch,
            "total_batches": self._total_batches,
            "locked_since": self._locked_since.isoformat() if self._locked_since else None,
        }
