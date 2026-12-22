"""Sequential background ingestion queue for Annual Report PDF uploads."""

from __future__ import annotations

import asyncio
import contextlib
import gc
import inspect
import logging
import shutil
import tempfile
import uuid
from collections import deque
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol, cast

from fastapi import UploadFile
from sqlalchemy import delete, desc, func, select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from backend.rag.schemas import (
    DEFAULT_PARSER_MODE,
    ParserMode,
    RagIngestionJobView,
    RagParseResult,
    infer_fiscal_year_from_filename,
    normalize_fiscal_year,
)
from backend.shared.db.models import RagIngestionJob
from backend.shared.news_ai.ollama_lock import OllamaModelCoordinator

logger = logging.getLogger(__name__)


class SupportsPdfPathIngest(Protocol):
    """Protocol implemented by HybridRagService for sequential queue ingestion."""

    async def ingest_pdf(
        self,
        *,
        symbol: str,
        fiscal_year: str,
        document_name: str,
        pdf_bytes: bytes | None = None,
        pdf_path: Path | None = None,
        parser_mode: ParserMode = DEFAULT_PARSER_MODE,
    ) -> int: ...

    async def ingest_pdf_with_metadata(
        self,
        *,
        symbol: str,
        fiscal_year: str,
        document_name: str,
        pdf_bytes: bytes | None = None,
        pdf_path: Path | None = None,
        parser_mode: ParserMode = DEFAULT_PARSER_MODE,
    ) -> tuple[int, RagParseResult]: ...


@dataclass
class _QueuedJobRecord:
    view: RagIngestionJobView
    temp_path: Path


def _row_to_job_view(row: RagIngestionJob) -> RagIngestionJobView:
    status_val = row.status
    if status_val not in {"queued", "processing", "completed", "failed"}:
        status_val = "failed"
    parser_val: ParserMode = "deep" if row.parser_mode == "deep" else "fast"
    engine_val: ParserMode | None = None
    if row.engine_used in {"fast", "deep"}:
        engine_val = cast(ParserMode, row.engine_used)

    return RagIngestionJobView(
        job_id=row.job_id,
        batch_id=row.batch_id,
        symbol=row.symbol,
        fiscal_year=row.fiscal_year,
        document_name=row.document_name,
        parser_mode=parser_val,
        engine_used=engine_val,
        fallback_used=bool(row.fallback_used),
        fallback_reason=row.fallback_reason,
        status=status_val,  # type: ignore[arg-type]
        chunks_indexed=int(row.chunks_indexed or 0),
        error=row.error,
        created_at=row.created_at,
        started_at=row.started_at,
        completed_at=row.completed_at,
    )


class RagIngestionQueue:
    """Strictly sequential FIFO worker queue protecting 16 GB RAM during multi-PDF uploads."""

    def __init__(
        self,
        rag_service: SupportsPdfPathIngest,
        *,
        session_factory: async_sessionmaker[AsyncSession] | None = None,
        ollama_coordinator: OllamaModelCoordinator | None = None,
        temp_root: Path | None = None,
        max_history: int = 200,
    ) -> None:
        self._rag_service = rag_service
        self._session_factory = session_factory
        self._ollama_coordinator = ollama_coordinator
        self._temp_root = temp_root or (Path(tempfile.gettempdir()) / "indian_equity_rag_queue")
        self._temp_root.mkdir(parents=True, exist_ok=True)
        self._process_lock = asyncio.Lock()
        self._state_lock = asyncio.Lock()
        self._pending: asyncio.Queue[_QueuedJobRecord] = asyncio.Queue()
        self._jobs_by_id: dict[str, RagIngestionJobView] = {}
        self._temp_paths_by_job_id: dict[str, Path] = {}
        self._job_order: deque[str] = deque(maxlen=max_history)
        self._worker_task: asyncio.Task[None] | None = None

    @property
    def temp_root(self) -> Path:
        return self._temp_root

    async def _persist_new_jobs(self, views: list[RagIngestionJobView]) -> None:
        if self._session_factory is None or not views:
            return
        try:
            async with self._session_factory() as session:
                session.add_all(
                    [
                        RagIngestionJob(
                            job_id=v.job_id,
                            batch_id=v.batch_id,
                            symbol=v.symbol,
                            fiscal_year=v.fiscal_year,
                            document_name=v.document_name,
                            parser_mode=v.parser_mode,
                            status=v.status,
                            chunks_indexed=v.chunks_indexed,
                            created_at=v.created_at,
                        )
                        for v in views
                    ]
                )
                await session.commit()
        except Exception:  # noqa: BLE001
            logger.exception("Failed persisting newly queued RAG jobs to database")

    async def _sync_job_to_db(self, view: RagIngestionJobView) -> None:
        if self._session_factory is None:
            return
        try:
            async with self._session_factory() as session:
                row = await session.get(RagIngestionJob, view.job_id)
                if row is None:
                    row = RagIngestionJob(
                        job_id=view.job_id,
                        batch_id=view.batch_id,
                        symbol=view.symbol,
                        fiscal_year=view.fiscal_year,
                        document_name=view.document_name,
                        parser_mode=view.parser_mode,
                        created_at=view.created_at,
                    )
                    session.add(row)
                row.status = view.status
                row.engine_used = view.engine_used
                row.fallback_used = view.fallback_used
                row.fallback_reason = view.fallback_reason
                row.chunks_indexed = view.chunks_indexed
                row.error = view.error
                row.started_at = view.started_at
                row.completed_at = view.completed_at
                await session.commit()
        except Exception:  # noqa: BLE001
            logger.exception(
                "Failed updating RAG job %s in database",
                view.job_id,
            )

    def _drain_pending_queue_nowait(self) -> list[_QueuedJobRecord]:
        drained: list[_QueuedJobRecord] = []
        while not self._pending.empty():
            try:
                record = self._pending.get_nowait()
            except asyncio.QueueEmpty:
                break
            drained.append(record)
            self._pending.task_done()
        return drained

    @staticmethod
    def _delete_temp_file_and_empty_parent(path: Path | None) -> None:
        if path is None:
            return
        with contextlib.suppress(OSError):
            path.unlink(missing_ok=True)
        with contextlib.suppress(OSError):
            parent = path.parent
            if parent.exists() and not any(parent.iterdir()):
                parent.rmdir()

    def _cleanup_job_temp_files(
        self,
        cleared_ids: set[str],
        extra_paths: list[Path],
    ) -> None:
        active_temp_paths = {
            path.resolve()
            for jid, path in self._temp_paths_by_job_id.items()
            if jid not in cleared_ids
        }
        for path in extra_paths:
            self._delete_temp_file_and_empty_parent(path)

        for jid in cleared_ids:
            tracked_path = self._temp_paths_by_job_id.pop(jid, None)
            self._delete_temp_file_and_empty_parent(tracked_path)

        if cleared_ids and self._temp_root.exists():
            for file_path in list(self._temp_root.rglob("*")):
                if not file_path.is_file():
                    continue
                if file_path.resolve() in active_temp_paths:
                    continue
                if any(file_path.name.startswith(f"{jid}_") for jid in cleared_ids):
                    self._delete_temp_file_and_empty_parent(file_path)

    async def mark_stale_jobs_failed(
        self,
        reason: str = "Interrupted by backend restart",
    ) -> int:
        """Reset leftover processing/queued jobs in DB & in-memory store to failed on startup."""
        now = datetime.now(UTC)
        reset_count = 0

        async with self._state_lock:
            for job in self._jobs_by_id.values():
                if job.status in {"processing", "queued"}:
                    job.status = "failed"
                    job.error = reason
                    job.completed_at = now
                    reset_count += 1
            self._drain_pending_queue_nowait()
            self._temp_paths_by_job_id.clear()

        if self._session_factory is not None:
            try:
                async with self._session_factory() as session:
                    stmt = (
                        update(RagIngestionJob)
                        .where(RagIngestionJob.status.in_(("processing", "queued")))
                        .values(status="failed", error=reason, completed_at=now)
                    )
                    res = await session.execute(stmt)
                    await session.commit()
                    db_count = int(getattr(res, "rowcount", 0) or 0)
                    reset_count = max(reset_count, db_count)
            except Exception:  # noqa: BLE001
                logger.exception("Failed resetting stale RAG jobs on startup")

        # Purge any leftover orphan temp uploads from previous process runs
        if self._temp_root.exists():
            for child in list(self._temp_root.iterdir()):
                shutil.rmtree(child, ignore_errors=True)
                with contextlib.suppress(OSError):
                    child.unlink(missing_ok=True)

        if reset_count > 0:
            logger.warning(
                "Marked %d stale RAG ingestion job(s) failed on startup: %s",
                reset_count,
                reason,
                extra={"event": "rag_stale_jobs_reset", "count": reset_count, "reason": reason},
            )
        return reset_count

    async def enqueue_uploads(
        self,
        *,
        symbol: str,
        files: list[UploadFile],
        fiscal_years: list[str] | None = None,
        fallback_fiscal_year: str | None = None,
        parser_mode: ParserMode = DEFAULT_PARSER_MODE,
    ) -> tuple[str, list[RagIngestionJobView]]:
        """Persist every UploadFile to temp storage BEFORE returning 202 Accepted."""
        batch_id = uuid.uuid4().hex[:12]
        batch_dir = self._temp_root / batch_id
        batch_dir.mkdir(parents=True, exist_ok=True)

        clean_symbol = symbol.strip().upper()
        fy_inputs = list(fiscal_years or [])
        if len(fy_inputs) == 1 and len(files) > 1 and "," in fy_inputs[0]:
            fy_inputs = [part.strip() for part in fy_inputs[0].split(",")]

        queued_views: list[RagIngestionJobView] = []
        for idx, upload in enumerate(files):
            raw_name = Path(upload.filename or f"{clean_symbol}_{idx + 1}.pdf").name
            explicit_fy = fy_inputs[idx].strip() if idx < len(fy_inputs) else ""
            if explicit_fy:
                resolved_fy = normalize_fiscal_year(explicit_fy)
            else:
                resolved_fy = infer_fiscal_year_from_filename(
                    raw_name,
                    fallback=normalize_fiscal_year(fallback_fiscal_year, fallback="FY26"),
                )

            job_id = uuid.uuid4().hex[:12]
            safe_name = raw_name.replace("..", "_")
            temp_path = batch_dir / f"{job_id}_{safe_name}"

            bytes_written = 0
            try:
                with temp_path.open("wb") as out_f:
                    while True:
                        chunk = await upload.read(1024 * 1024)
                        if not chunk:
                            break
                        out_f.write(chunk)
                        bytes_written += len(chunk)
            finally:
                await upload.close()

            if bytes_written == 0:
                temp_path.unlink(missing_ok=True)
                continue

            view = RagIngestionJobView(
                job_id=job_id,
                batch_id=batch_id,
                symbol=clean_symbol,
                fiscal_year=resolved_fy,
                document_name=raw_name,
                parser_mode=parser_mode,
                status="queued",
            )
            record = _QueuedJobRecord(view=view, temp_path=temp_path)
            async with self._state_lock:
                self._jobs_by_id[job_id] = view
                self._temp_paths_by_job_id[job_id] = temp_path
                self._job_order.appendleft(job_id)
                self._pending.put_nowait(record)
            queued_views.append(view)

        if not queued_views:
            shutil.rmtree(batch_dir, ignore_errors=True)
            raise ValueError("All uploaded PDF files were empty")

        await self._persist_new_jobs(queued_views)
        self._ensure_worker_running()
        return batch_id, [v.model_copy() for v in queued_views]

    def _ensure_worker_running(self) -> None:
        if self._worker_task is None or self._worker_task.done():
            self._worker_task = asyncio.create_task(
                self._drain_queue(),
                name="rag-sequential-ingest-worker",
            )

    async def _drain_queue(self) -> None:
        async with self._process_lock:
            while True:
                async with self._state_lock:
                    if self._pending.empty():
                        break
                    try:
                        record = self._pending.get_nowait()
                    except asyncio.QueueEmpty:
                        break
                    self._pending.task_done()
                    view = record.view
                    temp_path = record.temp_path
                    view.status = "processing"
                    view.started_at = datetime.now(UTC)
                await self._sync_job_to_db(view)

                coordinator = self._ollama_coordinator
                if coordinator is not None:
                    await coordinator.acquire_embedding(
                        document_name=view.document_name,
                        symbol=view.symbol,
                        fiscal_year=view.fiscal_year,
                    )

                def _on_progress(
                    current_batch: int,
                    total_batches: int,
                    *,
                    coord: OllamaModelCoordinator | None = coordinator,
                ) -> None:
                    if coord is not None:
                        coord.update_progress(current_batch, total_batches)

                try:
                    logger.info(
                        "Starting sequential RAG ingestion for %s %s (%s, parser=%s)",
                        view.symbol,
                        view.fiscal_year,
                        view.document_name,
                        view.parser_mode,
                        extra={
                            "event": "rag_queue_job_started",
                            "job_id": view.job_id,
                            "symbol": view.symbol,
                            "fiscal_year": view.fiscal_year,
                            "document_name": view.document_name,
                            "parser_mode": view.parser_mode,
                        },
                    )
                    if hasattr(self._rag_service, "ingest_pdf_with_metadata"):
                        ingest_fn = self._rag_service.ingest_pdf_with_metadata
                        ingest_kwargs: dict[str, Any] = {
                            "symbol": view.symbol,
                            "fiscal_year": view.fiscal_year,
                            "document_name": view.document_name,
                            "pdf_path": temp_path,
                            "parser_mode": view.parser_mode,
                        }
                        try:
                            sig = inspect.signature(ingest_fn)
                        except (TypeError, ValueError):
                            sig = None
                        if sig is not None and (
                            "progress_callback" in sig.parameters
                            or any(
                                p.kind == inspect.Parameter.VAR_KEYWORD
                                for p in sig.parameters.values()
                            )
                        ):
                            ingest_kwargs["progress_callback"] = _on_progress
                        count, parse_meta = await ingest_fn(**ingest_kwargs)
                        view.engine_used = parse_meta.engine_used
                        view.fallback_used = parse_meta.fallback_used
                        view.fallback_reason = parse_meta.fallback_reason
                    else:
                        count = await self._rag_service.ingest_pdf(
                            symbol=view.symbol,
                            fiscal_year=view.fiscal_year,
                            document_name=view.document_name,
                            pdf_path=temp_path,
                            parser_mode=view.parser_mode,
                        )
                        view.engine_used = view.parser_mode

                    view.chunks_indexed = int(count)
                    view.status = "completed"
                    view.completed_at = datetime.now(UTC)
                    logger.info(
                        "Completed RAG ingestion for %s %s (%d chunks, engine=%s)",
                        view.symbol,
                        view.fiscal_year,
                        view.chunks_indexed,
                        view.engine_used or view.parser_mode,
                        extra={
                            "event": "rag_queue_job_completed",
                            "job_id": view.job_id,
                            "symbol": view.symbol,
                            "fiscal_year": view.fiscal_year,
                            "chunks_indexed": view.chunks_indexed,
                            "engine_used": view.engine_used,
                        },
                    )
                except asyncio.CancelledError:
                    view.status = "failed"
                    view.error = "Worker cancelled before completion"
                    view.completed_at = datetime.now(UTC)
                    logger.warning(
                        "Queued RAG ingestion cancelled for %s %s",
                        view.symbol,
                        view.fiscal_year,
                        extra={"event": "rag_queue_job_cancelled", "job_id": view.job_id},
                    )
                    raise
                except Exception as exc:  # noqa: BLE001
                    view.status = "failed"
                    view.error = str(exc) or type(exc).__name__
                    view.completed_at = datetime.now(UTC)
                    logger.exception(
                        "Queued RAG ingestion failed for %s %s (%s): %s",
                        view.symbol,
                        view.fiscal_year,
                        view.document_name,
                        view.error,
                        extra={
                            "event": "rag_queue_job_failed",
                            "job_id": view.job_id,
                            "symbol": view.symbol,
                            "fiscal_year": view.fiscal_year,
                            "document_name": view.document_name,
                            "error": view.error,
                        },
                    )
                finally:
                    if coordinator is not None:
                        coordinator.release_embedding()
                    await self._sync_job_to_db(view)
                    async with self._state_lock:
                        self._temp_paths_by_job_id.pop(view.job_id, None)
                    self._delete_temp_file_and_empty_parent(temp_path)
                    gc.collect()

    def list_jobs(
        self,
        *,
        batch_id: str | None = None,
        limit: int = 100,
    ) -> list[RagIngestionJobView]:
        """Return newest jobs first from in-memory store, optionally filtered by batch_id."""
        out: list[RagIngestionJobView] = []
        for job_id in list(self._job_order):
            item = self._jobs_by_id.get(job_id)
            if item is None:
                continue
            if batch_id and item.batch_id != batch_id:
                continue
            out.append(item.model_copy())
            if len(out) >= limit:
                break
        return out

    async def list_jobs_async(
        self,
        *,
        batch_id: str | None = None,
        limit: int = 100,
    ) -> list[RagIngestionJobView]:
        """Return newest jobs first from PostgreSQL (or in-memory store when skip_db=True)."""
        if self._session_factory is None:
            return self.list_jobs(batch_id=batch_id, limit=limit)

        async with self._session_factory() as session:
            stmt = select(RagIngestionJob).order_by(desc(RagIngestionJob.created_at)).limit(limit)
            if batch_id:
                stmt = stmt.where(RagIngestionJob.batch_id == batch_id)
            rows = list((await session.execute(stmt)).scalars().all())
            return [_row_to_job_view(r) for r in rows]

    async def clear_jobs(
        self,
        include_queued: bool = True,
        include_failed: bool = True,
    ) -> dict[str, int]:
        """Clear matching queued/failed jobs while leaving processing and completed jobs intact."""
        statuses_to_clear: set[str] = set()
        if include_queued:
            statuses_to_clear.add("queued")
        if include_failed:
            statuses_to_clear.add("failed")

        async with self._state_lock:
            if not statuses_to_clear:
                remaining_only = len(self._jobs_by_id)
                if self._session_factory is not None:
                    async with self._session_factory() as session:
                        rem_res = await session.execute(
                            select(func.count(RagIngestionJob.job_id))
                        )
                        remaining_only = int(rem_res.scalar() or 0)
                return {"cleared_count": 0, "remaining_jobs": remaining_only}

            extra_temp_paths: list[Path] = []
            cleared_ids: set[str] = set()

            if include_queued:
                drained = self._drain_pending_queue_nowait()
                for record in drained:
                    extra_temp_paths.append(record.temp_path)
                    if record.view.status == "queued":
                        cleared_ids.add(record.view.job_id)

            for job_id, view in list(self._jobs_by_id.items()):
                if view.status in statuses_to_clear:
                    cleared_ids.add(job_id)

            for job_id in cleared_ids:
                self._jobs_by_id.pop(job_id, None)

            if cleared_ids:
                kept_order = [jid for jid in self._job_order if jid not in cleared_ids]
                self._job_order = deque(kept_order, maxlen=self._job_order.maxlen)

            self._cleanup_job_temp_files(cleared_ids, extra_temp_paths)

            cleared_count = len(cleared_ids)
            remaining_jobs = len(self._jobs_by_id)

            if self._session_factory is not None:
                try:
                    async with self._session_factory() as session:
                        del_stmt = delete(RagIngestionJob).where(
                            RagIngestionJob.status.in_(tuple(statuses_to_clear))
                        )
                        del_res = await session.execute(del_stmt)
                        rem_res = await session.execute(
                            select(func.count(RagIngestionJob.job_id))
                        )
                        await session.commit()
                        db_cleared = int(getattr(del_res, "rowcount", 0) or 0)
                        cleared_count = max(cleared_count, db_cleared)
                        remaining_jobs = int(rem_res.scalar() or 0)
                except Exception:  # noqa: BLE001
                    logger.exception("Failed deleting cleared RAG jobs from database")

        if cleared_count > 0:
            logger.info(
                "Cleared %d RAG queue job(s) (statuses=%s, remaining=%d)",
                cleared_count,
                ",".join(sorted(statuses_to_clear)),
                remaining_jobs,
                extra={
                    "event": "rag_queue_jobs_cleared",
                    "cleared_count": cleared_count,
                    "remaining_jobs": remaining_jobs,
                    "statuses": sorted(statuses_to_clear),
                },
            )
        return {"cleared_count": cleared_count, "remaining_jobs": remaining_jobs}

    async def wait_until_idle(self) -> None:
        """Await active sequential worker completion (helpful for tests & CLI)."""
        if self._worker_task is not None:
            await self._worker_task

    async def shutdown(self) -> None:
        """Cancel active worker cleanly and purge temporary queue files."""
        if self._worker_task is not None and not self._worker_task.done():
            self._worker_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._worker_task
        shutil.rmtree(self._temp_root, ignore_errors=True)
