"""Tests for Dual-Engine PDF parser (pymupdf4llm vs tuned Docling) and sequential RAG queue."""

from __future__ import annotations

import asyncio
import json
import logging
import sys
import types
from pathlib import Path
from typing import Any

import httpx
import pymupdf
import pytest
from fastapi.testclient import TestClient

from backend.main import create_app
from backend.rag import (
    DEFAULT_QUERY_INSTRUCTION,
    EMBEDDING_DIM,
    RagIngestionQueue,
    embed_texts,
)
from backend.rag import parser as rag_parser
from backend.rag.schemas import (
    ParsedRagChunk,
    RagIngestionJobView,
    infer_fiscal_year_from_filename,
)
from backend.shared.config import Settings
from backend.shared.market_data.mock_adapter import MockMarketDataAdapter
from backend.shared.news_ai import deep_rag as deep_rag_mod
from backend.shared.news_ai.deep_rag import HybridRagService


def _make_pdf_bytes(pages: list[str]) -> bytes:
    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        page.insert_text((72, 72), text)
    raw = doc.tobytes()
    doc.close()
    return raw


def test_infer_fiscal_year_from_filename() -> None:
    assert infer_fiscal_year_from_filename("Reliance_FY24_AR.pdf") == "FY24"
    assert infer_fiscal_year_from_filename("TCS_fy2025_concall.pdf") == "FY25"
    assert infer_fiscal_year_from_filename("HDFC-2025-26-AnnualReport.pdf") == "FY26"
    assert infer_fiscal_year_from_filename("investor_deck.pdf") == "FY26"


@pytest.mark.asyncio
async def test_dual_engine_fast_mode_and_deep_fallback_to_fast(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pdf_bytes = _make_pdf_bytes(
        [
            "Capex Plan\nCompany announced Rs 12,000 Cr Jamnagar expansion.",
            "Auditor Note\nClean audit opinion with no qualifications.",
        ]
    )

    fast_res = await rag_parser.parse_pdf_dual_engine(
        pdf_bytes=pdf_bytes,
        document_name="Reliance_FY26.pdf",
        parser_mode="fast",
    )
    assert fast_res.requested_mode == "fast"
    assert fast_res.engine_used == "fast"
    assert fast_res.fallback_used is False
    assert len(fast_res.chunks) == 2
    assert fast_res.chunks[0].page_number == 1
    assert "12,000 Cr" in fast_res.chunks[0].content_md

    def _boom_deep(**kwargs: Any) -> list[ParsedRagChunk]:
        raise RuntimeError("Simulated Docling OOM failure")

    monkeypatch.setattr(rag_parser, "_parse_pdf_deep_docling_sync", _boom_deep)

    fallback_res = await rag_parser.parse_pdf_dual_engine(
        pdf_bytes=pdf_bytes,
        document_name="Reliance_FY26.pdf",
        parser_mode="deep",
    )
    assert fallback_res.requested_mode == "deep"
    assert fallback_res.engine_used == "fast"
    assert fallback_res.fallback_used is True
    assert "Simulated Docling OOM failure" in (fallback_res.fallback_reason or "")
    assert len(fallback_res.chunks) == 2


def test_tuned_docling_uses_do_ocr_false_pypdfium_25page_slices_and_unload(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    pdf_bytes = _make_pdf_bytes([f"Section Page {i}\nContent {i}" for i in range(1, 61)])
    pdf_path = tmp_path / "Large_60p_FY26.pdf"
    pdf_path.write_bytes(pdf_bytes)

    captured_pipeline_opts: list[dict[str, Any]] = []
    captured_format_opts: list[dict[str, Any]] = []
    captured_ranges: list[tuple[int, int] | None] = []
    unload_calls = 0
    gc_calls = 0

    class _FakeBackendSentinel:
        pass

    class _FakePdfPipelineOptions:
        def __init__(self, *, do_ocr: bool = True, do_table_structure: bool = True) -> None:
            self.table_structure_options = types.SimpleNamespace(mode=None)
            captured_pipeline_opts.append(
                {"do_ocr": do_ocr, "do_table_structure": do_table_structure}
            )

    class _FakePdfFormatOption:
        def __init__(self, *, pipeline_options: Any, backend: Any = None) -> None:
            captured_format_opts.append(
                {"pipeline_options": pipeline_options, "backend": backend}
            )

    class _FakeBackend:
        def unload(self) -> None:
            nonlocal unload_calls
            unload_calls += 1

    class _FakeDocumentConverter:
        def __init__(self, *, format_options: dict[Any, Any]) -> None:
            self.format_options = format_options

        def convert(
            self, source: str, *, page_range: tuple[int, int] | None = None
        ) -> Any:
            captured_ranges.append(page_range)
            start_pg = page_range[0] if page_range else 1
            return types.SimpleNamespace(
                document={"start_pg": start_pg},
                input=types.SimpleNamespace(_backend=_FakeBackend()),
            )

    class _FakeHybridChunker:
        def __init__(self, *, max_tokens: int, merge_peers: bool) -> None:
            self.max_tokens = max_tokens
            self.merge_peers = merge_peers

        def chunk(self, *, dl_doc: dict[str, Any]) -> list[Any]:
            pg = int(dl_doc["start_pg"])
            return [
                types.SimpleNamespace(
                    meta=types.SimpleNamespace(
                        headings=[f"Heading {pg}"],
                        doc_items=[
                            types.SimpleNamespace(prov=[types.SimpleNamespace(page_no=pg)])
                        ],
                    )
                )
            ]

        def contextualize(self, *, chunk: Any) -> str:
            return f"Table chunk for {chunk.meta.headings[0]}"

    fake_modules = {
        "docling": types.ModuleType("docling"),
        "docling.backend": types.ModuleType("docling.backend"),
        "docling.backend.pypdfium2_backend": types.SimpleNamespace(
            PyPdfiumDocumentBackend=_FakeBackendSentinel
        ),
        "docling.chunking": types.SimpleNamespace(HybridChunker=_FakeHybridChunker),
        "docling.datamodel": types.ModuleType("docling.datamodel"),
        "docling.datamodel.base_models": types.SimpleNamespace(
            InputFormat=types.SimpleNamespace(PDF="PDF")
        ),
        "docling.datamodel.pipeline_options": types.SimpleNamespace(
            PdfPipelineOptions=_FakePdfPipelineOptions,
            TableFormerMode=types.SimpleNamespace(ACCURATE="ACCURATE"),
        ),
        "docling.document_converter": types.SimpleNamespace(
            DocumentConverter=_FakeDocumentConverter,
            PdfFormatOption=_FakePdfFormatOption,
        ),
    }
    for mod_name, mod_obj in fake_modules.items():
        monkeypatch.setitem(sys.modules, mod_name, mod_obj)  # type: ignore[arg-type]

    orig_gc = rag_parser.gc.collect

    def _spy_gc(*args: Any, **kwargs: Any) -> int:
        nonlocal gc_calls
        gc_calls += 1
        return orig_gc(*args, **kwargs)

    monkeypatch.setattr(rag_parser.gc, "collect", _spy_gc)

    chunks = rag_parser._parse_pdf_deep_docling_sync(
        pdf_path=pdf_path,
        document_name="Large_60p_FY26.pdf",
    )

    assert captured_pipeline_opts == [{"do_ocr": False, "do_table_structure": True}]
    assert captured_format_opts[0]["backend"] is _FakeBackendSentinel
    assert captured_ranges == [(1, 25), (26, 50), (51, 60)]
    assert unload_calls == 3
    assert gc_calls >= 3
    assert [c.page_number for c in chunks] == [1, 26, 51]


@pytest.mark.asyncio
async def test_ingest_chunks_commits_in_batches_of_16_with_gc(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    commit_batch_sizes: list[int] = []
    gc_calls = 0

    class _FakeSession:
        def __init__(self) -> None:
            self._rows: list[Any] = []

        async def __aenter__(self) -> _FakeSession:
            return self

        async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
            return None

        def add_all(self, rows: list[Any]) -> None:
            self._rows.extend(rows)

        async def commit(self) -> None:
            commit_batch_sizes.append(len(self._rows))
            self._rows.clear()

    class _FakeSessionFactory:
        def __call__(self) -> _FakeSession:
            return _FakeSession()

    orig_gc = deep_rag_mod.gc.collect

    def _spy_gc(*args: Any, **kwargs: Any) -> int:
        nonlocal gc_calls
        gc_calls += 1
        return orig_gc(*args, **kwargs)

    monkeypatch.setattr(deep_rag_mod.gc, "collect", _spy_gc)

    rag = HybridRagService(
        use_mock_ai=True,
        reranker_mode="mock",
        session_factory=_FakeSessionFactory(),  # type: ignore[arg-type]
    )
    chunks = [
        ParsedRagChunk(
            section_title=f"Section {i}",
            page_number=i,
            content_md=f"Consolidated revenue and capex guidance row {i}",
        )
        for i in range(1, 36)
    ]
    total = await rag.ingest_chunks(
        symbol="RELIANCE-EQ",
        fiscal_year="FY26",
        document_name="Reliance_FY26_AR.pdf",
        chunks=chunks,
    )

    assert total == 35
    assert commit_batch_sizes == [16, 16, 3]
    assert gc_calls == 3


def test_multifile_upload_202_sequential_queue_jobs_documents_and_temp_cleanup(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    cfg = Settings(
        market_data_provider="mock",
        use_mock_ai=True,
        telegram_dry_run=True,
    )
    app = create_app(
        settings=cfg,
        adapter=MockMarketDataAdapter(),
        skip_db=True,
        start_stream=False,
    )

    pdf_fy24 = _make_pdf_bytes(["FY24 Capex\nOrder book Rs 10,000 Cr."])
    pdf_fy25 = _make_pdf_bytes(["FY25 Capex\nOrder book Rs 15,000 Cr."])
    pdf_fy26 = _make_pdf_bytes(["FY26 Capex\nOrder book Rs 22,000 Cr."])

    concurrency_tracker = {"active": 0, "max_active": 0}

    with TestClient(app) as client:
        # Isolate temp directory to pytest tmp_path
        app.state.rag_queue._temp_root = tmp_path / "queue_tmp"
        app.state.rag_queue._temp_root.mkdir(parents=True, exist_ok=True)

        orig_ingest = app.state.rag_service.ingest_pdf_with_metadata

        async def _instrumented_ingest(**kwargs: Any) -> Any:
            concurrency_tracker["active"] += 1
            concurrency_tracker["max_active"] = max(
                concurrency_tracker["max_active"],
                concurrency_tracker["active"],
            )
            pdf_path = kwargs.get("pdf_path")
            assert isinstance(pdf_path, Path) and pdf_path.exists()
            try:
                await asyncio.sleep(0.03)
                return await orig_ingest(**kwargs)
            finally:
                concurrency_tracker["active"] -= 1

        monkeypatch.setattr(
            app.state.rag_service, "ingest_pdf_with_metadata", _instrumented_ingest
        )

        resp = client.post(
            "/api/rag/upload",
            data={"symbol": "RELIANCE-EQ", "parser_mode": "fast"},
            files=[
                ("files", ("Reliance_FY24_AR.pdf", pdf_fy24, "application/pdf")),
                ("files", ("Reliance_fy2025_Concall.pdf", pdf_fy25, "application/pdf")),
                ("files", ("Reliance-2025-26-AR.pdf", pdf_fy26, "application/pdf")),
            ],
        )
        assert resp.status_code == 202
        batch_body = resp.json()
        assert batch_body["status"] == "accepted"
        assert batch_body["symbol"] == "RELIANCE-EQ"
        assert batch_body["parser_mode"] == "fast"
        assert batch_body["queued_count"] == 3
        assert [j["fiscal_year"] for j in batch_body["jobs"]] == ["FY24", "FY25", "FY26"]

        # Wait deterministically for sequential background worker inside app portal
        client.portal.call(app.state.rag_queue.wait_until_idle)

        assert concurrency_tracker["max_active"] == 1

        # Verify all temp files were deleted cleanly after processing
        leftover_files = [p for p in app.state.rag_queue.temp_root.rglob("*") if p.is_file()]
        assert leftover_files == []

        jobs_resp = client.get(f"/api/rag/jobs?batch_id={batch_body['batch_id']}")
        assert jobs_resp.status_code == 200
        jobs = jobs_resp.json()
        assert len(jobs) == 3
        assert all(j["status"] == "completed" for j in jobs)
        assert all(j["chunks_indexed"] >= 1 for j in jobs)
        assert all(j["engine_used"] == "fast" for j in jobs)

        docs_resp = client.get("/api/rag/documents?symbol=RELIANCE-EQ")
        assert docs_resp.status_code == 200
        docs = docs_resp.json()
        assert {d["fiscal_year"] for d in docs} == {"FY24", "FY25", "FY26"}
        assert all(d["chunk_count"] >= 1 for d in docs)


@pytest.mark.asyncio
async def test_ollama_api_embed_batches_16_shared_query_space_and_progress_logs(
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorded_calls: list[dict[str, Any]] = []
    gc_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/embed"
        body = json.loads(request.content.decode("utf-8"))
        timeout_ext = request.extensions.get("timeout") or {}
        recorded_calls.append(
            {
                "body": body,
                "timeout": timeout_ext,
            }
        )
        # Return 1024-dim MRL vectors to verify clean 512-dim slicing & normalization
        inputs = body["input"]
        embeddings = []
        for idx, text in enumerate(inputs):
            vec = [0.0] * 1024
            vec[idx % 512] = 2.0
            vec[(len(text) + idx) % 512] += 1.0
            embeddings.append(vec)
        return httpx.Response(200, json={"embeddings": embeddings})

    orig_gc = deep_rag_mod.gc.collect

    def _spy_gc(*args: Any, **kwargs: Any) -> int:
        nonlocal gc_calls
        gc_calls += 1
        return orig_gc(*args, **kwargs)

    monkeypatch.setattr(deep_rag_mod.gc, "collect", _spy_gc)
    caplog.set_level(logging.INFO, logger="backend.shared.news_ai.deep_rag")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as embed_http:
        rag = HybridRagService(
            embedding_model="qwen3-embedding:0.6b",
            ollama_base_url="http://mock-ollama:11434",
            use_mock_ai=False,
            reranker_mode="mock",
            embed_http_client=embed_http,
        )
        chunks = [
            ParsedRagChunk(
                section_title=f"Capex Section {i}",
                page_number=i,
                content_md=f"Reliance FY25 solar capex guidance block {i}",
            )
            for i in range(1, 36)
        ]
        committed = await rag.ingest_chunks(
            symbol="RELIANCE-EQ",
            fiscal_year="FY25",
            document_name="Reliance_FY25_AR.pdf",
            chunks=chunks,
        )
        assert committed == 35
        assert len(recorded_calls) == 9
        assert [len(call["body"]["input"]) for call in recorded_calls] == [
            4,
            4,
            4,
            4,
            4,
            4,
            4,
            4,
            3,
        ]
        assert all(call["body"]["model"] == "qwen3-embedding:0.6b" for call in recorded_calls)
        assert all(
            call["timeout"] == {"connect": 10.0, "read": 300.0, "write": 30.0, "pool": 10.0}
            for call in recorded_calls
        )
        assert gc_calls >= 3
        assert all(len(c["embedding"]) == EMBEDDING_DIM for c in rag.memory_store.chunks)

        # Verify batch progress log format for docker compose logs
        messages = [rec.getMessage() for rec in caplog.records]
        assert (
            "Embedded batch 1/3 for Reliance_FY25_AR.pdf (RELIANCE-EQ FY25, 16 chunks)"
            in messages
        )
        assert (
            "Embedded batch 2/3 for Reliance_FY25_AR.pdf (RELIANCE-EQ FY25, 16 chunks)"
            in messages
        )
        assert (
            "Embedded batch 3/3 for Reliance_FY25_AR.pdf (RELIANCE-EQ FY25, 3 chunks)"
            in messages
        )

        # Query embedding must use the exact same Ollama /api/embed helper
        hits = await rag._retrieve_top20_rrf(
            symbol="RELIANCE-EQ",
            query="What solar capex guidance did Reliance report?",
            fiscal_years=["FY25"],
        )
        assert len(hits) > 0
        assert len(recorded_calls) == 10
        q_call = recorded_calls[-1]
        assert q_call["body"]["model"] == "qwen3-embedding:0.6b"
        assert q_call["body"]["input"][0].startswith(DEFAULT_QUERY_INSTRUCTION)
        assert q_call["timeout"] == {"connect": 10.0, "read": 300.0, "write": 30.0, "pool": 10.0}

        # Standalone embed_texts helper automatically batches >4 items into 4-item HTTP requests
        recorded_calls.clear()
        direct_vecs = await embed_texts(
            [f"chunk {i}" for i in range(20)],
            ollama_base_url="http://mock-ollama:11434",
            model_name="qwen3-embedding:0.6b",
            use_mock_ai=False,
            http_client=embed_http,
        )
        assert len(direct_vecs) == 20
        assert all(len(v) == EMBEDDING_DIM for v in direct_vecs)
        assert [len(c["body"]["input"]) for c in recorded_calls] == [4, 4, 4, 4, 4]


@pytest.mark.asyncio
async def test_ollama_embed_retries_3_attempts_with_5s_sleep_on_timeout_or_connect_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    embed_attempts = 0
    tags_polls = 0
    sleep_delays: list[float] = []
    seen_conn_headers: list[str | None] = []

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal embed_attempts, tags_polls
        if request.url.path == "/api/tags":
            tags_polls += 1
            return httpx.Response(200, json={"models": []})
        embed_attempts += 1
        seen_conn_headers.append(request.headers.get("connection"))
        if embed_attempts == 1:
            raise httpx.ReadTimeout("Simulated slow CPU batch", request=request)
        if embed_attempts == 2:
            raise httpx.ConnectError("Simulated transient reset", request=request)
        if embed_attempts == 3:
            raise httpx.RemoteProtocolError("Server disconnected", request=request)
        if embed_attempts == 4:
            return httpx.Response(503, text="Ollama reloading")
        vec = [0.0] * 512
        vec[0] = 1.0
        return httpx.Response(200, json={"embeddings": [vec, vec]})

    async def _fake_sleep(delay: float) -> None:
        sleep_delays.append(delay)

    monkeypatch.setattr("backend.rag.embeddings.asyncio.sleep", _fake_sleep)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as embed_http:
        vectors = await embed_texts(
            ["chunk A", "chunk B"],
            ollama_base_url="http://mock-ollama:11434",
            model_name="qwen3-embedding:0.6b",
            use_mock_ai=False,
            http_client=embed_http,
        )

    assert embed_attempts == 5
    assert tags_polls == 2  # ConnectError + RemoteProtocolError each verified /api/tags
    assert sleep_delays == [5.0, 10.0, 20.0, 30.0]
    assert all(hdr == "close" for hdr in seen_conn_headers)
    assert len(vectors) == 2
    assert len(vectors[0]) == EMBEDDING_DIM

    # When all 8 attempts fail, exception propagates after capped progression ending at 60s
    embed_attempts = 0
    sleep_delays.clear()

    def always_timeout(request: httpx.Request) -> httpx.Response:
        nonlocal embed_attempts
        embed_attempts += 1
        raise httpx.ReadTimeout("Persistent timeout", request=request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(always_timeout)) as fail_http:
        with pytest.raises(httpx.ReadTimeout):
            await embed_texts(
                ["chunk X"],
                ollama_base_url="http://mock-ollama:11434",
                model_name="qwen3-embedding:0.6b",
                use_mock_ai=False,
                http_client=fail_http,
            )

    assert embed_attempts == 8
    assert sleep_delays == [5.0, 10.0, 20.0, 30.0, 60.0, 60.0, 60.0]


def test_rag_worker_marks_failed_job_on_exception_and_continues_queue(
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    cfg = Settings(
        market_data_provider="mock",
        use_mock_ai=True,
        telegram_dry_run=True,
        ollama_embedding_model="qwen3-embedding:0.6b",
    )
    app = create_app(
        settings=cfg,
        adapter=MockMarketDataAdapter(),
        skip_db=True,
        start_stream=False,
    )

    pdf_fail = _make_pdf_bytes(["Bad file content"])
    pdf_ok = _make_pdf_bytes(["Good FY26 file content\nRevenue grew 18%."])

    with TestClient(app) as client:
        assert app.state.rag_service.embedding_model == "qwen3-embedding:0.6b"
        app.state.rag_queue._temp_root = tmp_path / "fail_queue_tmp"
        app.state.rag_queue._temp_root.mkdir(parents=True, exist_ok=True)

        orig_ingest = app.state.rag_service.ingest_pdf_with_metadata
        call_num = 0

        async def _flaky_ingest(**kwargs: Any) -> Any:
            nonlocal call_num
            call_num += 1
            if call_num == 1:
                raise RuntimeError("Ollama /api/embed HTTP 500 boom")
            return await orig_ingest(**kwargs)

        monkeypatch.setattr(app.state.rag_service, "ingest_pdf_with_metadata", _flaky_ingest)
        caplog.set_level(logging.INFO)

        resp = client.post(
            "/api/rag/upload",
            data={"symbol": "INFY-EQ", "parser_mode": "fast"},
            files=[
                ("files", ("Infosys_FY25_Broken.pdf", pdf_fail, "application/pdf")),
                ("files", ("Infosys_FY26_OK.pdf", pdf_ok, "application/pdf")),
            ],
        )
        assert resp.status_code == 202
        batch_id = resp.json()["batch_id"]
        client.portal.call(app.state.rag_queue.wait_until_idle)

        jobs = client.get(f"/api/rag/jobs?batch_id={batch_id}").json()
        by_name = {j["document_name"]: j for j in jobs}
        assert by_name["Infosys_FY25_Broken.pdf"]["status"] == "failed"
        assert by_name["Infosys_FY25_Broken.pdf"]["error"] == "Ollama /api/embed HTTP 500 boom"
        assert by_name["Infosys_FY26_OK.pdf"]["status"] == "completed"
        assert by_name["Infosys_FY26_OK.pdf"]["chunks_indexed"] >= 1
        assert any(
            rec.levelno == logging.ERROR and "Queued RAG ingestion failed" in rec.getMessage()
            for rec in caplog.records
        )
        assert [p for p in app.state.rag_queue.temp_root.rglob("*") if p.is_file()] == []


def test_no_sentence_transformers_import_in_rag_pipeline() -> None:
    deep_rag_src = Path("backend/shared/news_ai/deep_rag.py").read_text(encoding="utf-8")
    embeddings_src = Path("backend/rag/embeddings.py").read_text(encoding="utf-8")
    assert "SentenceTransformer" not in deep_rag_src
    assert "sentence_transformers" not in deep_rag_src
    assert "SentenceTransformer" not in embeddings_src
    settings = Settings(ollama_embedding_model="qwen3-embedding:0.6b")
    assert settings.ollama_embedding_model == "qwen3-embedding:0.6b"


@pytest.mark.asyncio
async def test_startup_resets_stale_processing_and_queued_jobs_to_failed(
    tmp_path: Path,
) -> None:
    executed_sql: list[str] = []

    class _FakeDbSession:
        async def __aenter__(self) -> _FakeDbSession:
            return self

        async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
            return None

        async def execute(self, stmt: Any) -> Any:
            executed_sql.append(str(stmt))
            return types.SimpleNamespace(rowcount=2)

        async def commit(self) -> None:
            return None

    class _FakeSessionFactory:
        def __call__(self) -> _FakeDbSession:
            return _FakeDbSession()

    rag = HybridRagService(use_mock_ai=True, reranker_mode="mock")
    temp_dir = tmp_path / "stale_tmp"
    temp_dir.mkdir(parents=True, exist_ok=True)
    orphan = temp_dir / "orphan.pdf"
    orphan.write_bytes(b"%PDF-1.4")

    queue = RagIngestionQueue(
        rag,
        session_factory=_FakeSessionFactory(),  # type: ignore[arg-type]
        temp_root=temp_dir,
    )
    stale_proc = RagIngestionJobView(
        job_id="job-proc",
        batch_id="b1",
        symbol="RELIANCE-EQ",
        fiscal_year="FY25",
        document_name="Reliance_FY25.pdf",
        parser_mode="fast",
        status="processing",
    )
    stale_queued = RagIngestionJobView(
        job_id="job-queued",
        batch_id="b1",
        symbol="RELIANCE-EQ",
        fiscal_year="FY26",
        document_name="Reliance_FY26.pdf",
        parser_mode="fast",
        status="queued",
    )
    done_job = RagIngestionJobView(
        job_id="job-done",
        batch_id="b0",
        symbol="TCS-EQ",
        fiscal_year="FY25",
        document_name="TCS_FY25.pdf",
        parser_mode="fast",
        status="completed",
        chunks_indexed=12,
    )
    queue._jobs_by_id = {
        stale_proc.job_id: stale_proc,
        stale_queued.job_id: stale_queued,
        done_job.job_id: done_job,
    }
    queue._job_order.extend([done_job.job_id, stale_queued.job_id, stale_proc.job_id])

    reset_count = await queue.mark_stale_jobs_failed()
    assert reset_count == 2
    assert stale_proc.status == "failed"
    assert stale_proc.error == "Interrupted by backend restart"
    assert stale_queued.status == "failed"
    assert stale_queued.error == "Interrupted by backend restart"
    assert done_job.status == "completed"
    assert not orphan.exists()
    assert any("rag_ingestion_jobs" in sql and "UPDATE" in sql.upper() for sql in executed_sql)


@pytest.mark.asyncio
async def test_clear_jobs_drains_queued_and_failed_without_crashing_processing(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    cfg = Settings(
        market_data_provider="mock",
        use_mock_ai=True,
        telegram_dry_run=True,
        ollama_embedding_model="qwen3-embedding:0.6b",
    )
    app = create_app(
        settings=cfg,
        adapter=MockMarketDataAdapter(),
        skip_db=True,
        start_stream=False,
    )

    pdf_active = _make_pdf_bytes(["Active FY25 Annual Report"])
    pdf_queued = _make_pdf_bytes(["Pending FY26 Annual Report"])

    processing_started = asyncio.Event()
    release_processing = asyncio.Event()

    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://test",
        ) as client,
    ):
        queue: RagIngestionQueue = app.state.rag_queue
        queue._temp_root = tmp_path / "clear_queue_tmp"
        queue._temp_root.mkdir(parents=True, exist_ok=True)

        # Empty queue returns zero counts cleanly
        empty_resp = await client.delete("/api/rag/jobs")
        assert empty_resp.status_code == 200
        assert empty_resp.json() == {"cleared_count": 0, "remaining_jobs": 0}

        orig_ingest = app.state.rag_service.ingest_pdf_with_metadata

        async def _gated_ingest(**kwargs: Any) -> Any:
            processing_started.set()
            await release_processing.wait()
            return await orig_ingest(**kwargs)

        monkeypatch.setattr(app.state.rag_service, "ingest_pdf_with_metadata", _gated_ingest)

        # Seed existing completed + failed jobs (including an orphaned failed PDF file on disk)
        completed_job = RagIngestionJobView(
            job_id="job-completed-keep",
            batch_id="b-old",
            symbol="TCS-EQ",
            fiscal_year="FY24",
            document_name="TCS_FY24.pdf",
            parser_mode="fast",
            status="completed",
            chunks_indexed=14,
        )
        failed_job = RagIngestionJobView(
            job_id="job-failed-clear",
            batch_id="b-old",
            symbol="INFY-EQ",
            fiscal_year="FY25",
            document_name="INFY_FY25_Err.pdf",
            parser_mode="fast",
            status="failed",
            error="Synthetic timeout",
        )
        orphan_dir = queue.temp_root / "b-old"
        orphan_dir.mkdir(parents=True, exist_ok=True)
        failed_orphan_file = orphan_dir / f"{failed_job.job_id}_INFY_FY25_Err.pdf"
        failed_orphan_file.write_bytes(b"%PDF-1.4")

        async with queue._state_lock:
            queue._jobs_by_id[completed_job.job_id] = completed_job
            queue._jobs_by_id[failed_job.job_id] = failed_job
            queue._temp_paths_by_job_id[failed_job.job_id] = failed_orphan_file
            queue._job_order.extendleft([completed_job.job_id, failed_job.job_id])

        upload_resp = await client.post(
            "/api/rag/upload",
            data={"symbol": "RELIANCE-EQ", "parser_mode": "fast"},
            files=[
                ("files", ("Reliance_FY25.pdf", pdf_active, "application/pdf")),
                ("files", ("Reliance_FY26.pdf", pdf_queued, "application/pdf")),
            ],
        )
        assert upload_resp.status_code == 202
        uploaded_jobs = upload_resp.json()["jobs"]
        active_job_id = uploaded_jobs[0]["job_id"]
        queued_job_id = uploaded_jobs[1]["job_id"]

        await asyncio.wait_for(processing_started.wait(), timeout=3.0)

        active_temp = queue._temp_paths_by_job_id[active_job_id]
        queued_temp = queue._temp_paths_by_job_id[queued_job_id]
        assert active_temp.exists()
        assert queued_temp.exists()
        assert failed_orphan_file.exists()

        # Clear queued + failed jobs while job 1 is mid-processing
        clear_resp = await client.delete("/api/rag/jobs")
        assert clear_resp.status_code == 200
        assert clear_resp.json() == {"cleared_count": 2, "remaining_jobs": 2}

        # Pending asyncio.Queue was drained, cleared PDFs deleted, active PDF untouched
        assert queue._pending.empty()
        assert not queued_temp.exists()
        assert not failed_orphan_file.exists()
        assert not orphan_dir.exists()
        assert active_temp.exists()

        listed_after_clear = (await client.get("/api/rag/jobs")).json()
        listed_by_id = {j["job_id"]: j for j in listed_after_clear}
        assert set(listed_by_id) == {active_job_id, completed_job.job_id}
        assert listed_by_id[active_job_id]["status"] == "processing"
        assert listed_by_id[completed_job.job_id]["status"] == "completed"

        # Unblock active processing job and verify clean completion
        release_processing.set()
        await queue.wait_until_idle()

        final_jobs = (await client.get("/api/rag/jobs")).json()
        final_by_id = {j["job_id"]: j for j in final_jobs}
        assert final_by_id[active_job_id]["status"] == "completed"
        assert final_by_id[active_job_id]["chunks_indexed"] >= 1
        assert final_by_id[completed_job.job_id]["status"] == "completed"
        assert [p for p in queue.temp_root.rglob("*") if p.is_file()] == []


@pytest.mark.asyncio
async def test_clear_jobs_selective_flags_and_db_deletion(tmp_path: Path) -> None:
    executed_sql: list[str] = []

    class _FakeDbSession:
        def __init__(self, state: dict[str, int]) -> None:
            self._state = state

        async def __aenter__(self) -> _FakeDbSession:
            return self

        async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
            return None

        async def execute(self, stmt: Any) -> Any:
            sql = str(stmt)
            executed_sql.append(sql)
            if sql.lstrip().upper().startswith("DELETE"):
                return types.SimpleNamespace(rowcount=self._state["deleted"])
            return types.SimpleNamespace(scalar=lambda: self._state["remaining"])

        async def commit(self) -> None:
            return None

    state = {"deleted": 1, "remaining": 2}

    class _FakeSessionFactory:
        def __call__(self) -> _FakeDbSession:
            return _FakeDbSession(state)

    rag = HybridRagService(use_mock_ai=True, reranker_mode="mock")
    queue = RagIngestionQueue(
        rag,
        session_factory=_FakeSessionFactory(),  # type: ignore[arg-type]
        temp_root=tmp_path / "selective_clear",
    )

    done_job = RagIngestionJobView(
        job_id="j-done",
        batch_id="b1",
        symbol="RELIANCE-EQ",
        fiscal_year="FY25",
        document_name="Done.pdf",
        parser_mode="fast",
        status="completed",
    )
    failed_job = RagIngestionJobView(
        job_id="j-fail",
        batch_id="b1",
        symbol="RELIANCE-EQ",
        fiscal_year="FY26",
        document_name="Fail.pdf",
        parser_mode="fast",
        status="failed",
    )
    queued_job = RagIngestionJobView(
        job_id="j-queue",
        batch_id="b1",
        symbol="TCS-EQ",
        fiscal_year="FY26",
        document_name="Queued.pdf",
        parser_mode="fast",
        status="queued",
    )
    queued_pdf = queue.temp_root / "b1" / "j-queue_Queued.pdf"
    queued_pdf.parent.mkdir(parents=True, exist_ok=True)
    queued_pdf.write_bytes(b"%PDF-1.4")

    from backend.rag.queue import _QueuedJobRecord

    queue._jobs_by_id = {
        done_job.job_id: done_job,
        failed_job.job_id: failed_job,
        queued_job.job_id: queued_job,
    }
    queue._job_order.extend([queued_job.job_id, failed_job.job_id, done_job.job_id])
    queue._temp_paths_by_job_id[queued_job.job_id] = queued_pdf
    queue._pending.put_nowait(_QueuedJobRecord(view=queued_job, temp_path=queued_pdf))

    # Clear ONLY failed jobs -> queued job and its asyncio.Queue entry + PDF stay untouched
    res_failed_only = await queue.clear_jobs(include_queued=False, include_failed=True)
    assert res_failed_only == {"cleared_count": 1, "remaining_jobs": 2}
    assert failed_job.job_id not in queue._jobs_by_id
    assert queued_job.job_id in queue._jobs_by_id
    assert done_job.job_id in queue._jobs_by_id
    assert not queue._pending.empty()
    assert queued_pdf.exists()
    assert any("DELETE FROM rag_ingestion_jobs" in s for s in executed_sql)

    # Clear ONLY queued jobs now -> drains queue, deletes PDF, keeps completed job
    state["deleted"] = 1
    state["remaining"] = 1
    res_queued_only = await queue.clear_jobs(include_queued=True, include_failed=False)
    assert res_queued_only == {"cleared_count": 1, "remaining_jobs": 1}
    assert queued_job.job_id not in queue._jobs_by_id
    assert done_job.job_id in queue._jobs_by_id
    assert queue._pending.empty()
    assert not queued_pdf.exists()


@pytest.mark.asyncio
async def test_ollama_embedding_lock_preflight_bypass_and_rag_503(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    cfg = Settings(
        market_data_provider="mock",
        use_mock_ai=True,
        telegram_dry_run=True,
        ollama_base_url="http://mock-ollama:11434",
        ollama_embedding_model="qwen3-embedding:0.6b",
    )
    app = create_app(
        settings=cfg,
        adapter=MockMarketDataAdapter(),
        skip_db=True,
        start_stream=False,
    )

    chat_calls = 0
    tags_calls = 0

    def ollama_handler(request: httpx.Request) -> httpx.Response:
        nonlocal chat_calls, tags_calls
        if request.url.path == "/api/tags":
            tags_calls += 1
            return httpx.Response(
                200,
                json={"models": [{"name": "qwen3:8b"}, {"name": "qwen3-embedding:0.6b"}]},
            )
        if request.url.path == "/api/chat":
            chat_calls += 1
            return httpx.Response(
                200,
                json={
                    "message": {
                        "content": '{"status":"OK","model":"qwen3:8b","message":"ok"}'
                    }
                },
            )
        return httpx.Response(404)

    embed_started = asyncio.Event()
    release_embed = asyncio.Event()
    pdf_bytes = _make_pdf_bytes(["Reliance FY25 Annual Report Capex Guidance"])

    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.MockTransport(ollama_handler)) as preflight_http,
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://test",
        ) as client,
    ):
        app.state.preflight_http_client = preflight_http
        app.state.rag_queue._temp_root = tmp_path / "lock_queue_tmp"
        app.state.rag_queue._temp_root.mkdir(parents=True, exist_ok=True)
        await app.state.rag_service.ingest_fixtures("RELIANCE-EQ")

        orig_ingest = app.state.rag_service.ingest_pdf_with_metadata

        async def _gated_ingest(**kwargs: Any) -> Any:
            cb = kwargs.get("progress_callback")
            if cb is not None:
                cb(1, 3)
            embed_started.set()
            await release_embed.wait()
            return await orig_ingest(**kwargs)

        monkeypatch.setattr(app.state.rag_service, "ingest_pdf_with_metadata", _gated_ingest)

        up = await client.post(
            "/api/rag/upload",
            data={"symbol": "RELIANCE-EQ", "parser_mode": "fast"},
            files=[("files", ("Reliance_Lock_FY25.pdf", pdf_bytes, "application/pdf"))],
        )
        assert up.status_code == 202
        await asyncio.wait_for(embed_started.wait(), timeout=3.0)

        coord = app.state.ollama_coordinator
        assert coord.is_embedding_locked is True
        assert coord.active_document == "Reliance_Lock_FY25.pdf"
        assert coord.current_batch == 1
        assert coord.total_batches == 3

        # 1) /api/rag/query and /api/rag/analyze immediately fail fast with 503
        q_resp = await client.post(
            "/api/rag/query",
            json={"symbol": "RELIANCE-EQ", "question": "What is the capex?"},
        )
        assert q_resp.status_code == 503
        assert "Reliance_Lock_FY25.pdf" in q_resp.json()["detail"]
        assert "batch 1/3" in q_resp.json()["detail"]

        a_resp = await client.post("/api/rag/analyze/RELIANCE-EQ")
        assert a_resp.status_code == 503

        # 2) Preflight skips /api/chat while locked & caches report for 300s (force=true bypasses)
        pf1 = await client.get("/api/system/preflight")
        assert pf1.status_code == 200
        assert tags_calls == 1
        assert chat_calls == 0
        ollama_chk = next(c for c in pf1.json()["checks"] if c["key"] == "ollama")
        assert ollama_chk["details"]["smoke_test_skipped"] is True

        pf2 = await client.get("/api/system/preflight")
        assert pf2.status_code == 200
        assert tags_calls == 1  # Served from 300s preflight cache

        pf_force = await client.get("/api/system/preflight", params={"force": True})
        assert pf_force.status_code == 200
        assert tags_calls == 2
        assert chat_calls == 0

        # 3) Live news polling defers cleanly while embedding lock is active
        news_fetch_called = False

        async def _fail_if_fetched(*args: Any, **kwargs: Any) -> list[Any]:
            nonlocal news_fetch_called
            news_fetch_called = True
            return []

        monkeypatch.setattr("backend.main.fetch_all_news_sources", _fail_if_fetched)
        await app.state.poll_live_news_job()
        assert news_fetch_called is False

        # Release embedding job -> lock MUST clear and /api/rag/query recovers to 200
        release_embed.set()
        await app.state.rag_queue.wait_until_idle()
        assert coord.is_embedding_locked is False

        ok_resp = await client.post(
            "/api/rag/query",
            json={"symbol": "RELIANCE-EQ", "question": "What is the capex?"},
        )
        assert ok_resp.status_code == 200


@pytest.mark.asyncio
async def test_ingest_chunks_resumable_skips_already_committed_batches() -> None:
    persisted_count = 32  # First 2 batches of 16 already committed
    added_batches: list[int] = []
    embedded_batches: list[int] = []

    class _FakeDbSession:
        def __init__(self) -> None:
            self._rows: list[Any] = []

        async def __aenter__(self) -> _FakeDbSession:
            return self

        async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
            return None

        async def execute(self, stmt: Any) -> Any:
            return types.SimpleNamespace(scalar=lambda: persisted_count)

        def add_all(self, rows: list[Any]) -> None:
            self._rows.extend(rows)

        async def commit(self) -> None:
            nonlocal persisted_count
            added_batches.append(len(self._rows))
            persisted_count += len(self._rows)
            self._rows.clear()

    class _FakeSessionFactory:
        def __call__(self) -> _FakeDbSession:
            return _FakeDbSession()

    def embed_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        inputs = body["input"]
        embedded_batches.append(len(inputs))
        vec = [0.0] * 512
        vec[0] = 1.0
        return httpx.Response(200, json={"embeddings": [vec for _ in inputs]})

    chunks = [
        ParsedRagChunk(
            section_title=f"Section {i}",
            page_number=i,
            content_md=f"Annual report disclosure paragraph {i}",
        )
        for i in range(1, 39)
    ]

    async with httpx.AsyncClient(transport=httpx.MockTransport(embed_handler)) as embed_http:
        rag = HybridRagService(
            use_mock_ai=False,
            reranker_mode="mock",
            session_factory=_FakeSessionFactory(),  # type: ignore[arg-type]
            embed_http_client=embed_http,
        )
        total = await rag.ingest_chunks(
            symbol="RELIANCE-EQ",
            fiscal_year="FY26",
            document_name="Reliance_AR_FY26.pdf",
            chunks=chunks,
            batch_size=16,
        )

    assert total == 38
    assert embedded_batches == [4, 2]  # Only remaining 6 chunks (33..38) embedded in <=4 batches
    assert added_batches == [6]
    assert persisted_count == 38
