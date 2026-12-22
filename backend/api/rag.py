"""FastAPI routes for Deep Annual Report Hybrid RAG (Dual-Engine, Batch Queue, Citations)."""

from __future__ import annotations

from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    HTTPException,
    Query,
    Request,
    UploadFile,
    status,
)
from pydantic import BaseModel

from backend.api import require_dev_simulation
from backend.rag import (
    DEFAULT_PARSER_MODE,
    ParserMode,
    RagIndexedDocumentSummary,
    RagIngestionJobView,
    RagIngestionQueue,
)
from backend.shared.news_ai.deep_rag import (
    HybridRagService,
    RagAnswerResponse,
    SwingScorecardView,
)
from backend.shared.news_ai.ollama_lock import OllamaModelCoordinator

router = APIRouter(prefix="/api/rag", tags=["annual-report-rag"])


class UploadBatchResponse(BaseModel):
    """Response returned with 202 Accepted after persisting uploaded PDFs to temp queue."""

    status: str = "accepted"
    batch_id: str
    symbol: str
    parser_mode: ParserMode
    queued_count: int
    jobs: list[RagIngestionJobView]


class IngestFixturesRequest(BaseModel):
    symbol: str | None = None


class IngestFixturesResponse(BaseModel):
    chunks_indexed: int


class RagQueryRequest(BaseModel):
    symbol: str
    question: str
    fiscal_year: str | None = None


class ClearRagJobsResponse(BaseModel):
    """Response returned by DELETE /api/rag/jobs."""

    cleared_count: int
    remaining_jobs: int


def _get_or_init_queue(request: Request) -> RagIngestionQueue:
    queue = getattr(request.app.state, "rag_queue", None)
    if queue is None:
        rag: HybridRagService = request.app.state.rag_service
        queue = RagIngestionQueue(
            rag,
            session_factory=getattr(request.app.state, "session_factory", None),
            ollama_coordinator=getattr(request.app.state, "ollama_coordinator", None),
        )
        request.app.state.rag_queue = queue
    return queue


def _require_ollama_unlocked(request: Request) -> None:
    coordinator: OllamaModelCoordinator | None = getattr(
        request.app.state, "ollama_coordinator", None
    )
    if coordinator is not None and coordinator.is_embedding_locked:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=coordinator.status_message(),
        )


@router.post(
    "/upload",
    response_model=UploadBatchResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
async def upload_annual_report_pdfs(
    request: Request,
    symbol: str = Form(...),
    files: list[UploadFile] | None = File(None),
    file: UploadFile | None = File(None),
    fiscal_years: list[str] | None = Form(None),
    fiscal_year: str | None = Form(None),
    parser_mode: ParserMode = Form(DEFAULT_PARSER_MODE),
) -> UploadBatchResponse:
    """Save multiple annual report PDFs to temp disk & queue sequential background ingestion."""
    upload_files = [*(files or []), *([file] if file is not None else [])]
    if not upload_files:
        raise HTTPException(status_code=400, detail="At least one PDF file is required")

    queue = _get_or_init_queue(request)
    try:
        batch_id, jobs = await queue.enqueue_uploads(
            symbol=symbol,
            files=upload_files,
            fiscal_years=fiscal_years,
            fallback_fiscal_year=fiscal_year,
            parser_mode=parser_mode,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return UploadBatchResponse(
        status="accepted",
        batch_id=batch_id,
        symbol=symbol.strip().upper(),
        parser_mode=parser_mode,
        queued_count=len(jobs),
        jobs=jobs,
    )


@router.get("/jobs", response_model=list[RagIngestionJobView])
async def list_rag_ingestion_jobs(
    request: Request,
    batch_id: str | None = Query(None),
    limit: int = Query(100, ge=1, le=500),
) -> list[RagIngestionJobView]:
    """Poll live sequential PDF ingestion queue status (queued, processing, completed, failed)."""
    queue: RagIngestionQueue | None = getattr(request.app.state, "rag_queue", None)
    if queue is None:
        return []
    return await queue.list_jobs_async(batch_id=batch_id, limit=limit)


@router.delete("/jobs", response_model=ClearRagJobsResponse)
async def clear_rag_ingestion_jobs(
    request: Request,
    include_queued: bool = Query(True),
    include_failed: bool = Query(True),
) -> ClearRagJobsResponse:
    """Drain queued PDFs and remove failed/queued jobs while keeping active/completed jobs."""
    queue: RagIngestionQueue | None = getattr(request.app.state, "rag_queue", None)
    if queue is None and getattr(request.app.state, "rag_service", None) is not None:
        queue = _get_or_init_queue(request)
    if queue is None:
        return ClearRagJobsResponse(cleared_count=0, remaining_jobs=0)
    result = await queue.clear_jobs(
        include_queued=include_queued,
        include_failed=include_failed,
    )
    return ClearRagJobsResponse(
        cleared_count=int(result["cleared_count"]),
        remaining_jobs=int(result["remaining_jobs"]),
    )


@router.get("/documents", response_model=list[RagIndexedDocumentSummary])
async def list_indexed_rag_documents(
    request: Request,
    symbol: str | None = Query(None),
) -> list[RagIndexedDocumentSummary]:
    """List all indexed (symbol, fiscal_year) chunk counts in fundamental_vectors."""
    rag: HybridRagService = request.app.state.rag_service
    sym = symbol.strip().upper() if symbol else None
    return await rag.list_indexed_documents(symbol=sym)


@router.post(
    "/ingest-fixtures",
    response_model=IngestFixturesResponse,
    dependencies=[Depends(require_dev_simulation)],
)
async def ingest_rag_fixtures(
    request: Request,
    body: IngestFixturesRequest,
) -> IngestFixturesResponse:
    """Seed multi-year (FY24-FY26) annual report fixtures into fundamental_vectors."""
    rag: HybridRagService = request.app.state.rag_service
    sym = body.symbol.strip().upper() if body.symbol else None
    count = await rag.ingest_fixtures(symbol=sym)
    return IngestFixturesResponse(chunks_indexed=count)


@router.post("/analyze/{symbol}", response_model=SwingScorecardView)
async def analyze_annual_reports(request: Request, symbol: str) -> SwingScorecardView:
    """Run automated overnight RAG queries (Red Flags, Capex, Promise Audit) for a symbol."""
    _require_ollama_unlocked(request)
    rag: HybridRagService = request.app.state.rag_service
    return await rag.run_overnight_scorecard(symbol.strip().upper())


@router.get("/scorecards", response_model=list[SwingScorecardView])
async def list_rag_scorecards(
    request: Request,
    symbol: str | None = Query(None),
    limit: int = Query(50, ge=1, le=200),
) -> list[SwingScorecardView]:
    """List multi-year Swing Quality & Red-Flag Scorecards."""
    rag: HybridRagService = request.app.state.rag_service
    cards = await rag.list_scorecards(limit=limit)
    if symbol:
        sym = symbol.strip().upper()
        cards = [c for c in cards if c.symbol == sym]
    return cards


@router.post("/query", response_model=RagAnswerResponse)
async def query_annual_report_rag(
    request: Request,
    body: RagQueryRequest,
) -> RagAnswerResponse:
    """Interactive Hybrid RRF + Qwen3-Reranker-0.6B + Qwen3 8B Q&A with exact citations."""
    _require_ollama_unlocked(request)
    rag: HybridRagService = request.app.state.rag_service
    return await rag.answer_question(
        symbol=body.symbol.strip().upper(),
        question=body.question.strip(),
        fiscal_year=body.fiscal_year.strip().upper() if body.fiscal_year else None,
    )
