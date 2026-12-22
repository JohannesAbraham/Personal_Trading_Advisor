"""Dual-Engine PDF parser: Fast pymupdf4llm default + tuned 25-page Docling with failsafe."""

from __future__ import annotations

import asyncio
import gc
import logging
import re
import tempfile
from pathlib import Path

import pymupdf

from backend.rag.schemas import (
    DEEP_DOCLING_PAGE_SLICE_SIZE,
    ParsedRagChunk,
    ParserMode,
    RagParseResult,
)

logger = logging.getLogger(__name__)

_HEADING_RE = re.compile(r"^\s{0,3}#{1,6}\s+(.+?)\s*#*$", re.MULTILINE)
MAX_FAST_CHUNK_CHARS = 2400


def _extract_section_title(markdown_text: str, page_number: int) -> str:
    m = _HEADING_RE.search(markdown_text)
    if m:
        return m.group(1).strip()[:250]
    for raw_line in markdown_text.splitlines():
        line = raw_line.strip().lstrip("-*|").strip()
        if line:
            return line[:120]
    return f"Page {page_number}"


def _split_markdown_page(
    markdown_text: str,
    *,
    page_number: int,
    max_chars: int = MAX_FAST_CHUNK_CHARS,
) -> list[ParsedRagChunk]:
    text_clean = markdown_text.strip()
    if not text_clean:
        return []
    title = _extract_section_title(text_clean, page_number)
    if len(text_clean) <= max_chars:
        return [
            ParsedRagChunk(
                section_title=title,
                page_number=page_number,
                content_md=text_clean,
            )
        ]

    # Split along paragraph breaks so Markdown tables stay intact whenever possible.
    paragraphs = re.split(r"\n\s*\n", text_clean)
    chunks: list[ParsedRagChunk] = []
    current_parts: list[str] = []
    current_len = 0

    for para in paragraphs:
        para_clean = para.strip()
        if not para_clean:
            continue
        added_len = len(para_clean) + (2 if current_parts else 0)
        if current_parts and current_len + added_len > max_chars:
            block = "\n\n".join(current_parts).strip()
            chunks.append(
                ParsedRagChunk(
                    section_title=_extract_section_title(block, page_number) or title,
                    page_number=page_number,
                    content_md=block,
                )
            )
            current_parts = [para_clean]
            current_len = len(para_clean)
        else:
            current_parts.append(para_clean)
            current_len += added_len

    if current_parts:
        block = "\n\n".join(current_parts).strip()
        chunks.append(
            ParsedRagChunk(
                section_title=_extract_section_title(block, page_number) or title,
                page_number=page_number,
                content_md=block,
            )
        )
    return chunks


def _parse_pdf_fast_pymupdf4llm_sync(
    *,
    pdf_path: Path | None = None,
    pdf_bytes: bytes | None = None,
) -> list[ParsedRagChunk]:
    """Low-RAM daytime parser using pymupdf4llm Markdown extraction page-by-page."""
    import pymupdf4llm

    if pdf_path is None and pdf_bytes is None:
        raise ValueError("Either pdf_path or pdf_bytes must be provided")

    doc = (
        pymupdf.open(str(pdf_path))
        if pdf_path is not None
        else pymupdf.open(stream=pdf_bytes, filetype="pdf")
    )
    chunks: list[ParsedRagChunk] = []
    try:
        try:
            page_records = pymupdf4llm.to_markdown(doc, page_chunks=True, use_ocr=False)
        except TypeError:
            page_records = pymupdf4llm.to_markdown(doc, page_chunks=True)

        if isinstance(page_records, list) and page_records:
            for idx, entry in enumerate(page_records):
                if not isinstance(entry, dict):
                    continue
                meta = entry.get("metadata") or {}
                raw_page_no = meta.get("page_number")
                if raw_page_no is None:
                    raw_page_no = int(meta.get("page", idx)) + 1
                page_no = max(1, int(raw_page_no))
                md_text = str(entry.get("text") or "").strip()
                if not md_text and 0 <= (page_no - 1) < len(doc):
                    md_text = doc[page_no - 1].get_text("text").strip()
                if md_text:
                    chunks.extend(_split_markdown_page(md_text, page_number=page_no))
        elif isinstance(page_records, str) and page_records.strip():
            chunks.extend(_split_markdown_page(page_records, page_number=1))
        else:
            for page_idx in range(len(doc)):
                raw_text = doc[page_idx].get_text("text").strip()
                if raw_text:
                    chunks.extend(_split_markdown_page(raw_text, page_number=page_idx + 1))
    finally:
        doc.close()
        gc.collect()
    return chunks


def _parse_pdf_deep_docling_sync(
    *,
    pdf_path: Path | None = None,
    pdf_bytes: bytes | None = None,
    document_name: str = "document.pdf",
    slice_size: int = DEEP_DOCLING_PAGE_SLICE_SIZE,
) -> list[ParsedRagChunk]:
    """Memory-tuned Docling parser (do_ocr=False, PyPdfiumDocumentBackend, 25-page slices)."""
    from docling.backend.pypdfium2_backend import PyPdfiumDocumentBackend
    from docling.chunking import HybridChunker
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions, TableFormerMode
    from docling.document_converter import DocumentConverter, PdfFormatOption

    temp_created: Path | None = None
    target_path = pdf_path
    if target_path is None:
        if pdf_bytes is None:
            raise ValueError("Either pdf_path or pdf_bytes must be provided")
        with tempfile.NamedTemporaryFile(
            suffix=f"_{Path(document_name).name}", delete=False
        ) as tmp:
            tmp.write(pdf_bytes)
            temp_created = Path(tmp.name)
            target_path = temp_created

    converter = None
    chunker = None
    chunks: list[ParsedRagChunk] = []

    try:
        doc = pymupdf.open(str(target_path))
        try:
            total_pages = len(doc)
        finally:
            doc.close()

        if total_pages <= 0:
            return []

        pipeline_opts = PdfPipelineOptions(do_ocr=False, do_table_structure=True)
        pipeline_opts.table_structure_options.mode = TableFormerMode.ACCURATE

        converter = DocumentConverter(
            format_options={
                InputFormat.PDF: PdfFormatOption(
                    pipeline_options=pipeline_opts,
                    backend=PyPdfiumDocumentBackend,
                ),
            }
        )
        chunker = HybridChunker(max_tokens=768, merge_peers=True)

        step = max(1, slice_size)
        for start_page in range(1, total_pages + 1, step):
            end_page = min(total_pages, start_page + step - 1)
            result = None
            dl_doc = None
            try:
                result = converter.convert(str(target_path), page_range=(start_page, end_page))
                dl_doc = result.document
                for chunk in chunker.chunk(dl_doc=dl_doc):
                    headings = getattr(getattr(chunk, "meta", None), "headings", None) or []
                    section = str(headings[-1])[:250] if headings else "Annual Report Section"
                    page_no = start_page
                    doc_items = getattr(getattr(chunk, "meta", None), "doc_items", None) or []
                    if doc_items:
                        prov = getattr(doc_items[0], "prov", None) or []
                        if prov and getattr(prov[0], "page_no", None):
                            page_no = int(prov[0].page_no)
                    content_md = str(chunker.contextualize(chunk=chunk)).strip()
                    if content_md:
                        chunks.append(
                            ParsedRagChunk(
                                section_title=section,
                                page_number=page_no,
                                content_md=content_md,
                            )
                        )
            finally:
                if result is not None:
                    input_obj = getattr(result, "input", None)
                    backend = getattr(input_obj, "_backend", None)
                    unload_fn = getattr(backend, "unload", None)
                    if callable(unload_fn):
                        unload_fn()
                del dl_doc
                del result
                gc.collect()
    finally:
        del chunker
        del converter
        if temp_created is not None:
            temp_created.unlink(missing_ok=True)
        gc.collect()

    return chunks


async def parse_pdf_dual_engine(
    *,
    pdf_path: Path | None = None,
    pdf_bytes: bytes | None = None,
    document_name: str = "document.pdf",
    parser_mode: ParserMode = "fast",
) -> RagParseResult:
    """Parse PDF via Fast (pymupdf4llm) or Deep (tuned Docling) with automatic fallback."""
    if parser_mode == "fast":
        chunks = await asyncio.to_thread(
            _parse_pdf_fast_pymupdf4llm_sync,
            pdf_path=pdf_path,
            pdf_bytes=pdf_bytes,
        )
        return RagParseResult(
            chunks=chunks,
            requested_mode="fast",
            engine_used="fast",
            fallback_used=False,
        )

    try:
        chunks = await asyncio.to_thread(
            _parse_pdf_deep_docling_sync,
            pdf_path=pdf_path,
            pdf_bytes=pdf_bytes,
            document_name=document_name,
        )
        return RagParseResult(
            chunks=chunks,
            requested_mode="deep",
            engine_used="deep",
            fallback_used=False,
        )
    except Exception as exc:  # noqa: BLE001
        reason = f"{type(exc).__name__}: {exc}"
        logger.warning(
            "Deep Docling parser failed; falling back automatically to fast pymupdf4llm",
            extra={
                "event": "rag_deep_parser_fallback",
                "document_name": document_name,
                "reason": reason,
            },
        )
        gc.collect()
        chunks = await asyncio.to_thread(
            _parse_pdf_fast_pymupdf4llm_sync,
            pdf_path=pdf_path,
            pdf_bytes=pdf_bytes,
        )
        return RagParseResult(
            chunks=chunks,
            requested_mode="deep",
            engine_used="fast",
            fallback_used=True,
            fallback_reason=reason,
        )
