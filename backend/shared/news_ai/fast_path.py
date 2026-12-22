"""Fast-path intraday PDF extractor using PyMuPDF4LLM with RapidOCR scanned fallback."""

from __future__ import annotations

import asyncio
import logging
from typing import Any

import httpx
import numpy as np
import pymupdf
import pymupdf4llm

from backend.shared.news_ai.scrapers import DEFAULT_BROWSER_HEADERS, RawNewsItem

logger = logging.getLogger(__name__)

_MIN_CHARS_PER_PAGE_BEFORE_OCR = 60
_MAX_PDF_DOWNLOAD_BYTES = 15 * 1024 * 1024
_rapid_ocr_instance: Any | None = None


def _get_rapid_ocr() -> Any:
    global _rapid_ocr_instance
    if _rapid_ocr_instance is None:
        from rapidocr_onnxruntime import RapidOCR

        _rapid_ocr_instance = RapidOCR()
    return _rapid_ocr_instance


def _ocr_page_image(page: pymupdf.Page, ocr_engine: Any) -> str:
    pix = page.get_pixmap(dpi=180)
    img_array = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
    if pix.n == 4:
        # Drop alpha channel for RapidOCR/OpenCV compatibility
        img_array = img_array[:, :, :3]
    result, _ = ocr_engine(img_array)
    if not result:
        return ""
    lines = [str(row[1]).strip() for row in result if len(row) >= 2 and str(row[1]).strip()]
    return "\n".join(lines)


def extract_pdf_markdown_sync(
    pdf_bytes: bytes,
    *,
    max_pages: int = 10,
    ocr_engine: Any | None = None,
) -> tuple[str, str]:
    """Extract Markdown from a 1-10 page filing PDF via PyMuPDF4LLM (+ RapidOCR fallback)."""
    if not pdf_bytes:
        return "", "empty"

    doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    try:
        page_count = min(len(doc), max(1, max_pages))
        pages = list(range(page_count))
        md_text = str(pymupdf4llm.to_markdown(doc, pages=pages)).strip()

        non_ws_len = len("".join(md_text.split()))
        if non_ws_len >= _MIN_CHARS_PER_PAGE_BEFORE_OCR * page_count:
            return md_text, "pymupdf4llm"

        # Scanned/image-only PDF -> fall back to RapidOCR page-by-page.
        engine = ocr_engine or _get_rapid_ocr()
        ocr_sections: list[str] = []
        for idx in pages:
            ocr_text = _ocr_page_image(doc[idx], engine)
            if ocr_text:
                ocr_sections.append(f"## Page {idx + 1}\n{ocr_text}")

        combined_ocr = "\n\n".join(ocr_sections).strip()
        if combined_ocr:
            return combined_ocr, "pymupdf4llm+rapidocr"
        return md_text, "pymupdf4llm"
    finally:
        doc.close()


async def extract_pdf_markdown(
    pdf_bytes: bytes,
    *,
    max_pages: int = 10,
    ocr_engine: Any | None = None,
) -> tuple[str, str]:
    """Async wrapper around PyMuPDF4LLM + RapidOCR extraction."""
    return await asyncio.to_thread(
        extract_pdf_markdown_sync,
        pdf_bytes,
        max_pages=max_pages,
        ocr_engine=ocr_engine,
    )


async def fetch_and_extract_filing_text(
    item: RawNewsItem,
    *,
    max_pages: int = 10,
    pdf_bytes_override: bytes | None = None,
) -> tuple[str, str]:
    """Download filing PDF when present and extract markdown; fall back cleanly to item text."""
    fallback_text = f"{item.title}\n\n{item.summary_text}".strip()

    if pdf_bytes_override is not None:
        extracted, method = await extract_pdf_markdown(pdf_bytes_override, max_pages=max_pages)
        return (extracted or fallback_text), method

    if not item.pdf_url:
        return fallback_text, "headline_summary"

    try:
        headers = {**DEFAULT_BROWSER_HEADERS, "Referer": item.raw_url or item.pdf_url}
        async with httpx.AsyncClient(
            headers=headers, follow_redirects=True, timeout=20.0
        ) as client:
            resp = await client.get(item.pdf_url)
            resp.raise_for_status()
            if len(resp.content) > _MAX_PDF_DOWNLOAD_BYTES:
                logger.warning("Skipping oversized fast-path PDF (%s bytes)", len(resp.content))
                return fallback_text, "headline_summary"
            extracted, method = await extract_pdf_markdown(resp.content, max_pages=max_pages)
            return (extracted or fallback_text), method
    except Exception as exc:  # noqa: BLE001
        logger.warning("PDF download/extraction failed for %s: %s", item.pdf_url, exc)
        return fallback_text, "headline_summary"
