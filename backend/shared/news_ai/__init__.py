"""Free news scrapers, fail-open Stage 1 filter, PyMuPDF4LLM fast path, and Qwen3 8B."""

from backend.shared.news_ai.fast_path import extract_pdf_markdown, fetch_and_extract_filing_text
from backend.shared.news_ai.filter_pipeline import (
    DeterministicMockEmbedder,
    FastEmbedTextEmbedder,
    Stage1FilterPipeline,
    Stage1FilterResult,
    Stage1Status,
    cosine_similarity,
)
from backend.shared.news_ai.llm_client import FundamentalContext, NewsVerdict, QwenNewsScorer
from backend.shared.news_ai.scrapers import (
    BseAnnouncementsScraper,
    NseAnnouncementsScraper,
    RawNewsItem,
    RssNewsScraper,
    fetch_all_news_sources,
)
from backend.shared.news_ai.service import IngestionSummary, ingest_news_items

__all__ = [
    "BseAnnouncementsScraper",
    "DeterministicMockEmbedder",
    "FastEmbedTextEmbedder",
    "FundamentalContext",
    "IngestionSummary",
    "NewsVerdict",
    "NseAnnouncementsScraper",
    "QwenNewsScorer",
    "RawNewsItem",
    "RssNewsScraper",
    "Stage1FilterPipeline",
    "Stage1FilterResult",
    "Stage1Status",
    "cosine_similarity",
    "extract_pdf_markdown",
    "fetch_all_news_sources",
    "fetch_and_extract_filing_text",
    "ingest_news_items",
]
