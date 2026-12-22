"""Fail-open Stage 1 news filter: Watchlist -> SEBI Reg 30 noise -> FastEmbed dedup -> Router.

Strictly NEVER uses sentiment-polarity models as a filtering gate.
"""

from __future__ import annotations

import asyncio
import hashlib
import math
import re
from datetime import UTC, datetime, timedelta
from typing import Any, Literal, Protocol

from pydantic import BaseModel, Field
from semantic_router import IndexedRouter, Route
from semantic_router.encoders import DenseEncoder, FastEmbedEncoder
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.shared.db.models import NewsEvent, NewsVector
from backend.shared.news_ai.scrapers import RawNewsItem

Stage1Status = Literal[
    "FILTERED_NON_WATCHLIST",
    "BLOCKED_REG30_NOISE",
    "DEDUPED_COSINE",
    "DROPPED_ROUTINE_ROUTER",
    "PASSED_ROUTER",
    "PASSED_FAIL_OPEN",
]

DEFAULT_FASTEMBED_MODEL = "BAAI/bge-small-en-v1.5"
EMBEDDING_DIM = 384

# Deterministic SEBI Reg 30 routine noise blocklist (zero polarity filtering).
SEBI_REG30_NOISE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bclosure\s+of\s+trading\s+window\b", re.IGNORECASE),
    re.compile(r"\btrading\s+window\s+closure\b", re.IGNORECASE),
    re.compile(r"\breg(?:ulation)?\.?\s*74\s*\(\s*5\s*\)", re.IGNORECASE),
    re.compile(r"\bloss\s+of\s+share\s+certificate", re.IGNORECASE),
    re.compile(r"\bduplicate\s+share\s+certificate", re.IGNORECASE),
    re.compile(r"\breg(?:ulation)?\.?\s*39\s*\(\s*3\s*\)", re.IGNORECASE),
    re.compile(r"\bnewspaper\s+(?:publication|advertisement|clipping)\b", re.IGNORECASE),
    re.compile(r"\b(?:iepf|unclaimed\s+dividend)\s+(?:transfer|notice)\b", re.IGNORECASE),
    re.compile(r"\bdispatch\s+of\s+(?:agm|annual\s+report)\s+notice\b", re.IGNORECASE),
)

_STOPWORDS = frozenset(
    {
        "the",
        "a",
        "an",
        "and",
        "or",
        "of",
        "for",
        "to",
        "in",
        "on",
        "at",
        "by",
        "from",
        "with",
        "under",
        "its",
        "is",
        "are",
        "was",
        "were",
    }
)


class TextEmbedder(Protocol):
    """Protocol for 384-dim sentence embeddings."""

    def embed_texts(self, texts: list[str]) -> list[list[float]]: ...


_SYNONYM_MAP: dict[str, str] = {
    "wins": "awarded",
    "bags": "awarded",
    "secures": "awarded",
    "contract": "order",
    "contracts": "order",
    "orders": "order",
    "crores": "crore",
}


class DeterministicMockEmbedder:
    """Offline signed feature-hashing embedder producing L2-normalized 384d vectors."""

    def __init__(self, dim: int = EMBEDDING_DIM) -> None:
        self.dim = dim

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        normalized = text.lower().replace("l&t", "larsen toubro").replace("&", " and ")
        raw_tokens = re.findall(r"[a-z0-9]+", normalized)
        tokens = [
            _SYNONYM_MAP.get(tok, tok)
            for tok in raw_tokens
            if tok not in _STOPWORDS
        ]
        # Deduplicate while preserving order so rephrased sentences retain high overlap.
        return list(dict.fromkeys(tokens))

    def embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        features = self._tokenize(text)
        if not features:
            vec[0] = 1.0
            return vec

        for feat in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "big") % self.dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            weight = 1.5 if feat.isdigit() else 1.0
            vec[idx] += sign * weight

        norm = math.sqrt(sum(v * v for v in vec))
        if norm == 0.0:
            vec[0] = 1.0
            return vec
        return [v / norm for v in vec]

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_one(text) for text in texts]


class FastEmbedTextEmbedder:
    """Lazy-loaded FastEmbed (BAAI/bge-small-en-v1.5) 384d embedder."""

    def __init__(self, model_name: str = DEFAULT_FASTEMBED_MODEL) -> None:
        self.model_name = model_name
        self._model: Any | None = None

    def _get_model(self) -> Any:
        if self._model is None:
            from fastembed import TextEmbedding

            self._model = TextEmbedding(model_name=self.model_name)
        return self._model

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        model = self._get_model()
        return [vec.tolist() for vec in model.embed(texts)]


class _MockSemanticDenseEncoder(DenseEncoder):
    """DenseEncoder adapter so semantic_router.IndexedRouter works identically offline."""

    name: str = "deterministic-bge-small-mock"
    type: str = "mock"
    embedder: Any = Field(default_factory=DeterministicMockEmbedder)

    def __call__(self, docs: list[Any]) -> list[list[float]]:
        return self.embedder.embed_texts([str(d) for d in docs])


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """Compute cosine similarity between two equal-length vectors."""
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b, strict=True))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def match_reg30_noise(title: str, summary_text: str = "") -> str | None:
    """Return matched SEBI Reg 30 routine noise pattern label if item is administrative noise."""
    combined = f"{title} {summary_text}"
    for pattern in SEBI_REG30_NOISE_PATTERNS:
        if pattern.search(combined):
            return pattern.pattern
    return None


def _build_news_routes() -> list[Route]:
    return [
        Route(
            name="material_catalyst",
            utterances=[
                "company wins mega EPC contract order crore revenue guidance",
                "quarterly Q1 Q2 Q3 Q4 financial results net profit EBITDA surge",
                "RBI SEBI USFDA imposes penalty warning regulatory compliance order",
                "board approves acquisition merger demerger buyback capex expansion",
                "promoter stake sale pledge release resignation CEO CFO",
            ],
            confidence_threshold=0.35,
        ),
        Route(
            name="routine_admin",
            utterances=[
                "postal ballot e-voting scrutinizer report voting results compliance",
                "corrigendum to annual general meeting AGM book closure notice",
                "change in registered office address of registrar share transfer agent RTA",
            ],
            confidence_threshold=0.72,
        ),
    ]


class Stage1FilterResult(BaseModel):
    """Detailed audit outcome of Stage 1 filtering for a single news item."""

    item: RawNewsItem
    status: Stage1Status
    matched_symbol: str | None = None
    reason: str
    max_cosine_similarity: float | None = None
    duplicate_of_external_id: str | None = None
    router_route: str | None = None
    router_confidence: float | None = None
    embedding: list[float] | None = None

    @property
    def should_call_llm(self) -> bool:
        return self.status in {"PASSED_ROUTER", "PASSED_FAIL_OPEN"}


class Stage1FilterPipeline:
    """Four-stage fail-open news triage without any sentiment polarity gate."""

    def __init__(
        self,
        *,
        use_mock_ai: bool = True,
        dedup_cosine_threshold: float = 0.85,
        embedder: TextEmbedder | None = None,
    ) -> None:
        self.use_mock_ai = use_mock_ai
        self.dedup_cosine_threshold = dedup_cosine_threshold
        self.embedder: TextEmbedder = embedder or (
            DeterministicMockEmbedder() if use_mock_ai else FastEmbedTextEmbedder()
        )
        self._router: IndexedRouter | None = None
        self._memory_vectors: list[tuple[str, str | None, datetime, list[float]]] = []

    def _get_router(self) -> IndexedRouter:
        if self._router is None:
            encoder: DenseEncoder = (
                _MockSemanticDenseEncoder(embedder=self.embedder)
                if self.use_mock_ai
                else FastEmbedEncoder(name=DEFAULT_FASTEMBED_MODEL)
            )
            self._router = IndexedRouter(
                encoder=encoder,
                routes=_build_news_routes(),
                top_k=2,
                aggregation="max",
            )
        return self._router

    async def _find_max_similarity(
        self,
        *,
        embedding: list[float],
        symbol: str | None,
        session: AsyncSession | None,
        lookback_days: int = 7,
    ) -> tuple[float, str | None]:
        max_sim = 0.0
        dup_id: str | None = None
        cutoff = datetime.now(UTC) - timedelta(days=lookback_days)

        # 1. Check in-memory recent vectors (handles intra-batch & offline mode).
        for ext_id, vec_sym, created_at, vec in self._memory_vectors:
            if created_at < cutoff:
                continue
            if symbol and vec_sym and vec_sym != symbol:
                continue
            sim = cosine_similarity(embedding, vec)
            if sim > max_sim:
                max_sim = sim
                dup_id = ext_id

        # 2. Check persisted 7-day TimescaleDB news_vectors hypertable when DB is active.
        if session is not None:
            distance_expr = NewsVector.embedding.cosine_distance(embedding)
            stmt = (
                select(
                    (1.0 - distance_expr).label("similarity"),
                    NewsEvent.external_id,
                )
                .outerjoin(NewsEvent, NewsEvent.id == NewsVector.news_event_id)
                .where(NewsVector.created_at >= cutoff)
            )
            if symbol:
                stmt = stmt.where(NewsVector.symbol == symbol)
            stmt = stmt.order_by(distance_expr.asc()).limit(1)
            row = (await session.execute(stmt)).first()
            if row is not None and row.similarity is not None:
                db_sim = float(row.similarity)
                if db_sim > max_sim:
                    max_sim = db_sim
                    dup_id = row.external_id

        return max_sim, dup_id

    async def evaluate_item(
        self,
        item: RawNewsItem,
        *,
        watchlist_symbols: set[str],
        session: AsyncSession | None = None,
    ) -> Stage1FilterResult:
        """Execute strict Stage 1 triage order on one item."""
        # Step 1: Watchlist ticker filter
        matched_sym = item.symbol
        if matched_sym is None or matched_sym not in watchlist_symbols:
            return Stage1FilterResult(
                item=item,
                status="FILTERED_NON_WATCHLIST",
                matched_symbol=matched_sym,
                reason="Symbol missing or not in active watchlist",
            )

        # Step 2: SEBI Reg 30 routine noise blocklist
        matched_noise = match_reg30_noise(item.title, item.summary_text)
        if matched_noise is not None:
            return Stage1FilterResult(
                item=item,
                status="BLOCKED_REG30_NOISE",
                matched_symbol=matched_sym,
                reason="Matched SEBI Reg 30 routine administrative disclosure blocklist",
            )

        # Step 3: FastEmbed (bge-small 384d) semantic deduplication (cosine > 0.85 over 7 days)
        doc_text = f"{item.title} {item.summary_text}".strip()
        vectors = await asyncio.to_thread(self.embedder.embed_texts, [doc_text])
        embedding = vectors[0]

        max_sim, dup_ext_id = await self._find_max_similarity(
            embedding=embedding,
            symbol=matched_sym,
            session=session,
        )
        if max_sim > self.dedup_cosine_threshold:
            return Stage1FilterResult(
                item=item,
                status="DEDUPED_COSINE",
                matched_symbol=matched_sym,
                reason=f"Semantic duplicate (cosine={max_sim:.3f} > {self.dedup_cosine_threshold})",
                max_cosine_similarity=round(max_sim, 4),
                duplicate_of_external_id=dup_ext_id,
                embedding=embedding,
            )

        # Store non-duplicate vector in memory buffer for subsequent items in batch
        self._memory_vectors.append((item.external_id, matched_sym, datetime.now(UTC), embedding))

        # Step 4: Fail-open Semantic Router (uncertain items go straight to Qwen3 8B)
        router = self._get_router()
        choice = await asyncio.to_thread(router, doc_text)
        route_name = getattr(choice, "name", None)
        route_conf = getattr(choice, "confidence", None)

        if route_name == "routine_admin":
            return Stage1FilterResult(
                item=item,
                status="DROPPED_ROUTINE_ROUTER",
                matched_symbol=matched_sym,
                reason="Routed with high confidence to routine_admin",
                max_cosine_similarity=round(max_sim, 4),
                router_route=route_name,
                router_confidence=float(route_conf) if route_conf is not None else None,
                embedding=embedding,
            )

        if route_name == "material_catalyst":
            return Stage1FilterResult(
                item=item,
                status="PASSED_ROUTER",
                matched_symbol=matched_sym,
                reason="Matched material_catalyst route",
                max_cosine_similarity=round(max_sim, 4),
                router_route=route_name,
                router_confidence=float(route_conf) if route_conf is not None else None,
                embedding=embedding,
            )

        # Fail-open guarantee: uncertain / unmatched items proceed straight to Qwen3 8B
        return Stage1FilterResult(
            item=item,
            status="PASSED_FAIL_OPEN",
            matched_symbol=matched_sym,
            reason="Router uncertain/unmatched -> fail-open to Qwen3 8B",
            max_cosine_similarity=round(max_sim, 4),
            router_route=route_name,
            router_confidence=float(route_conf) if route_conf is not None else None,
            embedding=embedding,
        )

    async def evaluate_batch(
        self,
        items: list[RawNewsItem],
        *,
        watchlist_symbols: set[str],
        session: AsyncSession | None = None,
    ) -> list[Stage1FilterResult]:
        """Evaluate a batch sequentially so dedup state updates cleanly across items."""
        results: list[Stage1FilterResult] = []
        for item in items:
            res = await self.evaluate_item(
                item,
                watchlist_symbols=watchlist_symbols,
                session=session,
            )
            results.append(res)
        return results
