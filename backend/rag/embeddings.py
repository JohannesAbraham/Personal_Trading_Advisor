"""Ollama /api/embed client (qwen3-embedding:0.6b, 512d MRL) with offline mock support."""

from __future__ import annotations

import asyncio
import gc
import hashlib
import logging
import math
import re
from typing import Any

import httpx

from backend.shared.config import get_settings

logger = logging.getLogger(__name__)

EMBEDDING_DIM = 512
EMBED_BATCH_SIZE = 4
EMBED_MAX_RETRIES = 8
EMBED_RETRY_DELAY_SECONDS = 5.0
EMBED_MAX_BACKOFF_SECONDS = 60.0
_EMBED_BACKOFF_SCHEDULE: tuple[float, ...] = (5.0, 10.0, 20.0, 30.0, 60.0)
EMBED_HTTP_TIMEOUT = httpx.Timeout(connect=10.0, read=300.0, write=30.0, pool=10.0)
DEFAULT_QUERY_INSTRUCTION = (
    "Instruct: Given an Indian equity corporate fundamental research query, "
    "retrieve relevant annual report, auditor note, or concall passages.\nQuery: "
)


def tokenize_for_rag(text_val: str) -> list[str]:
    """Normalize text tokens for hybrid lexical + mock vector similarity."""
    cleaned = text_val.lower().replace("&", " and ")
    return [tok for tok in re.findall(r"[a-z0-9]+", cleaned) if len(tok) >= 2]


def cosine_512(a: list[float], b: list[float]) -> float:
    """Compute cosine similarity between two fixed-length embeddings."""
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na > 0 and nb > 0 else 0.0


class MockQwen512Embedder:
    """Offline deterministic 512-dim MRL mock embedder preserving lexical/semantic overlap."""

    def __init__(self, dim: int = EMBEDDING_DIM) -> None:
        self.dim = dim

    def embed_one(self, text_val: str) -> list[float]:
        vec = [0.0] * self.dim
        tokens = tokenize_for_rag(text_val)
        if not tokens:
            vec[0] = 1.0
            return vec
        for tok in dict.fromkeys(tokens):
            digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "big") % self.dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx] += sign
        norm = math.sqrt(sum(v * v for v in vec))
        if norm == 0.0:
            vec[0] = 1.0
            return vec
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_one(t) for t in texts]

    def embed_query(self, query: str) -> list[float]:
        return self.embed_one(f"{DEFAULT_QUERY_INSTRUCTION}{query}")


def project_and_normalize_embedding(
    raw_vec: list[float],
    *,
    target_dim: int = EMBEDDING_DIM,
) -> list[float]:
    """Slice Matryoshka (MRL) embedding to target_dim (512d) and L2-normalize."""
    if len(raw_vec) < target_dim:
        raise ValueError(
            f"Ollama embedding length {len(raw_vec)} is smaller than target_dim={target_dim}"
        )
    sliced = [float(x) for x in raw_vec[:target_dim]]
    norm = math.sqrt(sum(x * x for x in sliced))
    if norm <= 0.0:
        sliced[0] = 1.0
        return sliced
    return [x / norm for x in sliced]


def _compute_embed_backoff(attempt: int, base_delay_seconds: float) -> float:
    """Return capped backoff progression (default 5s, 10s, 20s, 30s, 60s...)."""
    idx = max(0, attempt - 1)
    base_step = _EMBED_BACKOFF_SCHEDULE[min(idx, len(_EMBED_BACKOFF_SCHEDULE) - 1)]
    scale = max(0.0, float(base_delay_seconds)) / EMBED_RETRY_DELAY_SECONDS
    return min(EMBED_MAX_BACKOFF_SECONDS, base_step * scale)


async def _wait_for_ollama_tags(
    base_url: str,
    *,
    http_client: httpx.AsyncClient | None = None,
    poll_interval_seconds: float = 2.0,
    max_polls: int = 10,
) -> bool:
    """Poll GET /api/tags after connection errors until Ollama responds 200 OK."""
    tags_url = f"{base_url}/api/tags"
    for poll in range(1, max_polls + 1):
        try:
            if http_client is not None:
                resp = await http_client.get(
                    tags_url,
                    timeout=5.0,
                    headers={"Connection": "close"},
                )
            else:
                transport = httpx.AsyncHTTPTransport(retries=2)
                async with httpx.AsyncClient(
                    timeout=5.0,
                    transport=transport,
                    headers={"Connection": "close"},
                ) as client:
                    resp = await client.get(tags_url)
            if resp.status_code == 200:
                return True
        except httpx.HTTPError:
            pass
        if poll < max_polls:
            await asyncio.sleep(poll_interval_seconds)
    return False


async def embed_texts(
    texts: list[str],
    *,
    ollama_base_url: str | None = None,
    model_name: str | None = None,
    is_query: bool = False,
    use_mock_ai: bool | None = None,
    embedding_dim: int = EMBEDDING_DIM,
    batch_size: int = EMBED_BATCH_SIZE,
    timeout: httpx.Timeout | float | None = None,
    max_retries: int = EMBED_MAX_RETRIES,
    retry_delay_seconds: float = EMBED_RETRY_DELAY_SECONDS,
    http_client: httpx.AsyncClient | None = None,
) -> list[list[float]]:
    """Embed texts in batches of <=4 via Ollama /api/embed with resilient self-healing retries.

    Used identically by both Annual Report ingestion and Hybrid RAG query search.
    """
    if not texts:
        return []

    cfg = None
    if ollama_base_url is None or model_name is None or use_mock_ai is None:
        cfg = get_settings()

    resolved_base_url = (
        ollama_base_url if ollama_base_url is not None else cfg.ollama_base_url  # type: ignore[union-attr]
    ).rstrip("/")
    resolved_model = (
        model_name if model_name is not None else cfg.ollama_embedding_model  # type: ignore[union-attr]
    )
    resolved_mock = use_mock_ai if use_mock_ai is not None else cfg.use_mock_ai  # type: ignore[union-attr]

    if resolved_mock:
        mock_emb = MockQwen512Embedder(dim=embedding_dim)
        if is_query:
            return await asyncio.to_thread(lambda: [mock_emb.embed_query(t) for t in texts])
        return await asyncio.to_thread(mock_emb.embed_documents, texts)

    prepared = [f"{DEFAULT_QUERY_INSTRUCTION}{t}" for t in texts] if is_query else list(texts)
    step = max(1, min(EMBED_BATCH_SIZE, batch_size))
    resolved_timeout = timeout if timeout is not None else EMBED_HTTP_TIMEOUT
    attempts_limit = max(1, max_retries)
    all_vectors: list[list[float]] = []

    for idx in range(0, len(prepared), step):
        batch = prepared[idx : idx + step]
        payload = {"model": resolved_model, "input": batch}

        data: dict[str, Any] | None = None
        last_exc: Exception | None = None
        for attempt in range(1, attempts_limit + 1):
            try:
                if http_client is not None:
                    resp = await http_client.post(
                        f"{resolved_base_url}/api/embed",
                        json=payload,
                        timeout=resolved_timeout,
                        headers={"Connection": "close"},
                    )
                    resp.raise_for_status()
                    data = resp.json()
                else:
                    transport = httpx.AsyncHTTPTransport(retries=2)
                    async with httpx.AsyncClient(
                        timeout=resolved_timeout,
                        transport=transport,
                        headers={"Connection": "close"},
                    ) as client:
                        resp = await client.post(f"{resolved_base_url}/api/embed", json=payload)
                        resp.raise_for_status()
                        data = resp.json()
                break
            except (
                httpx.ConnectError,
                httpx.RemoteProtocolError,
                httpx.ReadTimeout,
                httpx.TimeoutException,
                httpx.HTTPStatusError,
            ) as exc:
                if isinstance(exc, httpx.HTTPStatusError):
                    status_code = exc.response.status_code if exc.response is not None else 0
                    if status_code < 500:
                        raise
                last_exc = exc
                logger.warning(
                    "Ollama /api/embed %s on attempt %d/%d (model=%s, batch_len=%d)",
                    type(exc).__name__,
                    attempt,
                    attempts_limit,
                    resolved_model,
                    len(batch),
                    extra={
                        "event": "rag_embed_retry",
                        "attempt": attempt,
                        "max_attempts": attempts_limit,
                        "model": resolved_model,
                        "batch_len": len(batch),
                        "error_type": type(exc).__name__,
                    },
                )
                if attempt < attempts_limit:
                    backoff = _compute_embed_backoff(attempt, retry_delay_seconds)
                    await asyncio.sleep(backoff)
                    if isinstance(exc, (httpx.ConnectError, httpx.RemoteProtocolError)):
                        await _wait_for_ollama_tags(
                            resolved_base_url,
                            http_client=http_client,
                            poll_interval_seconds=min(2.0, max(0.0, backoff))
                            if retry_delay_seconds > 0
                            else 0.0,
                        )

        if data is None:
            assert last_exc is not None
            raise last_exc

        raw_embeddings = data.get("embeddings")
        if not isinstance(raw_embeddings, list) or len(raw_embeddings) != len(batch):
            raise ValueError(
                f"Unexpected Ollama /api/embed response shape for model={resolved_model}"
            )
        all_vectors.extend(
            project_and_normalize_embedding(vec, target_dim=embedding_dim)
            for vec in raw_embeddings
        )
        if len(prepared) > step:
            gc.collect()

    return all_vectors
