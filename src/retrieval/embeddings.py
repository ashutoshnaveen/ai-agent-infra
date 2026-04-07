"""Embedding generation using Ollama with caching and batch support."""

import hashlib
import time
from typing import Optional

import structlog

from ..inference.ollama_client import OllamaClient
from .ingestion import Document

logger = structlog.get_logger(__name__)


class EmbeddingGenerator:
    """Generate embeddings using Ollama with optional caching."""

    def __init__(
        self,
        client: OllamaClient,
        batch_size: int = 32,
        cache_enabled: bool = True,
    ):
        self._client = client
        self._batch_size = batch_size
        self._cache_enabled = cache_enabled
        self._cache: dict[str, list[float]] = {}
        self._stats = {"cache_hits": 0, "cache_misses": 0, "total_embedded": 0}

    async def embed_documents(
        self, documents: list[Document]
    ) -> list[tuple[Document, list[float]]]:
        """Generate embeddings for a list of documents."""
        results = []
        texts_to_embed = []
        doc_indices = []

        for i, doc in enumerate(documents):
            cache_key = self._cache_key(doc.content)
            if self._cache_enabled and cache_key in self._cache:
                results.append((doc, self._cache[cache_key]))
                self._stats["cache_hits"] += 1
            else:
                texts_to_embed.append(doc.content)
                doc_indices.append(i)
                self._stats["cache_misses"] += 1

        if texts_to_embed:
            start_time = time.monotonic()
            embeddings = await self._client.embed_batch(
                texts_to_embed, batch_size=self._batch_size
            )
            elapsed = (time.monotonic() - start_time) * 1000

            for j, embedding in enumerate(embeddings):
                doc_idx = doc_indices[j]
                doc = documents[doc_idx]

                if self._cache_enabled:
                    cache_key = self._cache_key(doc.content)
                    self._cache[cache_key] = embedding

                results.append((doc, embedding))

            self._stats["total_embedded"] += len(texts_to_embed)
            logger.info(
                "batch_embedding_complete",
                count=len(texts_to_embed),
                latency_ms=round(elapsed, 2),
                cache_hits=self._stats["cache_hits"],
            )

        # Sort results back to original document order
        doc_id_order = {doc.doc_id: i for i, doc in enumerate(documents)}
        results.sort(key=lambda x: doc_id_order.get(x[0].doc_id, 0))

        return results

    async def embed_query(self, query: str) -> list[float]:
        """Generate embedding for a single query string."""
        cache_key = self._cache_key(query)
        if self._cache_enabled and cache_key in self._cache:
            self._stats["cache_hits"] += 1
            return self._cache[cache_key]

        embedding = await self._client.embed(query)

        if self._cache_enabled:
            self._cache[cache_key] = embedding

        self._stats["cache_misses"] += 1
        self._stats["total_embedded"] += 1
        return embedding

    def clear_cache(self):
        """Clear the embedding cache."""
        self._cache.clear()
        logger.info("embedding_cache_cleared")

    @staticmethod
    def _cache_key(text: str) -> str:
        return hashlib.sha256(text.encode()).hexdigest()[:32]

    @property
    def stats(self) -> dict:
        return {
            **self._stats,
            "cache_size": len(self._cache),
        }
