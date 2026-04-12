"""Reranker for improving retrieval quality with cross-encoder-style scoring."""

import structlog
from typing import Optional

from ..inference.ollama_client import OllamaClient
from .vectorstore import RetrievalResult

logger = structlog.get_logger(__name__)


class Reranker:
    """Rerank retrieval results using LLM-based relevance scoring.

    Uses the LLM to score query-document pairs for better relevance
    than pure embedding similarity. This is a lightweight alternative
    to a dedicated cross-encoder model.
    """

    RERANK_PROMPT = (
        "Rate the relevance of this document to the query on a scale of 0-10.\n"
        "Only respond with a single number.\n\n"
        "Query: {query}\n"
        "Document: {document}\n\n"
        "Relevance score (0-10):"
    )

    def __init__(
        self,
        client: OllamaClient,
        top_k: int = 3,
        score_threshold: float = 3.0,
    ):
        self._client = client
        self._top_k = top_k
        self._score_threshold = score_threshold
        self._stats = {"rerank_calls": 0, "documents_filtered": 0}

    async def rerank(
        self,
        query: str,
        results: list[RetrievalResult],
        top_k: Optional[int] = None,
    ) -> list[RetrievalResult]:
        """Rerank retrieval results using LLM relevance scoring."""
        if not results:
            return []

        k = top_k or self._top_k
        scored_results = []

        for result in results:
            prompt = self.RERANK_PROMPT.format(
                query=query,
                document=result.document.content[:500],
            )

            try:
                inference_result = await self._client.generate(
                    prompt=prompt,
                    temperature=0.1,
                    max_tokens=10,
                )
                score = self._parse_score(inference_result.text)
                scored_results.append((result, score))
            except Exception as e:
                logger.warning(
                    "rerank_scoring_error",
                    error=str(e),
                    doc_id=result.document.doc_id,
                )
                # Keep original score as fallback
                scored_results.append((result, result.score * 10))

        self._stats["rerank_calls"] += 1

        # Sort by rerank score descending
        scored_results.sort(key=lambda x: x[1], reverse=True)

        # Filter by threshold and limit to top_k
        reranked = []
        for result, score in scored_results[:k]:
            if score >= self._score_threshold:
                # Update the result score with normalized rerank score
                result.score = score / 10.0
                reranked.append(result)
            else:
                self._stats["documents_filtered"] += 1

        logger.info(
            "rerank_complete",
            input_count=len(results),
            output_count=len(reranked),
            filtered=len(results) - len(reranked),
        )
        return reranked

    @staticmethod
    def _parse_score(text: str) -> float:
        """Extract numeric score from LLM response."""
        text = text.strip()
        for token in text.split():
            try:
                score = float(token.replace(",", ""))
                return max(0.0, min(10.0, score))
            except ValueError:
                continue
        return 5.0  # default middle score if parsing fails

    @property
    def stats(self) -> dict:
        return dict(self._stats)
