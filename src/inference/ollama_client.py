"""Ollama client with async support, retry logic, and structured error handling."""

import time
import asyncio
from dataclasses import dataclass, field
from typing import Optional

import httpx
import structlog

logger = structlog.get_logger(__name__)


@dataclass
class InferenceResult:
    """Result from an inference call."""
    text: str
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    latency_ms: float = 0.0
    cached: bool = False


@dataclass
class RetryConfig:
    """Configuration for retry behavior."""
    max_retries: int = 3
    initial_delay: float = 1.0
    backoff_factor: float = 2.0
    retryable_status_codes: list = field(
        default_factory=lambda: [408, 429, 500, 502, 503, 504]
    )


class OllamaClient:
    """Client for Ollama local inference with retry and observability."""

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        model: str = "llama3.1:8b",
        temperature: float = 0.7,
        max_tokens: int = 2048,
        timeout: float = 120.0,
        retry_config: Optional[RetryConfig] = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.retry_config = retry_config or RetryConfig()
        self._client = httpx.AsyncClient(
            base_url=self.base_url,
            timeout=httpx.Timeout(self.timeout),
        )
        self._request_count = 0
        self._total_latency = 0.0

    async def generate(
        self,
        prompt: str,
        system: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> InferenceResult:
        """Generate a completion from Ollama with retry logic."""
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": temperature or self.temperature,
                "num_predict": max_tokens or self.max_tokens,
            },
        }
        if system:
            payload["system"] = system

        start_time = time.monotonic()
        response_data = await self._request_with_retry(
            "POST", "/api/generate", json=payload
        )
        latency_ms = (time.monotonic() - start_time) * 1000

        self._request_count += 1
        self._total_latency += latency_ms

        result = InferenceResult(
            text=response_data.get("response", ""),
            model=response_data.get("model", self.model),
            prompt_tokens=response_data.get("prompt_eval_count", 0),
            completion_tokens=response_data.get("eval_count", 0),
            total_tokens=(
                response_data.get("prompt_eval_count", 0)
                + response_data.get("eval_count", 0)
            ),
            latency_ms=latency_ms,
        )

        logger.info(
            "inference_complete",
            model=result.model,
            prompt_tokens=result.prompt_tokens,
            completion_tokens=result.completion_tokens,
            latency_ms=round(result.latency_ms, 2),
        )
        return result

    async def embed(self, text: str) -> list[float]:
        """Generate embeddings for a single text."""
        payload = {
            "model": self.model,
            "input": text,
        }
        response_data = await self._request_with_retry(
            "POST", "/api/embed", json=payload
        )
        embeddings = response_data.get("embeddings", [[]])
        return embeddings[0] if embeddings else []

    async def embed_batch(self, texts: list[str], batch_size: int = 32) -> list[list[float]]:
        """Generate embeddings for a batch of texts."""
        all_embeddings = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            payload = {
                "model": self.model,
                "input": batch,
            }
            response_data = await self._request_with_retry(
                "POST", "/api/embed", json=payload
            )
            embeddings = response_data.get("embeddings", [])
            all_embeddings.extend(embeddings)

            logger.debug(
                "embed_batch_progress",
                batch_index=i // batch_size,
                total_batches=(len(texts) + batch_size - 1) // batch_size,
            )
        return all_embeddings

    async def health_check(self) -> bool:
        """Check if Ollama is reachable and the model is available."""
        try:
            response = await self._client.get("/api/tags")
            if response.status_code != 200:
                return False
            data = response.json()
            available_models = [m["name"] for m in data.get("models", [])]
            model_available = any(
                self.model in m for m in available_models
            )
            if not model_available:
                logger.warning(
                    "model_not_found",
                    model=self.model,
                    available=available_models,
                )
            return model_available
        except Exception as e:
            logger.error("health_check_failed", error=str(e))
            return False

    async def _request_with_retry(
        self, method: str, path: str, **kwargs
    ) -> dict:
        """Execute HTTP request with exponential backoff retry."""
        last_exception = None
        delay = self.retry_config.initial_delay

        for attempt in range(self.retry_config.max_retries + 1):
            try:
                response = await self._client.request(method, path, **kwargs)

                if response.status_code == 200:
                    return response.json()

                if (
                    response.status_code
                    in self.retry_config.retryable_status_codes
                ):
                    logger.warning(
                        "retryable_error",
                        status_code=response.status_code,
                        attempt=attempt + 1,
                        max_retries=self.retry_config.max_retries,
                    )
                    last_exception = httpx.HTTPStatusError(
                        f"HTTP {response.status_code}",
                        request=response.request,
                        response=response,
                    )
                else:
                    response.raise_for_status()

            except (httpx.ConnectError, httpx.TimeoutException) as e:
                logger.warning(
                    "connection_error",
                    error=str(e),
                    attempt=attempt + 1,
                )
                last_exception = e

            if attempt < self.retry_config.max_retries:
                await asyncio.sleep(delay)
                delay *= self.retry_config.backoff_factor

        raise last_exception or RuntimeError("Request failed after retries")

    @property
    def stats(self) -> dict:
        """Return client statistics."""
        return {
            "request_count": self._request_count,
            "total_latency_ms": round(self._total_latency, 2),
            "avg_latency_ms": (
                round(self._total_latency / self._request_count, 2)
                if self._request_count > 0
                else 0
            ),
        }

    async def close(self):
        """Close the HTTP client."""
        await self._client.aclose()
