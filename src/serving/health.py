"""Health check endpoints for monitoring system components."""

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

import structlog

from ..inference.ollama_client import OllamaClient
from ..retrieval.vectorstore import VectorStore

logger = structlog.get_logger(__name__)


class ComponentStatus(Enum):
    HEALTHY = "healthy"
    DEGRADED = "degraded"
    UNHEALTHY = "unhealthy"


@dataclass
class ComponentHealth:
    """Health status of a single component."""
    name: str
    status: ComponentStatus
    latency_ms: float = 0.0
    details: dict = field(default_factory=dict)
    last_check: float = field(default_factory=time.time)


class HealthChecker:
    """Check health of all system components."""

    def __init__(
        self,
        ollama_client: OllamaClient,
        vectorstore: VectorStore,
    ):
        self._ollama = ollama_client
        self._vectorstore = vectorstore
        self._start_time = time.time()

    async def check_all(self) -> dict:
        """Run health checks on all components."""
        components = []

        # Check Ollama
        ollama_health = await self._check_ollama()
        components.append(ollama_health)

        # Check VectorStore
        vector_health = self._check_vectorstore()
        components.append(vector_health)

        # Determine overall status
        statuses = [c.status for c in components]
        if all(s == ComponentStatus.HEALTHY for s in statuses):
            overall = ComponentStatus.HEALTHY
        elif any(s == ComponentStatus.UNHEALTHY for s in statuses):
            overall = ComponentStatus.UNHEALTHY
        else:
            overall = ComponentStatus.DEGRADED

        return {
            "status": overall.value,
            "uptime_seconds": round(time.time() - self._start_time, 1),
            "components": {
                c.name: {
                    "status": c.status.value,
                    "latency_ms": round(c.latency_ms, 2),
                    "details": c.details,
                }
                for c in components
            },
        }

    async def _check_ollama(self) -> ComponentHealth:
        """Check Ollama connectivity and model availability."""
        start = time.monotonic()
        try:
            is_healthy = await self._ollama.health_check()
            latency = (time.monotonic() - start) * 1000
            return ComponentHealth(
                name="ollama",
                status=ComponentStatus.HEALTHY if is_healthy else ComponentStatus.DEGRADED,
                latency_ms=latency,
                details={"model": self._ollama.model},
            )
        except Exception as e:
            latency = (time.monotonic() - start) * 1000
            return ComponentHealth(
                name="ollama",
                status=ComponentStatus.UNHEALTHY,
                latency_ms=latency,
                details={"error": str(e)},
            )

    def _check_vectorstore(self) -> ComponentHealth:
        """Check vector store connectivity."""
        start = time.monotonic()
        try:
            stats = self._vectorstore.get_collection_stats()
            latency = (time.monotonic() - start) * 1000
            return ComponentHealth(
                name="vectorstore",
                status=ComponentStatus.HEALTHY,
                latency_ms=latency,
                details=stats,
            )
        except Exception as e:
            latency = (time.monotonic() - start) * 1000
            return ComponentHealth(
                name="vectorstore",
                status=ComponentStatus.UNHEALTHY,
                latency_ms=latency,
                details={"error": str(e)},
            )

    async def readiness_check(self) -> bool:
        """Quick readiness check — is the system ready to serve?"""
        try:
            return await self._ollama.health_check()
        except Exception:
            return False
