"""FastAPI middleware for request tracking, rate limiting, and logging."""

import time
import uuid
from collections import defaultdict
from typing import Callable

from fastapi import Request, Response
from starlette.middleware.base import BaseHTTPMiddleware
import structlog

logger = structlog.get_logger(__name__)


class RequestTrackingMiddleware(BaseHTTPMiddleware):
    """Track request metrics and add correlation IDs."""

    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        request_id = str(uuid.uuid4())[:8]
        start_time = time.monotonic()

        # Inject request_id into state
        request.state.request_id = request_id

        logger.info(
            "request_started",
            request_id=request_id,
            method=request.method,
            path=request.url.path,
        )

        try:
            response = await call_next(request)
            latency_ms = (time.monotonic() - start_time) * 1000

            response.headers["X-Request-ID"] = request_id
            response.headers["X-Response-Time-Ms"] = str(round(latency_ms, 2))

            logger.info(
                "request_completed",
                request_id=request_id,
                status_code=response.status_code,
                latency_ms=round(latency_ms, 2),
            )
            return response

        except Exception as e:
            latency_ms = (time.monotonic() - start_time) * 1000
            logger.error(
                "request_error",
                request_id=request_id,
                error=str(e),
                latency_ms=round(latency_ms, 2),
            )
            raise


class RateLimiter:
    """Simple in-memory rate limiter using sliding window."""

    def __init__(self, max_requests: int = 60, window_seconds: float = 60.0):
        self._max_requests = max_requests
        self._window = window_seconds
        self._requests: dict[str, list[float]] = defaultdict(list)

    def is_allowed(self, client_id: str) -> bool:
        """Check if a request from this client is allowed."""
        now = time.time()
        window_start = now - self._window

        # Clean old entries
        self._requests[client_id] = [
            t for t in self._requests[client_id] if t > window_start
        ]

        if len(self._requests[client_id]) >= self._max_requests:
            return False

        self._requests[client_id].append(now)
        return True

    def get_remaining(self, client_id: str) -> int:
        """Get remaining requests in the current window."""
        now = time.time()
        window_start = now - self._window
        recent = [
            t for t in self._requests[client_id] if t > window_start
        ]
        return max(0, self._max_requests - len(recent))
