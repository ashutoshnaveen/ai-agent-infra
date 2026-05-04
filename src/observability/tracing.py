"""Request tracing for end-to-end visibility across agent pipeline stages."""

import time
import uuid
from dataclasses import dataclass, field
from typing import Optional

import structlog

logger = structlog.get_logger(__name__)


@dataclass
class SpanRecord:
    """A single span in a request trace."""
    span_id: str
    name: str
    parent_id: Optional[str]
    start_time: float
    end_time: float = 0.0
    duration_ms: float = 0.0
    attributes: dict = field(default_factory=dict)
    status: str = "ok"
    error: Optional[str] = None


class RequestTracer:
    """Lightweight request tracing for the agent pipeline.

    Tracks timing and metadata across pipeline stages:
    retrieval → planning → tool_execution → generation → evaluation
    """

    def __init__(self):
        self._traces: dict[str, list[SpanRecord]] = {}

    def start_trace(self, trace_id: Optional[str] = None) -> str:
        """Start a new trace and return its ID."""
        tid = trace_id or str(uuid.uuid4())[:12]
        self._traces[tid] = []
        return tid

    def start_span(
        self,
        trace_id: str,
        name: str,
        parent_id: Optional[str] = None,
        attributes: Optional[dict] = None,
    ) -> str:
        """Start a new span within a trace."""
        span_id = str(uuid.uuid4())[:8]
        span = SpanRecord(
            span_id=span_id,
            name=name,
            parent_id=parent_id,
            start_time=time.monotonic(),
            attributes=attributes or {},
        )

        if trace_id in self._traces:
            self._traces[trace_id].append(span)

        return span_id

    def end_span(
        self,
        trace_id: str,
        span_id: str,
        status: str = "ok",
        error: Optional[str] = None,
        attributes: Optional[dict] = None,
    ) -> Optional[SpanRecord]:
        """End a span and calculate duration."""
        if trace_id not in self._traces:
            return None

        for span in self._traces[trace_id]:
            if span.span_id == span_id:
                span.end_time = time.monotonic()
                span.duration_ms = (span.end_time - span.start_time) * 1000
                span.status = status
                span.error = error
                if attributes:
                    span.attributes.update(attributes)

                logger.debug(
                    "span_complete",
                    trace_id=trace_id,
                    span=span.name,
                    duration_ms=round(span.duration_ms, 2),
                    status=status,
                )
                return span

        return None

    def get_trace(self, trace_id: str) -> dict:
        """Get the complete trace with all spans."""
        spans = self._traces.get(trace_id, [])
        total_duration = 0.0
        if spans:
            total_duration = max(
                s.duration_ms for s in spans if s.duration_ms > 0
            )

        return {
            "trace_id": trace_id,
            "total_duration_ms": round(total_duration, 2),
            "span_count": len(spans),
            "spans": [
                {
                    "span_id": s.span_id,
                    "name": s.name,
                    "parent_id": s.parent_id,
                    "duration_ms": round(s.duration_ms, 2),
                    "status": s.status,
                    "error": s.error,
                    "attributes": s.attributes,
                }
                for s in spans
            ],
        }

    def cleanup_old_traces(self, max_traces: int = 1000) -> int:
        """Remove oldest traces if over capacity."""
        if len(self._traces) <= max_traces:
            return 0
        to_remove = len(self._traces) - max_traces
        keys = list(self._traces.keys())[:to_remove]
        for key in keys:
            del self._traces[key]
        return to_remove
