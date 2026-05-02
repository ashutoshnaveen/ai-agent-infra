"""Feedback collection and signal processing for continuous improvement."""

import json
import os
import time
from dataclasses import dataclass, field, asdict
from enum import Enum
from pathlib import Path
from typing import Optional

import structlog

logger = structlog.get_logger(__name__)


class FeedbackType(Enum):
    THUMBS_UP = "thumbs_up"
    THUMBS_DOWN = "thumbs_down"
    RATING = "rating"
    CORRECTION = "correction"
    FLAG = "flag"


class SignalSource(Enum):
    USER_EXPLICIT = "user_explicit"
    TOOL_OUTCOME = "tool_outcome"
    EVALUATION = "evaluation"
    LATENCY = "latency"
    RETRIEVAL = "retrieval"


@dataclass
class FeedbackSignal:
    """A structured feedback signal from any source."""
    query_id: str
    signal_type: FeedbackType
    source: SignalSource
    value: float  # Normalized 0-1
    raw_value: str = ""
    metadata: dict = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)


class FeedbackCollector:
    """Collect, store, and analyze feedback signals.

    Aggregates feedback from multiple sources:
    - User explicit feedback (thumbs up/down, ratings)
    - Tool execution outcomes (success/failure)
    - Evaluation pipeline scores
    - Latency observations
    - Retrieval quality signals
    """

    def __init__(
        self,
        store_path: str = "./data/feedback",
        batch_size: int = 50,
        flush_interval: float = 300.0,
    ):
        self._store_path = Path(store_path)
        self._store_path.mkdir(parents=True, exist_ok=True)
        self._batch_size = batch_size
        self._flush_interval = flush_interval
        self._buffer: list[FeedbackSignal] = []
        self._last_flush = time.time()
        self._stats = {
            "total_signals": 0,
            "signals_by_type": {},
            "signals_by_source": {},
        }

    def record(self, signal: FeedbackSignal) -> None:
        """Record a feedback signal."""
        self._buffer.append(signal)
        self._stats["total_signals"] += 1

        type_key = signal.signal_type.value
        self._stats["signals_by_type"][type_key] = (
            self._stats["signals_by_type"].get(type_key, 0) + 1
        )

        source_key = signal.source.value
        self._stats["signals_by_source"][source_key] = (
            self._stats["signals_by_source"].get(source_key, 0) + 1
        )

        # Auto-flush if buffer is full or interval elapsed
        if (
            len(self._buffer) >= self._batch_size
            or time.time() - self._last_flush > self._flush_interval
        ):
            self.flush()

    def record_user_feedback(
        self,
        query_id: str,
        rating: Optional[int] = None,
        thumbs_up: Optional[bool] = None,
        correction: Optional[str] = None,
    ) -> None:
        """Convenience method for recording user feedback."""
        if thumbs_up is not None:
            self.record(FeedbackSignal(
                query_id=query_id,
                signal_type=FeedbackType.THUMBS_UP if thumbs_up else FeedbackType.THUMBS_DOWN,
                source=SignalSource.USER_EXPLICIT,
                value=1.0 if thumbs_up else 0.0,
            ))

        if rating is not None:
            self.record(FeedbackSignal(
                query_id=query_id,
                signal_type=FeedbackType.RATING,
                source=SignalSource.USER_EXPLICIT,
                value=max(0.0, min(1.0, rating / 5.0)),
                raw_value=str(rating),
            ))

        if correction:
            self.record(FeedbackSignal(
                query_id=query_id,
                signal_type=FeedbackType.CORRECTION,
                source=SignalSource.USER_EXPLICIT,
                value=0.0,
                raw_value=correction,
            ))

    def record_tool_outcome(
        self, query_id: str, tool_name: str, success: bool
    ) -> None:
        """Record feedback from tool execution outcome."""
        self.record(FeedbackSignal(
            query_id=query_id,
            signal_type=FeedbackType.RATING,
            source=SignalSource.TOOL_OUTCOME,
            value=1.0 if success else 0.0,
            metadata={"tool": tool_name},
        ))

    def record_evaluation_signal(
        self, query_id: str, aggregate_score: float
    ) -> None:
        """Record feedback from the evaluation pipeline."""
        self.record(FeedbackSignal(
            query_id=query_id,
            signal_type=FeedbackType.RATING,
            source=SignalSource.EVALUATION,
            value=aggregate_score,
        ))

    def flush(self) -> int:
        """Flush buffered signals to disk."""
        if not self._buffer:
            return 0

        filename = f"feedback_{int(time.time())}.jsonl"
        filepath = self._store_path / filename

        count = 0
        with open(filepath, "a") as f:
            for signal in self._buffer:
                record = {
                    "query_id": signal.query_id,
                    "signal_type": signal.signal_type.value,
                    "source": signal.source.value,
                    "value": signal.value,
                    "raw_value": signal.raw_value,
                    "metadata": signal.metadata,
                    "timestamp": signal.timestamp,
                }
                f.write(json.dumps(record) + "\n")
                count += 1

        self._buffer.clear()
        self._last_flush = time.time()

        logger.info("feedback_flushed", count=count, file=str(filepath))
        return count

    def get_query_signals(self, query_id: str) -> list[FeedbackSignal]:
        """Get all signals for a specific query (from buffer only)."""
        return [s for s in self._buffer if s.query_id == query_id]

    def get_aggregate_stats(self) -> dict:
        """Get aggregate feedback statistics."""
        return {
            **self._stats,
            "buffer_size": len(self._buffer),
            "store_path": str(self._store_path),
        }

    def close(self) -> None:
        """Flush remaining signals and close."""
        self.flush()
