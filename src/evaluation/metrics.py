"""Evaluation metrics for measuring agent response quality."""

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

import numpy as np
import structlog

logger = structlog.get_logger(__name__)


class MetricType(Enum):
    RELEVANCE = "relevance"
    COMPLETENESS = "completeness"
    LATENCY = "latency"
    TOOL_EFFICIENCY = "tool_efficiency"
    RETRIEVAL_PRECISION = "retrieval_precision"
    ANSWER_QUALITY = "answer_quality"


@dataclass
class MetricResult:
    """Result of a single metric evaluation."""
    metric_type: MetricType
    score: float  # 0.0 to 1.0 normalized
    raw_value: float
    details: dict = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)


class EvalMetrics:
    """Compute and track evaluation metrics for agent responses.

    Tracks rolling statistics across queries for monitoring
    agent quality over time.
    """

    def __init__(self, window_size: int = 100):
        self._window_size = window_size
        self._history: dict[MetricType, list[float]] = {
            mt: [] for mt in MetricType
        }

    def compute_latency_score(
        self, latency_ms: float, target_ms: float = 5000.0
    ) -> MetricResult:
        """Score response latency against a target threshold.

        Uses an inverse sigmoid to give high scores for fast responses
        and rapidly decreasing scores past the target.
        """
        # Normalize: 1.0 if instant, 0.5 at target, approaches 0 beyond
        ratio = latency_ms / target_ms
        score = 1.0 / (1.0 + ratio)
        normalized = max(0.0, min(1.0, score * 2))  # scale so target=0.5

        result = MetricResult(
            metric_type=MetricType.LATENCY,
            score=round(normalized, 4),
            raw_value=latency_ms,
            details={"target_ms": target_ms, "ratio": round(ratio, 3)},
        )
        self._record(result)
        return result

    def compute_tool_efficiency(
        self, tool_calls: int, successful_calls: int, iterations: int
    ) -> MetricResult:
        """Score how efficiently the agent used tools.

        Penalizes unnecessary tool calls and failed attempts.
        """
        if iterations == 0:
            score = 1.0  # No tools needed = efficient
        elif tool_calls == 0:
            score = 0.8  # No tools used when iterations happened
        else:
            success_rate = successful_calls / tool_calls if tool_calls > 0 else 0
            call_efficiency = min(1.0, 3.0 / tool_calls)  # Penalize >3 calls
            score = (success_rate * 0.6) + (call_efficiency * 0.4)

        result = MetricResult(
            metric_type=MetricType.TOOL_EFFICIENCY,
            score=round(score, 4),
            raw_value=tool_calls,
            details={
                "total_calls": tool_calls,
                "successful": successful_calls,
                "iterations": iterations,
            },
        )
        self._record(result)
        return result

    def compute_retrieval_precision(
        self, retrieved_count: int, relevant_count: int, used_count: int
    ) -> MetricResult:
        """Score retrieval precision based on how many retrieved docs were relevant.

        relevant_count: docs above similarity threshold
        used_count: docs actually referenced in the answer
        """
        if retrieved_count == 0:
            score = 0.0
        else:
            precision = relevant_count / retrieved_count
            usage_rate = used_count / relevant_count if relevant_count > 0 else 0
            score = (precision * 0.5) + (usage_rate * 0.5)

        result = MetricResult(
            metric_type=MetricType.RETRIEVAL_PRECISION,
            score=round(max(0.0, min(1.0, score)), 4),
            raw_value=relevant_count,
            details={
                "retrieved": retrieved_count,
                "relevant": relevant_count,
                "used": used_count,
            },
        )
        self._record(result)
        return result

    def compute_aggregate(self, results: list[MetricResult]) -> dict:
        """Compute an aggregate quality score from individual metrics."""
        if not results:
            return {"aggregate_score": 0.0, "metrics": {}}

        weights = {
            MetricType.RELEVANCE: 0.30,
            MetricType.COMPLETENESS: 0.20,
            MetricType.LATENCY: 0.15,
            MetricType.TOOL_EFFICIENCY: 0.15,
            MetricType.RETRIEVAL_PRECISION: 0.10,
            MetricType.ANSWER_QUALITY: 0.10,
        }

        weighted_sum = 0.0
        total_weight = 0.0
        metric_breakdown = {}

        for result in results:
            w = weights.get(result.metric_type, 0.1)
            weighted_sum += result.score * w
            total_weight += w
            metric_breakdown[result.metric_type.value] = {
                "score": result.score,
                "weight": w,
            }

        aggregate = weighted_sum / total_weight if total_weight > 0 else 0.0

        return {
            "aggregate_score": round(aggregate, 4),
            "metrics": metric_breakdown,
        }

    def get_rolling_stats(self) -> dict:
        """Get rolling average statistics for all metrics."""
        stats = {}
        for metric_type, values in self._history.items():
            if values:
                arr = np.array(values[-self._window_size:])
                stats[metric_type.value] = {
                    "mean": round(float(np.mean(arr)), 4),
                    "std": round(float(np.std(arr)), 4),
                    "min": round(float(np.min(arr)), 4),
                    "max": round(float(np.max(arr)), 4),
                    "count": len(arr),
                }
        return stats

    def _record(self, result: MetricResult) -> None:
        """Record a metric result in the rolling window."""
        history = self._history[result.metric_type]
        history.append(result.score)
        if len(history) > self._window_size * 2:
            self._history[result.metric_type] = history[-self._window_size:]
