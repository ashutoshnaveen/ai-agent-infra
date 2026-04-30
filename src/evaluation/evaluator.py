"""Response evaluator: multi-criteria quality scoring using LLM-as-judge."""

import time
from dataclasses import dataclass
from typing import Optional

import structlog

from ..inference.ollama_client import OllamaClient
from ..inference.prompt_builder import PromptBuilder
from ..inference.response_parser import ResponseParser
from .metrics import EvalMetrics, MetricResult, MetricType

logger = structlog.get_logger(__name__)


@dataclass
class EvaluationResult:
    """Complete evaluation result for an agent response."""
    query_id: str
    relevance: float = 0.0
    completeness: float = 0.0
    accuracy: float = 0.0
    clarity: float = 0.0
    latency_score: float = 0.0
    tool_efficiency: float = 0.0
    aggregate_score: float = 0.0
    reasoning: str = ""
    evaluation_latency_ms: float = 0.0

    def to_dict(self) -> dict:
        return {
            "query_id": self.query_id,
            "relevance": self.relevance,
            "completeness": self.completeness,
            "accuracy": self.accuracy,
            "clarity": self.clarity,
            "latency_score": self.latency_score,
            "tool_efficiency": self.tool_efficiency,
            "aggregate_score": self.aggregate_score,
            "reasoning": self.reasoning,
        }


class ResponseEvaluator:
    """Evaluate agent responses using LLM-as-judge and computed metrics.

    Combines:
    1. LLM-based quality scoring (relevance, completeness, accuracy, clarity)
    2. Computed metrics (latency, tool efficiency, retrieval precision)
    3. Aggregate scoring with configurable weights
    """

    def __init__(
        self,
        client: OllamaClient,
        sample_rate: float = 1.0,
    ):
        self._client = client
        self._prompt_builder = PromptBuilder()
        self._parser = ResponseParser()
        self._metrics = EvalMetrics()
        self._sample_rate = sample_rate
        self._eval_count = 0

    async def evaluate(
        self,
        query_id: str,
        query: str,
        response: str,
        context_docs: list[dict],
        tool_calls: list[dict],
        latency_ms: float,
    ) -> EvaluationResult:
        """Run full evaluation pipeline on an agent response."""
        start_time = time.monotonic()

        # Skip evaluation based on sample rate
        import random
        if random.random() > self._sample_rate:
            return EvaluationResult(query_id=query_id)

        # LLM-based quality evaluation
        context_summary = (
            f"{len(context_docs)} documents retrieved"
            if context_docs
            else "No context"
        )
        llm_scores = await self._evaluate_with_llm(
            query, response, context_summary
        )

        # Computed metrics
        latency_result = self._metrics.compute_latency_score(latency_ms)

        successful_tools = sum(1 for t in tool_calls if t.get("success"))
        tool_result = self._metrics.compute_tool_efficiency(
            tool_calls=len(tool_calls),
            successful_calls=successful_tools,
            iterations=len(tool_calls),
        )

        # Build metric results for aggregation
        all_results = [
            MetricResult(
                MetricType.RELEVANCE,
                score=llm_scores.get("relevance", 5) / 10.0,
                raw_value=llm_scores.get("relevance", 5),
            ),
            MetricResult(
                MetricType.COMPLETENESS,
                score=llm_scores.get("completeness", 5) / 10.0,
                raw_value=llm_scores.get("completeness", 5),
            ),
            MetricResult(
                MetricType.ANSWER_QUALITY,
                score=(
                    llm_scores.get("accuracy", 5)
                    + llm_scores.get("clarity", 5)
                ) / 20.0,
                raw_value=llm_scores.get("accuracy", 5),
            ),
            latency_result,
            tool_result,
        ]

        aggregate = self._metrics.compute_aggregate(all_results)

        eval_latency = (time.monotonic() - start_time) * 1000
        self._eval_count += 1

        result = EvaluationResult(
            query_id=query_id,
            relevance=llm_scores.get("relevance", 5) / 10.0,
            completeness=llm_scores.get("completeness", 5) / 10.0,
            accuracy=llm_scores.get("accuracy", 5) / 10.0,
            clarity=llm_scores.get("clarity", 5) / 10.0,
            latency_score=latency_result.score,
            tool_efficiency=tool_result.score,
            aggregate_score=aggregate["aggregate_score"],
            reasoning=llm_scores.get("reasoning", ""),
            evaluation_latency_ms=round(eval_latency, 2),
        )

        logger.info(
            "evaluation_complete",
            query_id=query_id,
            aggregate=result.aggregate_score,
            eval_latency_ms=round(eval_latency, 2),
        )

        return result

    async def _evaluate_with_llm(
        self, query: str, response: str, context_summary: str
    ) -> dict:
        """Use LLM-as-judge to score response quality."""
        prompt = self._prompt_builder.build_evaluation_prompt(
            query=query,
            response=response,
            context_summary=context_summary,
        )

        try:
            result = await self._client.generate(
                prompt=prompt,
                temperature=0.1,
                max_tokens=256,
            )
            scores = self._parser.parse_evaluation(result.text)
            return scores
        except Exception as e:
            logger.error("llm_evaluation_error", error=str(e))
            return {
                "relevance": 5, "completeness": 5,
                "accuracy": 5, "clarity": 5,
                "reasoning": f"Evaluation failed: {e}",
            }

    def get_metrics_summary(self) -> dict:
        """Get summary of evaluation metrics."""
        return {
            "total_evaluations": self._eval_count,
            "rolling_stats": self._metrics.get_rolling_stats(),
        }
