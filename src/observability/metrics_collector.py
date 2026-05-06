"""Prometheus metrics collection for monitoring agent performance."""

from prometheus_client import (
    Counter,
    Histogram,
    Gauge,
    Info,
    generate_latest,
    CONTENT_TYPE_LATEST,
)
import structlog

logger = structlog.get_logger(__name__)


class MetricsCollector:
    """Collect and expose Prometheus metrics for the agent system."""

    def __init__(self, namespace: str = "ai_agent"):
        self._namespace = namespace

        # Request metrics
        self.requests_total = Counter(
            f"{namespace}_requests_total",
            "Total number of agent queries",
            ["endpoint", "status"],
        )

        self.request_duration = Histogram(
            f"{namespace}_request_duration_seconds",
            "Request duration in seconds",
            ["endpoint"],
            buckets=[0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0, 60.0],
        )

        # Inference metrics
        self.inference_duration = Histogram(
            f"{namespace}_inference_duration_seconds",
            "LLM inference duration",
            ["model", "operation"],
            buckets=[0.5, 1.0, 2.0, 5.0, 10.0, 30.0],
        )

        self.tokens_processed = Counter(
            f"{namespace}_tokens_total",
            "Total tokens processed",
            ["type"],  # prompt, completion
        )

        # Retrieval metrics
        self.retrieval_results = Histogram(
            f"{namespace}_retrieval_results_count",
            "Number of retrieval results returned",
            buckets=[0, 1, 2, 3, 5, 10],
        )

        self.retrieval_duration = Histogram(
            f"{namespace}_retrieval_duration_seconds",
            "Retrieval pipeline duration",
            buckets=[0.05, 0.1, 0.25, 0.5, 1.0],
        )

        # Tool metrics
        self.tool_calls = Counter(
            f"{namespace}_tool_calls_total",
            "Total tool executions",
            ["tool_name", "status"],
        )

        # Evaluation metrics
        self.eval_scores = Histogram(
            f"{namespace}_eval_score",
            "Evaluation aggregate scores",
            ["metric_type"],
            buckets=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
        )

        # System metrics
        self.active_sessions = Gauge(
            f"{namespace}_active_sessions",
            "Number of active sessions",
        )

        self.vectorstore_documents = Gauge(
            f"{namespace}_vectorstore_documents",
            "Number of documents in vector store",
        )

    def record_request(
        self, endpoint: str, status: str, duration_s: float
    ) -> None:
        """Record an API request."""
        self.requests_total.labels(
            endpoint=endpoint, status=status
        ).inc()
        self.request_duration.labels(endpoint=endpoint).observe(duration_s)

    def record_inference(
        self,
        model: str,
        operation: str,
        duration_s: float,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
    ) -> None:
        """Record an inference call."""
        self.inference_duration.labels(
            model=model, operation=operation
        ).observe(duration_s)

        if prompt_tokens:
            self.tokens_processed.labels(type="prompt").inc(prompt_tokens)
        if completion_tokens:
            self.tokens_processed.labels(type="completion").inc(
                completion_tokens
            )

    def record_tool_call(
        self, tool_name: str, success: bool
    ) -> None:
        """Record a tool execution."""
        status = "success" if success else "failure"
        self.tool_calls.labels(
            tool_name=tool_name, status=status
        ).inc()

    def record_eval_score(
        self, metric_type: str, score: float
    ) -> None:
        """Record an evaluation score."""
        self.eval_scores.labels(metric_type=metric_type).observe(score)

    def get_metrics(self) -> bytes:
        """Generate Prometheus metrics output."""
        return generate_latest()

    @property
    def content_type(self) -> str:
        return CONTENT_TYPE_LATEST
