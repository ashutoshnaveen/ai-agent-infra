"""Tests for the evaluation metrics and feedback collection."""

import json
import tempfile
import pytest
from pathlib import Path

from src.evaluation.metrics import EvalMetrics, MetricType, MetricResult
from src.evaluation.feedback import (
    FeedbackCollector,
    FeedbackSignal,
    FeedbackType,
    SignalSource,
)


class TestEvalMetrics:
    """Test evaluation metric computation."""

    def test_latency_score_fast(self):
        metrics = EvalMetrics()
        result = metrics.compute_latency_score(100.0, target_ms=5000.0)
        assert result.score > 0.8  # Fast response should score high

    def test_latency_score_slow(self):
        metrics = EvalMetrics()
        result = metrics.compute_latency_score(30000.0, target_ms=5000.0)
        assert result.score < 0.3  # Slow response should score low

    def test_tool_efficiency_no_tools(self):
        metrics = EvalMetrics()
        result = metrics.compute_tool_efficiency(0, 0, 0)
        assert result.score == 1.0

    def test_tool_efficiency_all_success(self):
        metrics = EvalMetrics()
        result = metrics.compute_tool_efficiency(2, 2, 2)
        assert result.score > 0.7

    def test_tool_efficiency_with_failures(self):
        metrics = EvalMetrics()
        result = metrics.compute_tool_efficiency(5, 1, 5)
        assert result.score < 0.5

    def test_retrieval_precision(self):
        metrics = EvalMetrics()
        result = metrics.compute_retrieval_precision(5, 4, 3)
        assert 0.0 <= result.score <= 1.0

    def test_retrieval_precision_empty(self):
        metrics = EvalMetrics()
        result = metrics.compute_retrieval_precision(0, 0, 0)
        assert result.score == 0.0

    def test_aggregate_scores(self):
        metrics = EvalMetrics()
        results = [
            MetricResult(MetricType.RELEVANCE, 0.8, 8.0),
            MetricResult(MetricType.COMPLETENESS, 0.7, 7.0),
            MetricResult(MetricType.LATENCY, 0.9, 100.0),
        ]
        aggregate = metrics.compute_aggregate(results)
        assert 0.0 <= aggregate["aggregate_score"] <= 1.0
        assert "metrics" in aggregate

    def test_rolling_stats(self):
        metrics = EvalMetrics()
        for _ in range(10):
            metrics.compute_latency_score(500.0)
        stats = metrics.get_rolling_stats()
        assert "latency" in stats
        assert stats["latency"]["count"] == 10


class TestFeedbackCollector:
    """Test feedback collection and storage."""

    def test_record_signal(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            collector = FeedbackCollector(store_path=tmpdir, batch_size=100)
            signal = FeedbackSignal(
                query_id="test-1",
                signal_type=FeedbackType.THUMBS_UP,
                source=SignalSource.USER_EXPLICIT,
                value=1.0,
            )
            collector.record(signal)
            stats = collector.get_aggregate_stats()
            assert stats["total_signals"] == 1

    def test_record_user_feedback(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            collector = FeedbackCollector(store_path=tmpdir, batch_size=100)
            collector.record_user_feedback(
                query_id="test-2",
                rating=4,
                thumbs_up=True,
            )
            stats = collector.get_aggregate_stats()
            assert stats["total_signals"] == 2  # rating + thumbs_up

    def test_flush_to_disk(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            collector = FeedbackCollector(store_path=tmpdir, batch_size=100)
            for i in range(5):
                collector.record_tool_outcome(f"q-{i}", "search", True)

            count = collector.flush()
            assert count == 5

            # Check file was created
            files = list(Path(tmpdir).glob("feedback_*.jsonl"))
            assert len(files) == 1

            # Check file contents
            with open(files[0]) as f:
                lines = f.readlines()
            assert len(lines) == 5
            record = json.loads(lines[0])
            assert "query_id" in record

    def test_auto_flush_on_batch_size(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            collector = FeedbackCollector(
                store_path=tmpdir, batch_size=3
            )
            for i in range(5):
                collector.record_tool_outcome(f"q-{i}", "calc", True)

            # Should have auto-flushed at batch_size=3
            stats = collector.get_aggregate_stats()
            assert stats["total_signals"] == 5

    def test_get_query_signals(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            collector = FeedbackCollector(store_path=tmpdir, batch_size=100)
            collector.record_tool_outcome("q-1", "search", True)
            collector.record_tool_outcome("q-1", "calc", False)
            collector.record_tool_outcome("q-2", "search", True)

            signals = collector.get_query_signals("q-1")
            assert len(signals) == 2
