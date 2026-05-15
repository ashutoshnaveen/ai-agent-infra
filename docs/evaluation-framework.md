# Evaluation Framework

## Overview

The evaluation framework provides multi-criteria quality assessment for every agent response. It combines automated metrics, LLM-based judgment, and user feedback into a unified quality signal.

## Evaluation Pipeline

```
Agent Response
      │
      ├──▶ Computed Metrics
      │     ├── Latency Score (inverse sigmoid against target)
      │     ├── Tool Efficiency (success rate × call efficiency)
      │     └── Retrieval Precision (relevant / retrieved × usage rate)
      │
      ├──▶ LLM-as-Judge
      │     ├── Relevance (0-10)
      │     ├── Completeness (0-10)
      │     ├── Accuracy (0-10)
      │     └── Clarity (0-10)
      │
      └──▶ Aggregate Score
            └── Weighted combination → 0.0 to 1.0
```

## Metrics Detail

### Computed Metrics

| Metric | Formula | Weight |
|--------|---------|--------|
| Latency | `1 / (1 + latency/target)` normalized | 0.15 |
| Tool Efficiency | `success_rate × 0.6 + min(1, 3/calls) × 0.4` | 0.15 |
| Retrieval Precision | `(relevant/retrieved × 0.5) + (used/relevant × 0.5)` | 0.10 |

### LLM-Judged Metrics

| Metric | Description | Weight |
|--------|-------------|--------|
| Relevance | How well the response addresses the query | 0.30 |
| Completeness | Coverage of all query aspects | 0.20 |
| Answer Quality | Average of accuracy and clarity scores | 0.10 |

### Aggregate Score

Weighted combination of all metrics, producing a single 0.0-1.0 quality score per response.

## Feedback Sources

### 1. User Explicit
- Thumbs up/down → binary signal
- Star rating (1-5) → normalized to 0-1
- Text corrections → stored for analysis

### 2. Tool Outcomes
- Success → 1.0 signal
- Failure → 0.0 signal
- Partial → based on error type

### 3. Evaluation Pipeline
- Aggregate score from the evaluation pipeline itself
- Provides continuous, consistent signal even without user feedback

## Rolling Statistics

All metrics maintain a rolling window (configurable, default 100 queries) with:
- Mean, standard deviation, min, max
- Available via `/eval/metrics` endpoint
- Useful for monitoring quality trends over time

## Example Response

```json
{
  "query_id": "a1b2c3d4",
  "relevance": 0.8,
  "completeness": 0.7,
  "accuracy": 0.9,
  "clarity": 0.8,
  "latency_score": 0.85,
  "tool_efficiency": 1.0,
  "aggregate_score": 0.82,
  "reasoning": "Response directly addresses the query with relevant context..."
}
```

## Future Improvements

- **Comparative evaluation**: A/B test responses from different models
- **Human-in-the-loop**: Periodic human review of low-scoring responses
- **Reward modeling**: Train a lightweight reward model from accumulated feedback
- **Regression detection**: Alert when rolling average drops below threshold
