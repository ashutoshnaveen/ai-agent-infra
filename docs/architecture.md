# Architecture

## System Overview

The AI Agent Infrastructure is a production-grade system for building and deploying agentic AI workflows. It implements a **plan-execute-evaluate** loop with RAG retrieval, tool orchestration, and continuous feedback.

## Component Architecture

### 1. Inference Layer (`src/inference/`)
- **OllamaClient**: Async HTTP client for Ollama with exponential backoff retry, health checks, and connection pooling
- **PromptBuilder**: Jinja2-based template system for structured prompts (agent, RAG, evaluation)
- **ResponseParser**: Regex + JSON-based parser for extracting tool calls and answers from LLM output

### 2. Retrieval Layer (`src/retrieval/`)
- **DocumentIngester**: File/directory ingestion with configurable chunking (sentence/paragraph-aware boundaries)
- **EmbeddingGenerator**: Batch embedding via Ollama with in-memory caching
- **VectorStore**: ChromaDB integration with cosine similarity search and metadata filtering
- **Reranker**: LLM-based cross-encoder-style reranking for precision improvement

### 3. Agent Layer (`src/agent/`)
- **Agent (core)**: Orchestrates the full query pipeline: retrieve → plan → execute → generate → evaluate
- **AgentPlanner**: Multi-step reasoning with dynamic plan adjustment based on execution outcomes
- **ToolRegistry**: Typed tool registration with async execution, timeout, and error handling
- **ConversationMemory**: Sliding window with token budget management

### 4. Evaluation Layer (`src/evaluation/`)
- **EvalMetrics**: Computed metrics (latency score, tool efficiency, retrieval precision) with rolling statistics
- **ResponseEvaluator**: LLM-as-judge scoring (relevance, completeness, accuracy, clarity) + aggregation
- **FeedbackCollector**: Multi-source signal collection (user, tool outcomes, evaluation) with JSONL persistence

### 5. Serving Layer (`src/serving/`)
- **FastAPI Application**: RESTful API for queries, ingestion, feedback, health checks, and metrics
- **RequestTrackingMiddleware**: Correlation IDs, latency tracking, structured logging
- **RateLimiter**: Per-client sliding window rate limiting
- **HealthChecker**: Component-level health probes (Ollama, ChromaDB)

### 6. Observability Layer (`src/observability/`)
- **Structured Logging**: structlog with JSON/console formatters
- **MetricsCollector**: Prometheus counters, histograms, and gauges for all pipeline stages
- **RequestTracer**: Lightweight span-based tracing across pipeline stages

## Data Flow

```
User Query
    │
    ▼
┌──────────────────┐
│  FastAPI Route    │  ─── Rate Limiting, Request Tracking
└────────┬─────────┘
         │
    ▼
┌──────────────────┐
│  Agent Core      │
│  ┌────────────┐  │
│  │  Retrieve  │  │  ─── Embed query → Vector search → Rerank
│  └────────────┘  │
│  ┌────────────┐  │
│  │   Plan     │  │  ─── Analyze query, decide tool usage
│  └────────────┘  │
│  ┌────────────┐  │
│  │  Execute   │  │  ─── Run tools, collect results
│  └────────────┘  │
│  ┌────────────┐  │
│  │  Generate  │  │  ─── RAG prompt + tool results → LLM
│  └────────────┘  │
└────────┬─────────┘
         │
    ▼
┌──────────────────┐
│  Evaluate        │  ─── LLM-as-judge + computed metrics
└────────┬─────────┘
         │
    ▼
┌──────────────────┐
│  Feedback        │  ─── Signal collection → JSONL storage
└──────────────────┘
```

## Key Design Principles

1. **Local-first inference**: Ollama for privacy and latency control
2. **Evaluation by default**: Every query is scored for quality
3. **Multi-source feedback**: User, tool outcomes, and automated evaluation
4. **Graceful degradation**: Retry, fallback, and timeout at every layer
5. **Observable**: Structured logs, metrics, and traces for debugging
