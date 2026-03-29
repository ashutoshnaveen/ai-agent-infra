# AI Agent Infrastructure

Production-grade agentic AI workflow system with RAG retrieval, tool orchestration, evaluation pipelines, feedback loops, and reliability guardrails.

Built with **Ollama** for local inference, **ChromaDB** for vector storage, and **FastAPI** for serving.

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                     FastAPI Serving Layer                     │
│  ┌──────────┐  ┌───────────┐  ┌────────────┐  ┌──────────┐ │
│  │ API Routes│  │ Middleware │  │Rate Limiter│  │  Health   │ │
│  └─────┬────┘  └─────┬─────┘  └─────┬──────┘  └────┬─────┘ │
└────────┼─────────────┼───────────────┼──────────────┼───────┘
         │             │               │              │
┌────────▼─────────────▼───────────────▼──────────────▼───────┐
│                      Agent Core                              │
│  ┌──────────┐  ┌───────────┐  ┌────────────┐  ┌──────────┐ │
│  │ Planner  │  │ Tool Exec │  │  Memory    │  │State Mgr │ │
│  └─────┬────┘  └─────┬─────┘  └─────┬──────┘  └────┬─────┘ │
└────────┼─────────────┼───────────────┼──────────────┼───────┘
         │             │               │              │
┌────────▼─────────────▼───────────────▼──────────────▼───────┐
│                    Infrastructure Layer                       │
│  ┌──────────┐  ┌───────────┐  ┌────────────┐  ┌──────────┐ │
│  │ Ollama   │  │ ChromaDB  │  │ Evaluator  │  │ Feedback │ │
│  │ Inference│  │ Retrieval │  │  Pipeline  │  │   Loop   │ │
│  └──────────┘  └───────────┘  └────────────┘  └──────────┘ │
└─────────────────────────────────────────────────────────────┘
         │             │               │              │
┌────────▼─────────────▼───────────────▼──────────────▼───────┐
│                    Observability Layer                        │
│  ┌──────────┐  ┌───────────┐  ┌────────────┐               │
│  │Structured│  │ Prometheus │  │  Request   │               │
│  │ Logging  │  │  Metrics   │  │  Tracing   │               │
│  └──────────┘  └───────────┘  └────────────┘               │
└─────────────────────────────────────────────────────────────┘
```

## Features

- **Agentic Workflow**: Multi-step reasoning with plan-execute-evaluate loop
- **RAG Pipeline**: Document ingestion → embedding → vector retrieval → reranking
- **Tool Orchestration**: Extensible tool registry with timeout and error handling
- **Evaluation Pipeline**: Multi-criteria response quality scoring (relevance, completeness, latency)
- **Feedback Loop**: Structured signal collection from execution outcomes for continuous improvement
- **Reliability Guardrails**: Input validation, output verification, fallback strategies, retry logic
- **Local Inference**: Ollama integration for privacy-preserving local LLM inference
- **Observability**: Structured logging, Prometheus metrics, request tracing

## Quick Start

```bash
# Clone
git clone https://github.com/ashutoshnaveen/ai-agent-infra.git
cd ai-agent-infra

# Setup
cp .env.example .env
pip install -r requirements.txt

# Ensure Ollama is running with a model
ollama pull llama3.1:8b

# Run the server
make serve

# Or directly
uvicorn src.serving.api:app --host 0.0.0.0 --port 8000
```

## Usage

```bash
# Ask the agent a question
curl -X POST http://localhost:8000/agent/query \
  -H "Content-Type: application/json" \
  -d '{"query": "Explain how RAG pipelines work", "use_tools": true}'

# Ingest documents
curl -X POST http://localhost:8000/retrieval/ingest \
  -H "Content-Type: application/json" \
  -d '{"source": "./docs", "chunk_size": 512}'

# Get evaluation metrics
curl http://localhost:8000/eval/metrics

# Submit feedback
curl -X POST http://localhost:8000/feedback \
  -H "Content-Type: application/json" \
  -d '{"query_id": "...", "rating": 4, "signal": "relevant"}'
```

## Project Structure

```
src/
├── agent/          # Core agent loop, planning, tools, memory
├── retrieval/      # RAG pipeline: ingestion, embeddings, vectorstore, reranker
├── inference/      # Ollama client, prompt building, response parsing
├── evaluation/     # Quality metrics, response evaluator, feedback collection
├── serving/        # FastAPI server, middleware, health checks
└── observability/  # Structured logging, Prometheus metrics, tracing
```

## Design Decisions

See [docs/design-decisions.md](docs/design-decisions.md) for architectural choices and tradeoffs.

## Future Roadmap

- [ ] Multi-agent orchestration with task decomposition
- [ ] Fine-tuning pipeline with LoRA/QLoRA
- [ ] Advanced hybrid retrieval (BM25 + vector)
- [ ] RLHF-style preference optimization
- [ ] Model A/B testing framework
- [ ] Distributed inference with load balancing

## License

MIT
