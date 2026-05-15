# Design Decisions

## 1. Ollama for Local Inference

**Decision**: Use Ollama instead of cloud LLM APIs.

**Rationale**:
- Full control over inference lifecycle (start, stop, model swap)
- Zero data egress — all processing stays local
- Predictable latency without network variability
- No API key management or cost concerns during development

**Tradeoff**: Limited to models that fit in local memory. Production deployment would likely use vLLM or TGI with larger models.

## 2. ChromaDB for Vector Storage

**Decision**: ChromaDB as the vector store instead of Pinecone/Weaviate/FAISS.

**Rationale**:
- Embedded mode for zero infrastructure overhead
- Persistent storage with DuckDB+Parquet backend
- Native metadata filtering
- Good enough for prototype scale (<100K documents)

**Tradeoff**: Not suitable for production scale. Would migrate to Qdrant or Weaviate for >1M documents.

## 3. LLM-as-Judge for Evaluation

**Decision**: Use the same LLM to evaluate its own responses.

**Rationale**:
- No additional model infrastructure needed
- Structured scoring on multiple criteria
- Combined with computed metrics (latency, tool efficiency) for balanced scoring
- Good enough signal for prototype-stage quality monitoring

**Tradeoff**: Self-evaluation has known biases. Production would use a separate, larger evaluator model or human-in-the-loop evaluation.

## 4. LLM-based Reranking vs Cross-Encoder

**Decision**: Use LLM relevance scoring instead of a dedicated cross-encoder model.

**Rationale**:
- Avoids loading a second model (memory constraints with local inference)
- Flexible — can adjust scoring criteria via prompt
- Acceptable latency for top-5 reranking

**Tradeoff**: Slower than a dedicated cross-encoder. Would use `bge-reranker` or similar for production.

## 5. Plan-Execute-Evaluate Loop

**Decision**: Implement a full planning loop instead of single-shot query-answer.

**Rationale**:
- Enables multi-step reasoning for complex queries
- Dynamic plan adjustment based on tool results
- Mirrors production agent architectures (ReAct, Plan-and-Execute)
- Built-in iteration limits and failure detection

**Tradeoff**: Higher latency for simple queries that could be answered directly.

## 6. Structured Feedback from Multiple Sources

**Decision**: Collect feedback signals from user actions, tool outcomes, and automated evaluation.

**Rationale**:
- User feedback alone is sparse and biased
- Tool success/failure provides objective signal
- Evaluation scores provide consistent quality measurement
- Multi-source aggregation gives richer improvement signal

**Tradeoff**: More complexity in signal processing. Need to weight sources appropriately.

## 7. JSONL for Feedback Storage

**Decision**: Store feedback as append-only JSONL files instead of a database.

**Rationale**:
- Zero infrastructure dependency
- Naturally append-only (good for feedback data)
- Easy to process with standard tools
- Simple batch analysis

**Tradeoff**: No real-time querying. Would use PostgreSQL or ClickHouse for production analytics.

## 8. FastAPI with Lifespan Management

**Decision**: FastAPI with explicit resource lifecycle management.

**Rationale**:
- Async-native (matches Ollama client)
- Built-in Pydantic validation
- OpenAPI documentation generation
- Clean lifespan context manager for initialization/cleanup
