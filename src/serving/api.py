"""FastAPI application: routes for agent, retrieval, evaluation, and feedback."""

import os
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field
import structlog

from ..inference.ollama_client import OllamaClient
from ..retrieval.embeddings import EmbeddingGenerator
from ..retrieval.ingestion import DocumentIngester
from ..retrieval.vectorstore import VectorStore
from ..agent.core import Agent, AgentConfig
from ..agent.tools import (
    ToolRegistry,
    create_knowledge_search_tool,
    create_calculator_tool,
    create_code_executor_tool,
)
from ..evaluation.evaluator import ResponseEvaluator
from ..evaluation.feedback import FeedbackCollector
from .health import HealthChecker
from .middleware import RequestTrackingMiddleware, RateLimiter

logger = structlog.get_logger(__name__)


# --- Request/Response Models ---

class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=4096)
    use_tools: bool = True
    session_id: Optional[str] = None


class QueryResponse(BaseModel):
    query_id: str
    answer: str
    sources: list[dict] = []
    tool_calls: list[dict] = []
    iterations: int = 0
    latency_ms: float = 0.0
    evaluation: Optional[dict] = None


class IngestRequest(BaseModel):
    source: str
    chunk_size: int = 512
    chunk_overlap: int = 64


class FeedbackRequest(BaseModel):
    query_id: str
    rating: Optional[int] = Field(None, ge=1, le=5)
    thumbs_up: Optional[bool] = None
    correction: Optional[str] = None


# --- Application State ---

class AppState:
    """Container for application dependencies."""
    client: OllamaClient
    vectorstore: VectorStore
    embedding_gen: EmbeddingGenerator
    agent: Agent
    evaluator: ResponseEvaluator
    feedback: FeedbackCollector
    health: HealthChecker
    rate_limiter: RateLimiter


state = AppState()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize and clean up application resources."""
    # Startup
    logger.info("starting_application")

    base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    model = os.getenv("OLLAMA_MODEL", "llama3.1:8b")

    state.client = OllamaClient(base_url=base_url, model=model)
    state.vectorstore = VectorStore(
        persist_directory=os.getenv("CHROMA_PERSIST_DIR", "./chroma_data"),
        collection_name=os.getenv("CHROMA_COLLECTION_NAME", "agent_knowledge"),
    )
    state.embedding_gen = EmbeddingGenerator(state.client)

    # Setup tool registry
    tool_registry = ToolRegistry()

    async def knowledge_search(query: str) -> str:
        embedding = await state.embedding_gen.embed_query(query)
        results = state.vectorstore.search(embedding, top_k=3)
        if not results:
            return "No relevant documents found."
        return "\n---\n".join(
            f"[Score: {r.score:.2f}] {r.document.content[:300]}"
            for r in results
        )

    tool_registry.register(create_knowledge_search_tool(knowledge_search))
    tool_registry.register(create_calculator_tool())
    tool_registry.register(create_code_executor_tool())

    state.agent = Agent(
        client=state.client,
        vectorstore=state.vectorstore,
        embedding_generator=state.embedding_gen,
        tool_registry=tool_registry,
        config=AgentConfig(),
    )

    state.evaluator = ResponseEvaluator(state.client)
    state.feedback = FeedbackCollector(
        store_path=os.getenv("FEEDBACK_STORE_PATH", "./data/feedback")
    )
    state.health = HealthChecker(state.client, state.vectorstore)
    state.rate_limiter = RateLimiter(max_requests=60)

    logger.info("application_started", model=model, base_url=base_url)
    yield

    # Shutdown
    state.feedback.close()
    await state.client.close()
    logger.info("application_stopped")


app = FastAPI(
    title="AI Agent Infrastructure",
    description="Agentic AI workflow with RAG, evaluation, and feedback loops",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(RequestTrackingMiddleware)


# --- Routes ---

@app.post("/agent/query", response_model=QueryResponse)
async def agent_query(request: QueryRequest, req: Request):
    """Process a query through the full agent pipeline."""
    client_ip = req.client.host if req.client else "unknown"
    if not state.rate_limiter.is_allowed(client_ip):
        raise HTTPException(status_code=429, detail="Rate limit exceeded")

    try:
        response = await state.agent.query(
            user_query=request.query,
            use_tools=request.use_tools,
            session_id=request.session_id,
        )

        # Run evaluation asynchronously
        evaluation = await state.evaluator.evaluate(
            query_id=response.query_id,
            query=request.query,
            response=response.answer,
            context_docs=response.sources,
            tool_calls=response.tool_calls,
            latency_ms=response.total_latency_ms,
        )

        # Record evaluation feedback signal
        state.feedback.record_evaluation_signal(
            response.query_id, evaluation.aggregate_score
        )

        return QueryResponse(
            query_id=response.query_id,
            answer=response.answer,
            sources=response.sources,
            tool_calls=response.tool_calls,
            iterations=response.iterations,
            latency_ms=response.total_latency_ms,
            evaluation=evaluation.to_dict(),
        )

    except Exception as e:
        logger.error("query_error", error=str(e))
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/retrieval/ingest")
async def ingest_documents(request: IngestRequest):
    """Ingest documents from a source directory."""
    try:
        ingester = DocumentIngester(
            chunk_size=request.chunk_size,
            chunk_overlap=request.chunk_overlap,
        )
        documents = ingester.ingest_directory(request.source)

        if not documents:
            return {"status": "no_documents_found", "count": 0}

        # Generate embeddings
        doc_embeddings = await state.embedding_gen.embed_documents(documents)
        docs = [de[0] for de in doc_embeddings]
        embeddings = [de[1] for de in doc_embeddings]

        # Store in vector store
        count = state.vectorstore.add_documents(docs, embeddings)

        return {"status": "success", "documents_ingested": count}

    except Exception as e:
        logger.error("ingestion_error", error=str(e))
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/feedback")
async def submit_feedback(request: FeedbackRequest):
    """Submit user feedback for a query."""
    state.feedback.record_user_feedback(
        query_id=request.query_id,
        rating=request.rating,
        thumbs_up=request.thumbs_up,
        correction=request.correction,
    )
    return {"status": "recorded", "query_id": request.query_id}


@app.get("/eval/metrics")
async def get_eval_metrics():
    """Get evaluation metrics summary."""
    return state.evaluator.get_metrics_summary()


@app.get("/health")
async def health_check():
    """Full health check of all components."""
    return await state.health.check_all()


@app.get("/health/ready")
async def readiness():
    """Quick readiness probe."""
    ready = await state.health.readiness_check()
    if not ready:
        raise HTTPException(status_code=503, detail="Not ready")
    return {"status": "ready"}


@app.get("/stats")
async def get_stats():
    """Get system statistics."""
    return {
        "agent": state.agent.stats,
        "inference": state.client.stats,
        "vectorstore": state.vectorstore.get_collection_stats(),
        "feedback": state.feedback.get_aggregate_stats(),
    }
