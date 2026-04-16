"""Core agent loop: plan → retrieve → execute → evaluate → feedback."""

import time
import uuid
from dataclasses import dataclass
from typing import Optional

import structlog

from ..inference.ollama_client import OllamaClient
from ..inference.prompt_builder import PromptBuilder
from ..inference.response_parser import ResponseParser, ResponseType
from ..retrieval.embeddings import EmbeddingGenerator
from ..retrieval.vectorstore import VectorStore
from ..retrieval.reranker import Reranker
from .tools import ToolRegistry
from .planner import AgentPlanner, PlanStatus
from .memory import ConversationMemory

logger = structlog.get_logger(__name__)


@dataclass
class AgentConfig:
    """Configuration for the Agent."""
    max_iterations: int = 10
    planning_enabled: bool = True
    retrieval_top_k: int = 5
    rerank_enabled: bool = True
    rerank_top_k: int = 3
    similarity_threshold: float = 0.6


@dataclass
class AgentResponse:
    """Structured response from the agent."""
    query_id: str
    query: str
    answer: str
    sources: list[dict]
    tool_calls: list[dict]
    iterations: int
    total_latency_ms: float
    evaluation: Optional[dict] = None


class Agent:
    """Agentic AI workflow with plan-execute-evaluate loop.

    The agent orchestrates:
    1. Query analysis and planning
    2. Knowledge retrieval (RAG) with reranking
    3. Tool selection and execution
    4. Response generation
    5. Response evaluation and feedback collection
    """

    def __init__(
        self,
        client: OllamaClient,
        vectorstore: VectorStore,
        embedding_generator: EmbeddingGenerator,
        tool_registry: ToolRegistry,
        config: Optional[AgentConfig] = None,
    ):
        self._client = client
        self._vectorstore = vectorstore
        self._embeddings = embedding_generator
        self._tools = tool_registry
        self._config = config or AgentConfig()

        self._prompt_builder = PromptBuilder()
        self._parser = ResponseParser()
        self._reranker = Reranker(client, top_k=self._config.rerank_top_k)
        self._planner = AgentPlanner(
            client, self._prompt_builder, self._parser,
            max_iterations=self._config.max_iterations,
        )
        self._memory = ConversationMemory()
        self._query_count = 0

    async def query(
        self,
        user_query: str,
        use_tools: bool = True,
        session_id: Optional[str] = None,
    ) -> AgentResponse:
        """Process a user query through the full agent pipeline."""
        query_id = str(uuid.uuid4())[:8]
        start_time = time.monotonic()
        tool_calls_log = []
        sources = []

        logger.info("agent_query_start", query_id=query_id, query=user_query[:100])

        # Add user query to memory
        self._memory.add("user", user_query)

        # Step 1: Retrieve relevant context
        retrieved_docs = await self._retrieve(user_query)
        sources = [
            {"content": r.document.content[:200], "score": r.score}
            for r in retrieved_docs
        ]

        # Step 2: Plan execution
        available_tools = self._tools.list_tools() if use_tools else []
        context = self._memory.get_context()

        if self._config.planning_enabled:
            plan = await self._planner.create_plan(
                user_query, available_tools, context
            )
        else:
            plan = None

        # Step 3: Execute plan with tool calls
        iterations = 0
        final_answer = ""

        if plan and self._planner.should_continue(plan):
            for i in range(self._config.max_iterations):
                iterations += 1
                parsed = await self._planner.decide_next_action(
                    plan, available_tools
                )

                if parsed.response_type == ResponseType.TOOL_CALL and parsed.tool_call:
                    # Execute tool
                    tool_result = await self._tools.execute(
                        parsed.tool_call.tool_name,
                        parsed.tool_call.parameters,
                    )
                    tool_calls_log.append({
                        "tool": parsed.tool_call.tool_name,
                        "parameters": parsed.tool_call.parameters,
                        "success": tool_result.success,
                        "output": str(tool_result.output)[:200] if tool_result.output else None,
                    })

                    # Update plan and memory
                    self._planner.update_step(
                        plan, plan.current_step - 1,
                        PlanStatus.COMPLETED if tool_result.success else PlanStatus.FAILED,
                        result=str(tool_result.output) if tool_result.output else str(tool_result.error),
                    )
                    self._memory.add("tool", str(tool_result.output or tool_result.error), {
                        "tool": parsed.tool_call.tool_name,
                        "success": tool_result.success,
                    })

                    if not self._planner.should_continue(plan):
                        break

                elif parsed.response_type == ResponseType.ANSWER:
                    final_answer = parsed.content
                    break
                else:
                    break

        # Step 4: Generate final answer if not yet provided
        if not final_answer:
            final_answer = await self._generate_answer(
                user_query, retrieved_docs, tool_calls_log
            )

        # Add answer to memory
        self._memory.add("assistant", final_answer)

        total_latency = (time.monotonic() - start_time) * 1000
        self._query_count += 1

        response = AgentResponse(
            query_id=query_id,
            query=user_query,
            answer=final_answer,
            sources=sources,
            tool_calls=tool_calls_log,
            iterations=iterations,
            total_latency_ms=round(total_latency, 2),
        )

        logger.info(
            "agent_query_complete",
            query_id=query_id,
            iterations=iterations,
            tool_calls=len(tool_calls_log),
            latency_ms=round(total_latency, 2),
        )

        return response

    async def _retrieve(self, query: str) -> list:
        """Retrieve and optionally rerank relevant documents."""
        query_embedding = await self._embeddings.embed_query(query)

        results = self._vectorstore.search(
            query_embedding=query_embedding,
            top_k=self._config.retrieval_top_k,
            similarity_threshold=self._config.similarity_threshold,
        )

        if self._config.rerank_enabled and results:
            results = await self._reranker.rerank(
                query, results, top_k=self._config.rerank_top_k
            )

        return results

    async def _generate_answer(
        self,
        query: str,
        retrieved_docs: list,
        tool_results: list[dict],
    ) -> str:
        """Generate the final answer using retrieved context and tool results."""
        documents = [
            {"content": r.document.content} for r in retrieved_docs
        ]

        # Build RAG prompt
        prompt = self._prompt_builder.build_retrieval_prompt(query, documents)

        # Append tool results if any
        if tool_results:
            tool_context = "\n\nTool execution results:\n"
            for tr in tool_results:
                tool_context += f"- {tr['tool']}: {tr.get('output', tr.get('error', 'N/A'))}\n"
            prompt += tool_context

        result = await self._client.generate(prompt=prompt)
        return result.text

    @property
    def stats(self) -> dict:
        return {
            "query_count": self._query_count,
            "memory_size": self._memory.size,
            "memory_turns": self._memory.turn_count,
        }
