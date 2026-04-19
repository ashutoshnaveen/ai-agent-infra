"""Agent planner for multi-step reasoning and action selection."""

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

import structlog

from ..inference.ollama_client import OllamaClient
from ..inference.prompt_builder import PromptBuilder
from ..inference.response_parser import ResponseParser, ParsedResponse, ResponseType

logger = structlog.get_logger(__name__)


class PlanStatus(Enum):
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class PlanStep:
    """A single step in an execution plan."""
    step_number: int
    action: str
    reasoning: str = ""
    status: PlanStatus = PlanStatus.PENDING
    result: Optional[str] = None
    tool_name: Optional[str] = None
    tool_params: Optional[dict] = None


@dataclass
class ExecutionPlan:
    """An execution plan with ordered steps."""
    query: str
    steps: list[PlanStep] = field(default_factory=list)
    current_step: int = 0
    max_steps: int = 10

    @property
    def is_complete(self) -> bool:
        return self.current_step >= len(self.steps) or self.current_step >= self.max_steps

    @property
    def completed_steps(self) -> list[PlanStep]:
        return [s for s in self.steps if s.status == PlanStatus.COMPLETED]

    def add_step(self, action: str, reasoning: str = "", **kwargs) -> PlanStep:
        step = PlanStep(
            step_number=len(self.steps) + 1,
            action=action,
            reasoning=reasoning,
            **kwargs,
        )
        self.steps.append(step)
        return step


class AgentPlanner:
    """Plans and coordinates multi-step agent execution.

    Implements a plan-execute-evaluate loop:
    1. Analyze query and decide on approach
    2. Generate execution steps
    3. After each step, re-evaluate and adjust plan
    """

    def __init__(
        self,
        client: OllamaClient,
        prompt_builder: PromptBuilder,
        response_parser: ResponseParser,
        max_iterations: int = 10,
    ):
        self._client = client
        self._prompt_builder = prompt_builder
        self._parser = response_parser
        self._max_iterations = max_iterations

    async def create_plan(
        self, query: str, available_tools: list[dict], context: list[dict]
    ) -> ExecutionPlan:
        """Create an initial execution plan for a query."""
        plan = ExecutionPlan(query=query, max_steps=self._max_iterations)

        # Build planning prompt
        context_summary = self._summarize_context(context)
        tool_names = [t["name"] for t in available_tools]

        planning_prompt = (
            f"You need to answer the following query. Plan your approach.\n\n"
            f"Query: {query}\n\n"
            f"Available tools: {', '.join(tool_names)}\n"
            f"Previous context: {context_summary}\n\n"
            f"Decide: Can you answer directly, or do you need to use tools first?\n"
            f"If tools are needed, which one should you use first and why?\n\n"
            f"Respond with either a tool action or direct answer."
        )

        result = await self._client.generate(prompt=planning_prompt)
        parsed = self._parser.parse(result.text)

        if parsed.response_type == ResponseType.TOOL_CALL and parsed.tool_call:
            plan.add_step(
                action=f"Use tool: {parsed.tool_call.tool_name}",
                reasoning="Initial plan step from query analysis",
                tool_name=parsed.tool_call.tool_name,
                tool_params=parsed.tool_call.parameters,
            )
        else:
            plan.add_step(
                action="Direct answer",
                reasoning="Query can be answered without tools",
            )

        logger.info(
            "plan_created",
            query=query[:100],
            steps=len(plan.steps),
        )
        return plan

    async def decide_next_action(
        self,
        plan: ExecutionPlan,
        available_tools: list[dict],
    ) -> ParsedResponse:
        """Decide the next action based on plan execution history."""
        history = [
            {
                "step": s.step_number,
                "action": s.action,
                "result": s.result[:200] if s.result else None,
                "status": s.status.value,
            }
            for s in plan.steps
        ]

        prompt = self._prompt_builder.build_planning_prompt(
            query=plan.query, history=history
        )

        system = self._prompt_builder.build_agent_system_prompt(available_tools)
        result = await self._client.generate(prompt=prompt, system=system)
        parsed = self._parser.parse(result.text)

        logger.debug(
            "next_action_decided",
            response_type=parsed.response_type.value,
            step=plan.current_step,
        )
        return parsed

    def update_step(
        self,
        plan: ExecutionPlan,
        step_index: int,
        status: PlanStatus,
        result: Optional[str] = None,
    ) -> None:
        """Update a plan step with execution results."""
        if step_index < len(plan.steps):
            plan.steps[step_index].status = status
            plan.steps[step_index].result = result
            if status in (PlanStatus.COMPLETED, PlanStatus.FAILED):
                plan.current_step = step_index + 1

    def should_continue(self, plan: ExecutionPlan) -> bool:
        """Determine if the agent should continue executing."""
        if plan.is_complete:
            return False

        # Check for too many failures
        failures = sum(
            1 for s in plan.steps if s.status == PlanStatus.FAILED
        )
        if failures >= 3:
            logger.warning("plan_too_many_failures", failures=failures)
            return False

        return True

    @staticmethod
    def _summarize_context(context: list[dict]) -> str:
        if not context:
            return "No previous context"
        recent = context[-3:]
        parts = [f"{c['role']}: {c['content'][:100]}" for c in recent]
        return " | ".join(parts)
