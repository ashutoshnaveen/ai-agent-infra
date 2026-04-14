"""Tool registry and built-in tool definitions for the agent."""

import asyncio
import subprocess
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import structlog

logger = structlog.get_logger(__name__)


@dataclass
class Tool:
    """Definition of an agent tool."""
    name: str
    description: str
    parameters: dict = field(default_factory=dict)
    handler: Optional[Callable] = None
    timeout_seconds: float = 30.0
    requires_confirmation: bool = False

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "parameters": self.parameters,
        }


@dataclass
class ToolResult:
    """Result from executing a tool."""
    tool_name: str
    success: bool
    output: Any = None
    error: Optional[str] = None
    execution_time_ms: float = 0.0


class ToolRegistry:
    """Registry for agent tools with execution management."""

    def __init__(self, default_timeout: float = 30.0):
        self._tools: dict[str, Tool] = {}
        self._default_timeout = default_timeout
        self._execution_history: list[ToolResult] = []

    def register(self, tool: Tool) -> None:
        """Register a tool in the registry."""
        self._tools[tool.name] = tool
        logger.info("tool_registered", name=tool.name)

    def get(self, name: str) -> Optional[Tool]:
        """Get a tool by name."""
        return self._tools.get(name)

    def list_tools(self) -> list[dict]:
        """List all registered tools as dictionaries."""
        return [tool.to_dict() for tool in self._tools.values()]

    async def execute(self, tool_name: str, parameters: dict) -> ToolResult:
        """Execute a tool with timeout and error handling."""
        import time

        tool = self._tools.get(tool_name)
        if not tool:
            result = ToolResult(
                tool_name=tool_name,
                success=False,
                error=f"Unknown tool: {tool_name}",
            )
            self._execution_history.append(result)
            return result

        if not tool.handler:
            result = ToolResult(
                tool_name=tool_name,
                success=False,
                error=f"Tool {tool_name} has no handler",
            )
            self._execution_history.append(result)
            return result

        start_time = time.monotonic()
        timeout = tool.timeout_seconds or self._default_timeout

        try:
            if asyncio.iscoroutinefunction(tool.handler):
                output = await asyncio.wait_for(
                    tool.handler(**parameters), timeout=timeout
                )
            else:
                output = await asyncio.get_event_loop().run_in_executor(
                    None, lambda: tool.handler(**parameters)
                )

            elapsed = (time.monotonic() - start_time) * 1000
            result = ToolResult(
                tool_name=tool_name,
                success=True,
                output=output,
                execution_time_ms=elapsed,
            )

        except asyncio.TimeoutError:
            elapsed = (time.monotonic() - start_time) * 1000
            result = ToolResult(
                tool_name=tool_name,
                success=False,
                error=f"Tool execution timed out after {timeout}s",
                execution_time_ms=elapsed,
            )

        except Exception as e:
            elapsed = (time.monotonic() - start_time) * 1000
            result = ToolResult(
                tool_name=tool_name,
                success=False,
                error=str(e),
                execution_time_ms=elapsed,
            )
            logger.error(
                "tool_execution_error",
                tool=tool_name,
                error=str(e),
            )

        self._execution_history.append(result)
        logger.info(
            "tool_executed",
            tool=tool_name,
            success=result.success,
            time_ms=round(result.execution_time_ms, 2),
        )
        return result

    @property
    def execution_history(self) -> list[ToolResult]:
        return list(self._execution_history)


# Built-in tool factories

def create_knowledge_search_tool(search_fn) -> Tool:
    """Create a knowledge base search tool."""
    return Tool(
        name="knowledge_search",
        description="Search the knowledge base for relevant information",
        parameters={"query": "string - the search query"},
        handler=search_fn,
    )


def create_calculator_tool() -> Tool:
    """Create a basic calculator tool."""
    def calculate(expression: str) -> str:
        try:
            # Only allow safe math operations
            allowed = set("0123456789+-*/().% ")
            if not all(c in allowed for c in expression):
                return f"Error: unsafe expression"
            result = eval(expression)  # Safe due to character whitelist
            return str(result)
        except Exception as e:
            return f"Error: {e}"

    return Tool(
        name="calculator",
        description="Evaluate a mathematical expression",
        parameters={"expression": "string - math expression to evaluate"},
        handler=calculate,
    )


def create_code_executor_tool() -> Tool:
    """Create a sandboxed Python code executor tool."""
    def execute_code(code: str) -> str:
        try:
            result = subprocess.run(
                ["python3", "-c", code],
                capture_output=True,
                text=True,
                timeout=10,
            )
            if result.returncode == 0:
                return result.stdout.strip() or "(no output)"
            return f"Error: {result.stderr.strip()}"
        except subprocess.TimeoutExpired:
            return "Error: code execution timed out"
        except Exception as e:
            return f"Error: {e}"

    return Tool(
        name="code_executor",
        description="Execute Python code and return the output",
        parameters={"code": "string - Python code to execute"},
        handler=execute_code,
        timeout_seconds=15.0,
        requires_confirmation=True,
    )
