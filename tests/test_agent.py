"""Tests for the agent core, tools, planner, and memory."""

import pytest
import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

from src.agent.tools import (
    Tool,
    ToolRegistry,
    ToolResult,
    create_calculator_tool,
)
from src.agent.memory import ConversationMemory
from src.inference.response_parser import (
    ResponseParser,
    ResponseType,
    ParsedResponse,
)


class TestToolRegistry:
    """Test the tool registry and execution."""

    def test_register_and_list(self):
        registry = ToolRegistry()
        tool = Tool(name="test_tool", description="A test tool")
        registry.register(tool)

        tools = registry.list_tools()
        assert len(tools) == 1
        assert tools[0]["name"] == "test_tool"

    def test_get_tool(self):
        registry = ToolRegistry()
        tool = Tool(name="find_me", description="Find me")
        registry.register(tool)

        found = registry.get("find_me")
        assert found is not None
        assert found.name == "find_me"

        missing = registry.get("nonexistent")
        assert missing is None

    @pytest.mark.asyncio
    async def test_execute_tool_success(self):
        registry = ToolRegistry()
        tool = Tool(
            name="adder",
            description="Add numbers",
            handler=lambda a, b: a + b,
        )
        registry.register(tool)

        result = await registry.execute("adder", {"a": 3, "b": 4})
        assert result.success is True
        assert result.output == 7

    @pytest.mark.asyncio
    async def test_execute_unknown_tool(self):
        registry = ToolRegistry()
        result = await registry.execute("ghost", {})
        assert result.success is False
        assert "Unknown tool" in result.error

    @pytest.mark.asyncio
    async def test_execute_tool_error(self):
        def bad_handler(**kwargs):
            raise ValueError("something broke")

        registry = ToolRegistry()
        tool = Tool(name="broken", description="Breaks", handler=bad_handler)
        registry.register(tool)

        result = await registry.execute("broken", {})
        assert result.success is False
        assert "something broke" in result.error

    def test_calculator_tool(self):
        tool = create_calculator_tool()
        assert tool.name == "calculator"
        result = tool.handler(expression="2 + 3 * 4")
        assert result == "14"


class TestConversationMemory:
    """Test conversation memory management."""

    def test_add_and_get(self):
        memory = ConversationMemory(max_entries=10)
        memory.add("user", "Hello")
        memory.add("assistant", "Hi there")

        context = memory.get_context()
        assert len(context) == 2
        assert context[0]["role"] == "user"

    def test_sliding_window(self):
        memory = ConversationMemory(max_entries=3)
        for i in range(5):
            memory.add("user", f"Message {i}")

        assert memory.size == 3

    def test_token_budget(self):
        memory = ConversationMemory(max_entries=100, max_tokens=50)
        # Each message has ~4 token estimate (2 words * 2)
        for i in range(20):
            memory.add("user", f"Short message {i}")

        context = memory.get_context(max_tokens=50)
        total_tokens = sum(
            len(c["content"].split()) * 2 for c in context
        )
        assert total_tokens <= 50 + 20  # allow some margin

    def test_get_last_n(self):
        memory = ConversationMemory()
        for i in range(10):
            memory.add("user", f"Msg {i}")

        last_3 = memory.get_last_n(3)
        assert len(last_3) == 3
        assert last_3[-1]["content"] == "Msg 9"

    def test_clear(self):
        memory = ConversationMemory()
        memory.add("user", "Test")
        memory.clear()
        assert memory.size == 0
        assert memory.turn_count == 0

    def test_summarize(self):
        memory = ConversationMemory()
        memory.add("user", "What is RAG?")
        memory.add("tool", "Found docs about RAG")
        summary = memory.summarize_history()
        assert "user queries" in summary
        assert "tool calls" in summary


class TestResponseParser:
    """Test LLM response parsing."""

    def test_parse_action_block(self):
        parser = ResponseParser()
        raw = '```action\n{"tool": "search", "parameters": {"query": "test"}}\n```'
        result = parser.parse(raw)
        assert result.response_type == ResponseType.TOOL_CALL
        assert result.tool_call.tool_name == "search"

    def test_parse_answer_block(self):
        parser = ResponseParser()
        raw = "```answer\nThis is the answer.\n```"
        result = parser.parse(raw)
        assert result.response_type == ResponseType.ANSWER
        assert result.content == "This is the answer."

    def test_parse_plain_text(self):
        parser = ResponseParser()
        raw = "Just a normal response without structured blocks."
        result = parser.parse(raw)
        assert result.response_type == ResponseType.ANSWER
        assert result.confidence < 1.0

    def test_parse_empty(self):
        parser = ResponseParser()
        result = parser.parse("")
        assert result.response_type == ResponseType.ERROR

    def test_parse_evaluation(self):
        parser = ResponseParser()
        raw = '{"relevance": 8, "completeness": 7, "accuracy": 9, "clarity": 8, "reasoning": "good"}'
        scores = parser.parse_evaluation(raw)
        assert scores["relevance"] == 8
        assert scores["clarity"] == 8
