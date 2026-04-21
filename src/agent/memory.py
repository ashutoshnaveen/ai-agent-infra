"""Conversation memory with sliding window and summarization."""

import time
from collections import deque
from dataclasses import dataclass, field
from typing import Optional

import structlog

logger = structlog.get_logger(__name__)


@dataclass
class MemoryEntry:
    """A single entry in conversation memory."""
    role: str  # "user", "assistant", "tool", "system"
    content: str
    timestamp: float = field(default_factory=time.time)
    metadata: dict = field(default_factory=dict)
    token_estimate: int = 0

    def __post_init__(self):
        if not self.token_estimate:
            self.token_estimate = len(self.content.split()) * 2


class ConversationMemory:
    """Manages conversation context with a sliding window.

    Keeps recent interactions within a token budget and provides
    context for the agent's next action.
    """

    def __init__(
        self,
        max_entries: int = 20,
        max_tokens: int = 4096,
    ):
        self._entries: deque[MemoryEntry] = deque(maxlen=max_entries)
        self._max_tokens = max_tokens
        self._session_id: Optional[str] = None
        self._turn_count = 0

    def add(self, role: str, content: str, metadata: Optional[dict] = None) -> None:
        """Add an entry to memory."""
        entry = MemoryEntry(
            role=role,
            content=content,
            metadata=metadata or {},
        )
        self._entries.append(entry)
        self._turn_count += 1

        # Trim if over token budget
        self._trim_to_budget()

        logger.debug(
            "memory_entry_added",
            role=role,
            content_length=len(content),
            total_entries=len(self._entries),
        )

    def get_context(self, max_tokens: Optional[int] = None) -> list[dict]:
        """Get conversation context within token budget."""
        budget = max_tokens or self._max_tokens
        context = []
        token_count = 0

        # Iterate from most recent to oldest
        for entry in reversed(self._entries):
            if token_count + entry.token_estimate > budget:
                break
            context.append({
                "role": entry.role,
                "content": entry.content,
                "timestamp": entry.timestamp,
            })
            token_count += entry.token_estimate

        # Reverse back to chronological order
        context.reverse()
        return context

    def get_last_n(self, n: int) -> list[dict]:
        """Get the last N memory entries."""
        entries = list(self._entries)[-n:]
        return [
            {"role": e.role, "content": e.content, "timestamp": e.timestamp}
            for e in entries
        ]

    def get_tool_results(self) -> list[dict]:
        """Get all tool execution results from memory."""
        return [
            {"content": e.content, "metadata": e.metadata}
            for e in self._entries
            if e.role == "tool"
        ]

    def summarize_history(self) -> str:
        """Create a brief summary of the conversation history."""
        if not self._entries:
            return "No conversation history."

        user_queries = [
            e.content[:100] for e in self._entries if e.role == "user"
        ]
        tool_calls = sum(1 for e in self._entries if e.role == "tool")

        summary = (
            f"Conversation: {self._turn_count} turns, "
            f"{len(user_queries)} user queries, "
            f"{tool_calls} tool calls. "
        )
        if user_queries:
            summary += f"Latest query: '{user_queries[-1]}'"
        return summary

    def clear(self) -> None:
        """Clear all memory entries."""
        self._entries.clear()
        self._turn_count = 0
        logger.info("memory_cleared")

    def _trim_to_budget(self) -> None:
        """Remove oldest entries to fit within token budget."""
        total_tokens = sum(e.token_estimate for e in self._entries)
        while total_tokens > self._max_tokens and len(self._entries) > 1:
            removed = self._entries.popleft()
            total_tokens -= removed.token_estimate

    @property
    def size(self) -> int:
        return len(self._entries)

    @property
    def turn_count(self) -> int:
        return self._turn_count

    @property
    def token_usage(self) -> int:
        return sum(e.token_estimate for e in self._entries)
