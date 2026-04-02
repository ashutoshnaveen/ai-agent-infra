"""Parse structured responses from LLM output into actionable objects."""

import json
import re
from dataclasses import dataclass
from enum import Enum
from typing import Optional

import structlog

logger = structlog.get_logger(__name__)


class ResponseType(Enum):
    TOOL_CALL = "tool_call"
    ANSWER = "answer"
    ERROR = "error"
    UNKNOWN = "unknown"


@dataclass
class ToolCall:
    """Parsed tool call from LLM response."""
    tool_name: str
    parameters: dict
    raw_text: str = ""


@dataclass
class ParsedResponse:
    """Structured parsed response from LLM output."""
    response_type: ResponseType
    content: str = ""
    tool_call: Optional[ToolCall] = None
    confidence: float = 1.0
    raw_text: str = ""


# Regex patterns for extracting structured blocks
ACTION_PATTERN = re.compile(
    r"```action\s*\n(.*?)\n```", re.DOTALL
)
ANSWER_PATTERN = re.compile(
    r"```answer\s*\n(.*?)\n```", re.DOTALL
)
JSON_PATTERN = re.compile(
    r"\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}", re.DOTALL
)


class ResponseParser:
    """Parse LLM responses into structured actions or answers."""

    def parse(self, raw_text: str) -> ParsedResponse:
        """Parse raw LLM output into a structured response."""
        if not raw_text or not raw_text.strip():
            return ParsedResponse(
                response_type=ResponseType.ERROR,
                content="Empty response from model",
                raw_text=raw_text,
            )

        # Try to extract action block
        action_match = ACTION_PATTERN.search(raw_text)
        if action_match:
            return self._parse_tool_call(action_match.group(1), raw_text)

        # Try to extract answer block
        answer_match = ANSWER_PATTERN.search(raw_text)
        if answer_match:
            return ParsedResponse(
                response_type=ResponseType.ANSWER,
                content=answer_match.group(1).strip(),
                raw_text=raw_text,
            )

        # Fallback: check for inline JSON tool calls
        json_match = JSON_PATTERN.search(raw_text)
        if json_match:
            try:
                data = json.loads(json_match.group(0))
                if "tool" in data:
                    return self._parse_tool_call(
                        json_match.group(0), raw_text
                    )
            except json.JSONDecodeError:
                pass

        # If no structured format found, treat entire response as answer
        return ParsedResponse(
            response_type=ResponseType.ANSWER,
            content=raw_text.strip(),
            confidence=0.7,
            raw_text=raw_text,
        )

    def _parse_tool_call(
        self, json_str: str, raw_text: str
    ) -> ParsedResponse:
        """Parse a tool call from JSON string."""
        try:
            data = json.loads(json_str.strip())
            tool_call = ToolCall(
                tool_name=data["tool"],
                parameters=data.get("parameters", {}),
                raw_text=json_str,
            )
            return ParsedResponse(
                response_type=ResponseType.TOOL_CALL,
                tool_call=tool_call,
                raw_text=raw_text,
            )
        except (json.JSONDecodeError, KeyError) as e:
            logger.warning(
                "tool_call_parse_error",
                error=str(e),
                raw_json=json_str[:200],
            )
            return ParsedResponse(
                response_type=ResponseType.ERROR,
                content=f"Failed to parse tool call: {e}",
                raw_text=raw_text,
            )

    def parse_evaluation(self, raw_text: str) -> dict:
        """Parse evaluation scores from LLM response."""
        json_match = JSON_PATTERN.search(raw_text)
        if not json_match:
            logger.warning("eval_parse_no_json", raw_text=raw_text[:200])
            return self._default_eval_scores()

        try:
            scores = json.loads(json_match.group(0))
            # Validate score ranges
            for key in ["relevance", "completeness", "accuracy", "clarity"]:
                if key in scores:
                    scores[key] = max(0, min(10, float(scores[key])))
            return scores
        except (json.JSONDecodeError, ValueError) as e:
            logger.warning("eval_parse_error", error=str(e))
            return self._default_eval_scores()

    @staticmethod
    def _default_eval_scores() -> dict:
        return {
            "relevance": 5.0,
            "completeness": 5.0,
            "accuracy": 5.0,
            "clarity": 5.0,
            "reasoning": "Failed to parse evaluation",
        }
