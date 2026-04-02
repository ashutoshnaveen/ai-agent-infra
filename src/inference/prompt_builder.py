"""Prompt builder with Jinja2 templates for structured prompts."""

from typing import Optional
from jinja2 import Environment, BaseLoader


AGENT_SYSTEM_TEMPLATE = """You are an AI assistant with access to tools and a knowledge base.

Available tools:
{% for tool in tools %}
- {{ tool.name }}: {{ tool.description }}
  Parameters: {{ tool.parameters }}
{% endfor %}

Instructions:
1. Analyze the user's query carefully
2. Decide if you need to use any tools or search the knowledge base
3. If using a tool, respond with a JSON action block
4. If you have enough information, provide a direct answer
5. Always cite retrieved sources when applicable

To use a tool, respond with exactly:
```action
{"tool": "<tool_name>", "parameters": {<params>}}
```

To provide a final answer, respond with:
```answer
<your response>
```"""


RETRIEVAL_AUGMENTED_TEMPLATE = """Use the following context to answer the question.
If the context doesn't contain relevant information, say so.

Context:
{% for doc in documents %}
[Source {{ loop.index }}] {{ doc.content }}
{% endfor %}

Question: {{ query }}

Provide a clear, structured answer citing the source numbers when used."""


EVALUATION_TEMPLATE = """Evaluate the following AI response on these criteria:
1. Relevance (0-10): How well does it address the query?
2. Completeness (0-10): Does it cover all aspects?
3. Accuracy (0-10): Is the information correct based on the context?
4. Clarity (0-10): Is it well-structured and easy to understand?

Query: {{ query }}
Context provided: {{ context_summary }}
Response: {{ response }}

Respond with JSON:
{"relevance": <score>, "completeness": <score>, "accuracy": <score>, "clarity": <score>, "reasoning": "<brief explanation>"}"""


class PromptBuilder:
    """Builds structured prompts using Jinja2 templates."""

    def __init__(self):
        self._env = Environment(loader=BaseLoader())
        self._templates = {
            "agent_system": self._env.from_string(AGENT_SYSTEM_TEMPLATE),
            "retrieval": self._env.from_string(RETRIEVAL_AUGMENTED_TEMPLATE),
            "evaluation": self._env.from_string(EVALUATION_TEMPLATE),
        }

    def build_agent_system_prompt(self, tools: list[dict]) -> str:
        """Build the system prompt for the agent with tool descriptions."""
        return self._templates["agent_system"].render(tools=tools)

    def build_retrieval_prompt(
        self, query: str, documents: list[dict]
    ) -> str:
        """Build a RAG prompt with retrieved context."""
        return self._templates["retrieval"].render(
            query=query, documents=documents
        )

    def build_evaluation_prompt(
        self,
        query: str,
        response: str,
        context_summary: Optional[str] = None,
    ) -> str:
        """Build an evaluation prompt for response quality scoring."""
        return self._templates["evaluation"].render(
            query=query,
            response=response,
            context_summary=context_summary or "None provided",
        )

    def build_planning_prompt(self, query: str, history: list[dict]) -> str:
        """Build a planning prompt for the agent to decide next steps."""
        history_text = ""
        for step in history:
            history_text += f"\nStep {step['step']}: {step['action']}"
            if step.get("result"):
                history_text += f"\n  Result: {step['result'][:200]}"

        return (
            f"Given the following query and action history, decide the next step.\n\n"
            f"Query: {query}\n\n"
            f"History:{history_text}\n\n"
            f"What should be the next action? If you have enough information, "
            f"provide the final answer. Otherwise, specify which tool to use next.\n\n"
            f"Respond with either a tool action or final answer."
        )

    def register_template(self, name: str, template_str: str):
        """Register a custom prompt template."""
        self._templates[name] = self._env.from_string(template_str)

    def render(self, template_name: str, **kwargs) -> str:
        """Render a named template with the given context."""
        if template_name not in self._templates:
            raise ValueError(f"Unknown template: {template_name}")
        return self._templates[template_name].render(**kwargs)
