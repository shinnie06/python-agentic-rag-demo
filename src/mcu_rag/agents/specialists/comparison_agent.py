"""
ComparisonAgent — specialist for MCU entity comparison queries.

Design: Uses run_react_loop() but with a comparison-aware system prompt that
explicitly instructs the model to make at least 2 tool calls — one per entity.
The custom synthesize_fn formats the final answer as a structured comparison.

Tools available (3):
  - search_by_character: per-character retrieval
  - search_by_film: per-film retrieval
  - search_mcu_knowledge: fallback for concepts/events

Max iterations: 4 (needs at least 2 tool calls for meaningful comparison)
"""
from __future__ import annotations

import re

from mcu_rag.agents.base import AgentResult
from mcu_rag.agents.react_agent import run_react_loop
from mcu_rag.config import AGENT_MAX_ITERATIONS
from mcu_rag.generation.prompts import (
    COMPARISON_AGENT_SYSTEM,
    COMPARISON_SYNTHESIS_PROMPT,
    MCU_SYSTEM,
    format_context,
)
from mcu_rag.generation.llm import generate
from mcu_rag.tools.registry import TOOL_SCHEMAS

_COMPARISON_TOOLS = [
    s for s in TOOL_SCHEMAS
    if s["function"]["name"] in {
        "search_by_character",
        "search_by_film",
        "search_mcu_knowledge",
    }
]

_MAX_ITER = min(4, AGENT_MAX_ITERATIONS)


def _extract_entities(query: str) -> str:
    """
    Best-effort entity extraction from comparison queries.
    Returns a comma-separated string of entities for the synthesis prompt.
    Looks for patterns like "X vs Y", "X and Y", "X or Y".
    Falls back to the raw query if no entities found.
    """
    pattern = r"(.+?)\s+(?:vs\.?|versus|and|or|compared? (?:to|with))\s+(.+)"
    m = re.search(pattern, query, re.IGNORECASE)
    if m:
        return f"{m.group(1).strip()} vs {m.group(2).strip()}"
    return query


def _comparison_synthesize(query: str, chunks: list[dict]) -> str:
    """Custom synthesis: format retrieved facts as a structured comparison."""
    entities = _extract_entities(query)
    context = format_context(chunks)
    prompt = COMPARISON_SYNTHESIS_PROMPT.format(entities=entities, context=context)
    try:
        return generate(prompt, system=MCU_SYSTEM).strip()
    except Exception:
        return (
            "I retrieved information about both entities but could not synthesize "
            "a comparison. Please try rephrasing your question."
        )


class ComparisonAgent:
    """
    Specialist agent for MCU entity comparison queries ("X vs Y").

    Exposed tools: search_by_character, search_by_film, search_mcu_knowledge
    Max iterations: 4 (to allow 2 entity retrievals + optional follow-up)
    Custom synthesis: formats answer as a structured comparison.

    Usage:
        agent = ComparisonAgent()
        result = agent.run("Compare Thor and Captain America's strength")
    """

    def run(self, query: str, conversation_context: str = "") -> AgentResult:
        return run_react_loop(
            query=query,
            system_prompt=COMPARISON_AGENT_SYSTEM,
            tool_schemas=_COMPARISON_TOOLS,
            max_iterations=_MAX_ITER,
            synthesize_fn=_comparison_synthesize,
            agent_name="ComparisonAgent",
            conversation_context=conversation_context,
        )
