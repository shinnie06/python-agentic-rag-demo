"""
CharacterAgent — specialist for MCU character queries.

Tools available (2):
  - search_by_character: primary retrieval for the specific character
  - search_mcu_knowledge: supplementary context when character search is sparse

Max iterations: 3 (character queries typically need 1-2 tool calls max)
"""
from __future__ import annotations

from mcu_rag.agents.base import AgentResult
from mcu_rag.agents.react_agent import run_react_loop
from mcu_rag.config import AGENT_MAX_ITERATIONS
from mcu_rag.generation.prompts import CHARACTER_AGENT_SYSTEM
from mcu_rag.tools.registry import TOOL_SCHEMAS

# Only expose the 2 tools relevant to character queries
_CHARACTER_TOOLS = [
    s for s in TOOL_SCHEMAS
    if s["function"]["name"] in {"search_by_character", "search_mcu_knowledge"}
]

_MAX_ITER = min(3, AGENT_MAX_ITERATIONS)


class CharacterAgent:
    """
    Specialist agent for MCU character profile queries.

    Exposed tools: search_by_character, search_mcu_knowledge
    Max iterations: 3

    Usage:
        agent = CharacterAgent()
        result = agent.run("What are Wanda Maximoff's powers?")
    """

    def run(self, query: str, conversation_context: str = "") -> AgentResult:
        return run_react_loop(
            query=query,
            system_prompt=CHARACTER_AGENT_SYSTEM,
            tool_schemas=_CHARACTER_TOOLS,
            max_iterations=_MAX_ITER,
            agent_name="CharacterAgent",
            conversation_context=conversation_context,
        )
