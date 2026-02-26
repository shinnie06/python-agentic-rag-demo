"""
TimelineAgent — specialist for MCU phase and chronological timeline queries.

Tools available (2):
  - search_by_phase: primary retrieval for phase-scoped content
  - search_mcu_knowledge: supplementary context for cross-phase lore

Max iterations: 3
"""
from __future__ import annotations

from mcu_rag.agents.base import AgentResult
from mcu_rag.agents.react_agent import run_react_loop
from mcu_rag.config import AGENT_MAX_ITERATIONS
from mcu_rag.generation.prompts import TIMELINE_AGENT_SYSTEM
from mcu_rag.tools.registry import TOOL_SCHEMAS

_TIMELINE_TOOLS = [
    s for s in TOOL_SCHEMAS
    if s["function"]["name"] in {"search_by_phase", "search_mcu_knowledge"}
]

_MAX_ITER = min(3, AGENT_MAX_ITERATIONS)


class TimelineAgent:
    """
    Specialist agent for MCU phase and timeline queries.

    Exposed tools: search_by_phase, search_mcu_knowledge
    Max iterations: 3

    Usage:
        agent = TimelineAgent()
        result = agent.run("What films were in MCU Phase 3?")
    """

    def run(self, query: str, conversation_context: str = "") -> AgentResult:
        return run_react_loop(
            query=query,
            system_prompt=TIMELINE_AGENT_SYSTEM,
            tool_schemas=_TIMELINE_TOOLS,
            max_iterations=_MAX_ITER,
            agent_name="TimelineAgent",
            conversation_context=conversation_context,
        )
