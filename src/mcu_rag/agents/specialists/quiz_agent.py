"""
QuizAgent — specialist for MCU trivia quiz generation.

Loop structure:
  1. Retrieve MCU facts via search_mcu_knowledge or search_by_character
  2. Model synthesizes a quiz question from retrieved context
  3. Optionally calls evaluate_answer for self-validation

Tools available (3):
  - search_mcu_knowledge
  - search_by_character
  - evaluate_answer

Max iterations: 3
Custom synthesize_fn: formats answer as a structured quiz question.
"""
from __future__ import annotations

from mcu_rag.agents.base import AgentResult
from mcu_rag.agents.react_agent import run_react_loop
from mcu_rag.config import AGENT_MAX_ITERATIONS
from mcu_rag.generation.prompts import QUIZ_AGENT_SYSTEM, QUIZ_SYNTHESIS_PROMPT
from mcu_rag.generation.llm import generate
from mcu_rag.generation.prompts import format_context, MCU_SYSTEM
from mcu_rag.tools.registry import TOOL_SCHEMAS

_QUIZ_TOOLS = [
    s for s in TOOL_SCHEMAS
    if s["function"]["name"] in {
        "search_mcu_knowledge",
        "search_by_character",
        "evaluate_answer",
    }
]

_MAX_ITER = min(3, AGENT_MAX_ITERATIONS)


def _quiz_synthesize(query: str, chunks: list[dict]) -> str:
    """Custom synthesis: format retrieved facts as a trivia quiz question."""
    context = format_context(chunks)
    prompt = QUIZ_SYNTHESIS_PROMPT.format(context=context)
    try:
        return generate(prompt, system=MCU_SYSTEM).strip()
    except Exception:
        return (
            "I found some MCU facts but could not generate a quiz question. "
            "Please try again with a more specific topic."
        )


class QuizAgent:
    """
    Specialist agent for MCU trivia quiz generation.

    Exposed tools: search_mcu_knowledge, search_by_character, evaluate_answer
    Max iterations: 3
    Custom synthesis: formats answer as a multiple-choice trivia question.

    Usage:
        agent = QuizAgent()
        result = agent.run("Generate a quiz question about Iron Man")
    """

    def run(self, query: str, conversation_context: str = "") -> AgentResult:
        return run_react_loop(
            query=query,
            system_prompt=QUIZ_AGENT_SYSTEM,
            tool_schemas=_QUIZ_TOOLS,
            max_iterations=_MAX_ITER,
            synthesize_fn=_quiz_synthesize,
            agent_name="QuizAgent",
            conversation_context=conversation_context,
        )
