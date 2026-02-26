"""
OrchestratorAgent — intent classification + specialist routing.

Design philosophy:
  - Intent classification uses a simple LLM text-generation call (NOT tool-calling).
    This is cheaper, faster, and more reliable for routing decisions on an 8B model.
  - The orchestrator does NOT have its own ReAct loop. It classifies intent,
    delegates to the appropriate specialist, then enriches the AgentResult.
  - Falls back to MCUReActAgent (general-purpose) for unrecognised intent.

Intent → Agent mapping:
  "character"  → CharacterAgent
  "film"       → (uses MCUReActAgent with search_by_film)
  "phase"      → TimelineAgent
  "comparison" → ComparisonAgent
  "quiz"       → QuizAgent
  "general"    → MCUReActAgent  (fallback)

Note: "film" queries use MCUReActAgent because the general agent already
handles film queries well via search_by_film, and adding a FilmAgent would
be redundant for Phase 2 scope.
"""
from __future__ import annotations

import re

from mcu_rag.agents.base import AgentResult
from mcu_rag.agents.react_agent import MCUReActAgent
from mcu_rag.agents.specialists.character_agent import CharacterAgent
from mcu_rag.agents.specialists.timeline_agent import TimelineAgent
from mcu_rag.agents.specialists.quiz_agent import QuizAgent
from mcu_rag.agents.specialists.comparison_agent import ComparisonAgent
from mcu_rag.config import LLM_MODEL, OLLAMA_BASE_URL, OLLAMA_NUM_CTX
from mcu_rag.generation.prompts import ORCHESTRATOR_INTENT_PROMPT

import ollama

# Valid intent labels (must match ORCHESTRATOR_INTENT_PROMPT categories)
_VALID_INTENTS = {"character", "film", "phase", "comparison", "quiz", "general"}

# Default intent if classification fails
_DEFAULT_INTENT = "general"


def _classify_intent(query: str) -> str:
    """
    Classify the query intent using a single LLM call (no tool-calling).
    Returns one of the _VALID_INTENTS strings.
    Falls back to 'general' on any error or unrecognised output.
    """
    prompt = ORCHESTRATOR_INTENT_PROMPT.format(query=query)
    try:
        client = ollama.Client(host=OLLAMA_BASE_URL)
        response = client.chat(
            model=LLM_MODEL,
            messages=[{"role": "user", "content": prompt}],
            options={"temperature": 0.0, "num_ctx": OLLAMA_NUM_CTX},  # deterministic routing
        )
        # Extract content from response (supports both object and dict shapes)
        msg = response.message if hasattr(response, "message") else response.get("message", {})
        raw = msg.content if hasattr(msg, "content") else msg.get("content", "")
        # Normalise: lowercase, strip, extract first word
        intent = re.split(r"[\s\n.,;:]", raw.strip().lower())[0]
        return intent if intent in _VALID_INTENTS else _DEFAULT_INTENT
    except Exception:
        return _DEFAULT_INTENT


class OrchestratorAgent:
    """
    Routes MCU queries to the appropriate specialist agent.

    Flow:
        1. Classify query intent via LLM text generation
        2. Dispatch to specialist (CharacterAgent, TimelineAgent, etc.)
        3. Enrich AgentResult with .intent and .routed_to
        4. Return enriched AgentResult

    Usage:
        agent = OrchestratorAgent()
        result = agent.run("Compare Thor and Captain America")
        print(result.intent)     # "comparison"
        print(result.routed_to)  # "ComparisonAgent"
        print(result.answer)
    """

    def __init__(self) -> None:
        self._character  = CharacterAgent()
        self._timeline   = TimelineAgent()
        self._quiz       = QuizAgent()
        self._comparison = ComparisonAgent()
        self._general    = MCUReActAgent()

    def run(self, query: str, conversation_context: str = "") -> AgentResult:
        intent = _classify_intent(query)

        if intent == "character":
            result = self._character.run(query, conversation_context=conversation_context)
        elif intent == "film":
            # MCUReActAgent handles film queries well via search_by_film
            result = self._general.run(query, conversation_context=conversation_context)
        elif intent == "phase":
            result = self._timeline.run(query, conversation_context=conversation_context)
        elif intent == "comparison":
            result = self._comparison.run(query, conversation_context=conversation_context)
        elif intent == "quiz":
            result = self._quiz.run(query, conversation_context=conversation_context)
        else:
            result = self._general.run(query, conversation_context=conversation_context)

        # Enrich result with routing metadata
        result.intent    = intent
        result.routed_to = result.trace.agent_name

        return result


# ── Module-level singleton ─────────────────────────────────────────────────────

_orchestrator: OrchestratorAgent | None = None


def get_orchestrator() -> OrchestratorAgent:
    """Return (or lazily create) the module-level orchestrator singleton."""
    global _orchestrator
    if _orchestrator is None:
        _orchestrator = OrchestratorAgent()
    return _orchestrator
