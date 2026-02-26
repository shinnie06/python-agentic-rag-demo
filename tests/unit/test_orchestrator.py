"""
Unit tests for OrchestratorAgent: intent classification and specialist routing.

All Ollama calls are mocked — no live server required.
"""
from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from mcu_rag.agents.orchestrator import OrchestratorAgent, _classify_intent, _VALID_INTENTS, _DEFAULT_INTENT
from mcu_rag.agents.base import AgentResult, AgentTrace


# ── Fixtures ───────────────────────────────────────────────────────────────────

STUB_RESULT = AgentResult(
    answer="Stubbed agent answer.",
    trace=AgentTrace(
        steps=[],
        total_iterations=1,
        aborted=False,
        agent_name="StubAgent",
    ),
    chunks=[],
    context="",
)


def _make_intent_response(intent_text: str):
    """Build a mock Ollama response that returns intent_text as content."""
    msg = MagicMock()
    msg.content = intent_text
    resp = MagicMock()
    resp.message = msg
    return resp


# ── _classify_intent unit tests ────────────────────────────────────────────────

class TestClassifyIntent:

    def test_valid_intent_character(self, monkeypatch):
        """Returns 'character' when LLM outputs 'character'."""
        monkeypatch.setattr(
            "mcu_rag.agents.orchestrator.ollama.Client",
            lambda **kw: MagicMock(chat=MagicMock(return_value=_make_intent_response("character"))),
        )
        assert _classify_intent("Who is Iron Man?") == "character"

    def test_valid_intent_comparison(self, monkeypatch):
        monkeypatch.setattr(
            "mcu_rag.agents.orchestrator.ollama.Client",
            lambda **kw: MagicMock(chat=MagicMock(return_value=_make_intent_response("comparison"))),
        )
        assert _classify_intent("Compare Thor vs Captain America") == "comparison"

    def test_normalises_uppercase(self, monkeypatch):
        """LLM output is normalised to lowercase."""
        monkeypatch.setattr(
            "mcu_rag.agents.orchestrator.ollama.Client",
            lambda **kw: MagicMock(chat=MagicMock(return_value=_make_intent_response("CHARACTER\n"))),
        )
        assert _classify_intent("What are Loki's powers?") == "character"

    def test_normalises_trailing_punctuation(self, monkeypatch):
        """Trailing punctuation/newlines don't break classification."""
        monkeypatch.setattr(
            "mcu_rag.agents.orchestrator.ollama.Client",
            lambda **kw: MagicMock(chat=MagicMock(return_value=_make_intent_response("film."))),
        )
        assert _classify_intent("What happened in Endgame?") == "film"

    def test_unknown_intent_falls_back_to_general(self, monkeypatch):
        """Unrecognised LLM output falls back to 'general'."""
        monkeypatch.setattr(
            "mcu_rag.agents.orchestrator.ollama.Client",
            lambda **kw: MagicMock(chat=MagicMock(return_value=_make_intent_response("unknown_category"))),
        )
        assert _classify_intent("something weird") == _DEFAULT_INTENT

    def test_ollama_exception_falls_back_to_general(self, monkeypatch):
        """Ollama failure falls back to 'general', does not raise."""
        monkeypatch.setattr(
            "mcu_rag.agents.orchestrator.ollama.Client",
            lambda **kw: MagicMock(chat=MagicMock(side_effect=RuntimeError("connection refused"))),
        )
        assert _classify_intent("any query") == _DEFAULT_INTENT

    @pytest.mark.parametrize("intent", sorted(_VALID_INTENTS))
    def test_all_valid_intents_accepted(self, monkeypatch, intent):
        """All valid intent strings are returned as-is."""
        monkeypatch.setattr(
            "mcu_rag.agents.orchestrator.ollama.Client",
            lambda **kw: MagicMock(chat=MagicMock(return_value=_make_intent_response(intent))),
        )
        assert _classify_intent("test query") == intent


# ── OrchestratorAgent routing tests ───────────────────────────────────────────

class TestOrchestratorRouting:
    """Test that each intent routes to the correct specialist agent."""

    def _make_orchestrator_with_intent(self, monkeypatch, intent: str) -> OrchestratorAgent:
        """Patch _classify_intent to return a fixed intent."""
        monkeypatch.setattr(
            "mcu_rag.agents.orchestrator._classify_intent",
            lambda query: intent,
        )
        return OrchestratorAgent()

    def _stub_specialist(self, monkeypatch, orchestrator: OrchestratorAgent, attr: str):
        """Replace a specialist's run() with a stub returning STUB_RESULT."""
        stub = MagicMock(return_value=STUB_RESULT)
        getattr(orchestrator, attr).run = stub
        return stub

    def test_character_intent_routes_to_character_agent(self, monkeypatch):
        orch = self._make_orchestrator_with_intent(monkeypatch, "character")
        stub = self._stub_specialist(monkeypatch, orch, "_character")
        result = orch.run("Who is Thor?")
        stub.assert_called_once()
        assert result.intent == "character"
        assert result.routed_to == "StubAgent"

    def test_film_intent_routes_to_general_agent(self, monkeypatch):
        """Film queries use MCUReActAgent (general)."""
        orch = self._make_orchestrator_with_intent(monkeypatch, "film")
        stub = self._stub_specialist(monkeypatch, orch, "_general")
        result = orch.run("What happened in WandaVision?")
        stub.assert_called_once()
        assert result.intent == "film"

    def test_phase_intent_routes_to_timeline_agent(self, monkeypatch):
        orch = self._make_orchestrator_with_intent(monkeypatch, "phase")
        stub = self._stub_specialist(monkeypatch, orch, "_timeline")
        result = orch.run("What's in Phase 4?")
        stub.assert_called_once()
        assert result.intent == "phase"

    def test_comparison_intent_routes_to_comparison_agent(self, monkeypatch):
        orch = self._make_orchestrator_with_intent(monkeypatch, "comparison")
        stub = self._stub_specialist(monkeypatch, orch, "_comparison")
        result = orch.run("Compare Thor and Iron Man")
        stub.assert_called_once()
        assert result.intent == "comparison"

    def test_quiz_intent_routes_to_quiz_agent(self, monkeypatch):
        orch = self._make_orchestrator_with_intent(monkeypatch, "quiz")
        stub = self._stub_specialist(monkeypatch, orch, "_quiz")
        result = orch.run("Quiz me on Spider-Man")
        stub.assert_called_once()
        assert result.intent == "quiz"

    def test_general_intent_routes_to_general_agent(self, monkeypatch):
        orch = self._make_orchestrator_with_intent(monkeypatch, "general")
        stub = self._stub_specialist(monkeypatch, orch, "_general")
        result = orch.run("How do the Infinity Stones work?")
        stub.assert_called_once()
        assert result.intent == "general"

    def test_unknown_intent_routes_to_general_agent(self, monkeypatch):
        """Unrecognised intent falls through to general."""
        orch = self._make_orchestrator_with_intent(monkeypatch, "unexpected_value")
        stub = self._stub_specialist(monkeypatch, orch, "_general")
        result = orch.run("something unusual")
        stub.assert_called_once()

    def test_result_enriched_with_intent_and_routed_to(self, monkeypatch):
        """AgentResult always has intent and routed_to populated after orchestration."""
        orch = self._make_orchestrator_with_intent(monkeypatch, "character")
        self._stub_specialist(monkeypatch, orch, "_character")
        result = orch.run("Who is Loki?")
        assert isinstance(result.intent, str) and len(result.intent) > 0
        assert isinstance(result.routed_to, str) and len(result.routed_to) > 0

    def test_only_one_specialist_called_per_query(self, monkeypatch):
        """Each query routes to exactly one specialist — no double-dispatch."""
        orch = self._make_orchestrator_with_intent(monkeypatch, "character")
        char_stub  = self._stub_specialist(monkeypatch, orch, "_character")
        comp_stub  = self._stub_specialist(monkeypatch, orch, "_comparison")
        quiz_stub  = self._stub_specialist(monkeypatch, orch, "_quiz")
        timeline_stub = self._stub_specialist(monkeypatch, orch, "_timeline")

        orch.run("Who is Thanos?")

        char_stub.assert_called_once()
        comp_stub.assert_not_called()
        quiz_stub.assert_not_called()
        timeline_stub.assert_not_called()
