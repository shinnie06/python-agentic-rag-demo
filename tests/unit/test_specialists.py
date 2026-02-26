"""
Unit tests for all four specialist agents.

Tests verify:
  - Each specialist uses run_react_loop() with the correct system prompt and tool subset
  - Tool schema whitelisting (each specialist only exposes its designated tools)
  - AgentResult shape contract is satisfied
  - agent_name is correctly set in AgentTrace
  - Custom synthesize_fn is used by QuizAgent and ComparisonAgent

All Ollama calls are mocked via conftest.py fixtures (mock_ollama_tool_then_answer).
"""
from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from mcu_rag.agents.specialists.character_agent import CharacterAgent, _CHARACTER_TOOLS
from mcu_rag.agents.specialists.timeline_agent import TimelineAgent, _TIMELINE_TOOLS
from mcu_rag.agents.specialists.quiz_agent import QuizAgent, _QUIZ_TOOLS
from mcu_rag.agents.specialists.comparison_agent import (
    ComparisonAgent, _COMPARISON_TOOLS, _extract_entities,
)
from mcu_rag.agents.base import AgentResult, AgentTrace
from mcu_rag.config import AGENT_MAX_ITERATIONS


# ── Tool schema whitelist tests ────────────────────────────────────────────────

class TestToolWhitelists:
    """Each specialist exposes only its designated tools."""

    def _tool_names(self, schemas):
        return {s["function"]["name"] for s in schemas}

    def test_character_agent_tools(self):
        names = self._tool_names(_CHARACTER_TOOLS)
        assert names == {"search_by_character", "search_mcu_knowledge"}
        assert "search_by_film" not in names
        assert "search_by_phase" not in names

    def test_timeline_agent_tools(self):
        names = self._tool_names(_TIMELINE_TOOLS)
        assert names == {"search_by_phase", "search_mcu_knowledge"}
        assert "search_by_character" not in names

    def test_quiz_agent_tools(self):
        names = self._tool_names(_QUIZ_TOOLS)
        assert names == {"search_mcu_knowledge", "search_by_character", "evaluate_answer"}
        assert "search_by_phase" not in names

    def test_comparison_agent_tools(self):
        names = self._tool_names(_COMPARISON_TOOLS)
        assert names == {"search_by_character", "search_by_film", "search_mcu_knowledge"}
        assert "search_by_phase" not in names
        assert "evaluate_answer" not in names


# ── CharacterAgent ─────────────────────────────────────────────────────────────

class TestCharacterAgent:

    def test_run_returns_agent_result(self, mock_ollama_tool_then_answer):
        agent = CharacterAgent()
        result = agent.run("What are Iron Man's powers?")
        assert isinstance(result, AgentResult)
        assert len(result.answer.strip()) > 0

    def test_agent_name_in_trace(self, mock_ollama_tool_then_answer):
        agent = CharacterAgent()
        result = agent.run("Who is Thor?")
        assert result.trace.agent_name == "CharacterAgent"

    def test_respects_max_iterations(self, mock_ollama_always_tool):
        """Character agent aborts cleanly at its iteration cap (≤3)."""
        agent = CharacterAgent()
        result = agent.run("Tell me about Wanda")
        assert result.trace.total_iterations <= 3
        assert result.trace.aborted

    def test_result_shape(self, mock_ollama_tool_then_answer):
        agent = CharacterAgent()
        result = agent.run("Who is Captain America?")
        assert isinstance(result.answer, str)
        assert isinstance(result.chunks, list)
        assert isinstance(result.context, str)
        assert isinstance(result.trace, AgentTrace)
        assert result.trace.total_iterations >= 1


# ── TimelineAgent ─────────────────────────────────────────────────────────────

class TestTimelineAgent:

    def test_run_returns_agent_result(self, mock_ollama_tool_then_answer):
        agent = TimelineAgent()
        result = agent.run("What happened in MCU Phase 3?")
        assert isinstance(result, AgentResult)
        assert len(result.answer.strip()) > 0

    def test_agent_name_in_trace(self, mock_ollama_tool_then_answer):
        agent = TimelineAgent()
        result = agent.run("List Phase 4 shows")
        assert result.trace.agent_name == "TimelineAgent"

    def test_respects_max_iterations(self, mock_ollama_always_tool):
        agent = TimelineAgent()
        result = agent.run("Explain Phase 5")
        assert result.trace.total_iterations <= 3
        assert result.trace.aborted

    def test_result_shape(self, mock_ollama_tool_then_answer):
        agent = TimelineAgent()
        result = agent.run("What films are in MCU Phase 1?")
        assert isinstance(result.answer, str)
        assert isinstance(result.chunks, list)
        assert isinstance(result.trace, AgentTrace)


# ── QuizAgent ─────────────────────────────────────────────────────────────────

class TestQuizAgent:

    def test_run_returns_agent_result(self, mock_ollama_tool_then_answer):
        agent = QuizAgent()
        result = agent.run("Generate a quiz question about Iron Man")
        assert isinstance(result, AgentResult)
        assert len(result.answer.strip()) > 0

    def test_agent_name_in_trace(self, mock_ollama_tool_then_answer):
        agent = QuizAgent()
        result = agent.run("Quiz me on Thanos")
        assert result.trace.agent_name == "QuizAgent"

    def test_respects_max_iterations(self, mock_ollama_always_tool):
        agent = QuizAgent()
        result = agent.run("Quiz about Spider-Man")
        assert result.trace.total_iterations <= 3
        assert result.trace.aborted

    def test_custom_synthesize_used_on_abort(self, monkeypatch, sample_chunks):
        """When agent aborts, _quiz_synthesize is called (not default synthesize)."""
        from mcu_rag.agents.specialists import quiz_agent as qa_mod

        monkeypatch.setattr(
            "mcu_rag.agents.react_agent.execute_tool",
            lambda name, args: {"chunks": sample_chunks, "sources": ["Iron Man"]},
        )

        synthesize_calls = []

        def fake_quiz_syn(query, chunks):
            synthesize_calls.append((query, chunks))
            return "QUIZ: What is Tony Stark's alias? A) Thor B) Iron Man C) Hulk D) Loki. Correct: B"

        monkeypatch.setattr(qa_mod, "_quiz_synthesize", fake_quiz_syn)

        client = MagicMock()
        fn = MagicMock(); fn.name = "search_mcu_knowledge"; fn.arguments = {"query": "test"}
        tc = MagicMock(); tc.function = fn
        msg = MagicMock(); msg.content = ""; msg.tool_calls = [tc]
        resp = MagicMock(); resp.message = msg
        client.chat.return_value = resp

        monkeypatch.setattr("mcu_rag.agents.react_agent._get_ollama_client", lambda: client)

        agent = QuizAgent()
        result = agent.run("Quiz question about Iron Man")

        assert result.trace.aborted
        assert len(synthesize_calls) == 1
        assert "QUIZ" in result.answer


# ── ComparisonAgent ───────────────────────────────────────────────────────────

class TestComparisonAgent:

    def test_run_returns_agent_result(self, mock_ollama_tool_then_answer):
        agent = ComparisonAgent()
        result = agent.run("Compare Thor and Captain America")
        assert isinstance(result, AgentResult)
        assert len(result.answer.strip()) > 0

    def test_agent_name_in_trace(self, mock_ollama_tool_then_answer):
        agent = ComparisonAgent()
        result = agent.run("Thor vs Iron Man")
        assert result.trace.agent_name == "ComparisonAgent"

    def test_respects_max_iterations(self, mock_ollama_always_tool):
        agent = ComparisonAgent()
        result = agent.run("Compare Thor and Loki and Odin")
        assert result.trace.total_iterations <= 4
        assert result.trace.aborted


# ── _extract_entities helper ──────────────────────────────────────────────────

class TestExtractEntities:
    """Test the entity extraction utility used by ComparisonAgent."""

    def test_vs_pattern(self):
        assert "Thor" in _extract_entities("Compare Thor vs Iron Man")
        assert "Iron Man" in _extract_entities("Compare Thor vs Iron Man")

    def test_versus_pattern(self):
        result = _extract_entities("Thor versus Captain America")
        assert "Thor" in result
        assert "Captain America" in result

    def test_and_pattern(self):
        result = _extract_entities("Spider-Man and Iron Man comparison")
        assert "Spider-Man" in result

    def test_fallback_returns_original_query(self):
        query = "some random text without comparison keywords"
        result = _extract_entities(query)
        assert result == query


# ── Cross-specialist: all agents satisfy AgentResult shape contract ───────────

@pytest.mark.parametrize("AgentClass,query", [
    (CharacterAgent,  "Who is Thor?"),
    (TimelineAgent,   "What is in Phase 3?"),
    (QuizAgent,       "Quiz on Spider-Man"),
    (ComparisonAgent, "Compare Thor and Iron Man"),
])
def test_all_specialists_satisfy_shape_contract(
    monkeypatch, mock_ollama_tool_then_answer, AgentClass, query
):
    """All specialist agents return a valid AgentResult regardless of intent."""
    agent = AgentClass()
    result = agent.run(query)

    assert isinstance(result, AgentResult)
    assert isinstance(result.answer, str) and len(result.answer) > 0
    assert isinstance(result.chunks, list)
    assert isinstance(result.context, str)
    assert isinstance(result.trace, AgentTrace)
    assert result.trace.total_iterations >= 1
    assert result.trace.total_iterations <= AGENT_MAX_ITERATIONS
