"""
Unit tests for MCUReActAgent.

All Ollama calls are mocked via conftest fixtures.
Tests cover: final-answer path, tool-then-answer path, iteration cap, trace shape.
"""
from __future__ import annotations

import pytest

from mcu_rag.agents.base import AgentResult, AgentTrace, AgentStep
from mcu_rag.agents.react_agent import MCUReActAgent, _deduplicate_chunks, _extract_tool_calls
from mcu_rag.config import AGENT_MAX_ITERATIONS


# ── Helper / utility tests ─────────────────────────────────────────────────────

class TestDeduplicateChunks:
    def test_removes_duplicates_by_text_prefix(self):
        chunks = [
            {"text": "A" * 300, "metadata": {}},
            {"text": "A" * 300, "metadata": {}},   # duplicate
            {"text": "B" * 300, "metadata": {}},
        ]
        result = _deduplicate_chunks(chunks)
        assert len(result) == 2

    def test_empty_input(self):
        assert _deduplicate_chunks([]) == []

    def test_preserves_order_of_first_occurrence(self):
        chunks = [
            {"text": "First unique", "metadata": {}},
            {"text": "Second unique", "metadata": {}},
            {"text": "First unique", "metadata": {}},  # dup of first
        ]
        result = _deduplicate_chunks(chunks)
        assert result[0]["text"] == "First unique"
        assert result[1]["text"] == "Second unique"


class TestExtractToolCalls:
    """Test the safe tool-call extractor against different Ollama response shapes."""

    def test_none_tool_calls_returns_empty(self):
        from unittest.mock import MagicMock
        msg = MagicMock()
        msg.tool_calls = None
        assert _extract_tool_calls(msg) == []

    def test_empty_list_returns_empty(self):
        from unittest.mock import MagicMock
        msg = MagicMock()
        msg.tool_calls = []
        assert _extract_tool_calls(msg) == []

    def test_object_style_tool_call(self):
        from unittest.mock import MagicMock
        fn = MagicMock(); fn.name = "search_mcu_knowledge"; fn.arguments = {"query": "Iron Man"}
        tc = MagicMock(); tc.function = fn
        msg = MagicMock(); msg.tool_calls = [tc]
        result = _extract_tool_calls(msg)
        assert len(result) == 1
        assert result[0]["name"] == "search_mcu_knowledge"
        assert result[0]["arguments"] == {"query": "Iron Man"}

    def test_dict_style_tool_call(self):
        msg = {
            "tool_calls": [
                {"function": {"name": "search_by_character", "arguments": {"character_name": "Thor"}}}
            ]
        }
        result = _extract_tool_calls(msg)
        assert result[0]["name"] == "search_by_character"
        assert result[0]["arguments"]["character_name"] == "Thor"

    def test_string_arguments_parsed_as_json(self):
        """Some ollama versions return arguments as a JSON string."""
        import json
        from unittest.mock import MagicMock
        fn = MagicMock()
        fn.name = "search_by_film"
        fn.arguments = json.dumps({"film_title": "Endgame"})  # string, not dict
        tc = MagicMock(); tc.function = fn
        msg = MagicMock(); msg.tool_calls = [tc]
        result = _extract_tool_calls(msg)
        assert result[0]["arguments"] == {"film_title": "Endgame"}


# ── AgentResult shape validation ──────────────────────────────────────────────

def _validate_agent_result(result: AgentResult):
    """Shared assertions that every AgentResult must satisfy."""
    assert isinstance(result, AgentResult)
    assert isinstance(result.answer, str)
    assert len(result.answer) > 0
    assert isinstance(result.trace, AgentTrace)
    assert isinstance(result.trace.steps, list)
    assert isinstance(result.chunks, list)
    assert isinstance(result.context, str)
    assert result.mode == "agent"


# ── Core loop tests ───────────────────────────────────────────────────────────

class TestMCUReActAgentLoop:

    def test_final_answer_on_first_call(self, mock_ollama_final_answer):
        """When model returns text (no tool_calls), loop stops after 1 iteration."""
        agent = MCUReActAgent()
        result = agent.run("Who is Iron Man?")
        _validate_agent_result(result)
        assert "Iron Man" in result.answer or "Tony Stark" in result.answer
        assert result.trace.total_iterations == 1
        assert result.trace.steps == []        # no tool calls → no steps
        assert not result.trace.aborted

    def test_tool_then_final_answer(self, mock_ollama_tool_then_answer, sample_chunks):
        """When model calls one tool then returns final answer."""
        agent = MCUReActAgent()
        result = agent.run("Tell me about Iron Man")
        _validate_agent_result(result)
        assert result.trace.total_iterations == 2
        assert len(result.trace.steps) == 1
        step = result.trace.steps[0]
        assert isinstance(step, AgentStep)
        assert step.tool_name == "search_mcu_knowledge"
        assert step.iteration == 1
        assert not result.trace.aborted

    def test_step_records_thought(self, mock_ollama_tool_then_answer):
        """AgentStep.thought should capture any text before the tool call."""
        agent = MCUReActAgent()
        result = agent.run("What are Iron Man's powers?")
        step = result.trace.steps[0]
        assert isinstance(step.thought, str)  # may be empty or have text

    def test_chunks_accumulated_from_tool(self, mock_ollama_tool_then_answer, sample_chunks):
        """Chunks returned by tools are collected into result.chunks."""
        agent = MCUReActAgent()
        result = agent.run("Iron Man facts")
        assert len(result.chunks) == len(sample_chunks)

    def test_context_formatted_from_chunks(self, mock_ollama_tool_then_answer, sample_chunks):
        """result.context should be a non-empty string when chunks are found."""
        agent = MCUReActAgent()
        result = agent.run("Iron Man facts")
        assert "[Source:" in result.context

    def test_iteration_cap_triggers_abort(self, mock_ollama_always_tool):
        """When model never stops calling tools, abort gracefully at AGENT_MAX_ITERATIONS."""
        agent = MCUReActAgent()
        result = agent.run("Endless question")
        _validate_agent_result(result)
        assert result.trace.aborted
        assert result.trace.total_iterations == AGENT_MAX_ITERATIONS
        assert AGENT_MAX_ITERATIONS > 0

    def test_aborted_trace_has_abort_reason(self, mock_ollama_always_tool):
        agent = MCUReActAgent()
        result = agent.run("Loop forever")
        assert result.trace.abort_reason != ""

    def test_aborted_still_returns_answer(self, mock_ollama_always_tool):
        """Even on abort, the agent must return a non-empty answer string."""
        agent = MCUReActAgent()
        result = agent.run("Any question")
        assert len(result.answer.strip()) > 0

    def test_ollama_error_returns_error_result(self, monkeypatch):
        """If Ollama is unreachable, return a graceful error AgentResult."""
        def raise_error():
            m = __import__("unittest.mock", fromlist=["MagicMock"]).MagicMock()
            m.chat.side_effect = RuntimeError("Connection refused")
            return m
        monkeypatch.setattr("mcu_rag.agents.react_agent._get_ollama_client", raise_error)
        agent = MCUReActAgent()
        result = agent.run("Any question")
        _validate_agent_result(result)
        assert result.trace.aborted
        assert "error" in result.answer.lower() or "failed" in result.answer.lower()

    def test_chunks_deduplicated_across_iterations(self, monkeypatch, sample_chunks):
        """Same chunks returned by two tool calls should appear only once in result."""
        import mcu_rag.tools.registry as reg_module
        monkeypatch.setattr(
            reg_module, "execute_tool",
            lambda name, args: {"chunks": sample_chunks, "sources": ["Iron Man"]},
        )
        # Patch generate for the fallback synthesis
        monkeypatch.setattr("mcu_rag.agents.react_agent.generate", lambda *a, **kw: "answer")

        call_count = {"n": 0}
        from unittest.mock import MagicMock
        def fake_chat(*args, **kwargs):
            call_count["n"] += 1
            if call_count["n"] < AGENT_MAX_ITERATIONS:
                fn = MagicMock(); fn.name = "search_mcu_knowledge"; fn.arguments = {"query": "q"}
                tc = MagicMock(); tc.function = fn
                msg = MagicMock(); msg.content = ""; msg.tool_calls = [tc]
                r = MagicMock(); r.message = msg
                return r
            # Final call: return final answer
            msg = MagicMock(); msg.content = "Final answer."; msg.tool_calls = None
            r = MagicMock(); r.message = msg
            return r

        client = MagicMock()
        client.chat.side_effect = fake_chat
        monkeypatch.setattr("mcu_rag.agents.react_agent._get_ollama_client", lambda: client)

        agent = MCUReActAgent()
        result = agent.run("A complex question")
        # Despite multiple iterations returning the same chunks, result.chunks should be deduplicated
        seen_texts = set()
        for c in result.chunks:
            key = c.get("text", "")[:200]
            assert key not in seen_texts, "Duplicate chunk in result!"
            seen_texts.add(key)
