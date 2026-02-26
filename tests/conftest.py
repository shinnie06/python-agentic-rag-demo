"""
Shared pytest fixtures for the MCU agent test suite.

All fixtures that require Ollama are carefully isolated using monkeypatch
so that tests run without a live Ollama server.
"""
from __future__ import annotations

from unittest.mock import MagicMock

import pytest


# ── Sample data fixtures ───────────────────────────────────────────────────────

@pytest.fixture
def sample_chunks() -> list[dict]:
    """Minimal realistic chunk list for use across tests."""
    return [
        {
            "id": "chunk-001",
            "text": (
                "Tony Stark, also known as Iron Man, is a genius billionaire inventor. "
                "He built the Iron Man suit in a cave to escape captivity."
            ),
            "metadata": {"title": "Iron Man", "source": "wikipedia"},
            "score": 0.92,
            "rerank_score": 4.8,
        },
        {
            "id": "chunk-002",
            "text": (
                "Steve Rogers became Captain America after being injected with the super-soldier serum. "
                "He wielded a vibranium shield and led the Avengers."
            ),
            "metadata": {"title": "Captain America", "source": "fandom_wiki"},
            "score": 0.87,
            "rerank_score": 4.2,
        },
    ]


@pytest.fixture
def sample_context(sample_chunks) -> str:
    """Pre-formatted context string from sample_chunks."""
    from mcu_rag.generation.prompts import format_context
    return format_context(sample_chunks)


# ── Ollama mock helpers ────────────────────────────────────────────────────────

def _make_final_answer_response(text: str = "Iron Man is Tony Stark."):
    """Build a mock Ollama response that has a final text answer (no tool calls)."""
    msg = MagicMock()
    msg.content = text
    msg.tool_calls = None
    response = MagicMock()
    response.message = msg
    return response


def _make_tool_call_response(tool_name: str, tool_args: dict, thought: str = ""):
    """Build a mock Ollama response that calls one tool."""
    fn = MagicMock()
    fn.name = tool_name
    fn.arguments = tool_args

    tc = MagicMock()
    tc.function = fn

    msg = MagicMock()
    msg.content = thought
    msg.tool_calls = [tc]

    response = MagicMock()
    response.message = msg
    return response


# ── Client mock fixtures ───────────────────────────────────────────────────────

@pytest.fixture
def mock_ollama_final_answer(monkeypatch):
    """
    Patch _get_ollama_client() so the first (and only) call returns a final answer.
    Used to test the single-step path through the ReAct loop.
    """
    client = MagicMock()
    client.chat.return_value = _make_final_answer_response("Iron Man is Tony Stark [Source: Iron Man].")
    monkeypatch.setattr(
        "mcu_rag.agents.react_agent._get_ollama_client",
        lambda: client,
    )
    return client


@pytest.fixture
def mock_ollama_tool_then_answer(monkeypatch, sample_chunks):
    """
    Patch _get_ollama_client() to simulate:
      Call 1: model calls search_mcu_knowledge
      Call 2: model returns final answer
    Also patches execute_tool to return sample_chunks.
    """
    # Patch at the usage site — react_agent imported execute_tool directly,
    # so we must patch the name in that module's namespace.
    monkeypatch.setattr(
        "mcu_rag.agents.react_agent.execute_tool",
        lambda name, args: {"chunks": sample_chunks, "sources": ["Iron Man"]},
    )

    call_count = {"n": 0}

    def fake_chat(*args, **kwargs):
        call_count["n"] += 1
        if call_count["n"] == 1:
            return _make_tool_call_response(
                "search_mcu_knowledge",
                {"query": "Iron Man Tony Stark"},
                thought="I need to search for Iron Man information.",
            )
        return _make_final_answer_response(
            "Tony Stark is Iron Man [Source: Iron Man]."
        )

    client = MagicMock()
    client.chat.side_effect = fake_chat
    monkeypatch.setattr(
        "mcu_rag.agents.react_agent._get_ollama_client",
        lambda: client,
    )
    return client


@pytest.fixture
def mock_ollama_always_tool(monkeypatch, sample_chunks):
    """
    Simulate a runaway agent: model always calls a tool (hits iteration cap).
    """
    monkeypatch.setattr(
        "mcu_rag.agents.react_agent.execute_tool",
        lambda name, args: {"chunks": sample_chunks, "sources": ["Iron Man"]},
    )

    # Patch generate() for the fallback synthesis
    monkeypatch.setattr(
        "mcu_rag.agents.react_agent.generate",
        lambda *a, **kw: "Synthesized fallback answer.",
    )

    client = MagicMock()
    client.chat.return_value = _make_tool_call_response(
        "search_mcu_knowledge", {"query": "anything"}
    )
    monkeypatch.setattr(
        "mcu_rag.agents.react_agent._get_ollama_client",
        lambda: client,
    )
    return client
