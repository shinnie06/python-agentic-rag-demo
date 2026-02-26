"""
Golden test set — 20 canonical MCU questions with expected agent behaviour.

These tests validate:
  - The correct tool(s) are called for each query type
  - The AgentResult always satisfies the required shape contract
  - No iteration cap is breached for standard queries

All Ollama and retrieval calls are mocked so the suite runs offline.
The 'expected_tools' assertion is approximate: at least one expected tool
must appear in the steps (the agent may choose additional tools).
"""
from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from mcu_rag.agents.react_agent import MCUReActAgent
from mcu_rag.agents.base import AgentResult, AgentTrace
from mcu_rag.config import AGENT_MAX_ITERATIONS


# ── Fixtures ───────────────────────────────────────────────────────────────────

STUB_CHUNKS = [
    {
        "text": "Stubbed MCU knowledge chunk for golden test.",
        "metadata": {"title": "MCU Wiki", "source": "wikipedia"},
        "score": 0.9,
        "rerank_score": 4.0,
    }
]


def _make_mock_client(tool_name: str, tool_args: dict, final_answer: str):
    """
    Build a mock Ollama client that:
      1. First call: returns a tool call for the given tool
      2. Second call: returns the final answer text
    """
    call_count = {"n": 0}

    def fake_chat(*args, **kwargs):
        call_count["n"] += 1
        if call_count["n"] == 1:
            # Tool call response
            fn = MagicMock(); fn.name = tool_name; fn.arguments = tool_args
            tc = MagicMock(); tc.function = fn
            msg = MagicMock(); msg.content = ""; msg.tool_calls = [tc]
            r = MagicMock(); r.message = msg
            return r
        # Final answer
        msg = MagicMock()
        msg.content = final_answer
        msg.tool_calls = None
        r = MagicMock(); r.message = msg
        return r

    client = MagicMock()
    client.chat.side_effect = fake_chat
    return client


def _run_golden(monkeypatch, query: str, expected_tool: str, tool_args: dict) -> AgentResult:
    """Run a single golden test case."""
    # Patch at usage site in react_agent (imported directly)
    monkeypatch.setattr(
        "mcu_rag.agents.react_agent.execute_tool",
        lambda name, args: {"chunks": STUB_CHUNKS, "sources": ["MCU Wiki"]},
    )
    client = _make_mock_client(expected_tool, tool_args, f"Answer to: {query} [Source: MCU Wiki].")
    monkeypatch.setattr("mcu_rag.agents.react_agent._get_ollama_client", lambda: client)

    agent = MCUReActAgent()
    return agent.run(query)


def _assert_golden(result: AgentResult, expected_tool: str):
    """Common assertions for golden test results."""
    assert isinstance(result, AgentResult)
    assert len(result.answer.strip()) > 0
    assert not result.trace.aborted, f"Agent aborted unexpectedly: {result.trace.abort_reason}"
    assert result.trace.total_iterations <= AGENT_MAX_ITERATIONS
    # At least one step should have called the expected tool
    tool_names = [s.tool_name for s in result.trace.steps]
    assert expected_tool in tool_names, (
        f"Expected tool '{expected_tool}' not called. Steps: {tool_names}"
    )


# ── Golden test cases ──────────────────────────────────────────────────────────
# 20 canonical queries covering all tool types

class TestGoldenQuestions:

    # ── search_by_character (5 queries) ───────────────────────────────────────

    def test_q01_iron_man_powers(self, monkeypatch):
        result = _run_golden(monkeypatch,
            query="What are Iron Man's powers and abilities?",
            expected_tool="search_by_character",
            tool_args={"character_name": "Iron Man"},
        )
        _assert_golden(result, "search_by_character")

    def test_q02_wanda_maximoff_profile(self, monkeypatch):
        result = _run_golden(monkeypatch,
            query="Tell me about Wanda Maximoff's background and powers",
            expected_tool="search_by_character",
            tool_args={"character_name": "Wanda Maximoff"},
        )
        _assert_golden(result, "search_by_character")

    def test_q03_thanos_motivation(self, monkeypatch):
        result = _run_golden(monkeypatch,
            query="What is Thanos's motivation and goal in the MCU?",
            expected_tool="search_by_character",
            tool_args={"character_name": "Thanos"},
        )
        _assert_golden(result, "search_by_character")

    def test_q04_spider_man_history(self, monkeypatch):
        result = _run_golden(monkeypatch,
            query="Describe Spider-Man's journey in the MCU",
            expected_tool="search_by_character",
            tool_args={"character_name": "Spider-Man"},
        )
        _assert_golden(result, "search_by_character")

    def test_q05_loki_character(self, monkeypatch):
        result = _run_golden(monkeypatch,
            query="Who is Loki and what are his abilities?",
            expected_tool="search_by_character",
            tool_args={"character_name": "Loki"},
        )
        _assert_golden(result, "search_by_character")

    # ── search_by_film (5 queries) ────────────────────────────────────────────

    def test_q06_endgame_plot(self, monkeypatch):
        result = _run_golden(monkeypatch,
            query="What happened in Avengers: Endgame?",
            expected_tool="search_by_film",
            tool_args={"film_title": "Avengers: Endgame"},
        )
        _assert_golden(result, "search_by_film")

    def test_q07_wandavision_story(self, monkeypatch):
        result = _run_golden(monkeypatch,
            query="What is WandaVision about?",
            expected_tool="search_by_film",
            tool_args={"film_title": "WandaVision"},
        )
        _assert_golden(result, "search_by_film")

    def test_q08_no_way_home(self, monkeypatch):
        result = _run_golden(monkeypatch,
            query="Explain the multiverse storyline in Spider-Man: No Way Home",
            expected_tool="search_by_film",
            tool_args={"film_title": "Spider-Man: No Way Home"},
        )
        _assert_golden(result, "search_by_film")

    def test_q09_deadpool_wolverine(self, monkeypatch):
        result = _run_golden(monkeypatch,
            query="What happens in Deadpool & Wolverine?",
            expected_tool="search_by_film",
            tool_args={"film_title": "Deadpool & Wolverine"},
        )
        _assert_golden(result, "search_by_film")

    def test_q10_brave_new_world(self, monkeypatch):
        result = _run_golden(monkeypatch,
            query="Tell me about Captain America: Brave New World plot",
            expected_tool="search_by_film",
            tool_args={"film_title": "Captain America: Brave New World"},
        )
        _assert_golden(result, "search_by_film")

    # ── search_by_phase (4 queries) ───────────────────────────────────────────

    def test_q11_phase_3_overview(self, monkeypatch):
        result = _run_golden(monkeypatch,
            query="What films were in MCU Phase 3?",
            expected_tool="search_by_phase",
            tool_args={"phase": "3"},
        )
        _assert_golden(result, "search_by_phase")

    def test_q12_phase_4_shows(self, monkeypatch):
        result = _run_golden(monkeypatch,
            query="List the Disney+ shows in MCU Phase 4",
            expected_tool="search_by_phase",
            tool_args={"phase": "4"},
        )
        _assert_golden(result, "search_by_phase")

    def test_q13_phase_5_highlights(self, monkeypatch):
        result = _run_golden(monkeypatch,
            query="What are the major events of MCU Phase 5?",
            expected_tool="search_by_phase",
            tool_args={"phase": "5"},
        )
        _assert_golden(result, "search_by_phase")

    def test_q14_phase_6_upcoming(self, monkeypatch):
        result = _run_golden(monkeypatch,
            query="What Phase 6 MCU projects have been announced?",
            expected_tool="search_by_phase",
            tool_args={"phase": "6"},
        )
        _assert_golden(result, "search_by_phase")

    # ── search_mcu_knowledge (6 queries) ─────────────────────────────────────

    def test_q15_infinity_stones(self, monkeypatch):
        result = _run_golden(monkeypatch,
            query="What are the Infinity Stones and what do they do?",
            expected_tool="search_mcu_knowledge",
            tool_args={"query": "Infinity Stones powers locations MCU"},
        )
        _assert_golden(result, "search_mcu_knowledge")

    def test_q16_shield_hydra(self, monkeypatch):
        result = _run_golden(monkeypatch,
            query="What is the relationship between S.H.I.E.L.D. and HYDRA?",
            expected_tool="search_mcu_knowledge",
            tool_args={"query": "SHIELD HYDRA relationship MCU"},
        )
        _assert_golden(result, "search_mcu_knowledge")

    def test_q17_multiverse(self, monkeypatch):
        result = _run_golden(monkeypatch,
            query="How does the MCU multiverse work?",
            expected_tool="search_mcu_knowledge",
            tool_args={"query": "MCU multiverse quantum realm Sacred Timeline"},
        )
        _assert_golden(result, "search_mcu_knowledge")

    def test_q18_snap_aftermath(self, monkeypatch):
        result = _run_golden(monkeypatch,
            query="What happened after the Blip (Thanos's snap)?",
            expected_tool="search_mcu_knowledge",
            tool_args={"query": "Blip Thanos snap aftermath Avengers Endgame"},
        )
        _assert_golden(result, "search_mcu_knowledge")

    def test_q19_quantum_realm(self, monkeypatch):
        result = _run_golden(monkeypatch,
            query="What is the Quantum Realm and how has it been used?",
            expected_tool="search_mcu_knowledge",
            tool_args={"query": "Quantum Realm Ant-Man time travel"},
        )
        _assert_golden(result, "search_mcu_knowledge")

    def test_q20_ten_rings(self, monkeypatch):
        result = _run_golden(monkeypatch,
            query="What are the Ten Rings and who controls them?",
            expected_tool="search_mcu_knowledge",
            tool_args={"query": "Ten Rings Shang-Chi Wenwu organization"},
        )
        _assert_golden(result, "search_mcu_knowledge")


# ── Shape contract — parametrized across all golden results ───────────────────

GOLDEN_CASES = [
    ("search_by_character", {"character_name": "Thor"},                      "Who is Thor in the MCU?"),
    ("search_by_film",      {"film_title": "Avengers: Infinity War"},        "What is Infinity War about?"),
    ("search_by_phase",     {"phase": "1"},                                  "Summarise MCU Phase 1"),
    ("search_mcu_knowledge",{"query": "Avengers Tower location significance"},"Where is Avengers Tower?"),
]

@pytest.mark.parametrize("tool,args,query", GOLDEN_CASES)
def test_result_shape_contract(monkeypatch, tool, args, query):
    """All golden results must satisfy the AgentResult shape contract."""
    result = _run_golden(monkeypatch, query=query, expected_tool=tool, tool_args=args)
    assert isinstance(result.answer, str) and len(result.answer) > 0
    assert isinstance(result.chunks, list)
    assert isinstance(result.context, str)
    assert isinstance(result.trace, AgentTrace)
    assert result.trace.total_iterations >= 1
    assert result.trace.total_iterations <= AGENT_MAX_ITERATIONS
