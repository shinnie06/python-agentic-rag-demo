"""
Regression tests for RAGPipeline.
Ensures all existing modes (qa, character, timeline, quiz, no_rag) remain
functional after the agentic additions, and that mode="agent" correctly
delegates to MCUReActAgent.
"""
from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from mcu_rag.generation.pipeline import RAGPipeline, get_pipeline


# ── Shared mocks ──────────────────────────────────────────────────────────────

FAKE_ANSWER = "This is a test answer [Source: Test]."
FAKE_CHUNKS = [
    {
        "text": "Tony Stark is Iron Man.",
        "metadata": {"title": "Iron Man", "source": "wikipedia"},
        "score": 0.9,
        "rerank_score": 4.5,
    }
]
FAKE_TRACE = {
    "bm25_results":   FAKE_CHUNKS[:1],
    "vector_results": FAKE_CHUNKS[:1],
    "merged":         FAKE_CHUNKS,
    "reranked":       FAKE_CHUNKS,
}


def _patch_pipeline(monkeypatch):
    """Patch all external calls made by RAGPipeline (non-agent modes)."""
    monkeypatch.setattr("mcu_rag.generation.pipeline.rewrite_query",   lambda q, history=None: q)
    monkeypatch.setattr("mcu_rag.generation.pipeline.expand_queries",   lambda q, history=None: [])
    monkeypatch.setattr("mcu_rag.generation.pipeline.hybrid_retrieve",  lambda q, **kw: (FAKE_CHUNKS, FAKE_TRACE))
    monkeypatch.setattr("mcu_rag.generation.pipeline.generate",         lambda *a, **kw: FAKE_ANSWER)


# ── Existing mode regression tests ─────────────────────────────────────────────

class TestExistingModesUnchanged:
    """Every pre-existing mode must still return the same dict shape."""

    REQUIRED_KEYS = {"answer", "rewritten_query", "chunks", "trace", "context"}

    def _run_mode(self, monkeypatch, mode, **kwargs):
        _patch_pipeline(monkeypatch)
        pipeline = RAGPipeline()
        return pipeline.run("Test query", mode=mode, **kwargs)

    def test_qa_mode_keys(self, monkeypatch):
        result = self._run_mode(monkeypatch, "qa")
        assert self.REQUIRED_KEYS.issubset(result.keys())

    def test_qa_mode_answer_is_string(self, monkeypatch):
        result = self._run_mode(monkeypatch, "qa")
        assert isinstance(result["answer"], str)
        assert len(result["answer"]) > 0

    def test_character_mode(self, monkeypatch):
        result = self._run_mode(monkeypatch, "character", character="Iron Man")
        assert self.REQUIRED_KEYS.issubset(result.keys())

    def test_timeline_mode(self, monkeypatch):
        result = self._run_mode(monkeypatch, "timeline")
        assert self.REQUIRED_KEYS.issubset(result.keys())

    def test_quiz_mode(self, monkeypatch):
        result = self._run_mode(monkeypatch, "quiz", topic="Avengers", num_questions=3)
        assert self.REQUIRED_KEYS.issubset(result.keys())

    def test_no_rag_mode_skips_retrieval(self, monkeypatch):
        """no_rag mode must NOT call hybrid_retrieve."""
        calls = {"retrieve": 0}
        def fake_retrieve(*a, **kw):
            calls["retrieve"] += 1
            return FAKE_CHUNKS, FAKE_TRACE
        monkeypatch.setattr("mcu_rag.generation.pipeline.rewrite_query", lambda q, history=None: q)
        monkeypatch.setattr("mcu_rag.generation.pipeline.expand_queries", lambda q, history=None: [])
        monkeypatch.setattr("mcu_rag.generation.pipeline.hybrid_retrieve", fake_retrieve)
        monkeypatch.setattr("mcu_rag.generation.pipeline.generate", lambda *a, **kw: FAKE_ANSWER)
        pipeline = RAGPipeline()
        result = pipeline.run("Test question", mode="no_rag")
        assert calls["retrieve"] == 0
        assert result["chunks"] == []

    def test_chunks_returned_in_qa_mode(self, monkeypatch):
        result = self._run_mode(monkeypatch, "qa")
        assert isinstance(result["chunks"], list)

    def test_rewritten_query_is_string(self, monkeypatch):
        result = self._run_mode(monkeypatch, "qa")
        assert isinstance(result["rewritten_query"], str)

    def test_history_forwarded_to_rewrite_query(self, monkeypatch):
        """history kwarg must reach rewrite_query so pronouns can be resolved."""
        received: dict = {}

        def fake_rewrite(q, history=None):
            received["history"] = history
            return q

        monkeypatch.setattr("mcu_rag.generation.pipeline.rewrite_query", fake_rewrite)
        monkeypatch.setattr("mcu_rag.generation.pipeline.expand_queries", lambda q, history=None: [])
        monkeypatch.setattr("mcu_rag.generation.pipeline.hybrid_retrieve", lambda q, **kw: (FAKE_CHUNKS, FAKE_TRACE))
        monkeypatch.setattr("mcu_rag.generation.pipeline.generate", lambda *a, **kw: FAKE_ANSWER)

        history = [
            {"role": "user",      "content": "Who is Thor?"},
            {"role": "assistant", "content": "Thor is the Asgardian god of thunder."},
        ]
        pipeline = RAGPipeline()
        pipeline.run("Does he have a girlfriend?", mode="qa", history=history)
        assert received["history"] == history


# ── Agent mode routing test ───────────────────────────────────────────────────

class TestAgentModeRouting:
    """mode='agent' must delegate to MCUReActAgent and return the same dict shape."""

    REQUIRED_KEYS = {"answer", "rewritten_query", "chunks", "trace", "context"}

    def _make_fake_agent_result(self):
        from mcu_rag.agents.base import AgentResult, AgentTrace
        return AgentResult(
            answer=FAKE_ANSWER,
            trace=AgentTrace(steps=[], total_iterations=1),
            chunks=FAKE_CHUNKS,
            context="[Source: Iron Man]\nTony Stark is Iron Man.",
        )

    def test_agent_mode_calls_react_agent(self, monkeypatch):
        """pipeline.run(mode='agent') must call get_agent().run()."""
        fake_result = self._make_fake_agent_result()
        mock_agent = MagicMock()
        mock_agent.run.return_value = fake_result
        monkeypatch.setattr(
            "mcu_rag.agents.react_agent.get_agent",
            lambda: mock_agent,
        )
        pipeline = RAGPipeline()
        result = pipeline.run("Who is Iron Man?", mode="agent")
        mock_agent.run.assert_called_once_with("Who is Iron Man?")

    def test_agent_mode_returns_required_keys(self, monkeypatch):
        fake_result = self._make_fake_agent_result()
        mock_agent = MagicMock()
        mock_agent.run.return_value = fake_result
        monkeypatch.setattr("mcu_rag.agents.react_agent.get_agent", lambda: mock_agent)
        pipeline = RAGPipeline()
        result = pipeline.run("Test", mode="agent")
        assert self.REQUIRED_KEYS.issubset(result.keys())

    def test_agent_mode_answer_preserved(self, monkeypatch):
        fake_result = self._make_fake_agent_result()
        mock_agent = MagicMock()
        mock_agent.run.return_value = fake_result
        monkeypatch.setattr("mcu_rag.agents.react_agent.get_agent", lambda: mock_agent)
        pipeline = RAGPipeline()
        result = pipeline.run("Test", mode="agent")
        assert result["answer"] == FAKE_ANSWER

    def test_agent_mode_chunks_preserved(self, monkeypatch):
        fake_result = self._make_fake_agent_result()
        mock_agent = MagicMock()
        mock_agent.run.return_value = fake_result
        monkeypatch.setattr("mcu_rag.agents.react_agent.get_agent", lambda: mock_agent)
        pipeline = RAGPipeline()
        result = pipeline.run("Test", mode="agent")
        assert result["chunks"] == FAKE_CHUNKS

    def test_agent_mode_trace_contains_agent_trace(self, monkeypatch):
        """trace dict must include 'agent_trace' key for UI consumption."""
        fake_result = self._make_fake_agent_result()
        mock_agent = MagicMock()
        mock_agent.run.return_value = fake_result
        monkeypatch.setattr("mcu_rag.agents.react_agent.get_agent", lambda: mock_agent)
        pipeline = RAGPipeline()
        result = pipeline.run("Test", mode="agent")
        assert "agent_trace" in result["trace"]

    def test_agent_mode_does_not_call_hybrid_retrieve(self, monkeypatch):
        """Agent manages retrieval itself; pipeline must not call hybrid_retrieve."""
        retrieve_called = {"n": 0}
        def fake_retrieve(*a, **kw):
            retrieve_called["n"] += 1
            return FAKE_CHUNKS, FAKE_TRACE
        monkeypatch.setattr("mcu_rag.generation.pipeline.hybrid_retrieve", fake_retrieve)

        fake_result = self._make_fake_agent_result()
        mock_agent = MagicMock()
        mock_agent.run.return_value = fake_result
        monkeypatch.setattr("mcu_rag.agents.react_agent.get_agent", lambda: mock_agent)

        pipeline = RAGPipeline()
        pipeline.run("Test", mode="agent")
        assert retrieve_called["n"] == 0


# ── get_pipeline singleton ─────────────────────────────────────────────────────

def test_get_pipeline_returns_singleton():
    p1 = get_pipeline()
    p2 = get_pipeline()
    assert p1 is p2
