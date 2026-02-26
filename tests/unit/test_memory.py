"""
Unit tests for Phase 3 memory layer.

ConversationBuffer:
  - Rolling eviction at max_turns
  - Formatted context output
  - inject_into_prompt integration
  - clear() and property accessors

SessionMemoryStore:
  - Entity extraction heuristics
  - store() success / failure conditions
  - recall() format
  - clear() operation
  - Graceful degradation when ChromaDB unavailable

Self-correction in run_react_loop:
  - Correction step appended when faithfulness below threshold
  - No correction when faithfulness above threshold
  - Max 1 correction attempt (no infinite loop)
"""
from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from mcu_rag.agents.memory.conversation_buffer import ConversationBuffer, MAX_CHARS
from mcu_rag.agents.memory.session_store import (
    SessionMemoryStore,
    _extract_entities,
    MIN_ANSWER_CHARS,
)


# ── ConversationBuffer ────────────────────────────────────────────────────────

class TestConversationBuffer:

    def test_empty_buffer_returns_empty_context(self):
        buf = ConversationBuffer()
        assert buf.get_context() == ""

    def test_empty_buffer_is_empty_property(self):
        buf = ConversationBuffer()
        assert buf.is_empty is True
        assert buf.turn_count == 0

    def test_add_increments_turn_count(self):
        buf = ConversationBuffer()
        buf.add("Who is Thor?", "Thor is the Asgardian god of thunder.")
        assert buf.turn_count == 1
        assert buf.is_empty is False

    def test_context_contains_query_and_answer(self):
        buf = ConversationBuffer()
        buf.add("Who is Thor?", "Thor is the god of thunder.")
        ctx = buf.get_context()
        assert "Who is Thor?" in ctx
        assert "Thor is the god of thunder." in ctx

    def test_rolling_eviction_at_max_turns(self):
        buf = ConversationBuffer(max_turns=2)
        buf.add("Q1", "A1")
        buf.add("Q2", "A2")
        buf.add("Q3", "A3")
        assert buf.turn_count == 2
        ctx = buf.get_context()
        assert "Q1" not in ctx, "Oldest exchange should be evicted"
        assert "Q2" in ctx
        assert "Q3" in ctx

    def test_clear_resets_buffer(self):
        buf = ConversationBuffer()
        buf.add("Q", "A")
        buf.clear()
        assert buf.is_empty
        assert buf.turn_count == 0
        assert buf.get_context() == ""

    def test_context_respects_max_chars_cap(self):
        buf = ConversationBuffer(max_turns=10)
        long_answer = "X" * 1000
        for i in range(10):
            buf.add(f"Question {i}", long_answer)
        ctx = buf.get_context()
        assert len(ctx) <= MAX_CHARS

    def test_inject_into_prompt_empty_buffer(self):
        buf = ConversationBuffer()
        prompt = "You are MarvelMind Agent."
        result = buf.inject_into_prompt(prompt)
        assert result == prompt

    def test_inject_into_prompt_with_history(self):
        buf = ConversationBuffer()
        buf.add("Who is Thor?", "Thor is the god of thunder.")
        result = buf.inject_into_prompt("You are MarvelMind Agent.")
        assert "Who is Thor?" in result
        assert "You are MarvelMind Agent." in result

    def test_inject_into_prompt_history_prepended(self):
        buf = ConversationBuffer()
        buf.add("Who is Thor?", "Thor is the god of thunder.")
        result = buf.inject_into_prompt("SYSTEM_PROMPT")
        # History should appear before the system prompt
        history_idx = result.index("Who is Thor?")
        prompt_idx  = result.index("SYSTEM_PROMPT")
        assert history_idx < prompt_idx

    def test_long_answers_truncated_in_context(self):
        buf = ConversationBuffer()
        long_answer = "A" * 1000
        buf.add("Q", long_answer)
        ctx = buf.get_context()
        # The full 1000-char answer should not appear verbatim (truncated to 400)
        assert "A" * 401 not in ctx


# ── _extract_entities ─────────────────────────────────────────────────────────

class TestExtractEntities:

    def test_extracts_known_characters(self):
        entities = _extract_entities("Who is Iron Man?", "Tony Stark is Iron Man.")
        names = [e.lower() for e in entities]
        assert "iron man" in names or "tony stark" in names

    def test_extracts_from_combined_query_and_answer(self):
        entities = _extract_entities("Tell me about Thanos", "Thanos used the Infinity Gauntlet.")
        names = [e.lower() for e in entities]
        assert "thanos" in names

    def test_deduplicates_entities(self):
        entities = _extract_entities("Iron Man Iron Man", "Iron Man is Tony Stark")
        count = sum(1 for e in entities if e.lower() == "iron man")
        assert count == 1

    def test_caps_at_ten_entities(self):
        # Query mentions many entities
        query = (
            "Iron Man Captain America Thor Hulk Black Widow Hawkeye "
            "Spider-Man Doctor Strange Black Panther Thanos Loki"
        )
        entities = _extract_entities(query, "")
        assert len(entities) <= 10

    def test_returns_empty_for_non_mcu_text(self):
        entities = _extract_entities("What is the capital of France?", "Paris.")
        assert entities == []


# ── SessionMemoryStore ────────────────────────────────────────────────────────

class TestSessionMemoryStore:

    def _make_store(self, session_id="test-session-001") -> SessionMemoryStore:
        """Create a store with a mocked ChromaDB collection."""
        store = SessionMemoryStore(session_id=session_id)
        mock_col = MagicMock()
        mock_col.query.return_value = {"documents": [[]], "metadatas": [[]]}
        mock_col.get.return_value = {"ids": []}
        store._collection = mock_col
        return store

    def test_store_returns_false_for_short_answer(self):
        store = self._make_store()
        result = store.store("Q", "Short.")
        assert result is False

    def test_store_returns_false_when_no_entities(self):
        store = self._make_store()
        result = store.store("What is the capital of France?", "Paris is the capital of France. " * 5)
        assert result is False

    def test_store_returns_true_for_valid_exchange(self):
        store = self._make_store()
        result = store.store(
            "Who is Iron Man?",
            "Tony Stark, also known as Iron Man, is a genius billionaire. " * 3,
        )
        assert result is True
        store._collection.upsert.assert_called_once()

    def test_store_calls_upsert_with_session_id_in_metadata(self):
        store = self._make_store(session_id="sess-xyz")
        store.store(
            "Who is Thor?",
            "Thor is the Asgardian god of thunder and Avenger. " * 3,
        )
        call_kwargs = store._collection.upsert.call_args[1]
        assert call_kwargs["metadatas"][0]["session_id"] == "sess-xyz"

    def test_recall_returns_empty_when_no_results(self):
        store = self._make_store()
        result = store.recall("Who is Thor?")
        assert result == ""

    def test_recall_returns_formatted_string_with_results(self):
        store = self._make_store()
        store._collection.query.return_value = {
            "documents": [["Session query: Who is Thor?\nEntities: Thor\nAnswer summary: Thor is a god."]],
            "metadatas": [[{"session_id": "test-session-001", "query": "Who is Thor?", "entities": "Thor"}]],
        }
        result = store.recall("Tell me about Asgard")
        assert "Previously discussed" in result
        assert "Thor" in result

    def test_recall_filters_by_session_id(self):
        store = self._make_store(session_id="my-session")
        store.recall("something")
        call_kwargs = store._collection.query.call_args[1]
        assert call_kwargs["where"] == {"session_id": "my-session"}

    def test_clear_deletes_session_entries(self):
        store = self._make_store()
        store._collection.get.return_value = {"ids": ["id1", "id2"]}
        store.clear()
        store._collection.delete.assert_called_once_with(ids=["id1", "id2"])

    def test_clear_does_nothing_when_no_entries(self):
        store = self._make_store()
        store._collection.get.return_value = {"ids": []}
        store.clear()
        store._collection.delete.assert_not_called()

    def test_store_gracefully_handles_chromadb_unavailable(self):
        store = SessionMemoryStore(session_id="test")
        store._collection = None
        # _col() tries to connect — patch _get_chroma_collection to raise
        with patch(
            "mcu_rag.agents.memory.session_store._get_chroma_collection",
            side_effect=RuntimeError("ChromaDB not available"),
        ):
            result = store.store("Who is Thor?", "Thor is the god of thunder." * 5)
        assert result is False

    def test_recall_gracefully_handles_chromadb_unavailable(self):
        store = SessionMemoryStore(session_id="test")
        store._collection = None
        with patch(
            "mcu_rag.agents.memory.session_store._get_chroma_collection",
            side_effect=RuntimeError("ChromaDB not available"),
        ):
            result = store.recall("Who is Thor?")
        assert result == ""

    def test_entry_count_returns_zero_when_unavailable(self):
        store = SessionMemoryStore(session_id="test")
        store._collection = None
        with patch(
            "mcu_rag.agents.memory.session_store._get_chroma_collection",
            side_effect=RuntimeError("ChromaDB not available"),
        ):
            assert store.entry_count == 0


# ── Self-correction in run_react_loop ─────────────────────────────────────────

class TestSelfCorrection:
    """Test that self-correction triggers at the right faithfulness thresholds."""

    def _make_tool_response(self, tool_name="search_mcu_knowledge"):
        fn = MagicMock(); fn.name = tool_name; fn.arguments = {"query": "test"}
        tc = MagicMock(); tc.function = fn
        msg = MagicMock(); msg.content = ""; msg.tool_calls = [tc]
        r = MagicMock(); r.message = msg
        return r

    def _make_answer_response(self, text="Iron Man is Tony Stark."):
        msg = MagicMock(); msg.content = text; msg.tool_calls = None
        r = MagicMock(); r.message = msg
        return r

    def test_self_correction_triggers_when_faithfulness_low(self, monkeypatch, sample_chunks):
        """When faithfulness < threshold, a retry step is added."""
        call_count = {"n": 0}

        def fake_chat(*a, **kw):
            call_count["n"] += 1
            if call_count["n"] == 1:
                return self._make_tool_response()
            return self._make_answer_response("Low-quality answer.")

        client = MagicMock(); client.chat.side_effect = fake_chat
        monkeypatch.setattr("mcu_rag.agents.react_agent._get_ollama_client", lambda: client)
        monkeypatch.setattr(
            "mcu_rag.agents.react_agent.execute_tool",
            lambda name, args: {"chunks": sample_chunks, "sources": ["Iron Man"]},
        )
        # Force faithfulness to be below threshold
        monkeypatch.setattr(
            "mcu_rag.agents.react_agent._check_faithfulness",
            lambda answer, context: 0.1,  # below AGENT_MIN_FAITHFULNESS (0.4)
        )

        from mcu_rag.agents.react_agent import run_react_loop
        from mcu_rag.generation.prompts import AGENT_SYSTEM_PROMPT
        from mcu_rag.tools.registry import TOOL_SCHEMAS

        result = run_react_loop(
            query="Who is Iron Man?",
            system_prompt=AGENT_SYSTEM_PROMPT,
            tool_schemas=TOOL_SCHEMAS,
            max_iterations=5,
            self_correct=True,
        )

        # Verify a self-correction step was added
        correction_steps = [
            s for s in result.trace.steps if "[Self-correction]" in s.thought
        ]
        assert len(correction_steps) == 1

    def test_no_self_correction_when_faithfulness_high(self, monkeypatch, sample_chunks):
        """When faithfulness >= threshold, no correction step is added."""
        call_count = {"n": 0}

        def fake_chat(*a, **kw):
            call_count["n"] += 1
            if call_count["n"] == 1:
                return self._make_tool_response()
            return self._make_answer_response("High-quality grounded answer.")

        client = MagicMock(); client.chat.side_effect = fake_chat
        monkeypatch.setattr("mcu_rag.agents.react_agent._get_ollama_client", lambda: client)
        monkeypatch.setattr(
            "mcu_rag.agents.react_agent.execute_tool",
            lambda name, args: {"chunks": sample_chunks, "sources": ["Iron Man"]},
        )
        monkeypatch.setattr(
            "mcu_rag.agents.react_agent._check_faithfulness",
            lambda answer, context: 0.9,  # above threshold
        )

        from mcu_rag.agents.react_agent import run_react_loop
        from mcu_rag.generation.prompts import AGENT_SYSTEM_PROMPT
        from mcu_rag.tools.registry import TOOL_SCHEMAS

        result = run_react_loop(
            query="Who is Iron Man?",
            system_prompt=AGENT_SYSTEM_PROMPT,
            tool_schemas=TOOL_SCHEMAS,
            max_iterations=5,
            self_correct=True,
        )

        correction_steps = [
            s for s in result.trace.steps if "[Self-correction]" in s.thought
        ]
        assert len(correction_steps) == 0

    def test_self_correction_disabled_by_default(self, monkeypatch, sample_chunks):
        """self_correct=False (default) never triggers correction."""
        faith_calls = []

        def fake_chat(*a, **kw):
            msg = MagicMock(); msg.content = "Answer."; msg.tool_calls = None
            r = MagicMock(); r.message = msg
            return r

        client = MagicMock(); client.chat.side_effect = fake_chat
        monkeypatch.setattr("mcu_rag.agents.react_agent._get_ollama_client", lambda: client)
        monkeypatch.setattr(
            "mcu_rag.agents.react_agent._check_faithfulness",
            lambda answer, context: (faith_calls.append(1) or 0.0),  # low faith
        )

        from mcu_rag.agents.react_agent import run_react_loop
        from mcu_rag.generation.prompts import AGENT_SYSTEM_PROMPT
        from mcu_rag.tools.registry import TOOL_SCHEMAS

        run_react_loop(
            query="Who is Thor?",
            system_prompt=AGENT_SYSTEM_PROMPT,
            tool_schemas=TOOL_SCHEMAS,
            max_iterations=5,
            self_correct=False,  # default
        )

        assert len(faith_calls) == 0, "Faithfulness check should not run when self_correct=False"

    def test_self_correction_max_one_attempt(self, monkeypatch, sample_chunks):
        """Even if retry answer is still low-faithfulness, only 1 correction step."""
        call_count = {"n": 0}

        def fake_chat(*a, **kw):
            call_count["n"] += 1
            if call_count["n"] == 1:
                return self._make_tool_response()
            return self._make_answer_response("Still low quality.")

        client = MagicMock(); client.chat.side_effect = fake_chat
        monkeypatch.setattr("mcu_rag.agents.react_agent._get_ollama_client", lambda: client)
        monkeypatch.setattr(
            "mcu_rag.agents.react_agent.execute_tool",
            lambda name, args: {"chunks": sample_chunks, "sources": ["Iron Man"]},
        )
        monkeypatch.setattr(
            "mcu_rag.agents.react_agent._check_faithfulness",
            lambda answer, context: 0.0,  # always below threshold
        )

        from mcu_rag.agents.react_agent import run_react_loop
        from mcu_rag.generation.prompts import AGENT_SYSTEM_PROMPT
        from mcu_rag.tools.registry import TOOL_SCHEMAS

        result = run_react_loop(
            query="Who is Iron Man?",
            system_prompt=AGENT_SYSTEM_PROMPT,
            tool_schemas=TOOL_SCHEMAS,
            max_iterations=5,
            self_correct=True,
        )

        correction_steps = [
            s for s in result.trace.steps if "[Self-correction]" in s.thought
        ]
        # Exactly 1 correction — no infinite retry loop
        assert len(correction_steps) == 1
