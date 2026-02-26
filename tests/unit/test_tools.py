"""
Unit tests for the tool registry and search tool functions.
No live Ollama or ChromaDB required — all retrieval is mocked.
"""
from __future__ import annotations

import pytest

from mcu_rag.tools.registry import TOOL_SCHEMAS, execute_tool


# ── Schema validation ──────────────────────────────────────────────────────────

class TestToolSchemas:
    """TOOL_SCHEMAS must conform to the Ollama / OpenAI tool-calling format."""

    EXPECTED_TOOL_NAMES = {
        "search_mcu_knowledge",
        "search_by_character",
        "search_by_film",
        "search_by_phase",
        "evaluate_answer",
    }

    def test_schema_count(self):
        assert len(TOOL_SCHEMAS) == 5, "Expected exactly 5 tools"

    def test_all_tools_present(self):
        names = {t["function"]["name"] for t in TOOL_SCHEMAS}
        assert names == self.EXPECTED_TOOL_NAMES

    @pytest.mark.parametrize("schema", TOOL_SCHEMAS)
    def test_schema_structure(self, schema):
        assert schema["type"] == "function"
        fn = schema["function"]
        assert "name" in fn
        assert "description" in fn
        assert len(fn["description"]) > 10, "Description too short"
        params = fn["parameters"]
        assert params["type"] == "object"
        assert "properties" in params
        assert "required" in params

    @pytest.mark.parametrize("schema", TOOL_SCHEMAS)
    def test_flat_parameters_only(self, schema):
        """Nested parameter objects break llama3.1:8b tool calling."""
        props = schema["function"]["parameters"]["properties"]
        for prop_name, prop_def in props.items():
            assert prop_def["type"] in ("string", "integer"), (
                f"Tool '{schema['function']['name']}' param '{prop_name}' "
                f"uses type '{prop_def['type']}' — must be string or integer"
            )

    @pytest.mark.parametrize("schema", TOOL_SCHEMAS)
    def test_required_fields_are_in_properties(self, schema):
        params = schema["function"]["parameters"]
        for req in params["required"]:
            assert req in params["properties"], (
                f"Required field '{req}' missing from properties"
            )


# ── execute_tool dispatcher ────────────────────────────────────────────────────

class TestExecuteTool:

    def test_unknown_tool_returns_error_dict(self):
        result = execute_tool("does_not_exist", {})
        assert "error" in result
        assert result["chunks"] == []
        assert result["sources"] == []

    def test_bad_args_returns_error_dict(self, monkeypatch):
        """Passing wrong kwargs should be caught and return error dict."""
        import mcu_rag.tools.search_tools as st
        monkeypatch.setattr(st, "search_mcu_knowledge", lambda **kw: (_ for _ in ()).throw(TypeError("bad arg")))
        result = execute_tool("search_mcu_knowledge", {"unexpected_param": "x"})
        assert "error" in result

    def test_search_mcu_knowledge_dispatched(self, monkeypatch, sample_chunks):
        """execute_tool routes to the correct callable."""
        import mcu_rag.tools.search_tools as st
        monkeypatch.setattr(
            st,
            "search_mcu_knowledge",
            lambda query, top_k=5: {"chunks": sample_chunks, "sources": ["Iron Man"], "query_used": query},
        )
        result = execute_tool("search_mcu_knowledge", {"query": "Iron Man"})
        assert result["chunks"] == sample_chunks
        assert result["sources"] == ["Iron Man"]

    def test_search_by_character_dispatched(self, monkeypatch, sample_chunks):
        import mcu_rag.tools.search_tools as st
        monkeypatch.setattr(
            st,
            "search_by_character",
            lambda character_name, top_k=5: {
                "chunks": sample_chunks, "sources": ["Iron Man"],
                "query_used": character_name, "character": character_name,
            },
        )
        result = execute_tool("search_by_character", {"character_name": "Tony Stark"})
        assert result["character"] == "Tony Stark"

    def test_search_by_film_dispatched(self, monkeypatch, sample_chunks):
        import mcu_rag.tools.search_tools as st
        monkeypatch.setattr(
            st,
            "search_by_film",
            lambda film_title, top_k=5: {
                "chunks": sample_chunks, "sources": ["Endgame"],
                "query_used": film_title, "film": film_title,
            },
        )
        result = execute_tool("search_by_film", {"film_title": "Avengers: Endgame"})
        assert result["film"] == "Avengers: Endgame"

    def test_search_by_phase_dispatched(self, monkeypatch, sample_chunks):
        import mcu_rag.tools.search_tools as st
        monkeypatch.setattr(
            st,
            "search_by_phase",
            lambda phase, top_k=5: {
                "chunks": sample_chunks, "sources": [], "query_used": "phase query", "phase": phase,
            },
        )
        result = execute_tool("search_by_phase", {"phase": "3"})
        assert result["phase"] == "3"

    def test_evaluate_answer_dispatched(self, monkeypatch):
        import mcu_rag.tools.search_tools as st
        monkeypatch.setattr(
            st,
            "evaluate_answer",
            lambda answer, context: {
                "faithfulness": 0.75, "quality": "excellent", "chunks": [], "sources": [],
            },
        )
        result = execute_tool("evaluate_answer", {"answer": "test", "context": "test ctx"})
        assert result["faithfulness"] == 0.75
        assert result["quality"] == "excellent"


# ── search_tools unit tests ────────────────────────────────────────────────────

class TestSearchToolFunctions:
    """Test the callable wrappers in search_tools.py with mocked retrieval."""

    def test_search_mcu_knowledge_returns_chunks(self, monkeypatch, sample_chunks):
        import mcu_rag.tools.search_tools as st
        monkeypatch.setattr(st, "hybrid_retrieve", lambda q, top_k: (sample_chunks, {}))
        from mcu_rag.tools.search_tools import search_mcu_knowledge
        result = search_mcu_knowledge("Iron Man history")
        assert "chunks" in result
        assert "sources" in result
        assert "query_used" in result
        assert len(result["chunks"]) == len(sample_chunks)

    def test_search_mcu_knowledge_handles_retrieval_error(self, monkeypatch):
        import mcu_rag.tools.search_tools as st
        monkeypatch.setattr(st, "hybrid_retrieve", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("db down")))
        from mcu_rag.tools.search_tools import search_mcu_knowledge
        result = search_mcu_knowledge("anything")
        assert result["chunks"] == []
        assert "error" in result

    def test_top_k_capped_at_10(self, monkeypatch, sample_chunks):
        """top_k > 10 should be silently clamped to 10."""
        import mcu_rag.tools.search_tools as st
        captured = {}
        def fake_retrieve(q, top_k):
            captured["top_k"] = top_k
            return sample_chunks, {}
        monkeypatch.setattr(st, "hybrid_retrieve", fake_retrieve)
        from mcu_rag.tools.search_tools import search_mcu_knowledge
        search_mcu_knowledge("query", top_k=999)
        assert captured["top_k"] <= 10

    def test_search_by_character_augments_query(self, monkeypatch, sample_chunks):
        import mcu_rag.tools.search_tools as st
        captured = {}
        def fake_retrieve(q, top_k):
            captured["query"] = q
            return sample_chunks, {}
        monkeypatch.setattr(st, "hybrid_retrieve", fake_retrieve)
        from mcu_rag.tools.search_tools import search_by_character
        search_by_character("Thor")
        assert "Thor" in captured["query"]

    def test_search_by_phase_normalises_input(self, monkeypatch, sample_chunks):
        """'Phase 3', '3', and 3 should all result in the same query."""
        import mcu_rag.tools.search_tools as st
        captured = []
        def fake_retrieve(q, top_k):
            captured.append(q)
            return sample_chunks, {}
        monkeypatch.setattr(st, "hybrid_retrieve", fake_retrieve)
        from mcu_rag.tools.search_tools import search_by_phase
        search_by_phase("Phase 3")
        search_by_phase("3")
        assert "3" in captured[0]
        assert "3" in captured[1]

    def test_evaluate_answer_returns_score(self, monkeypatch):
        import mcu_rag.tools.search_tools as st
        monkeypatch.setattr(st, "faithfulness_score", lambda a, c: 0.8)
        from mcu_rag.tools.search_tools import evaluate_answer
        result = evaluate_answer("test answer", "test context")
        assert result["faithfulness"] == 0.8
        assert result["quality"] == "excellent"

    def test_evaluate_answer_quality_labels(self, monkeypatch):
        import mcu_rag.tools.search_tools as st
        from mcu_rag.tools.search_tools import evaluate_answer
        for score, expected_label in [(0.9, "excellent"), (0.6, "good"), (0.2, "poor")]:
            monkeypatch.setattr(st, "faithfulness_score", lambda a, c, s=score: s)
            result = evaluate_answer("a", "b")
            assert result["quality"] == expected_label, f"score={score}"

    def test_evaluate_answer_empty_inputs(self, monkeypatch):
        import mcu_rag.tools.search_tools as st
        monkeypatch.setattr(st, "faithfulness_score", lambda a, c: 0.5)
        from mcu_rag.tools.search_tools import evaluate_answer
        result = evaluate_answer("", "context")
        assert result["faithfulness"] == 0.0
