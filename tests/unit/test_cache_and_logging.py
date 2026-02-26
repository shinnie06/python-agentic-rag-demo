"""
Unit tests for Phase 4: LRU cache, metrics, and logging instrumentation.

AgentCache:
  - LRU eviction at max_size
  - TTL expiry
  - Cache hit/miss stats
  - Thread-safe set/get
  - invalidate() and clear()
  - Query normalisation (case/whitespace)

AgentMetrics:
  - record_run accumulates correctly
  - avg_iterations, avg_latency_ms, cache_hit_rate, top_tools
  - reset() zeroes everything

Integration:
  - run_react_loop() records a cache hit on second identical query
  - run_react_loop() records metrics after every run
"""
from __future__ import annotations

import time
from unittest.mock import MagicMock

import pytest

from mcu_rag.agents.cache import AgentCache, _query_key
from mcu_rag.agents.metrics import AgentMetrics
from mcu_rag.agents.base import AgentResult, AgentTrace


# ── Helpers ───────────────────────────────────────────────────────────────────

def _make_result(answer: str = "Iron Man is Tony Stark.") -> AgentResult:
    return AgentResult(
        answer=answer,
        trace=AgentTrace(steps=[], total_iterations=1, agent_name="TestAgent"),
        chunks=[],
        context="",
    )


# ── _query_key normalisation ──────────────────────────────────────────────────

class TestQueryKey:
    def test_same_key_for_same_query(self):
        assert _query_key("Who is Thor?") == _query_key("Who is Thor?")

    def test_case_insensitive(self):
        assert _query_key("Who is Thor?") == _query_key("WHO IS THOR?")

    def test_strips_whitespace(self):
        assert _query_key("  Who is Thor?  ") == _query_key("Who is Thor?")

    def test_different_queries_different_keys(self):
        assert _query_key("Who is Thor?") != _query_key("Who is Iron Man?")


# ── AgentCache ────────────────────────────────────────────────────────────────

class TestAgentCache:

    def test_cache_miss_returns_none(self):
        cache = AgentCache()
        assert cache.get("Who is Thor?") is None

    def test_set_then_get_returns_result(self):
        cache  = AgentCache()
        result = _make_result("Thor is the god of thunder.")
        cache.set("Who is Thor?", result)
        cached = cache.get("Who is Thor?")
        assert cached is not None
        assert cached.answer == "Thor is the god of thunder."

    def test_hit_increments_hit_stat(self):
        cache  = AgentCache()
        cache.set("Q", _make_result())
        cache.get("Q")
        assert cache.stats.hits == 1
        assert cache.stats.misses == 0

    def test_miss_increments_miss_stat(self):
        cache = AgentCache()
        cache.get("unknown query")
        assert cache.stats.misses == 1
        assert cache.stats.hits == 0

    def test_lru_eviction_at_max_size(self):
        cache = AgentCache(max_size=2)
        cache.set("Q1", _make_result("A1"))
        cache.set("Q2", _make_result("A2"))
        cache.set("Q3", _make_result("A3"))  # should evict Q1
        assert cache.size == 2
        assert cache.get("Q1") is None, "Q1 should have been evicted"
        assert cache.get("Q2") is not None
        assert cache.get("Q3") is not None

    def test_lru_access_prevents_eviction(self):
        """Accessing Q1 makes it recently used; Q2 gets evicted instead."""
        cache = AgentCache(max_size=2)
        cache.set("Q1", _make_result("A1"))
        cache.set("Q2", _make_result("A2"))
        cache.get("Q1")                      # Q1 is now most recently used
        cache.set("Q3", _make_result("A3"))  # should evict Q2
        assert cache.get("Q1") is not None
        assert cache.get("Q2") is None, "Q2 should have been evicted"
        assert cache.get("Q3") is not None

    def test_ttl_expiry_returns_none(self, monkeypatch):
        """Expired entries are treated as misses."""
        cache = AgentCache(ttl_seconds=1)
        cache.set("Q", _make_result())
        # Simulate time passing by patching time.monotonic
        original = time.monotonic
        monkeypatch.setattr(
            "mcu_rag.agents.cache.time.monotonic",
            lambda: original() + 3600,   # 1 hour later
        )
        assert cache.get("Q") is None

    def test_case_insensitive_get(self):
        cache = AgentCache()
        cache.set("who is thor?", _make_result("Thor answer"))
        # Should hit even with different casing
        assert cache.get("WHO IS THOR?") is not None

    def test_invalidate_removes_entry(self):
        cache = AgentCache()
        cache.set("Q", _make_result())
        assert cache.invalidate("Q") is True
        assert cache.get("Q") is None

    def test_invalidate_returns_false_for_missing(self):
        cache = AgentCache()
        assert cache.invalidate("nonexistent") is False

    def test_clear_empties_cache(self):
        cache = AgentCache()
        cache.set("Q1", _make_result())
        cache.set("Q2", _make_result())
        cache.clear()
        assert cache.size == 0
        assert cache.get("Q1") is None

    def test_returned_result_is_copy(self):
        """Mutations to the returned result should not affect the cache."""
        cache  = AgentCache()
        result = _make_result("Original answer")
        cache.set("Q", result)
        cached = cache.get("Q")
        cached.answer = "Mutated answer"
        # Original cached value should be unchanged
        assert cache.get("Q").answer == "Original answer"

    def test_size_property(self):
        cache = AgentCache()
        assert cache.size == 0
        cache.set("Q1", _make_result())
        assert cache.size == 1
        cache.set("Q2", _make_result())
        assert cache.size == 2


# ── AgentMetrics ──────────────────────────────────────────────────────────────

class TestAgentMetrics:

    def test_initial_state_all_zeros(self):
        m = AgentMetrics()
        assert m.total_queries == 0
        assert m.avg_iterations == 0.0
        assert m.avg_latency_ms == 0.0
        assert m.cache_hit_rate == 0.0
        assert m.top_tools == []

    def test_record_run_increments_total_queries(self):
        m = AgentMetrics()
        m.record_run(iterations=2, latency_ms=3000, tools=[], corrected=False, cache_hit=False)
        assert m.total_queries == 1

    def test_avg_iterations_computed_correctly(self):
        m = AgentMetrics()
        m.record_run(iterations=2, latency_ms=1000, tools=[], corrected=False, cache_hit=False)
        m.record_run(iterations=4, latency_ms=1000, tools=[], corrected=False, cache_hit=False)
        assert m.avg_iterations == 3.0

    def test_avg_latency_computed_correctly(self):
        m = AgentMetrics()
        m.record_run(iterations=1, latency_ms=2000, tools=[], corrected=False, cache_hit=False)
        m.record_run(iterations=1, latency_ms=4000, tools=[], corrected=False, cache_hit=False)
        assert m.avg_latency_ms == 3000.0

    def test_cache_hit_rate(self):
        m = AgentMetrics()
        m.record_run(iterations=1, latency_ms=100, tools=[], corrected=False, cache_hit=True)
        m.record_run(iterations=1, latency_ms=100, tools=[], corrected=False, cache_hit=False)
        assert m.cache_hit_rate == 0.5

    def test_tool_counts_accumulated(self):
        m = AgentMetrics()
        m.record_run(iterations=1, latency_ms=100,
                     tools=["search_by_character", "search_mcu_knowledge"],
                     corrected=False, cache_hit=False)
        m.record_run(iterations=1, latency_ms=100,
                     tools=["search_by_character"],
                     corrected=False, cache_hit=False)
        counts = dict(m.top_tools)
        assert counts["search_by_character"] == 2
        assert counts["search_mcu_knowledge"] == 1

    def test_self_corrections_counted(self):
        m = AgentMetrics()
        m.record_run(iterations=2, latency_ms=5000, tools=[], corrected=True,  cache_hit=False)
        m.record_run(iterations=1, latency_ms=2000, tools=[], corrected=False, cache_hit=False)
        assert m.self_corrections == 1

    def test_reset_zeroes_all_stats(self):
        m = AgentMetrics()
        m.record_run(iterations=3, latency_ms=4000,
                     tools=["search_mcu_knowledge"], corrected=True, cache_hit=True)
        m.reset()
        assert m.total_queries == 0
        assert m.total_iterations == 0
        assert m.total_latency_ms == 0.0
        assert m.self_corrections == 0
        assert m.cache_hits == 0
        assert m.top_tools == []

    def test_top_tools_returns_at_most_five(self):
        m = AgentMetrics()
        tools = [f"tool_{i}" for i in range(8)]
        m.record_run(iterations=1, latency_ms=100, tools=tools, corrected=False, cache_hit=False)
        assert len(m.top_tools) <= 5


# ── Integration: cache + metrics in run_react_loop ────────────────────────────

class TestCacheMetricsIntegration:
    """Verify that run_react_loop() correctly uses cache and records metrics."""

    def _make_final_answer_client(self, text="Iron Man is Tony Stark."):
        msg = MagicMock(); msg.content = text; msg.tool_calls = None
        r = MagicMock(); r.message = msg
        client = MagicMock(); client.chat.return_value = r
        return client

    def test_second_identical_query_is_cache_hit(self, monkeypatch):
        """Running the same query twice should hit the cache on the second call."""
        from mcu_rag.agents.react_agent import run_react_loop
        from mcu_rag.agents.cache import AgentCache, get_cache
        from mcu_rag.agents.metrics import AgentMetrics, get_metrics
        from mcu_rag.generation.prompts import AGENT_SYSTEM_PROMPT
        from mcu_rag.tools.registry import TOOL_SCHEMAS

        # Isolated cache and metrics for this test
        test_cache   = AgentCache()
        test_metrics = AgentMetrics()
        monkeypatch.setattr("mcu_rag.agents.react_agent.get_cache",   lambda: test_cache)
        monkeypatch.setattr("mcu_rag.agents.react_agent.get_metrics", lambda: test_metrics)

        client = self._make_final_answer_client()
        monkeypatch.setattr("mcu_rag.agents.react_agent._get_ollama_client", lambda: client)

        query = "Who is Iron Man in the MCU?"

        # First call — cache miss, Ollama called
        run_react_loop(query, AGENT_SYSTEM_PROMPT, TOOL_SCHEMAS, 5, use_cache=True)
        assert client.chat.call_count == 1
        assert test_metrics.total_queries == 1
        assert test_metrics.cache_hits == 0

        # Second call — cache hit, Ollama NOT called again
        run_react_loop(query, AGENT_SYSTEM_PROMPT, TOOL_SCHEMAS, 5, use_cache=True)
        assert client.chat.call_count == 1, "Ollama should not be called on cache hit"
        assert test_metrics.total_queries == 2
        assert test_metrics.cache_hits == 1

    def test_metrics_recorded_on_every_run(self, monkeypatch):
        from mcu_rag.agents.react_agent import run_react_loop
        from mcu_rag.agents.cache import AgentCache
        from mcu_rag.agents.metrics import AgentMetrics
        from mcu_rag.generation.prompts import AGENT_SYSTEM_PROMPT
        from mcu_rag.tools.registry import TOOL_SCHEMAS

        test_metrics = AgentMetrics()
        monkeypatch.setattr("mcu_rag.agents.react_agent.get_cache",   lambda: AgentCache())
        monkeypatch.setattr("mcu_rag.agents.react_agent.get_metrics", lambda: test_metrics)

        client = self._make_final_answer_client()
        monkeypatch.setattr("mcu_rag.agents.react_agent._get_ollama_client", lambda: client)

        run_react_loop("Who is Thor?", AGENT_SYSTEM_PROMPT, TOOL_SCHEMAS, 5)
        run_react_loop("Who is Loki?", AGENT_SYSTEM_PROMPT, TOOL_SCHEMAS, 5)

        assert test_metrics.total_queries == 2

    def test_no_cache_used_when_use_cache_false(self, monkeypatch):
        """use_cache=False (default in specialists) never calls get_cache()."""
        from mcu_rag.agents.react_agent import run_react_loop
        from mcu_rag.agents.metrics import AgentMetrics
        from mcu_rag.generation.prompts import AGENT_SYSTEM_PROMPT
        from mcu_rag.tools.registry import TOOL_SCHEMAS

        cache_get_calls = []

        def fake_get_cache():
            cache_get_calls.append(1)
            from mcu_rag.agents.cache import AgentCache
            return AgentCache()

        monkeypatch.setattr("mcu_rag.agents.react_agent.get_cache",   fake_get_cache)
        monkeypatch.setattr("mcu_rag.agents.react_agent.get_metrics", lambda: AgentMetrics())

        client = self._make_final_answer_client()
        monkeypatch.setattr("mcu_rag.agents.react_agent._get_ollama_client", lambda: client)

        run_react_loop("Who is Thor?", AGENT_SYSTEM_PROMPT, TOOL_SCHEMAS, 5, use_cache=False)

        assert len(cache_get_calls) == 0, "Cache should not be accessed when use_cache=False"
