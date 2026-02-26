"""
AgentMetrics — lightweight in-process KPI tracker for the Agent Mode page.

Tracks per-session stats that feed the Home.py KPI panel:
  - total queries run
  - cache hits / misses
  - average iterations per query
  - per-tool call counts
  - average latency (ms)
  - self-correction count

Stored in st.session_state["agent_metrics"] by the Streamlit UI layer.
Can be used standalone (no Streamlit dependency).

Thread-safe for single-user Streamlit sessions.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from collections import Counter


@dataclass
class AgentMetrics:
    """
    Accumulates KPI data across agent runs in a session.

    Usage:
        m = AgentMetrics()
        m.record_run(iterations=2, latency_ms=4200, tools=["search_by_character"], corrected=False, cache_hit=False)
        print(m.avg_iterations)   # 2.0
    """
    total_queries:    int            = 0
    cache_hits:       int            = 0
    total_iterations: int            = 0
    total_latency_ms: float          = 0.0
    self_corrections: int            = 0
    tool_counts:      Counter        = field(default_factory=Counter)
    _lock:            threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)

    def record_run(
        self,
        iterations:  int,
        latency_ms:  float,
        tools:       list[str],
        corrected:   bool,
        cache_hit:   bool,
    ) -> None:
        """Record stats for one completed agent run."""
        with self._lock:
            self.total_queries    += 1
            self.total_iterations += iterations
            self.total_latency_ms += latency_ms
            if corrected:
                self.self_corrections += 1
            if cache_hit:
                self.cache_hits += 1
            for t in tools:
                self.tool_counts[t] += 1

    @property
    def avg_iterations(self) -> float:
        if self.total_queries == 0:
            return 0.0
        return round(self.total_iterations / self.total_queries, 2)

    @property
    def avg_latency_ms(self) -> float:
        if self.total_queries == 0:
            return 0.0
        return round(self.total_latency_ms / self.total_queries, 1)

    @property
    def cache_hit_rate(self) -> float:
        if self.total_queries == 0:
            return 0.0
        return round(self.cache_hits / self.total_queries, 3)

    @property
    def top_tools(self) -> list[tuple[str, int]]:
        """Top 5 most-called tools as (name, count) pairs."""
        return self.tool_counts.most_common(5)

    def reset(self) -> None:
        with self._lock:
            self.total_queries    = 0
            self.cache_hits       = 0
            self.total_iterations = 0
            self.total_latency_ms = 0.0
            self.self_corrections = 0
            self.tool_counts      = Counter()


# ── Module-level singleton ─────────────────────────────────────────────────────

_metrics: AgentMetrics | None = None


def get_metrics() -> AgentMetrics:
    """Return (or lazily create) the module-level metrics singleton."""
    global _metrics
    if _metrics is None:
        _metrics = AgentMetrics()
    return _metrics
