"""
LRU result cache for agent queries.

Design:
  - Keyed on SHA-256(query.lower().strip()) — normalises whitespace/case
  - Capacity: CACHE_MAX_SIZE entries (default 128)
  - TTL: CACHE_TTL_SECONDS (default 3600 — 1 hour)
  - Thread-safe: uses a threading.Lock for the ordered dict
  - On hit: returns a shallow copy of the cached AgentResult
    (so callers cannot mutate the cached value)
  - Metrics tracked: hits, misses, evictions

Usage:
    from mcu_rag.agents.cache import AgentCache
    cache = AgentCache()
    cached = cache.get("Who is Thor?")
    if cached is None:
        result = agent.run("Who is Thor?")
        cache.set("Who is Thor?", result)
"""
from __future__ import annotations

import copy
import hashlib
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field

from mcu_rag.agents.base import AgentResult
from mcu_rag.config import CACHE_MAX_SIZE, CACHE_TTL_SECONDS


def _query_key(query: str) -> str:
    """Stable cache key: SHA-256 of normalised query string."""
    normalised = query.lower().strip()
    return hashlib.sha256(normalised.encode()).hexdigest()[:16]


@dataclass
class _CacheEntry:
    result:     AgentResult
    stored_at:  float = field(default_factory=time.monotonic)


@dataclass
class CacheStats:
    hits:      int = 0
    misses:    int = 0
    evictions: int = 0

    @property
    def total(self) -> int:
        return self.hits + self.misses

    @property
    def hit_rate(self) -> float:
        return self.hits / self.total if self.total else 0.0


class AgentCache:
    """
    LRU cache for AgentResult objects.

    Thread-safe. TTL-based expiry. Size-bounded with LRU eviction.

    Usage:
        cache = AgentCache(max_size=128, ttl_seconds=3600)
        result = cache.get("Who is Thor?")
        if result is None:
            result = agent.run("Who is Thor?")
            cache.set("Who is Thor?", result)
    """

    def __init__(
        self,
        max_size:    int = CACHE_MAX_SIZE,
        ttl_seconds: int = CACHE_TTL_SECONDS,
    ) -> None:
        self._max_size    = max_size
        self._ttl         = ttl_seconds
        self._store:  OrderedDict[str, _CacheEntry] = OrderedDict()
        self._lock    = threading.Lock()
        self.stats    = CacheStats()

    def get(self, query: str) -> AgentResult | None:
        """
        Return a cached AgentResult for query, or None on miss/expiry.
        Moves the hit entry to the end (LRU recency order).
        """
        key = _query_key(query)
        with self._lock:
            entry = self._store.get(key)
            if entry is None:
                self.stats.misses += 1
                return None
            # TTL check
            if time.monotonic() - entry.stored_at > self._ttl:
                del self._store[key]
                self.stats.misses += 1
                return None
            # Cache hit — move to end (most recently used)
            self._store.move_to_end(key)
            self.stats.hits += 1
            return copy.copy(entry.result)

    def set(self, query: str, result: AgentResult) -> None:
        """
        Store an AgentResult for query.
        Evicts the least-recently-used entry if at capacity.
        """
        key = _query_key(query)
        with self._lock:
            if key in self._store:
                self._store.move_to_end(key)
            self._store[key] = _CacheEntry(result=result)
            if len(self._store) > self._max_size:
                self._store.popitem(last=False)   # evict LRU (front of OrderedDict)
                self.stats.evictions += 1

    def invalidate(self, query: str) -> bool:
        """Remove a specific query from the cache. Returns True if it was present."""
        key = _query_key(query)
        with self._lock:
            if key in self._store:
                del self._store[key]
                return True
            return False

    def clear(self) -> None:
        """Empty the entire cache."""
        with self._lock:
            self._store.clear()

    @property
    def size(self) -> int:
        with self._lock:
            return len(self._store)


# ── Module-level singleton ─────────────────────────────────────────────────────

_cache: AgentCache | None = None


def get_cache() -> AgentCache:
    """Return (or lazily create) the module-level cache singleton."""
    global _cache
    if _cache is None:
        _cache = AgentCache()
    return _cache
