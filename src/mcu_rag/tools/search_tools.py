"""
Callable tool functions that wrap existing retrieval and evaluation functions.
Each function returns a dict with at minimum:
  - "chunks": list[dict]   — retrieved chunks (may be empty)
  - "sources": list[str]   — source titles extracted from chunk metadata
  - "query_used": str      — the query that was actually run
"""
from __future__ import annotations

from mcu_rag.config import AGENT_TOOL_TOP_K
from mcu_rag.retrieval.hybrid import hybrid_retrieve
from mcu_rag.evaluation.scorer import faithfulness_score


def _extract_sources(chunks: list[dict]) -> list[str]:
    """Pull human-readable source labels from chunk metadata."""
    seen: set[str] = set()
    sources: list[str] = []
    for chunk in chunks:
        meta = chunk.get("metadata", {})
        label = (
            meta.get("title")
            or meta.get("filename")
            or meta.get("character")
            or meta.get("source", "Unknown")
        )
        if label not in seen:
            seen.add(label)
            sources.append(label)
    return sources


# ── Tool functions ─────────────────────────────────────────────────────────────

def search_mcu_knowledge(query: str, top_k: int = AGENT_TOOL_TOP_K) -> dict:
    """
    Hybrid BM25 + vector search with CrossEncoder reranking.
    Wraps hybrid_retrieve() — the full retrieval pipeline.
    """
    top_k = max(1, min(int(top_k), 10))
    try:
        chunks, _ = hybrid_retrieve(query, top_k=top_k)
    except Exception as exc:
        return {"chunks": [], "sources": [], "query_used": query, "error": str(exc)}
    return {
        "chunks": chunks,
        "sources": _extract_sources(chunks),
        "query_used": query,
    }


def search_by_character(character_name: str, top_k: int = AGENT_TOOL_TOP_K) -> dict:
    """
    Search the knowledge base focused on a specific MCU character.
    Augments the query with character-specific retrieval terms.
    """
    top_k = max(1, min(int(top_k), 10))
    query = f"{character_name} MCU character powers abilities history appearances"
    try:
        chunks, _ = hybrid_retrieve(query, top_k=top_k)
    except Exception as exc:
        return {
            "chunks": [], "sources": [], "query_used": query,
            "character": character_name, "error": str(exc),
        }
    return {
        "chunks": chunks,
        "sources": _extract_sources(chunks),
        "query_used": query,
        "character": character_name,
    }


def search_by_film(film_title: str, top_k: int = AGENT_TOOL_TOP_K) -> dict:
    """
    Search the knowledge base focused on a specific MCU film or Disney+ show.
    """
    top_k = max(1, min(int(top_k), 10))
    query = f"{film_title} MCU film plot summary events characters"
    try:
        chunks, _ = hybrid_retrieve(query, top_k=top_k)
    except Exception as exc:
        return {
            "chunks": [], "sources": [], "query_used": query,
            "film": film_title, "error": str(exc),
        }
    return {
        "chunks": chunks,
        "sources": _extract_sources(chunks),
        "query_used": query,
        "film": film_title,
    }


def search_by_phase(phase: str, top_k: int = AGENT_TOOL_TOP_K) -> dict:
    """
    Search for MCU content from a specific Phase (1–6).
    Uses phase number to construct a targeted query.
    """
    top_k = max(1, min(int(top_k), 10))
    # Normalise: accept "Phase 3", "3", 3, etc.
    phase_num = str(phase).strip().replace("Phase", "").replace("phase", "").strip()
    query = f"MCU Phase {phase_num} films events storylines characters timeline"
    try:
        chunks, _ = hybrid_retrieve(query, top_k=top_k)
    except Exception as exc:
        return {
            "chunks": [], "sources": [], "query_used": query,
            "phase": phase_num, "error": str(exc),
        }
    return {
        "chunks": chunks,
        "sources": _extract_sources(chunks),
        "query_used": query,
        "phase": phase_num,
    }


def evaluate_answer(answer: str, context: str) -> dict:
    """
    Evaluate answer faithfulness using LLM-as-judge.
    Returns a score in [0, 1] and a qualitative label.
    Wraps evaluation/scorer.faithfulness_score().
    """
    if not answer.strip() or not context.strip():
        return {"faithfulness": 0.0, "quality": "unknown", "chunks": [], "sources": []}
    try:
        score = faithfulness_score(answer, context)
    except Exception as exc:
        return {
            "faithfulness": 0.0, "quality": "unknown",
            "chunks": [], "sources": [], "error": str(exc),
        }
    quality = "excellent" if score >= 0.75 else "good" if score >= 0.5 else "poor"
    return {
        "faithfulness": score,
        "quality": quality,
        "chunks": [],   # evaluation tool returns no new chunks
        "sources": [],
    }
