"""
SessionMemoryStore — ChromaDB-backed persistent entity memory.

Stores key MCU entities (characters, films, topics) mentioned across agent
interactions, keyed by session_id. On new queries, recalls relevant past
context via semantic search so the agent can reference earlier exchanges.

Design notes:
  - Uses a separate ChromaDB collection "agent_memory" (not "mcu_knowledge")
    to avoid contaminating the knowledge base with session data.
  - Entity extraction is done by lightweight keyword heuristics first,
    with an LLM fallback for richer extraction — avoids a full LLM call
    on every store operation.
  - Recall returns at most RECALL_TOP_K items to keep context lean.
  - Confidence threshold: only store entities when the agent answer is
    substantive (> MIN_ANSWER_CHARS) to avoid storing error messages.
"""
from __future__ import annotations

import hashlib
import re
from datetime import datetime, timezone

from mcu_rag.config import CHROMA_DIR, EMBED_MODEL, OLLAMA_BASE_URL

# ChromaDB collection name for agent memory (separate from mcu_knowledge)
MEMORY_COLLECTION = "agent_memory"

# Maximum recalled items to inject into context
RECALL_TOP_K = 3

# Minimum answer length before we bother storing (filters out error msgs)
MIN_ANSWER_CHARS = 50

# Known MCU proper nouns for fast keyword-based entity extraction
_MCU_KEYWORDS = re.compile(
    r"\b(Iron Man|Tony Stark|Captain America|Steve Rogers|Thor|Hulk|Bruce Banner|"
    r"Black Widow|Natasha Romanoff|Hawkeye|Clint Barton|Spider-Man|Peter Parker|"
    r"Doctor Strange|Stephen Strange|Black Panther|T'Challa|Captain Marvel|Carol Danvers|"
    r"Ant-Man|Scott Lang|Scarlet Witch|Wanda Maximoff|Vision|Falcon|Sam Wilson|"
    r"Thanos|Loki|Nick Fury|Shang-Chi|Deadpool|Wade Wilson|Wolverine|Logan|"
    r"Infinity Stone[s]?|Infinity Gauntlet|S\.?H\.?I\.?E\.?L\.?D\.?|HYDRA|"
    r"Avengers?|Guardians of the Galaxy|S\.?W\.?O\.?R\.?D\.?|"
    r"Endgame|Infinity War|WandaVision|No Way Home|Multiverse|"
    r"Phase [1-6]|MCU|Marvel)\b",
    re.IGNORECASE,
)


def _extract_entities(query: str, answer: str) -> list[str]:
    """Extract MCU entity keywords from query + answer using regex heuristics."""
    combined = f"{query} {answer}"
    found = _MCU_KEYWORDS.findall(combined)
    # Deduplicate preserving order, normalise case
    seen: set[str] = set()
    out: list[str] = []
    for e in found:
        key = e.lower()
        if key not in seen:
            seen.add(key)
            out.append(e)
    return out[:10]  # cap at 10 entities per exchange


def _doc_id(session_id: str, query: str) -> str:
    """Stable document ID for deduplication in ChromaDB."""
    raw = f"{session_id}:{query[:100]}"
    return hashlib.md5(raw.encode()).hexdigest()


def _get_chroma_collection():
    """Lazy-import and return the agent_memory ChromaDB collection."""
    import chromadb
    from chromadb.utils.embedding_functions import OllamaEmbeddingFunction

    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    ef = OllamaEmbeddingFunction(
        model_name=EMBED_MODEL,
        url=f"{OLLAMA_BASE_URL}/api/embed",
    )
    return client.get_or_create_collection(
        name=MEMORY_COLLECTION,
        embedding_function=ef,
        metadata={"hnsw:space": "cosine"},
    )


class SessionMemoryStore:
    """
    Persistent memory store for MCU agent sessions.

    Each store instance is bound to a session_id. Entities mentioned in
    queries/answers are stored as searchable documents; on new queries,
    semantically similar past context is recalled and formatted as a
    string for injection into the agent system prompt.

    Usage:
        store = SessionMemoryStore(session_id="abc123")
        store.store(query="Who is Thor?", answer="Thor is the god of thunder…")
        context = store.recall("Tell me more about Asgard")
        # context → "Past context: You previously asked about Thor…"
        store.clear()
    """

    def __init__(self, session_id: str) -> None:
        self.session_id = session_id
        self._collection = None   # lazy init — only connects when first used

    def _col(self):
        if self._collection is None:
            try:
                self._collection = _get_chroma_collection()
            except Exception:
                self._collection = None
        return self._collection

    def store(self, query: str, answer: str) -> bool:
        """
        Extract entities from (query, answer) and store in ChromaDB.
        Returns True on success, False if storage failed (non-fatal).
        """
        if len(answer.strip()) < MIN_ANSWER_CHARS:
            return False

        entities = _extract_entities(query, answer)
        if not entities:
            return False

        col = self._col()
        if col is None:
            return False

        doc_id = _doc_id(self.session_id, query)
        document = (
            f"Session query: {query.strip()}\n"
            f"Entities mentioned: {', '.join(entities)}\n"
            f"Answer summary: {answer.strip()[:300]}"
        )

        try:
            col.upsert(
                ids=[doc_id],
                documents=[document],
                metadatas=[{
                    "session_id": self.session_id,
                    "query":      query[:200],
                    "entities":   ", ".join(entities),
                    "timestamp":  datetime.now(timezone.utc).isoformat(),
                }],
            )
            return True
        except Exception:
            return False

    def recall(self, query: str) -> str:
        """
        Retrieve past context relevant to the query for this session.
        Returns a formatted string, or "" if nothing relevant found.
        """
        col = self._col()
        if col is None:
            return ""

        try:
            results = col.query(
                query_texts=[query],
                n_results=RECALL_TOP_K,
                where={"session_id": self.session_id},
            )
        except Exception:
            return ""

        docs = results.get("documents", [[]])[0]
        metas = results.get("metadatas", [[]])[0]

        if not docs:
            return ""

        lines = ["--- Recalled from this session ---"]
        for doc, meta in zip(docs, metas):
            past_query = meta.get("query", "unknown query")
            lines.append(f"• Previously discussed: {past_query}")
            # Show entities only, not the full document
            entities = meta.get("entities", "")
            if entities:
                lines.append(f"  Entities: {entities}")
        lines.append("--- End of recalled context ---")

        return "\n".join(lines)

    def clear(self) -> None:
        """Delete all memory entries for this session."""
        col = self._col()
        if col is None:
            return
        try:
            # Get all IDs for this session, then delete them
            results = col.get(where={"session_id": self.session_id})
            ids = results.get("ids", [])
            if ids:
                col.delete(ids=ids)
        except Exception:
            pass

    @property
    def entry_count(self) -> int:
        """Number of stored memory entries for this session."""
        col = self._col()
        if col is None:
            return 0
        try:
            results = col.get(where={"session_id": self.session_id})
            return len(results.get("ids", []))
        except Exception:
            return 0
