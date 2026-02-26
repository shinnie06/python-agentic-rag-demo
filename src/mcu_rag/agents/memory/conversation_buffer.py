"""
ConversationBuffer — short-term in-memory exchange buffer.

Stores the last N (query, answer) pairs and formats them as a context
string that can be prepended to agent system prompts.

Design notes:
  - Stored in st.session_state["agent_buffer"] by the Streamlit UI layer.
    The buffer object itself is UI-agnostic — it can be used standalone too.
  - Token budget: formatted context is capped at MAX_CHARS characters
    (~500 tokens) to stay well within llama3.1:8b's 131K context.
  - Thread-safe for single-user Streamlit sessions (no concurrency needed).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import NamedTuple


MAX_CHARS = 2_000   # ~500 tokens — well within the 131K context budget


class Exchange(NamedTuple):
    query:  str
    answer: str


@dataclass
class ConversationBuffer:
    """
    Rolling buffer of the last `max_turns` Q&A exchanges.

    Usage:
        buf = ConversationBuffer(max_turns=5)
        buf.add("Who is Thor?", "Thor is the Asgardian god of thunder…")
        context = buf.get_context()   # formatted string, empty if no history
        buf.clear()
    """
    max_turns: int = 5
    _exchanges: list[Exchange] = field(default_factory=list, repr=False)

    def add(self, query: str, answer: str) -> None:
        """Append a new Q&A exchange, evicting the oldest if at capacity."""
        self._exchanges.append(Exchange(query=query, answer=answer))
        if len(self._exchanges) > self.max_turns:
            self._exchanges.pop(0)

    def get_context(self) -> str:
        """
        Return a formatted string of recent exchanges for injection into
        a system prompt.  Returns "" if the buffer is empty.
        """
        if not self._exchanges:
            return ""

        lines: list[str] = ["--- Recent conversation history ---"]
        for ex in self._exchanges:
            lines.append(f"User: {ex.query.strip()}")
            # Truncate very long answers to keep context lean
            answer_preview = ex.answer.strip()
            if len(answer_preview) > 400:
                answer_preview = answer_preview[:400] + "…"
            lines.append(f"Assistant: {answer_preview}")
        lines.append("--- End of history ---")

        full = "\n".join(lines)
        # Hard cap: trim from the front (oldest first) if over budget
        if len(full) > MAX_CHARS:
            full = full[-MAX_CHARS:]
        return full

    def clear(self) -> None:
        """Reset the buffer to empty."""
        self._exchanges.clear()

    @property
    def is_empty(self) -> bool:
        return len(self._exchanges) == 0

    @property
    def turn_count(self) -> int:
        return len(self._exchanges)

    def inject_into_prompt(self, system_prompt: str) -> str:
        """
        Prepend recent conversation history to a system prompt.
        Returns the system prompt unchanged if the buffer is empty.
        """
        ctx = self.get_context()
        if not ctx:
            return system_prompt
        return f"{ctx}\n\n{system_prompt}"
