"""
Agent Mode page — OrchestratorAgent with full ReAct trace visualisation.

Phase 3 additions:
  - ConversationBuffer: recent Q&A history prepended to system prompt
  - SessionMemoryStore: entity memory recalled and displayed before each answer
  - Memory panel in sidebar: turn count, entity store size, clear button

Educational purpose: Show students how a multi-agent system works step by step:
  1. Intent classification (Orchestrator decides which specialist to use)
  2. Memory recall (past context surfaced and injected)
  3. ReAct loop trace (Thought → Tool Call → Observation at each iteration)
  4. Final answer with source citations
  5. Side-by-side comparison with the static RAG pipeline answer
"""
import sys
import uuid
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mcu_rag.agents.orchestrator import get_orchestrator
from mcu_rag.agents.base import AgentTrace, AgentStep
from mcu_rag.agents.memory.conversation_buffer import ConversationBuffer
from mcu_rag.agents.memory.session_store import SessionMemoryStore
from mcu_rag.generation.llm import is_ollama_running
from mcu_rag.generation.pipeline import get_pipeline, rewrite_query

st.set_page_config(
    page_title="Agent Mode — MarvelMind",
    page_icon="🤖",
    layout="wide",
)

st.title("🤖 MCU Agent Mode")
st.caption(
    "Watch the multi-agent system reason step-by-step. "
    "The Orchestrator classifies your query and routes it to the best specialist agent."
)

# ── Session state bootstrap ───────────────────────────────────────────────────
if "agent_session_id" not in st.session_state:
    st.session_state["agent_session_id"] = str(uuid.uuid4())[:8]

if "agent_buffer" not in st.session_state:
    st.session_state["agent_buffer"] = ConversationBuffer(max_turns=5)

if "agent_store" not in st.session_state:
    st.session_state["agent_store"] = SessionMemoryStore(
        session_id=st.session_state["agent_session_id"]
    )

_buf:   ConversationBuffer  = st.session_state["agent_buffer"]
_store: SessionMemoryStore  = st.session_state["agent_store"]

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("Agent Settings")

    show_trace      = st.toggle("Show ReAct trace",           value=True)
    show_comparison = st.toggle("Show static RAG comparison", value=True)
    use_memory      = st.toggle("Enable conversation memory", value=True)

    st.divider()

    # ── Memory panel ─────────────────────────────────────────────────────────
    st.subheader("Memory")
    col_a, col_b = st.columns(2)
    col_a.metric("Buffer turns", _buf.turn_count)
    col_b.metric("Session ID", st.session_state["agent_session_id"])

    if st.button("Clear memory", use_container_width=True):
        _buf.clear()
        _store.clear()
        st.success("Memory cleared.")
        st.rerun()

    st.divider()
    st.markdown("**Example queries by type:**")

    examples = {
        "Character": "What are Wanda Maximoff's powers and abilities?",
        "Film":      "What happened in Avengers: Endgame?",
        "Phase":     "What films were released in MCU Phase 3?",
        "Comparison":"Compare Thor and Captain America's strength and role in the MCU",
        "Quiz":      "Generate a trivia question about Iron Man",
        "General":   "How do the Infinity Stones work and where were they found?",
    }

    for label, query_text in examples.items():
        if st.button(f"[{label}] {query_text[:45]}…", key=f"ex_{label}"):
            st.session_state["agent_pending"] = query_text
            st.rerun()

    st.divider()
    st.markdown(
        "**Intent → Agent routing:**\n"
        "- `character` → CharacterAgent\n"
        "- `film` → MCUReActAgent\n"
        "- `phase` → TimelineAgent\n"
        "- `comparison` → ComparisonAgent\n"
        "- `quiz` → QuizAgent\n"
        "- `general` → MCUReActAgent (self-correction enabled)"
    )


# ── Ollama pre-flight check ───────────────────────────────────────────────────
if not is_ollama_running():
    st.error(
        "Ollama is not running. Start it with `ollama serve` and ensure "
        "llama3.1:8b is available (`ollama pull llama3.1:8b`)."
    )
    st.stop()


# ── Helper: render a single AgentStep ────────────────────────────────────────
def _render_step(step: AgentStep, index: int) -> None:
    """Render one ReAct iteration as a collapsible expander."""
    is_correction = "[Self-correction]" in step.thought
    icon = "🔄" if is_correction else ("✅" if not step.error else "❌")
    label = (
        f"{icon} **Iteration {step.iteration}** — "
        f"`{step.tool_name}` "
        f"({step.num_results} chunk{'s' if step.num_results != 1 else ''} retrieved)"
        + (" *(self-correction)*" if is_correction else "")
    )
    with st.expander(label, expanded=(index == 0)):
        if step.thought:
            st.markdown("**Thought:**")
            st.info(step.thought)

        st.markdown("**Action (tool call):**")
        st.code(
            f"Tool: {step.tool_name}\nArgs: {step.tool_args}",
            language="yaml",
        )

        st.markdown("**Observation:**")
        if step.error:
            st.error(f"Tool error: {step.error}")
        elif step.sources:
            st.success(
                f"Retrieved {step.num_results} chunk(s) from: "
                + ", ".join(f"*{s}*" for s in step.sources)
            )
        else:
            st.warning("No results returned.")


# ── Helper: render full AgentTrace ───────────────────────────────────────────
def _render_trace(trace: AgentTrace) -> None:
    """Render the full ReAct execution trace."""
    col1, col2, col3 = st.columns(3)
    col1.metric("Agent", trace.agent_name)
    col2.metric("Iterations", f"{trace.total_iterations}")
    col3.metric("Status", "Aborted" if trace.aborted else "Completed")

    if trace.aborted:
        st.warning(f"Agent aborted: {trace.abort_reason}")

    if not trace.steps:
        st.info("No tool calls were made (model answered directly from knowledge).")
        return

    st.markdown("---")
    for i, step in enumerate(trace.steps):
        _render_step(step, i)


# ── Query input ───────────────────────────────────────────────────────────────
pending = st.session_state.pop("agent_pending", None)
query = st.text_input(
    "Ask anything about the MCU:",
    value=pending or "",
    placeholder="e.g. Compare Thor and Iron Man, or Generate a quiz about Spider-Man",
    key="agent_query_input",
)

run_button = st.button("Run Agent", type="primary", disabled=not query.strip())


# ── Run agent ─────────────────────────────────────────────────────────────────
if run_button and query.strip():
    q = query.strip()

    # ── Phase 3: recall past context ─────────────────────────────────────────
    recalled_context = ""
    if use_memory:
        recalled_context = _store.recall(q)
        if recalled_context:
            st.info(f"**Memory recall:** {recalled_context[:200]}…" if len(recalled_context) > 200 else f"**Memory recall:** {recalled_context}")

    # ── Resolve pronouns using conversation history ───────────────────────────
    # Convert ConversationBuffer exchanges to the history-dict format that
    # rewrite_query() expects, then resolve pronouns like "he", "she", "they"
    # before the orchestrator sees the query.
    buf_history: list[dict] | None = None
    if use_memory and not _buf.is_empty:
        buf_history = []
        for ex in _buf._exchanges:
            buf_history.append({"role": "user",      "content": ex.query})
            buf_history.append({"role": "assistant",  "content": ex.answer})

    q_resolved = rewrite_query(q, history=buf_history) if buf_history else q

    # ── Build conversation_context for all agents ─────────────────────────────
    conversation_context = ""
    if use_memory:
        parts = [p for p in [recalled_context, _buf.get_context()] if p]
        conversation_context = "\n\n".join(parts)

    # ── Intent classification & routing ──────────────────────────────────────
    with st.status("Running OrchestratorAgent…", expanded=True) as status:
        st.write("Classifying query intent…")
        orchestrator = get_orchestrator()

        try:
            result = orchestrator.run(q_resolved, conversation_context=conversation_context)
            status.update(label="Agent completed!", state="complete", expanded=False)
        except Exception as exc:
            status.update(label="Agent error", state="error")
            st.error(f"Agent failed: {exc}")
            st.stop()

    # ── Phase 3: store exchange in memory ─────────────────────────────────────
    if use_memory:
        _buf.add(q, result.answer)
        _store.store(q, result.answer)

    # ── Routing info banner ───────────────────────────────────────────────────
    intent_colours = {
        "character":  "🟢",
        "film":       "🔵",
        "phase":      "🟡",
        "comparison": "🟠",
        "quiz":       "🟣",
        "general":    "⚪",
    }
    icon = intent_colours.get(result.intent, "⚪")
    st.success(
        f"{icon} **Intent detected:** `{result.intent}`  →  "
        f"**Routed to:** `{result.routed_to}`"
    )

    # ── Main layout: answer + trace ───────────────────────────────────────────
    if show_comparison:
        left_col, right_col = st.columns(2)
    else:
        left_col = st.container()

    # Agent answer (left / full)
    with left_col:
        st.subheader("🤖 Agent Answer")
        st.markdown(result.answer)

        if result.chunks:
            with st.expander(f"Sources ({len(result.chunks)} chunks)", expanded=False):
                for chunk in result.chunks:
                    meta   = chunk.get("metadata", {})
                    source = meta.get("title") or meta.get("source", "Unknown")
                    score  = chunk.get("rerank_score") or chunk.get("score", 0.0)
                    st.markdown(f"**[{source}]** (score: {score:.2f})")
                    st.caption(chunk.get("text", "")[:300] + "…")

    # Static RAG comparison (right)
    if show_comparison:
        with right_col:
            st.subheader("📚 Static RAG Answer")
            with st.spinner("Running static RAG pipeline…"):
                try:
                    pipeline = get_pipeline()
                    rag_result = pipeline.run(q_resolved, mode="qa", history=buf_history)
                    st.markdown(rag_result.get("answer", "No answer returned."))
                except Exception as exc:
                    st.warning(f"Static RAG unavailable: {exc}")

    # ── ReAct trace ──────────────────────────────────────────────────────────
    if show_trace:
        st.divider()
        st.subheader("🔍 ReAct Execution Trace")
        st.caption(
            "Each iteration: the model's **Thought**, the **Tool** it called, "
            "and the **Observation** (retrieved chunks) returned. "
            "🔄 marks self-correction steps."
        )
        _render_trace(result.trace)

    # ── Conversation history panel ─────────────────────────────────────────
    if use_memory and not _buf.is_empty:
        st.divider()
        with st.expander(f"Conversation history ({_buf.turn_count} turns)", expanded=False):
            st.code(_buf.get_context(), language=None)

elif not run_button:
    # Landing state — show educational explainer
    st.divider()
    st.subheader("How Agent Mode works")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.markdown(
            "### 1. Memory Recall\n"
            "The **SessionMemoryStore** recalls relevant past context from this "
            "session. The **ConversationBuffer** prepends recent Q&A history "
            "to the agent system prompt."
        )
    with col2:
        st.markdown(
            "### 2. Intent Classification\n"
            "The **OrchestratorAgent** analyses your query and classifies it as "
            "`character`, `film`, `phase`, `comparison`, `quiz`, or `general`."
        )
    with col3:
        st.markdown(
            "### 3. Specialist Routing\n"
            "The query is routed to the best specialist: **CharacterAgent**, "
            "**TimelineAgent**, **ComparisonAgent**, **QuizAgent**, "
            "or the general-purpose **MCUReActAgent**."
        )
    with col4:
        st.markdown(
            "### 4. ReAct + Self-Correction\n"
            "The specialist runs a **Thought → Tool → Observation** loop. "
            "The general agent also checks faithfulness — if the answer is "
            "poorly grounded, it retries once with a broader query."
        )

    st.info(
        "**vs. Static RAG Pipeline:** The static pipeline always runs the same "
        "10 steps regardless of query type. The agent *autonomously decides* "
        "which tools to call, in what order, and can self-correct low-quality answers."
    )
