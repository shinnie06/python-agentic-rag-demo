"""
MCUReActAgent — a ReAct-style agent using llama3.1:8b's native tool calling.
Also exposes run_react_loop() — the shared core loop used by all specialist agents.

Design constraints (llama3.1:8b Q4_K_M, local Ollama):
  - Max 5 iterations to prevent runaway loops
  - Max 5 tools registered (model reliability degrades above this)
  - Flat tool schemas only (no nested parameters)
  - Graceful abort: on iteration cap, synthesize from accumulated chunks

Phase 3 additions:
  - Self-correction: after producing a final answer, faithfulness is checked.
    If faithfulness < AGENT_MIN_FAITHFULNESS, one retry is attempted with a
    broader query ("MCU " + original query). Max 1 self-correction attempt.
  - ConversationBuffer support: pass a buffer-injected prompt from the UI layer.

Phase 4 additions:
  - LRU result cache via AgentCache (keyed on normalised query hash).
  - Structured logging at every decision point via structlog.
  - Latency timing on every run_react_loop() call.
  - Metrics recording via AgentMetrics.

Loop structure:
  [Cache lookup] → hit: return immediately
  [System (+ optional history)] → [User query]
    → Model: tool_call(search_mcu_knowledge, ...)
    → Tool result appended as {"role": "tool", "content": formatted_context}
    → Model: tool_call(search_by_character, ...)   [optional second call]
    → Tool result appended
    → Model: final answer text (no tool_calls in response)
    → [Phase 3] Faithfulness check → self-correct once if below threshold
    → [Phase 4] Cache set + metrics record
  → Return AgentResult with full trace
"""
from __future__ import annotations

import json
import time
from collections.abc import Callable

import ollama

from mcu_rag.config import AGENT_MAX_ITERATIONS, AGENT_MIN_FAITHFULNESS, LLM_MODEL, OLLAMA_BASE_URL, OLLAMA_NUM_CTX
from mcu_rag.agents.base import AgentResult, AgentStep, AgentTrace
from mcu_rag.generation.prompts import AGENT_SYSTEM_PROMPT, QA_TEMPLATE, MCU_SYSTEM, format_context
from mcu_rag.generation.llm import generate
from mcu_rag.tools.registry import TOOL_SCHEMAS, execute_tool
from mcu_rag.agents.logging_config import get_logger
from mcu_rag.agents.cache import get_cache
from mcu_rag.agents.metrics import get_metrics

log = get_logger("mcu_rag.agents.react")


def _get_ollama_client() -> ollama.Client:
    """Isolated client factory — makes unit-test monkeypatching easy."""
    return ollama.Client(host=OLLAMA_BASE_URL)


def _extract_tool_calls(message) -> list[dict]:
    """
    Safely extract tool calls from an Ollama message (object or dict).
    Returns a list of {"name": str, "arguments": dict} dicts.
    """
    if hasattr(message, "tool_calls"):
        raw = message.tool_calls
    else:
        raw = message.get("tool_calls") if isinstance(message, dict) else None

    if not raw:
        return []

    result = []
    for tc in raw:
        if hasattr(tc, "function"):
            fn = tc.function
            name = fn.name if hasattr(fn, "name") else fn.get("name", "")
            args = fn.arguments if hasattr(fn, "arguments") else fn.get("arguments", {})
        elif isinstance(tc, dict) and "function" in tc:
            fn = tc["function"]
            name = fn.get("name", "")
            args = fn.get("arguments", {})
        else:
            continue
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except Exception:
                args = {}
        result.append({"name": name, "arguments": args if isinstance(args, dict) else {}})
    return result


def _get_content(message) -> str:
    """Safely extract text content from an Ollama message."""
    if hasattr(message, "content"):
        return message.content or ""
    if isinstance(message, dict):
        return message.get("content") or ""
    return ""


def _deduplicate_chunks(chunks: list[dict]) -> list[dict]:
    """Remove duplicate chunks using first-200-chars as key."""
    seen: set[str] = set()
    out: list[dict] = []
    for c in chunks:
        key = c.get("text", "")[:200]
        if key and key not in seen:
            seen.add(key)
            out.append(c)
    return out


def _default_synthesize(query: str, chunks: list[dict]) -> str:
    """Default fallback synthesis using QA_TEMPLATE + generate()."""
    context = format_context(chunks)
    prompt  = QA_TEMPLATE.format(question=query, context=context, history_block="")
    try:
        return generate(prompt, system=MCU_SYSTEM).strip()
    except Exception:
        return (
            "I found relevant information but could not synthesize a final answer. "
            "Please try rephrasing your question."
        )


def _check_faithfulness(answer: str, context: str) -> float:
    """
    Run the faithfulness scorer on (answer, context).
    Returns a float in [0, 1]. Returns 1.0 (pass) on any error so that
    scorer failures don't silently trigger unnecessary self-corrections.
    """
    if not answer.strip() or not context.strip():
        return 1.0
    try:
        from mcu_rag.evaluation.scorer import faithfulness_score
        return faithfulness_score(answer, context)
    except Exception:
        return 1.0  # fail-safe: assume faithful if scorer crashes


# ── Shared ReAct loop ──────────────────────────────────────────────────────────

def run_react_loop(
    query: str,
    system_prompt: str,
    tool_schemas: list[dict],
    max_iterations: int,
    synthesize_fn: Callable[[str, list[dict]], str] | None = None,
    agent_name: str = "MCUReActAgent",
    self_correct: bool = False,
    use_cache: bool = False,
    conversation_context: str = "",
) -> AgentResult:
    """
    Core ReAct loop — shared by MCUReActAgent and all specialist agents.

    Parameters:
        query:                The user question to answer
        system_prompt:        System message controlling agent persona and behaviour
        tool_schemas:         Ollama-compatible tool schemas to expose to the model
        max_iterations:       Hard cap on loop iterations before graceful abort
        synthesize_fn:        Optional custom synthesis function (query, chunks) → str
                              Defaults to QA_TEMPLATE-based synthesis
        agent_name:           Label stored in AgentTrace for UI display
        self_correct:         If True, check faithfulness after first answer and
                              retry once with a broader query if below threshold.
        use_cache:            If True, check LRU cache before running; store result after.
        conversation_context: Optional prior conversation context (from ConversationBuffer).
                              When provided, it is prepended to system_prompt so the agent
                              is aware of recent exchanges (pronoun resolution, follow-ups).

    Returns:
        AgentResult with answer, full trace, accumulated chunks, and context
    """
    _synthesize = synthesize_fn or _default_synthesize
    _start_ms   = time.monotonic() * 1000

    log.info("agent_run_start", agent=agent_name, query=query[:80])

    # ── Phase 4: Cache lookup ──────────────────────────────────────────────────
    if use_cache:
        cache  = get_cache()
        cached = cache.get(query)
        if cached is not None:
            latency_ms = time.monotonic() * 1000 - _start_ms
            log.info("cache_hit", agent=agent_name, query=query[:80], latency_ms=round(latency_ms))
            get_metrics().record_run(
                iterations=cached.trace.total_iterations,
                latency_ms=latency_ms,
                tools=[s.tool_name for s in cached.trace.steps],
                corrected=any("[Self-correction]" in s.thought for s in cached.trace.steps),
                cache_hit=True,
            )
            return cached

    client = _get_ollama_client()

    # Prepend conversation context so the agent can resolve pronouns and
    # maintain conversational coherence across multi-turn interactions.
    effective_system = (
        f"{conversation_context}\n\n{system_prompt}"
        if conversation_context
        else system_prompt
    )

    messages: list[dict] = [
        {"role": "system", "content": effective_system},
        {"role": "user",   "content": query},
    ]

    all_chunks: list[dict] = []
    steps:      list[AgentStep] = []
    iteration:  int = 0

    while iteration < max_iterations:
        iteration += 1

        log.debug("agent_iteration", agent=agent_name, iteration=iteration)

        try:
            response = client.chat(
                model=LLM_MODEL,
                messages=messages,
                tools=tool_schemas,
                options={"temperature": 0.1, "num_ctx": OLLAMA_NUM_CTX},
            )
        except Exception as exc:
            log.error("ollama_call_failed", agent=agent_name, error=str(exc))
            return AgentResult(
                answer=f"Agent error: Ollama call failed. {exc}",
                trace=AgentTrace(
                    steps=steps,
                    total_iterations=iteration,
                    aborted=True,
                    abort_reason=str(exc),
                    agent_name=agent_name,
                ),
                chunks=all_chunks,
                context=format_context(all_chunks) if all_chunks else "",
            )

        msg     = response.message if hasattr(response, "message") else response.get("message", {})
        content = _get_content(msg)
        calls   = _extract_tool_calls(msg)

        if not calls:
            # No tool calls → final answer
            answer = content.strip()
            if not answer and all_chunks:
                answer = _synthesize(query, all_chunks)
            elif not answer:
                answer = "I could not find enough information in the knowledge base to answer this question."

            context_str = format_context(all_chunks) if all_chunks else ""

            # ── Phase 3: self-correction ──────────────────────────────────────
            corrected = False
            if self_correct and all_chunks:
                faith = _check_faithfulness(answer, context_str)
                log.debug("faithfulness_check", agent=agent_name, score=faith, threshold=AGENT_MIN_FAITHFULNESS)
                if faith < AGENT_MIN_FAITHFULNESS:
                    broader_query = f"MCU {query}"
                    log.info(
                        "self_correction_triggered",
                        agent=agent_name,
                        faith=faith,
                        broader_query=broader_query[:80],
                    )
                    retry_result  = execute_tool(
                        "search_mcu_knowledge", {"query": broader_query}
                    )
                    retry_chunks = retry_result.get("chunks", [])
                    if retry_chunks:
                        all_chunks  = _deduplicate_chunks(all_chunks + retry_chunks)
                        context_str = format_context(all_chunks)
                        answer      = _synthesize(query, all_chunks)
                        corrected   = True
                        steps.append(AgentStep(
                            iteration=iteration,
                            thought=(
                                f"[Self-correction] Faithfulness {faith:.2f} < "
                                f"{AGENT_MIN_FAITHFULNESS}. Retrying with broader query."
                            ),
                            tool_name="search_mcu_knowledge",
                            tool_args={"query": broader_query},
                            num_results=len(retry_chunks),
                            sources=retry_result.get("sources", []),
                        ))

            result = AgentResult(
                answer=answer,
                trace=AgentTrace(
                    steps=steps,
                    total_iterations=iteration,
                    agent_name=agent_name,
                ),
                chunks=all_chunks,
                context=context_str,
            )

            # ── Phase 4: cache set + metrics ──────────────────────────────────
            latency_ms = time.monotonic() * 1000 - _start_ms
            log.info(
                "agent_run_complete",
                agent=agent_name,
                iterations=iteration,
                chunks=len(all_chunks),
                corrected=corrected,
                latency_ms=round(latency_ms),
            )
            if use_cache:
                get_cache().set(query, result)
            get_metrics().record_run(
                iterations=iteration,
                latency_ms=latency_ms,
                tools=[s.tool_name for s in steps],
                corrected=corrected,
                cache_hit=False,
            )
            return result

        # ── Process tool calls ──────────────────────────────────────────────
        messages.append({
            "role":       "assistant",
            "content":    content or "",
            "tool_calls": [
                {"function": {"name": c["name"], "arguments": c["arguments"]}}
                for c in calls
            ],
        })

        for call in calls:
            tool_name  = call["name"]
            tool_args  = call["arguments"]

            log.info("tool_called", agent=agent_name, iteration=iteration,
                     tool=tool_name, args=str(tool_args)[:120])

            result     = execute_tool(tool_name, tool_args)
            new_chunks = result.get("chunks", [])
            sources    = result.get("sources", [])
            error      = result.get("error", "")

            if error:
                log.warning("tool_error", agent=agent_name, tool=tool_name, error=error)

            all_chunks = _deduplicate_chunks(all_chunks + new_chunks)

            steps.append(AgentStep(
                iteration=iteration,
                thought=content or f"Calling {tool_name}",
                tool_name=tool_name,
                tool_args=tool_args,
                num_results=len(new_chunks),
                sources=sources,
                error=error,
            ))

            tool_content = (
                format_context(new_chunks)
                if new_chunks
                else "No relevant results found for this search."
            )
            messages.append({"role": "tool", "content": tool_content})

    # ── Graceful abort ──────────────────────────────────────────────────────
    abort_reason = f"Reached maximum iteration limit ({max_iterations}). Answer synthesized from accumulated context."
    log.warning("agent_aborted", agent=agent_name, iterations=iteration, reason=abort_reason)

    answer = (
        _synthesize(query, all_chunks)
        if all_chunks
        else "I reached the search limit without finding sufficient information."
    )

    result = AgentResult(
        answer=answer,
        trace=AgentTrace(
            steps=steps,
            total_iterations=iteration,
            aborted=True,
            abort_reason=abort_reason,
            agent_name=agent_name,
        ),
        chunks=all_chunks,
        context=format_context(all_chunks) if all_chunks else "",
    )

    latency_ms = time.monotonic() * 1000 - _start_ms
    get_metrics().record_run(
        iterations=iteration,
        latency_ms=latency_ms,
        tools=[s.tool_name for s in steps],
        corrected=False,
        cache_hit=False,
    )
    return result


# ── MCUReActAgent (general-purpose, all 5 tools) ──────────────────────────────

class MCUReActAgent:
    """
    General-purpose ReAct agent with access to all 5 MCU tools.
    Used as the default fallback by OrchestratorAgent for "general" intent.
    Phase 3: self-correction enabled by default for the general agent.
    Phase 4: LRU cache enabled by default.

    Usage:
        agent = MCUReActAgent()
        result = agent.run("What are Iron Man's most iconic moments?")
        print(result.answer)
    """

    def run(
        self,
        query: str,
        system_prompt: str | None = None,
        conversation_context: str = "",
    ) -> AgentResult:
        """
        Run the ReAct loop.

        Parameters:
            query:                The user question to answer.
            system_prompt:        Override the default AGENT_SYSTEM_PROMPT.
            conversation_context: Recent conversation history from ConversationBuffer.
                                  Prepended to the system prompt so the agent can
                                  resolve pronouns and maintain conversational context.
        """
        return run_react_loop(
            query=query,
            system_prompt=system_prompt or AGENT_SYSTEM_PROMPT,
            tool_schemas=TOOL_SCHEMAS,
            max_iterations=AGENT_MAX_ITERATIONS,
            agent_name="MCUReActAgent",
            self_correct=True,
            use_cache=True,
            conversation_context=conversation_context,
        )


# ── Module-level singleton ─────────────────────────────────────────────────────

_agent: MCUReActAgent | None = None


def get_agent() -> MCUReActAgent:
    """Return (or lazily create) the module-level agent singleton."""
    global _agent
    if _agent is None:
        _agent = MCUReActAgent()
    return _agent
