# CLAUDE.md — MarvelMind MCU Agentic RAG

This file tells Claude Code how to work in this repository.

---

## Project Overview

MarvelMind is a 4-phase Agentic RAG system built for an enterprise AI course.
It uses the MCU as the knowledge domain. The full system includes: hybrid retrieval
(BM25 + vector + RRF + CrossEncoder), a multi-agent ReAct system (Orchestrator +
4 specialists), memory (ConversationBuffer + ChromaDB session store), LRU caching,
structured logging, and a 7-page Streamlit UI.

**Working directory**: `python-agentic-rag-demo/` (this directory)

---

## Key Commands

```bash
# Run the Streamlit app
uv run streamlit run Home.py

# Run all 199 tests (no Ollama required — fully mocked)
uv run pytest tests/ -v

# Run a specific test file
uv run pytest tests/unit/test_cache_and_logging.py -v

# Add a dependency
uv add <package>

# Build / rebuild the knowledge base
uv run python scripts/ingest.py

# Verify config loads from .env
uv run python -c "from mcu_rag.config import LLM_MODEL; print(LLM_MODEL)"
```

---

## Package Manager

**Always use `uv`** — never `pip install` directly into the project venv.

```bash
uv add <package>        # add a runtime dependency
uv add --dev <package>  # add a dev/test dependency
uv sync                 # rebuild .venv from pyproject.toml (e.g. after pulling)
```

The `uv.lock` file is committed and must stay in sync with `pyproject.toml`.

---

## Critical Architectural Rules

### 1. Tool schemas must be flat
`llama3.1:8b` (8B params) reliably handles flat schemas only.
- Max 4 params per tool, all `string` or `integer` type
- No nested objects, no arrays in schemas
- Max 5 tools registered per agent context

### 2. Monkeypatch at the usage site
For tests, always patch at the **import/usage site**, not the definition site:
```python
# CORRECT — patches where react_agent imports it
monkeypatch.setattr("mcu_rag.agents.react_agent.execute_tool", fake_fn)

# WRONG — patches definition, test sees old binding
monkeypatch.setattr("mcu_rag.tools.registry.execute_tool", fake_fn)
```
This is why `registry.py` uses lazy import: `import mcu_rag.tools.search_tools as _st`
and `getattr(_st, name)` for dispatch — so individual tool functions can be patched.

### 3. `run_react_loop()` is the shared core
ALL specialist agents call `run_react_loop()` with different params — they do NOT
re-implement the loop. Never add loop logic to a specialist directly.

Key parameters:
```python
run_react_loop(
    query, system_prompt, tool_schemas, max_iterations,
    synthesize_fn=None, agent_name="MCUReActAgent",
    self_correct=False, use_cache=False,
    conversation_context="",   # ← prepended to effective_system prompt
)
```

`conversation_context` flows: `ConversationBuffer.get_context()` + recalled memory → `orchestrator.run(conversation_context=…)` → all 5 agent `.run(conversation_context=…)` → `run_react_loop(conversation_context=…)` → `effective_system = f"{conversation_context}\n\n{system_prompt}"`.

### 4. Singletons
- `get_cache()` → `AgentCache` singleton (module-level `_cache`)
- `get_metrics()` → `AgentMetrics` singleton (module-level `_metrics`)
- `get_agent()` → `MCUReActAgent` singleton (module-level `_agent`)

In tests, always monkeypatch `get_cache`/`get_metrics` on the usage module:
```python
monkeypatch.setattr("mcu_rag.agents.react_agent.get_cache", lambda: AgentCache())
```

### 5. Max iterations
Hard cap: `AGENT_MAX_ITERATIONS=5` (configurable via `.env`).
On cap hit, the agent synthesizes from accumulated chunks and returns an
`AgentResult` with `trace.aborted=True`. Never bypass this cap.

### 6. Self-correction
Self-correction in `run_react_loop()` fires once only (max 1 attempt).
It retries with `"MCU " + original_query` via `search_mcu_knowledge`.
`_check_faithfulness()` returns `1.0` on any scorer error (fail-safe — assume faithful).

---

## Environment Variables

See `.env.example` for the full reference. Key vars:

| Variable | Default | Notes |
|----------|---------|-------|
| `LLM_PROVIDER` | `ollama` | `ollama` or `openai` |
| `LLM_MODEL` | `llama3.1:8b` | Ollama model to use |
| `EMBED_MODEL` | `nomic-embed-text` | Ollama embedding model |
| `OLLAMA_NUM_CTX` | `8192` | Ollama context window in tokens (Ollama default: 2048; max for llama3.1:8b: 131072) |
| `OPENAI_API_KEY` | *(empty)* | Set to enable OpenAI mode |
| `AGENT_MAX_ITERATIONS` | `5` | ReAct hard cap |
| `CACHE_TTL_SECONDS` | `3600` | LRU cache TTL |
| `LOG_LEVEL` | `INFO` | structlog output level |

`.env` is gitignored. `.env.example` is committed as a template.

---

## Test Suite (199 tests)

All tests mock Ollama at `mcu_rag.agents.react_agent._get_ollama_client`.
No live Ollama instance is required.

| File | What it tests |
|------|--------------|
| `unit/test_tools.py` | Tool schemas, search_tools wrappers |
| `unit/test_react.py` | ReAct loop, max iterations, tool dispatch |
| `unit/test_pipeline.py` | RAGPipeline modes (regression) + history forwarding to rewrite_query |
| `unit/test_orchestrator.py` | Intent classification, routing |
| `unit/test_specialists.py` | Character/Timeline/Quiz/Comparison agents |
| `unit/test_memory.py` | ConversationBuffer, SessionMemoryStore |
| `unit/test_cache_and_logging.py` | LRU cache TTL/eviction, AgentMetrics |
| `integration/test_golden.py` | 20 canonical MCU questions |

---

## Important Files

| File | Purpose |
|------|---------|
| [src/mcu_rag/config.py](src/mcu_rag/config.py) | Central constants — all loaded from `.env` via python-dotenv |
| [src/mcu_rag/agents/react_agent.py](src/mcu_rag/agents/react_agent.py) | `run_react_loop()` + `MCUReActAgent` — the core |
| [src/mcu_rag/agents/orchestrator.py](src/mcu_rag/agents/orchestrator.py) | Intent routing to specialists |
| [src/mcu_rag/tools/registry.py](src/mcu_rag/tools/registry.py) | Tool schemas + `execute_tool()` dispatcher |
| [src/mcu_rag/agents/cache.py](src/mcu_rag/agents/cache.py) | LRU `AgentCache` (TTL, thread-safe, copy-on-return) |
| [src/mcu_rag/agents/metrics.py](src/mcu_rag/agents/metrics.py) | `AgentMetrics` KPI accumulator |
| [src/mcu_rag/generation/prompts.py](src/mcu_rag/generation/prompts.py) | All prompt templates (RAG + all agents) |
| [src/mcu_rag/retrieval/hybrid.py](src/mcu_rag/retrieval/hybrid.py) | `hybrid_retrieve()` — do not rewrite |
| [tests/conftest.py](tests/conftest.py) | Shared fixtures: `sample_chunks`, `mock_ollama_*` |
| [.env.example](.env.example) | Config template |

---

## Phase Summary

- **Phase 1**: RAG pipeline + Streamlit app (no agents)
- **Phase 2**: 5-tool registry + `MCUReActAgent` + `run_react_loop()` + Agent Mode page
- **Phase 3**: `OrchestratorAgent` + 4 specialists + `ConversationBuffer` + `SessionMemoryStore` + self-correction
- **Phase 4**: `AgentCache` (LRU) + `AgentMetrics` + structlog + Home.py KPI panel
- **Post-Phase 4 (conversation quality fixes)**:
  - `conversation_context` param added to `run_react_loop()` and all 5 agents — all specialists now receive buffer context (not just the general agent)
  - `rewrite_query(history=…)` + `{history_block}` template slot — pronoun resolution before retrieval in QA Chat and Agent Mode
  - Quiz JSON repair: regex fallback + stronger prompt rules for option quoting
  - `pages/6_Agent_Mode.py`: replaced brittle monkey-patch hack with clean `orchestrator.run(q_resolved, conversation_context=…)`
