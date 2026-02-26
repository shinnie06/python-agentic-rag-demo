"""
Tool registry: Ollama-compatible JSON schemas and a dispatcher.

llama3.1:8b tool-calling constraints observed in practice:
  - Flat parameter schemas only (no nested objects) — model reliably calls these
  - 3–5 tools maximum per context — beyond this, tool selection degrades
  - Parameter types: "string" or "integer" only
  - Keep descriptions concise; verbose descriptions confuse routing
"""
from __future__ import annotations

import mcu_rag.tools.search_tools as _st  # lazy module ref — enables monkeypatching in tests

# ── Ollama-compatible tool schemas (OpenAI format) ────────────────────────────

TOOL_SCHEMAS: list[dict] = [
    {
        "type": "function",
        "function": {
            "name": "search_mcu_knowledge",
            "description": (
                "Search the MCU knowledge base using hybrid keyword + semantic search. "
                "Use for general Marvel/MCU questions not specific to one character or film."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The search query (e.g. 'Infinity Stones origins powers')",
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_by_character",
            "description": (
                "Search for information about a specific MCU character: "
                "powers, history, relationships, appearances."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "character_name": {
                        "type": "string",
                        "description": "Full name of the MCU character (e.g. 'Tony Stark', 'Wanda Maximoff')",
                    },
                },
                "required": ["character_name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_by_film",
            "description": (
                "Search for information about a specific MCU film or Disney+ show: "
                "plot, events, cast, reception."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "film_title": {
                        "type": "string",
                        "description": "Full title of the MCU film or show (e.g. 'Avengers: Endgame', 'WandaVision')",
                    },
                },
                "required": ["film_title"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_by_phase",
            "description": (
                "Search for MCU content from a specific Phase (1–6): films, events, characters, storylines."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "phase": {
                        "type": "string",
                        "description": "MCU Phase number as a string: '1', '2', '3', '4', '5', or '6'",
                    },
                },
                "required": ["phase"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "evaluate_answer",
            "description": (
                "Evaluate how faithfully an answer is grounded in source context. "
                "Returns a faithfulness score (0–1) and quality label."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "answer": {
                        "type": "string",
                        "description": "The answer text to evaluate",
                    },
                    "context": {
                        "type": "string",
                        "description": "The source context the answer should be based on",
                    },
                },
                "required": ["answer", "context"],
            },
        },
    },
]

# ── Known tool names (for error messages) ────────────────────────────────────

_KNOWN_TOOLS = {
    "search_mcu_knowledge",
    "search_by_character",
    "search_by_film",
    "search_by_phase",
    "evaluate_answer",
}


def execute_tool(name: str, args: dict) -> dict:
    """
    Dispatch a tool call by name with the given arguments.
    Always returns a dict with at least {"chunks": [], "sources": []}.
    Gracefully handles unknown tool names and argument errors.

    Uses lazy attribute lookup on the _st module so that test monkeypatching
    of mcu_rag.tools.search_tools.<fn> is correctly reflected at call time.
    """
    if name not in _KNOWN_TOOLS:
        return {
            "chunks": [],
            "sources": [],
            "error": f"Unknown tool: '{name}'. Available: {sorted(_KNOWN_TOOLS)}",
        }
    fn = getattr(_st, name, None)
    if fn is None:
        return {
            "chunks": [],
            "sources": [],
            "error": f"Tool '{name}' not found in search_tools module.",
        }
    try:
        return fn(**args)
    except TypeError as exc:
        return {
            "chunks": [],
            "sources": [],
            "error": f"Tool '{name}' received bad arguments {args}: {exc}",
        }
    except Exception as exc:
        return {
            "chunks": [],
            "sources": [],
            "error": f"Tool '{name}' raised an error: {exc}",
        }
