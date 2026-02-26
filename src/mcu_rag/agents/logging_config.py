"""
Structured logging configuration for the MarvelMind agent system.

Uses structlog for JSON-structured log output. Every agent decision point
emits a structured event with consistent fields for offline analysis:

  timestamp, event, agent, query_hash, intent, routed_to,
  iteration, tool_name, tool_args, num_results, faithfulness,
  corrected, latency_ms

Usage (import and call at module top-level):
    from mcu_rag.agents.logging_config import get_logger
    log = get_logger(__name__)
    log.info("tool_called", tool_name="search_by_character", num_results=5)

Log output goes to stderr by default (visible in terminal / Streamlit logs).
Set LOG_LEVEL env var to "DEBUG" / "INFO" / "WARNING" (default: INFO).
"""
from __future__ import annotations

import logging
import os
import sys

import structlog


def _configure() -> None:
    """One-time structlog configuration. Idempotent."""
    log_level_name = os.environ.get("LOG_LEVEL", "INFO").upper()
    log_level = getattr(logging, log_level_name, logging.INFO)

    # Standard library root logger
    logging.basicConfig(
        format="%(message)s",
        stream=sys.stderr,
        level=log_level,
    )

    structlog.configure(
        processors=[
            structlog.stdlib.filter_by_level,
            structlog.stdlib.add_log_level,
            structlog.stdlib.add_logger_name,
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.processors.StackInfoRenderer(),
            structlog.processors.format_exc_info,
            structlog.processors.JSONRenderer(),
        ],
        wrapper_class=structlog.stdlib.BoundLogger,
        context_class=dict,
        logger_factory=structlog.stdlib.LoggerFactory(),
        cache_logger_on_first_use=True,
    )


_configured = False


def get_logger(name: str = "mcu_rag.agents") -> structlog.stdlib.BoundLogger:
    """
    Return a bound structlog logger.
    Configures structlog on first call (idempotent).
    """
    global _configured
    if not _configured:
        _configure()
        _configured = True
    return structlog.get_logger(name)
