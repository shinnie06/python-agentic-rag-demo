"""
Specialist agents for Phase 2 of the MarvelMind agentic system.
Each specialist wraps run_react_loop() with a domain-specific system prompt
and a curated subset of tools.
"""
from mcu_rag.agents.specialists.character_agent import CharacterAgent
from mcu_rag.agents.specialists.timeline_agent import TimelineAgent
from mcu_rag.agents.specialists.quiz_agent import QuizAgent
from mcu_rag.agents.specialists.comparison_agent import ComparisonAgent

__all__ = [
    "CharacterAgent",
    "TimelineAgent",
    "QuizAgent",
    "ComparisonAgent",
]
