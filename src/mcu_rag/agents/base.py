"""
Data classes for agent execution results and trace logging.
Used by react_agent.py, specialists, orchestrator, and the Streamlit UI.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class AgentStep:
    """
    One iteration of the ReAct agent loop.

    Attributes:
        iteration:   1-based iteration number within the loop
        thought:     Any text content the model output before/alongside the tool call
        tool_name:   Name of the tool that was invoked
        tool_args:   Arguments passed to the tool
        num_results: Number of chunks the tool returned
        sources:     Human-readable source titles from the returned chunks
        error:       Set if the tool raised an exception
    """
    iteration:   int
    thought:     str
    tool_name:   str
    tool_args:   dict
    num_results: int
    sources:     list[str] = field(default_factory=list)
    error:       str = ""


@dataclass
class AgentTrace:
    """
    Complete execution trace for one agent run.
    Exposed in the Streamlit Agent Mode page for educational display.

    Attributes:
        steps:            Ordered list of ReAct iterations
        total_iterations: How many iterations ran (≤ max_iterations)
        aborted:          True if the loop hit the iteration cap
        abort_reason:     Human-readable reason when aborted=True
        agent_name:       Which agent class executed the loop (for UI labelling)
    """
    steps:            list[AgentStep] = field(default_factory=list)
    total_iterations: int = 0
    aborted:          bool = False
    abort_reason:     str = ""
    agent_name:       str = "MCUReActAgent"   # Phase 2: set by run_react_loop


@dataclass
class AgentResult:
    """
    Final output from any agent run() call.

    Attributes:
        answer:     Final answer text (synthesized from retrieved context)
        trace:      Full ReAct execution trace (for UI display)
        chunks:     All chunks accumulated across all tool calls (deduplicated)
        context:    Formatted context string built from chunks
        mode:       Always "agent" — used by pipeline.py for routing
        intent:     Phase 2: classified query intent from OrchestratorAgent
        routed_to:  Phase 2: which specialist agent handled the query
    """
    answer:    str
    trace:     AgentTrace
    chunks:    list[dict]
    context:   str
    mode:      str = "agent"
    intent:    str = ""       # Phase 2: "character" | "film" | "phase" | "comparison" | "quiz" | "general"
    routed_to: str = ""       # Phase 2: agent class name that handled the query
