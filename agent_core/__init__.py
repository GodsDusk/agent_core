"""agent_core — minimal scaffold for stateless tool-use LLM agents.

Public surface (stable):

    from agent_core.protocol import (
        ChatRequest, ChatResponse, AgentResult,
        SenderInfo, GroupInfo, ActionType,
    )
    from agent_core.runtime import ToolLoopAgent, UsageTracker
    from agent_core.tools import ToolRegistry
    from agent_core.skills import SkillLoader
    from agent_core.http import (
        create_service_app, create_combined_app, make_logging_middleware,
    )
    from agent_core.observability import configure_logging

Everything else under ``agent_core`` is implementation detail and may change
between minor versions without notice.
"""

from __future__ import annotations

__version__ = "0.1.0"
__all__ = ["__version__"]
