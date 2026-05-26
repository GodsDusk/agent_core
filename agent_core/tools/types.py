"""Tool data classes used by ``ToolRegistry`` and the agent loop."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Union

from agent_core.protocol.models import AgentResult
from agent_core.runtime.usage_tracker import UsageTracker

# A tool handler may be sync (string return) or async (awaitable string).
# The loop wraps sync handlers with ``asyncio.to_thread`` so neither flavour
# blocks the event loop.
ToolHandler = Callable[..., Union[str, Awaitable[str]]]

# A terminal-tool action builder produces the AgentResult that ends the
# round. It receives the LLM-supplied input dict plus the cumulative usage.
TerminalActionBuilder = Callable[[dict[str, Any], UsageTracker], AgentResult]

# Progress text shown while a non-terminal tool runs. Either a literal
# string or a callable that derives it from the tool input.
ProgressText = Union[str, Callable[[dict[str, Any]], str]]


@dataclass
class RegisteredTool:
    """Internal record stored in ``ToolRegistry``.

    Most fields are mutually exclusive between ``terminal=True`` and
    ``terminal=False``; the registry's ``register_*`` methods enforce that.
    """

    name: str
    schema_for_llm: dict[str, Any]
    terminal: bool = False
    handler: ToolHandler | None = None
    action_builder: TerminalActionBuilder | None = None
    progress_text: ProgressText = "Processing..."
    # When non-None, the tool is only exposed to the LLM after a skill with
    # this exact name has been loaded into the conversation. ``None`` means
    # the tool is always visible.
    skill_gate: str | None = None
    # Tools whose name starts with ``$`` are "builtin" passthrough tools
    # (e.g. Kimi's ``$web_search``). They have no handler — the loop just
    # echoes the raw arguments back as the tool result.
    echo: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)
