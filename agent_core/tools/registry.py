"""Single source of truth for tool definitions, handlers, and visibility.

The agent loop consumes a ``ToolRegistry`` instance — it never reaches
into the registry's internals beyond the public methods declared here.
That keeps the "what tools does this agent expose" question answerable
in one place, instead of being scattered across schema files, handler
maps, and progress-text tables.
"""

from __future__ import annotations

from typing import Any

from agent_core.tools.types import (
    ProgressText,
    RegisteredTool,
    TerminalActionBuilder,
    ToolHandler,
)


class ToolRegistry:
    """Holds the tools a single agent can call.

    Tools fall into three flavours:

    * **intermediate** — runs a handler, the result is fed back to the LLM.
    * **terminal** — produces an ``AgentResult`` that ends the round.
    * **echo** — a ``$``-prefixed builtin tool (e.g. Kimi ``$web_search``)
      whose execution happens server-side at the LLM provider; we just
      mirror the raw arguments back as the tool result.

    Tools may also be "skill-gated", meaning the LLM only sees them after
    a specific skill name has been loaded into the conversation.
    """

    def __init__(self) -> None:
        self._tools: dict[str, RegisteredTool] = {}

    # ------------------------------------------------------------------
    # Registration
    # ------------------------------------------------------------------

    def register_intermediate(
        self,
        *,
        name: str,
        schema_for_llm: dict[str, Any],
        handler: ToolHandler,
        progress_text: ProgressText = "Processing...",
        skill_gate: str | None = None,
    ) -> None:
        self._guard_duplicate(name)
        self._tools[name] = RegisteredTool(
            name=name,
            schema_for_llm=schema_for_llm,
            terminal=False,
            handler=handler,
            progress_text=progress_text,
            skill_gate=skill_gate,
        )

    def register_terminal(
        self,
        *,
        name: str,
        schema_for_llm: dict[str, Any],
        action_builder: TerminalActionBuilder,
        skill_gate: str | None = None,
    ) -> None:
        self._guard_duplicate(name)
        self._tools[name] = RegisteredTool(
            name=name,
            schema_for_llm=schema_for_llm,
            terminal=True,
            action_builder=action_builder,
            skill_gate=skill_gate,
        )

    def register_echo(
        self,
        *,
        name: str,
        schema_for_llm: dict[str, Any],
        progress_text: ProgressText = "",
        skill_gate: str | None = None,
    ) -> None:
        """Register a server-side builtin tool (Kimi ``$web_search`` etc.)."""
        self._guard_duplicate(name)
        self._tools[name] = RegisteredTool(
            name=name,
            schema_for_llm=schema_for_llm,
            terminal=False,
            handler=None,
            echo=True,
            progress_text=progress_text,
            skill_gate=skill_gate,
        )

    def _guard_duplicate(self, name: str) -> None:
        if name in self._tools:
            raise ValueError(f"Tool {name!r} is already registered")

    # ------------------------------------------------------------------
    # Lookups
    # ------------------------------------------------------------------

    def get(self, name: str) -> RegisteredTool | None:
        return self._tools.get(name)

    def is_terminal(self, name: str) -> bool:
        tool = self._tools.get(name)
        return bool(tool and tool.terminal)

    def list_visible_schemas(
        self, active_skills: set[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Return the LLM-facing schemas filtered by active skill gates."""
        active = active_skills or set()
        result: list[dict[str, Any]] = []
        for tool in self._tools.values():
            if tool.skill_gate is not None and tool.skill_gate not in active:
                continue
            result.append(tool.schema_for_llm)
        return result

    def progress_text_for(self, name: str, tool_input: dict[str, Any]) -> str:
        tool = self._tools.get(name)
        if tool is None:
            return "Processing..."
        text = tool.progress_text
        if callable(text):
            return text(tool_input)
        return text or "Processing..."
