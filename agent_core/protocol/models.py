"""Stable wire-level models shared by every agent built on this scaffold.

These types live at the HTTP boundary: the integrating backend serialises
``ChatRequest`` into the request body, and the SSE stream emits one
``ChatResponse`` per chunk. They deliberately contain only the fields that
EVERY agent needs — anything domain-specific (e.g. medical role tags,
report flags) belongs in the calling project's own Pydantic models.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

# Terminal actions end the agent's processing for this turn.
#   "pending"        – intermediate progress chunk
#   "reply"          – send ``content`` back to the user
#   "ignore"         – do nothing (no user-visible output)
#   "request_upload" – ask the backend to present an upload UI
#   "error"          – processing failed
ActionType = Literal["pending", "reply", "ignore", "request_upload", "error"]


class SenderInfo(BaseModel):
    """Identity of whoever sent the incoming message."""

    id: str
    name: str = ""
    role: str | None = None


class GroupInfo(BaseModel):
    """Conversation container metadata.

    For 1-1 chats, callers should still pass a ``GroupInfo`` whose ``id``
    identifies the channel, so that history-lookup tools can route by id.
    """

    id: str
    name: str = ""
    member_count: int | None = None
    # Identifier of the bot itself inside this conversation. Used by
    # tools/prompts that need to format chat history with self-attribution.
    ai_id: str = ""


class ChatRequest(BaseModel):
    """Stateless agent input.

    The integrating backend MUST send the full agent-compatible message
    history on every call — the scaffold itself never persists anything.
    """

    messages: list[dict[str, Any]]
    chat_type: Literal["group", "private"] = "private"
    sender: SenderInfo
    group_info: GroupInfo | None = None
    request_id: str = ""
    message_id: str = ""
    # Free-form bag the calling project can use to carry domain-specific
    # context (e.g. report ids, locale, A/B flags) without bloating this
    # schema. The agent loop forwards it untouched.
    extra: dict[str, Any] = Field(default_factory=dict)


class AgentResult(BaseModel):
    """Outcome of a single agent step (intermediate or terminal)."""

    action: ActionType
    content: str | None = None
    reason: str | None = None
    mention_sender: bool = False
    data: dict[str, Any] | None = None
    messages: list[dict[str, Any]] = Field(default_factory=list)
    usage: dict[str, dict[str, int]] = Field(default_factory=dict)
    request_id: str | None = None
    message_id: str | None = None


class ChatResponse(AgentResult):
    """SSE chunk payload — identical schema to ``AgentResult``.

    Each chunk yielded by ``ToolLoopAgent.run_stream`` is serialised as
    one ``event: chunk`` SSE event carrying this model as JSON.
    """
