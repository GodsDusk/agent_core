"""Generic tool-use agent loop.

Stateless: conversation history is owned by the calling backend and passed
in via ``ChatRequest.messages`` on every call. The loop drives an LLM
through repeated tool-call rounds until one of the registered tools
terminates the round, ``max_rounds`` is exceeded, or the client disconnects.

This file knows nothing about specific domains (medical, finance, etc.) —
all domain coupling lives in:

* the ``ToolRegistry`` you hand in,
* the ``system_prompt_builder`` callable,
* the optional ``SkillLoader``.
"""

from __future__ import annotations

import asyncio
import logging
import re
from collections.abc import AsyncIterator, Awaitable
from typing import Any, Callable

from openai import AsyncOpenAI

from agent_core.protocol.models import AgentResult, ChatRequest, ChatResponse
from agent_core.runtime.image_utils import resolve_image_urls_to_base64
from agent_core.runtime.message_adapter import (
    serialize_assistant_message,
    to_openai_messages,
)
from agent_core.runtime.usage_tracker import UsageTracker
from agent_core.skills.loader import SkillLoader
from agent_core.tools.registry import ToolRegistry

logger = logging.getLogger(__name__)

SKILL_TAG_RE = re.compile(r"<skill name=\"([^\"]+)\">")

# Type aliases ---------------------------------------------------------------

SystemPromptBuilder = Callable[[ChatRequest, set[str]], str]
"""Project-supplied callable returning the system prompt for a request.

Signature: ``(request, active_skill_names) -> system_prompt_string``.
The ``active_skill_names`` set reflects which skills have been loaded into
the conversation so far, in case the prompt needs to mention them.
"""


class ToolLoopAgent:
    """Generic streaming tool-use agent.

    Single shared instance per worker process; ``run_stream`` is fully
    async and safe to invoke concurrently for different requests.
    """

    def __init__(
        self,
        *,
        client: AsyncOpenAI,
        model: str,
        tools: ToolRegistry,
        system_prompt_builder: SystemPromptBuilder,
        skill_loader: SkillLoader | None = None,
        max_rounds: int = 15,
        max_tokens: int | None = None,
        pending_message: str = "Your message has been received, processing...",
        chat_completion_extra_kwargs: dict[str, Any] | None = None,
    ) -> None:
        self._client = client
        self._model = model
        self._tools = tools
        self._build_system_prompt = system_prompt_builder
        self._skill_loader = skill_loader
        self._max_rounds = max_rounds
        self._max_tokens = max_tokens
        self._pending_message = pending_message
        self._extra_kwargs = chat_completion_extra_kwargs or {}

    # ------------------------------------------------------------------
    # Public entrypoint
    # ------------------------------------------------------------------

    async def run_stream(
        self,
        request: ChatRequest,
        is_disconnected: Callable[[], Awaitable[bool]] | None = None,
    ) -> AsyncIterator[ChatResponse]:
        """Drive the tool loop and yield ``ChatResponse`` chunks.

        ``is_disconnected``: optional async callable used as a backpressure
        signal. If it returns ``True`` between rounds the loop aborts early
        and stops consuming LLM tokens. Route handlers typically wire this
        to ``starlette.Request.is_disconnected``.
        """
        yield ChatResponse(
            action="pending",
            content=self._pending_message,
            message_id=request.message_id,
            request_id=request.request_id,
        )

        messages = [msg.copy() for msg in request.messages]
        usage = UsageTracker()
        image_cache: dict[str, str | None] = {}

        for round_idx in range(self._max_rounds):
            if is_disconnected is not None and await is_disconnected():
                logger.info(
                    "client disconnected before round %d, aborting", round_idx
                )
                return

            active_skills = self._extract_loaded_skill_names(messages)
            system_prompt = self._build_system_prompt(request, active_skills)

            openai_msgs = await asyncio.to_thread(
                resolve_image_urls_to_base64,
                to_openai_messages(messages),
                image_cache,
            )

            create_kwargs: dict[str, Any] = {
                "model": self._model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    *openai_msgs,
                ],
                "tools": self._tools.list_visible_schemas(active_skills),
            }
            if self._max_tokens is not None:
                create_kwargs["max_tokens"] = self._max_tokens
            create_kwargs.update(self._extra_kwargs)

            response = await self._client.chat.completions.create(**create_kwargs)
            usage += UsageTracker(response)

            assistant_message = response.choices[0].message
            serialized_content = serialize_assistant_message(assistant_message)
            messages.append({"role": "assistant", "content": serialized_content})

            tool_calls = [
                block for block in serialized_content if block.get("type") == "tool_use"
            ]

            if not tool_calls:
                messages.append({
                    "role": "user",
                    "content": (
                        "You must finish processing this message by calling "
                        "a registered terminal tool. Do NOT summarise; "
                        "reproduce the full reply inside the tool call."
                    ),
                })
                logger.warning(
                    "Round %d: LLM stopped without tool call, nudging", round_idx
                )
                continue

            # 1. Terminal tools short-circuit the round immediately.
            for block in tool_calls:
                if self._tools.is_terminal(block["name"]):
                    result = self._make_terminal_result(block, usage)
                    self._append_terminal_tool_result(messages, block, result)
                    result.messages = messages
                    result.message_id = request.message_id
                    result.request_id = request.request_id
                    yield ChatResponse(**result.model_dump())
                    return

            # 2. Non-terminal tools: emit progress chunks, then run
            #    concurrently. Independent IO overlaps instead of serialising.
            pending_specs: list[tuple[dict, Callable[[], Awaitable[str]]]] = []
            for block in tool_calls:
                desc = self._tools.progress_text_for(block["name"], block.get("input", {}))
                yield ChatResponse(
                    action="pending",
                    content=desc,
                    messages=messages,
                    usage=usage,
                    message_id=request.message_id,
                    request_id=request.request_id,
                )
                pending_specs.append((block, self._dispatch_tool(block)))

            outputs = await asyncio.gather(
                *(coro() for _, coro in pending_specs),
                return_exceptions=True,
            )

            tool_results: list[dict] = []
            for (block, _coro), output in zip(pending_specs, outputs):
                if isinstance(output, BaseException):
                    logger.exception(
                        "Tool %s failed", block["name"], exc_info=output
                    )
                    output_text = f"Error: {output}"
                else:
                    output_text = output
                logger.info("tool %s -> %s", block["name"], output_text[:120])
                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": block["id"],
                    "name": block["name"],
                    "content": output_text,
                })

            if tool_results:
                messages.append({"role": "user", "content": tool_results})

        logger.warning("Max rounds (%d) exceeded, defaulting to ignore", self._max_rounds)
        yield ChatResponse(
            action="ignore",
            reason="max rounds exceeded",
            messages=messages,
            usage=usage,
            message_id=request.message_id,
            request_id=request.request_id,
        )

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _make_terminal_result(
        self,
        block: dict[str, Any],
        usage: UsageTracker,
    ) -> AgentResult:
        tool = self._tools.get(block["name"])
        if tool is None or tool.action_builder is None:
            return AgentResult(
                action="error",
                reason=f"Terminal tool {block['name']!r} has no action_builder",
                usage=usage,
            )
        return tool.action_builder(block.get("input", {}) or {}, usage)

    def _dispatch_tool(self, block: dict[str, Any]) -> Callable[[], Awaitable[str]]:
        """Return an awaitable that produces the tool result string.

        Sync handlers are wrapped in ``asyncio.to_thread`` so they don't
        block the event loop. Unknown / mis-registered tools produce an
        error string rather than raising, so the loop can feed the error
        back to the model.
        """
        name = block["name"]
        tool = self._tools.get(name)

        if tool is not None and tool.echo:
            raw_arguments = block.get("raw_arguments")
            text = raw_arguments if isinstance(raw_arguments, str) else ""

            async def _echo() -> str:
                return text

            return _echo

        # Fallback echo for ``$``-prefixed builtin tools registered implicitly.
        if tool is None and name.startswith("$"):
            raw_arguments = block.get("raw_arguments")
            text = raw_arguments if isinstance(raw_arguments, str) else ""

            async def _implicit_echo() -> str:
                return text

            return _implicit_echo

        if tool is None or tool.handler is None:
            async def _unknown() -> str:
                return f"Error: unknown tool '{name}'"

            return _unknown

        handler = tool.handler
        tool_input = block.get("input", {}) or {}

        if asyncio.iscoroutinefunction(handler):
            async def _async_run() -> str:
                return await handler(**tool_input)  # type: ignore[misc]

            return _async_run

        async def _sync_run() -> str:
            return await asyncio.to_thread(handler, **tool_input)

        return _sync_run

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _extract_loaded_skill_names(self, messages: list[dict]) -> set[str]:
        if self._skill_loader is None:
            return set()
        loaded_skills: set[str] = set()
        for message in messages:
            content = message.get("content")
            if isinstance(content, str):
                match = SKILL_TAG_RE.search(content)
                if match:
                    loaded_skills.add(match.group(1))
                continue
            if not isinstance(content, list):
                continue
            for block in content:
                if not isinstance(block, dict):
                    continue
                block_content = block.get("content")
                if not isinstance(block_content, str):
                    continue
                match = SKILL_TAG_RE.search(block_content)
                if match:
                    loaded_skills.add(match.group(1))
        return loaded_skills

    @staticmethod
    def _append_terminal_tool_result(
        messages: list[dict],
        block: dict[str, Any],
        result: AgentResult,
    ) -> None:
        """Append a synthetic ``tool_result`` so the history stays valid for
        the next LLM call (if the caller decides to continue the conversation
        later)."""
        if result.action == "reply":
            summary = result.content or ""
        elif result.action == "request_upload":
            summary = f"[requested upload: {result.content or ''}]"
        elif result.action == "ignore":
            summary = f"[ignored: {result.reason or ''}]"
        else:
            summary = f"[{result.action}: {result.reason or ''}]"
        messages.append({
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": block["id"],
                    "content": summary or "(done)",
                }
            ],
        })
