"""OpenAI message format conversion helpers.

Pure stateless functions that convert between the internal message format
(list-of-blocks) and the OpenAI Chat Completions API format.
"""

from __future__ import annotations

import json
from typing import Any


def to_openai_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert internal block-based messages to OpenAI-compatible dicts."""
    openai_messages: list[dict[str, Any]] = []
    for message in messages:
        role = message.get("role")
        content = message.get("content")

        if role == "tool":
            openai_messages.append(message)
            continue

        if role not in {"user", "assistant"}:
            continue

        if isinstance(content, str):
            openai_messages.append({"role": role, "content": content})
            continue

        if not isinstance(content, list):
            continue

        if role == "assistant":
            text_parts: list[str] = []
            tool_calls: list[dict[str, Any]] = []
            for idx, block in enumerate(content):
                if not isinstance(block, dict):
                    continue
                if block.get("type") == "text":
                    text = block.get("text")
                    if isinstance(text, str) and text:
                        text_parts.append(text)
                    continue
                if block.get("type") != "tool_use":
                    continue
                tool_calls.append({
                    "id": block.get("id") or f"tool_call_{idx}",
                    "type": "function",
                    "function": {
                        "name": block.get("name", ""),
                        "arguments": json.dumps(
                            block.get("input", {}),
                            ensure_ascii=False,
                        ),
                    },
                })

            if not text_parts and not tool_calls:
                continue

            assistant_message: dict[str, Any] = {
                "role": "assistant",
                "content": "\n".join(text_parts) if text_parts else None,
            }
            if tool_calls:
                assistant_message["tool_calls"] = tool_calls
            openai_messages.append(assistant_message)
            continue

        pending_parts: list[dict[str, Any]] = []
        for block in content:
            if not isinstance(block, dict):
                continue
            if block.get("type") == "tool_result":
                if pending_parts:
                    openai_messages.append({
                        "role": "user",
                        "content": _flush_user_parts(pending_parts),
                    })
                    pending_parts = []
                tool_content = block.get("content", "")
                if not isinstance(tool_content, str):
                    tool_content = json.dumps(tool_content, ensure_ascii=False)
                tool_message: dict[str, Any] = {
                    "role": "tool",
                    "tool_call_id": block.get("tool_use_id", ""),
                    "content": tool_content,
                }
                tool_name = block.get("name", "")
                if isinstance(tool_name, str) and tool_name.startswith("$"):
                    tool_message["name"] = tool_name
                openai_messages.append(tool_message)
                continue
            if block.get("type") == "image_url":
                pending_parts.append({
                    "type": "image_url",
                    "image_url": block.get("image_url", {}),
                })
                continue
            if block.get("type") == "pdf_url":
                pending_parts.append({
                    "type": "pdf_url",
                    "pdf_url": block.get("pdf_url", {}),
                })
                continue
            if block.get("type") == "text":
                text = block.get("text")
            else:
                text = block.get("content")
            if isinstance(text, str) and text:
                pending_parts.append({"type": "text", "text": text})

        if pending_parts:
            openai_messages.append({
                "role": "user",
                "content": _flush_user_parts(pending_parts),
            })

    return openai_messages


def _flush_user_parts(
    parts: list[dict[str, Any]],
) -> str | list[dict[str, Any]]:
    """Collapse accumulated user content parts into OpenAI content format.

    If all parts are plain text, join them into a single string (backwards-
    compatible).  Otherwise return the list as-is so the API receives the
    multimodal ``content`` array (e.g. text + image_url/pdf_url parts).
    """
    if all(p.get("type") == "text" for p in parts):
        return "\n".join(p["text"] for p in parts)
    return list(parts)


def serialize_assistant_message(message: Any) -> list[dict[str, Any]]:
    """Serialize an OpenAI assistant message into internal block format."""
    blocks: list[dict[str, Any]] = []
    text = _coerce_message_text(_get_value(message, "content"))
    if text:
        blocks.append({"type": "text", "text": text})

    for idx, tool_call in enumerate(_get_value(message, "tool_calls", []) or []):
        function_payload = _get_value(tool_call, "function", {})
        raw_arguments = _get_value(function_payload, "arguments", "{}")
        blocks.append({
            "type": "tool_use",
            "id": _get_value(tool_call, "id") or f"tool_call_{idx}",
            "name": _get_value(function_payload, "name", ""),
            "input": parse_tool_arguments(raw_arguments),
            "raw_arguments": raw_arguments if isinstance(raw_arguments, str) else "",
        })

    return blocks


def _coerce_message_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""

    text_parts: list[str] = []
    for item in content:
        item_type = _get_value(item, "type")
        if item_type not in {"text", "output_text"}:
            continue
        text = _get_value(item, "text")
        if isinstance(text, str) and text:
            text_parts.append(text)
            continue
        value = _get_value(text, "value")
        if isinstance(value, str) and value:
            text_parts.append(value)
    return "\n".join(text_parts)


def _get_value(payload: Any, key: str, default: Any = None) -> Any:
    if isinstance(payload, dict):
        return payload.get(key, default)
    return getattr(payload, key, default)


def parse_tool_arguments(arguments: Any) -> dict[str, Any]:
    if isinstance(arguments, dict):
        return arguments
    if not isinstance(arguments, str) or not arguments.strip():
        return {}
    try:
        parsed = json.loads(arguments)
    except json.JSONDecodeError:
        return {"_raw_arguments": arguments}
    return parsed if isinstance(parsed, dict) else {"value": parsed}
