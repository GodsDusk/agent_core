"""SSE chunk formatting helpers.

The wire format is one ``event: chunk`` per yielded ``ChatResponse``:

    event: chunk
    data: {"action":"pending",...}\n\n

Use ``format_sse_chunk(chunk)`` to render a model instance to that string.
"""

from __future__ import annotations

from agent_core.protocol.models import ChatResponse


def format_sse_chunk(chunk: ChatResponse, event: str = "chunk") -> str:
    """Render a single SSE ``event: chunk`` frame.

    The double newline at the tail is required by the SSE spec to terminate
    the event. Clients reading the stream should split on ``\\n\\n``.
    """
    return f"event: {event}\ndata: {chunk.model_dump_json()}\n\n"
