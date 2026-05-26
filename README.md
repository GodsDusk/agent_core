# agent-core

Minimal scaffold for building **stateless tool-use LLM agents** behind FastAPI.

Designed for production-style integrations (one HTTP service serving many users
via a backend that owns the conversation state) instead of "one Docker container
per user" architectures. The whole package is ~1k lines.

## Status

Pre-1.0. The public surface listed in `agent_core/__init__.py` is the only
stable contract; everything else can change between minor versions.

## What's in the box

| Module | Purpose |
|--------|---------|
| `agent_core.protocol` | `ChatRequest` / `ChatResponse` / `AgentResult` — the HTTP-boundary types, plus an SSE chunk formatter. |
| `agent_core.runtime.ToolLoopAgent` | Async tool-use loop with concurrent tool dispatch, client-disconnect backpressure, and image/PDF URL resolution. |
| `agent_core.tools.ToolRegistry` | Single source of truth for tool schemas, handlers, terminal vs intermediate, and skill-gated visibility. |
| `agent_core.skills.SkillLoader` | Loads `SKILL.md` files from a directory; exposed to the LLM via your `load_skill` tool. |
| `agent_core.observability` | Per-service logging, request-scoped notify context, optional Feishu notify handler. |
| `agent_core.http` | FastAPI launcher with a service registry; logging middleware. |

What's **not** in the box (deliberately):

- Concrete knowledge / chat-history / user-profile providers — bring your own.
- Concrete prompts — write them in your project.
- Specific tool implementations beyond the registry plumbing.
- A prejudge classifier (planned for v0.2).

## Install

```bash
pip install -e .
# or with gunicorn for production:
pip install -e ".[gunicorn]"
```

Requires Python ≥ 3.10 and an OpenAI-compatible LLM endpoint (OpenAI, Kimi,
Anthropic-proxy, etc).

## Minimal example

```python
# myagent/app.py
from openai import AsyncOpenAI
from fastapi import APIRouter, FastAPI, Request
from starlette.responses import StreamingResponse

from agent_core.http import make_logging_middleware
from agent_core.observability import configure_logging, LoggingConfig
from agent_core.protocol import (
    AgentResult, ChatRequest, ChatResponse, format_sse_chunk,
)
from agent_core.runtime import ToolLoopAgent, UsageTracker
from agent_core.tools import ToolRegistry

# 1. Build a tool registry
registry = ToolRegistry()

def _reply_action(args, usage):
    return AgentResult(
        action="reply",
        content=args.get("content", ""),
        mention_sender=bool(args.get("mention_sender", False)),
        usage=usage,
    )

registry.register_terminal(
    name="reply_user",
    schema_for_llm={
        "type": "function",
        "function": {
            "name": "reply_user",
            "description": "Send a reply to the user (ends the round).",
            "parameters": {
                "type": "object",
                "properties": {
                    "content": {"type": "string"},
                    "mention_sender": {"type": "boolean"},
                },
                "required": ["content"],
            },
        },
    },
    action_builder=_reply_action,
)

# 2. Compose the agent
client = AsyncOpenAI(api_key="...", base_url="...")
agent = ToolLoopAgent(
    client=client,
    model="kimi-k2.5",
    tools=registry,
    system_prompt_builder=lambda req, active_skills: "You are a helpful agent.",
    max_rounds=10,
)

# 3. Stand up the route
router = APIRouter()

@router.post("/chat/message")
async def chat_message(payload: ChatRequest, http_request: Request):
    async def stream():
        async for chunk in agent.run_stream(
            payload, is_disconnected=http_request.is_disconnected,
        ):
            yield format_sse_chunk(chunk)

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )

# 4. Wire logging + middleware
configure_logging("myagent", LoggingConfig(log_dir="./logs", project_packages=("myagent",)))

app = FastAPI(title="my agent")
app.middleware("http")(make_logging_middleware("myagent", important_paths=("/chat/message",)))
app.include_router(router)
```

That's the entire interface. The medical_agent / patient_agent projects on the
`master` branch are the larger reference implementations.

## Design choices

- **Stateless.** No conversation memory inside the agent. Callers pass the full
  history on every request.
- **Async-first.** `AsyncOpenAI` plus `asyncio.to_thread` for sync provider
  SDKs. A single Gunicorn worker can serve dozens of concurrent SSE streams.
- **Client-disconnect backpressure.** `is_disconnected` is checked between
  rounds; LLM tokens stop burning the moment the client closes the connection.
- **Concurrent tool dispatch.** Multiple tool calls in one round run via
  `asyncio.gather`.
- **One place for tools.** Schema, handler, terminal flag, progress text and
  skill gate all live in a single `ToolRegistry.register_*` call.
