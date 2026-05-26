"""HTTP request/response logging middleware factory."""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable, Iterable

from fastapi import Request
from starlette.responses import Response

from agent_core.observability.http_logging import (
    decode_body,
    log_http_request,
    log_http_response,
)
from agent_core.observability.logging import (
    reset_notify_context,
    set_notify_context,
)

logger = logging.getLogger(__name__)


def make_logging_middleware(
    service_name: str,
    *,
    important_paths: Iterable[str] = (),
):
    """Build an HTTP middleware that logs every request/response body.

    ``important_paths`` (e.g. the SSE chat route) are promoted to INFO and
    persisted in ``app.log``; everything else stays at DEBUG.
    """
    important = tuple(important_paths)

    async def request_response_logging(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        body = await request.body()
        request.state.logged_body = body
        log_http_request(service_name, request, important_paths=important)

        token = set_notify_context(
            method=request.method,
            path=str(request.url.path),
            body=decode_body(body),
        )

        async def receive() -> dict:
            return {"type": "http.request", "body": body, "more_body": False}

        request = Request(request.scope, receive)
        try:
            response = await call_next(request)
        except Exception:
            logger.exception(
                "request failed method=%s path=%s",
                request.method, request.url.path,
            )
            raise
        finally:
            reset_notify_context(token)

        log_http_response(service_name, request, response, b"[streaming]")
        return response

    return request_response_logging
