"""HTTP request/response body logging helpers.

The dedicated ``{service_name}.payload.info`` and
``{service_name}.payload.debug`` loggers are configured by
``configure_logging``.

Routes the caller cares about (typically the SSE chat endpoint and the
prejudge classifier) can be promoted from DEBUG to INFO via
``important_paths``; everything else stays at DEBUG.
"""

from __future__ import annotations

import json
import logging
from typing import Iterable

from fastapi import Request
from starlette.responses import Response


def decode_body(body: bytes) -> str:
    if not body:
        return "<empty>"

    text = body.decode("utf-8", errors="replace")
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return text
    return json.dumps(parsed, ensure_ascii=False, separators=(",", ":"))


def _build_log_message(
    *,
    direction: str,
    method: str,
    path: str,
    body: str,
    status_code: int | None = None,
) -> str:
    parts = [f"direction={direction}", f"method={method}", f"path={path}"]
    if status_code is not None:
        parts.append(f"status_code={status_code}")
    parts.append(f"body={body}")
    return " ".join(parts)


def log_http_request(
    service_name: str,
    request: Request,
    *,
    important_paths: Iterable[str] = (),
) -> None:
    """Log a request body for ``service_name``.

    ``important_paths`` routes go to ``app.log`` (INFO); everything else
    goes to ``debug.log``.
    """
    request_body = getattr(request.state, "logged_body", b"")
    request_text = decode_body(request_body)

    message = _build_log_message(
        direction="request",
        method=request.method,
        path=request.url.path,
        body=request_text,
    )

    if request.url.path in set(important_paths):
        logging.getLogger(f"{service_name}.payload.info").info(message)
    else:
        logging.getLogger(f"{service_name}.payload.debug").debug(message)


def log_http_response(
    service_name: str,
    request: Request,
    response: Response,
    response_body: bytes,
) -> None:
    """Log a response body. Always DEBUG; SSE streams pass a placeholder."""
    response_text = decode_body(response_body)
    message = _build_log_message(
        direction="response",
        method=request.method,
        path=request.url.path,
        status_code=response.status_code,
        body=response_text,
    )
    logging.getLogger(f"{service_name}.payload.debug").debug(message)
