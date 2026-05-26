"""Logging infrastructure: filters, notify-context API, project-focused
traceback formatter, and the root logging setup.

This module is intentionally generic — it knows nothing about Feishu,
Slack, or any other notification channel. Callers wire up their own
notification handler (any ``logging.Handler``) by passing it to
``configure_logging(..., notify_handler=...)``.
"""

from __future__ import annotations

import atexit
import contextvars
import logging
import threading
import traceback
from dataclasses import dataclass, field
from logging.handlers import QueueHandler, QueueListener, RotatingFileHandler
from pathlib import Path
from queue import Queue
from types import TracebackType
from typing import Any, Sequence

_notify_listener: QueueListener | None = None
_notify_context: contextvars.ContextVar[dict[str, Any]] = contextvars.ContextVar(
    "notify_context", default={},
)
_inside_notify_send = threading.local()


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class LoggingConfig:
    """Tunable knobs for ``configure_logging``.

    A single instance is shared across one service. Pass the same instance
    to every ``configure_logging`` call within a worker.
    """

    log_dir: Path
    log_max_bytes: int = 5 * 1024 * 1024
    log_backup_count: int = 99
    # Importer packages whose frames should survive the traceback filter.
    # Frames from packages outside this list are collapsed.
    project_packages: Sequence[str] = field(default_factory=tuple)
    # Number of innermost project frames kept in filtered tracebacks.
    max_project_frames: int = 5


# ---------------------------------------------------------------------------
# Request-scoped notify context
# ---------------------------------------------------------------------------

def set_notify_context(**kwargs: Any) -> contextvars.Token[dict[str, Any]]:
    """Bind request-scoped key/value pairs attached to every notification
    fired within the current async task / thread."""
    return _notify_context.set(kwargs)


def reset_notify_context(token: contextvars.Token[dict[str, Any]]) -> None:
    """Reset the notify context to its previous value (call in ``finally``)."""
    _notify_context.reset(token)


def mark_notify_send_active(active: bool) -> None:
    """Re-entrancy guard: while a notify handler is emitting, any error it
    logs itself must NOT re-trigger notification."""
    _inside_notify_send.active = active


# ---------------------------------------------------------------------------
# Filters
# ---------------------------------------------------------------------------

class _ExactLevelFilter(logging.Filter):
    def __init__(self, level: int) -> None:
        super().__init__()
        self._level = level

    def filter(self, record: logging.LogRecord) -> bool:
        return record.levelno == self._level


class NotifyFilter(logging.Filter):
    """ERROR+ unconditionally passes; WARNING passes only when record carries
    ``notify=True``.

    When a record passes, the current request context from
    ``set_notify_context()`` is snapshotted onto ``record.notify_context``
    so it survives the cross-thread hop through ``QueueHandler``.
    """

    def __init__(self, project_packages: Sequence[str], max_project_frames: int) -> None:
        super().__init__()
        self._project_packages = tuple(project_packages)
        self._max_project_frames = max_project_frames

    def filter(self, record: logging.LogRecord) -> bool:
        if getattr(_inside_notify_send, "active", False):
            return False

        if record.levelno >= logging.ERROR:
            passed = True
        elif record.levelno == logging.WARNING:
            passed = bool(getattr(record, "notify", False))
        else:
            passed = False

        if passed:
            record.notify_context = _notify_context.get()  # type: ignore[attr-defined]
            if record.exc_info and record.exc_info[0] is not None:
                record.notify_traceback = _format_project_traceback(  # type: ignore[attr-defined]
                    record.exc_info,
                    project_packages=self._project_packages,
                    max_frames=self._max_project_frames,
                )
            else:
                record.notify_traceback = ""  # type: ignore[attr-defined]
        return passed


# ---------------------------------------------------------------------------
# Project-focused traceback formatter
# ---------------------------------------------------------------------------

def _format_project_traceback(
    exc_info: tuple[type[BaseException], BaseException, TracebackType | None],
    *,
    project_packages: Sequence[str],
    max_frames: int,
) -> str:
    """Format a traceback keeping only the innermost project frames.

    Third-party frames are collapsed into a single
    ``... (N dependency frames omitted)`` marker; project frames beyond
    ``max_frames`` are similarly collapsed at the outermost end.
    """
    exc_type, exc_value, exc_tb = exc_info
    all_frames = traceback.extract_tb(exc_tb)

    tagged: list[tuple[bool, traceback.FrameSummary]] = [
        (any(pkg in (f.filename or "") for pkg in project_packages), f)
        for f in all_frames
    ]

    project_indices = [i for i, (is_proj, _) in enumerate(tagged) if is_proj]
    if len(project_indices) > max_frames:
        drop = set(project_indices[: -max_frames])
    else:
        drop: set[int] = set()

    lines: list[str] = []
    skipped_deps = 0
    skipped_proj = 0
    for i, (is_proj, frame) in enumerate(tagged):
        if not is_proj:
            skipped_deps += 1
            continue
        if i in drop:
            skipped_proj += 1
            continue

        if skipped_deps or skipped_proj:
            parts: list[str] = []
            if skipped_proj:
                parts.append(f"{skipped_proj} project")
            if skipped_deps:
                parts.append(f"{skipped_deps} dependency")
            lines.append(f"  ... ({', '.join(parts)} frames omitted)")
            skipped_deps = skipped_proj = 0

        lines.append(f'  File "{frame.filename}", line {frame.lineno}, in {frame.name}')
        if frame.line:
            lines.append(f"    {frame.line}")

    if skipped_deps or skipped_proj:
        parts = []
        if skipped_proj:
            parts.append(f"{skipped_proj} project")
        if skipped_deps:
            parts.append(f"{skipped_deps} dependency")
        lines.append(f"  ... ({', '.join(parts)} frames omitted)")

    lines.append(f"{exc_type.__qualname__}: {exc_value}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Root logging setup
# ---------------------------------------------------------------------------

def shutdown_notify_listener() -> None:
    global _notify_listener  # noqa: PLW0603
    if _notify_listener is not None:
        _notify_listener.stop()
        _notify_listener = None


def configure_logging(
    service_name: str,
    cfg: LoggingConfig,
    *,
    notify_handler: logging.Handler | None = None,
) -> None:
    """Initialise the root logger plus per-service file handlers.

    Safe to call multiple times in the same process for different
    ``service_name`` values; subsequent calls with the same name are no-ops.

    ``notify_handler``: optional pre-constructed ``logging.Handler`` (e.g.
    ``FeishuNotifyHandler``) that receives WARNING+ records with
    ``notify=True`` and all ERROR+ records via a background queue listener.
    Pass ``None`` to disable notifications entirely.
    """
    root_logger = logging.getLogger()
    configured_flag = f"_{service_name}_logging_configured"
    if getattr(root_logger, configured_flag, False):
        return

    root_logger.setLevel(logging.DEBUG)

    formatter = logging.Formatter(
        "%(asctime)s %(name)s %(levelname)s %(message)s"
    )
    log_dir = Path(cfg.log_dir) / service_name
    log_dir.mkdir(parents=True, exist_ok=True)

    if not root_logger.handlers:
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)
        console_handler.setFormatter(formatter)
        root_logger.addHandler(console_handler)

    info_handler = RotatingFileHandler(
        log_dir / "app.log",
        maxBytes=cfg.log_max_bytes,
        backupCount=cfg.log_backup_count,
        encoding="utf-8",
    )
    info_handler.setLevel(logging.INFO)
    info_handler.addFilter(_ExactLevelFilter(logging.INFO))
    info_handler.setFormatter(formatter)

    debug_handler = RotatingFileHandler(
        log_dir / "debug.log",
        maxBytes=cfg.log_max_bytes,
        backupCount=cfg.log_backup_count,
        encoding="utf-8",
    )
    debug_handler.setLevel(logging.DEBUG)
    debug_handler.addFilter(_ExactLevelFilter(logging.DEBUG))
    debug_handler.setFormatter(formatter)

    request_info_logger = logging.getLogger(f"{service_name}.payload.info")
    request_info_logger.setLevel(logging.INFO)
    request_info_logger.propagate = False
    request_info_logger.addHandler(info_handler)

    request_debug_logger = logging.getLogger(f"{service_name}.payload.debug")
    request_debug_logger.setLevel(logging.DEBUG)
    request_debug_logger.propagate = False
    request_debug_logger.addHandler(debug_handler)

    if notify_handler is not None:
        global _notify_listener  # noqa: PLW0603
        notify_queue: Queue[logging.LogRecord] = Queue(-1)
        queue_handler = QueueHandler(notify_queue)
        queue_handler.setLevel(logging.WARNING)
        queue_handler.addFilter(
            NotifyFilter(cfg.project_packages, cfg.max_project_frames)
        )

        notify_handler.setFormatter(formatter)

        _notify_listener = QueueListener(
            notify_queue, notify_handler, respect_handler_level=True,
        )
        _notify_listener.start()
        atexit.register(shutdown_notify_listener)

        root_logger.addHandler(queue_handler)

    setattr(root_logger, configured_flag, True)
