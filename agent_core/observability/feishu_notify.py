"""Optional Feishu notification handler.

Importing this module pulls in ``requests``; only use it if your project
actually wires it up via ``configure_logging(..., notify_handler=...)``.
The handler is environment-agnostic — all configuration is passed
explicitly at construction time.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from functools import lru_cache, wraps
from typing import Any
import time

import requests

from agent_core.observability.logging import mark_notify_send_active

_DOC_TEXT_BLOCK_MAX_CHARS = 5000
_TENANT_TOKEN_TTL_SECONDS = 15 * 60


# ---------------------------------------------------------------------------
# Tenant access token (Feishu open API)
# ---------------------------------------------------------------------------

class _TimedLRUCache:
    """Tiny lru_cache wrapper with a TTL on each entry."""

    def __init__(self, maxsize: int = 128, timeout: int | None = None) -> None:
        self.maxsize = maxsize
        self.timeout = timeout
        self.timestamps: dict[Any, float] = {}

    def __call__(self, func):
        cached_func = lru_cache(maxsize=self.maxsize)(func)
        timestamps = self.timestamps
        timeout = self.timeout

        @wraps(func)
        def wrapper(*args, **kwargs):
            key = args + tuple(sorted(kwargs.items()))
            now = time.time()
            if timeout is not None and key in timestamps:
                if now - timestamps[key] > timeout:
                    cached_func.cache_clear()
                    timestamps.clear()
            result = cached_func(*args, **kwargs)
            timestamps[key] = now
            return result

        wrapper.cache_clear = cached_func.cache_clear
        return wrapper


@_TimedLRUCache(timeout=_TENANT_TOKEN_TTL_SECONDS)
def _fetch_tenant_access_token(app_id: str, app_secret: str) -> str:
    payload = json.dumps({"app_id": app_id, "app_secret": app_secret})
    resp = requests.post(
        "https://open.feishu.cn/open-apis/auth/v3/tenant_access_token/internal",
        headers={"Content-Type": "application/json"},
        data=payload.encode(),
        timeout=10,
    )
    return resp.json()["tenant_access_token"]


# ---------------------------------------------------------------------------
# Configuration + handler
# ---------------------------------------------------------------------------

@dataclass
class FeishuNotifyConfig:
    """Settings consumed by ``FeishuNotifyHandler``.

    ``webhook_url`` is required; ``doc_url`` / ``app_id`` / ``app_secret``
    are optional and only used when you also want each notification appended
    to a Feishu doc as an audit trail. ``card_template_id`` defaults to the
    template shipped with the original medical_agent project.
    """

    webhook_url: str
    env_label: str = "dev"
    app_label: str = "agent"
    card_template_id: str = "AAqewlueeCXJ3"
    doc_url: str | None = None
    app_id: str | None = None
    app_secret: str | None = None
    send_timeout_seconds: int = 10
    # Keys to extract from the JSON request body for the card variables.
    # Each entry is a dotted path interpreted on the body dict.
    body_card_fields: dict[str, str] = field(default_factory=lambda: {
        "user_id": "sender.id",
        "group_id": "group_info.id",
        "request_id": "request_id",
        "message_id": "message_id",
    })


def _read_dotted(payload: dict[str, Any], path: str) -> Any:
    cur: Any = payload
    for part in path.split("."):
        if not isinstance(cur, dict):
            return ""
        cur = cur.get(part, "")
    return cur


def split_text_elements(
    elements: list[dict[str, Any]],
    max_size: int = _DOC_TEXT_BLOCK_MAX_CHARS,
) -> list[dict[str, Any]]:
    """Split long ``text_run`` blocks so the Feishu doc append API accepts them."""
    new_elements: list[dict[str, Any]] = []
    for element in elements:
        if "text_run" in element and "content" in element["text_run"]:
            content = element["text_run"]["content"]
            if len(content) > max_size:
                chunks = [content[i:i + max_size] for i in range(0, len(content), max_size)]
                new_elements.extend({"text_run": {"content": chunk}} for chunk in chunks)
            else:
                new_elements.append(element)
        else:
            new_elements.append(element)
    return new_elements


class FeishuNotifyHandler(logging.Handler):
    """Send qualifying log records to Feishu (webhook card + optional doc)."""

    def __init__(self, cfg: FeishuNotifyConfig) -> None:
        super().__init__()
        self._cfg = cfg
        self._logger = logging.getLogger(__name__)

    def emit(self, record: logging.LogRecord) -> None:
        mark_notify_send_active(True)
        try:
            context = getattr(record, "notify_context", {})
            tb_text = getattr(record, "notify_traceback", "")
            self._send(record, context, tb_text)
        except Exception:
            self.handleError(record)
        finally:
            mark_notify_send_active(False)

    def _send(
        self,
        record: logging.LogRecord,
        context: dict[str, Any],
        traceback_text: str,
    ) -> None:
        if not self._cfg.webhook_url:
            return

        level_name = record.levelname

        body: dict[str, Any] = {}
        raw_body = context.get("body", "")
        if raw_body:
            try:
                body = json.loads(raw_body)
            except (json.JSONDecodeError, TypeError):
                pass

        message = traceback_text or self.format(record) or record.getMessage()

        self._post_webhook(
            self._build_webhook_payload(record, level_name, context, body, message)
        )
        if self._cfg.doc_url and self._cfg.app_id and self._cfg.app_secret:
            self._post_doc(self._build_doc_payload(record, context, body))

    def _build_webhook_payload(
        self,
        record: logging.LogRecord,
        level_name: str,
        context: dict[str, Any],
        body: dict[str, Any],
        message: str,
    ) -> dict[str, Any]:
        variables: dict[str, Any] = {
            "title": f"【{self._cfg.app_label} {level_name}】",
            "env": self._cfg.env_label,
            "color": "red" if level_name == "ERROR" else "yellow",
            "alarm_time": self._format_time(record),
            "path": context.get("path", ""),
            "message": message,
        }
        for var_name, dotted_path in self._cfg.body_card_fields.items():
            variables[var_name] = _read_dotted(body, dotted_path)
        return {
            "msg_type": "interactive",
            "card": {
                "type": "template",
                "data": {
                    "template_id": self._cfg.card_template_id,
                    "template_variable": variables,
                },
            },
        }

    def _build_doc_payload(
        self,
        record: logging.LogRecord,
        context: dict[str, Any],
        body: dict[str, Any],
    ) -> list[dict[str, Any]]:
        messages_json = json.dumps(body.get("messages", {}), ensure_ascii=False, indent=2)
        return [
            {"block_type": 3, "heading1": {"elements": [{"text_run": {"content": self._format_time(record)}}]}},
            {"block_type": 4, "heading2": {"elements": [{"text_run": {"content": self._cfg.env_label}}]}},
            {"block_type": 4, "heading2": {"elements": [{"text_run": {"content": context.get("path", "")}}]}},
            {"block_type": 4, "heading2": {"elements": [{"text_run": {"content": "REQUEST DATA"}}]}},
            {
                "block_type": 14,
                "code": {
                    "elements": split_text_elements([{"text_run": {"content": messages_json}}]),
                    "style": {"language": 28, "wrap": True},
                },
            },
        ]

    def _post_webhook(self, payload: dict[str, Any]) -> None:
        try:
            resp = requests.post(
                self._cfg.webhook_url,
                json=payload,
                timeout=self._cfg.send_timeout_seconds,
            )
            resp_data = resp.json()
        except requests.RequestException:
            self._logger.exception("Feishu webhook request failed")
            return
        except (ValueError, TypeError):
            self._logger.error(
                "Feishu webhook returned non-JSON response: %s", resp.text[:200]
            )
            return
        if resp_data.get("code") != 0:
            self._logger.error(
                "Feishu webhook rejected: %s", resp_data.get("msg", resp_data),
            )

    def _post_doc(self, payload: list[dict[str, Any]]) -> None:
        assert self._cfg.doc_url and self._cfg.app_id and self._cfg.app_secret
        try:
            token = _fetch_tenant_access_token(self._cfg.app_id, self._cfg.app_secret)
        except Exception:
            self._logger.exception("Feishu tenant_access_token fetch failed")
            return
        try:
            resp = requests.post(
                self._cfg.doc_url,
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {token}",
                },
                data=json.dumps({"children": payload, "index": 0}).encode(),
                timeout=self._cfg.send_timeout_seconds,
            )
            resp_data = resp.json()
        except requests.RequestException:
            self._logger.exception("Feishu doc request failed")
            return
        except (ValueError, TypeError):
            self._logger.error(
                "Feishu doc returned non-JSON response: %s", resp.text[:200],
            )
            return
        if resp_data.get("code") != 0:
            self._logger.error(
                "Feishu doc rejected: %s", resp_data.get("msg", resp_data),
            )

    @staticmethod
    def _format_time(record: logging.LogRecord) -> str:
        if hasattr(record, "asctime"):
            return record.asctime
        return logging.Formatter().formatTime(record)
