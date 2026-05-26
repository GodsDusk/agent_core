"""Image URL → base64 conversion for Kimi multimodal API.

The calling backend sends image URLs to keep logs clean.  Before forwarding
messages to the LLM we replace HTTP(S) URLs with ``data:`` URIs.  The
returned conversation history always keeps the original URLs so that
round-tripping through the backend stays lightweight.
"""

from __future__ import annotations

import base64
import logging
import mimetypes
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen

import fitz  # type: ignore[import-not-found]  # pyright: ignore[reportMissingImports]

logger = logging.getLogger(__name__)

_DEFAULT_TIMEOUT = 30
_USER_AGENT = "medical-agent/0.1"
_CACHE_MISS = object()


def is_http_url(url: str) -> bool:
    return isinstance(url, str) and url.startswith(("http://", "https://"))


def url_to_base64_data_uri(url: str, timeout: int = _DEFAULT_TIMEOUT) -> str:
    """Download *url* and return a ``data:<mime>;base64,…`` string."""
    parsed = urlparse(url)
    ext = _guess_mime_from_path(parsed.path)

    req = Request(url, headers={"User-Agent": _USER_AGENT})
    try:
        with urlopen(req, timeout=timeout) as resp:  # noqa: S310
            ct = (resp.headers.get("Content-Type") or "").split(";")[0].strip()
            mime = ct if ct.startswith("image/") else ext
            data = resp.read()
    except HTTPError as exc:
        raise RuntimeError(
            f"HTTPError: Failed to download image URL with HTTP error: {url}",
        ) from exc
    except (URLError, TimeoutError) as exc:
        raise RuntimeError(
            f"URLError/TimeoutError: Failed to download image URL due to network issue: {url}",
        ) from exc

    encoded = base64.b64encode(data).decode("ascii")
    return f"data:{mime};base64,{encoded}"


def pdf_url_to_base64_data_uris(url: str, timeout: int = _DEFAULT_TIMEOUT) -> list[str]:
    """Download *url* and return one PNG data URI per PDF page."""
    req = Request(url, headers={"User-Agent": _USER_AGENT})
    try:
        with urlopen(req, timeout=timeout) as resp:  # noqa: S310
            data = resp.read()
    except HTTPError as exc:
        raise RuntimeError(
            f"HTTPError: Failed to download PDF URL with HTTP error: {url}",
        ) from exc
    except (URLError, TimeoutError) as exc:
        raise RuntimeError(
            f"URLError/TimeoutError: Failed to download PDF URL due to network issue: {url}",
        ) from exc

    data_uris: list[str] = []
    # Use a slightly higher render scale to keep text readable.
    matrix = fitz.Matrix(1.8, 1.8)
    with fitz.open(stream=data, filetype="pdf") as doc:
        if doc.page_count == 0:
            raise RuntimeError(f"Invalid PDF: no pages found: {url}")
        for page in doc:
            pix = page.get_pixmap(matrix=matrix, alpha=False)
            png_bytes = pix.tobytes("png")
            encoded = base64.b64encode(png_bytes).decode("ascii")
            data_uris.append(f"data:image/png;base64,{encoded}")
    return data_uris


def _guess_mime_from_path(path: str) -> str:
    mime, _ = mimetypes.guess_type(path)
    return mime if mime and mime.startswith("image/") else "image/png"


def _resolve_image_part(
    part: dict[str, Any],
    cache: dict[str, str | list[str] | None],
) -> tuple[list[dict[str, Any]], bool]:
    image_info = part.get("image_url")
    url = image_info.get("url", "") if isinstance(image_info, dict) else ""
    if not is_http_url(url):
        return [part], False

    try:
        cached = cache.get(url, _CACHE_MISS)
        if cached is _CACHE_MISS:
            data_uri = url_to_base64_data_uri(url)
            cache[url] = data_uri
            return [{
                "type": "image_url",
                "image_url": {"url": data_uri},
            }], True
        if cached is None:
            return [{"type": "text", "text": f"[图片下载失败: {url}]"}], True
        if isinstance(cached, list):
            return [part], False
        return [{
            "type": "image_url",
            "image_url": {"url": cached},
        }], True
    except Exception:
        logger.exception("Failed to download image: %s", url)
        cache[url] = None
        return [{"type": "text", "text": f"[图片下载失败: {url}]"}], True


def _resolve_pdf_part(
    part: dict[str, Any],
    cache: dict[str, str | list[str] | None],
) -> tuple[list[dict[str, Any]], bool]:
    pdf_info = part.get("pdf_url")
    url = pdf_info.get("url", "") if isinstance(pdf_info, dict) else ""
    if not is_http_url(url):
        return [part], False

    try:
        cached = cache.get(url, _CACHE_MISS)
        if cached is _CACHE_MISS:
            data_uris = pdf_url_to_base64_data_uris(url)
            if not data_uris:
                raise RuntimeError(f"Failed to convert PDF pages: {url}")
            cache[url] = data_uris
        elif cached is None:
            return [{"type": "text", "text": f"[PDF下载失败: {url}]"}], True
        elif isinstance(cached, str):
            return [part], False
        else:
            data_uris = cached
        return [
            {
                "type": "image_url",
                "image_url": {"url": data_uri},
            }
            for data_uri in data_uris
        ], True
    except Exception:
        logger.exception("Failed to download/convert pdf: %s", url)
        cache[url] = None
        return [{"type": "text", "text": f"[PDF下载失败: {url}]"}], True


def _resolve_content_part(
    part: Any,
    cache: dict[str, str | list[str] | None],
) -> tuple[list[Any], bool]:
    if not isinstance(part, dict):
        return [part], False

    resolver = {
        "image_url": _resolve_image_part,
        "pdf_url": _resolve_pdf_part,
    }.get(part.get("type"))

    if resolver is None:
        return [part], False
    return resolver(part, cache)


# ---------------------------------------------------------------------------
# Message-level helpers
# ---------------------------------------------------------------------------

def resolve_image_urls_to_base64(
    messages: list[dict[str, Any]],
    cache: dict[str, str | list[str] | None] | None = None,
) -> list[dict[str, Any]]:
    """Return a **shallow copy** of *messages* with image HTTP URLs replaced
    by base64 data URIs.  Non-image / non-user messages are passed through
    unchanged.  *cache* is mutated in-place so repeated calls across LLM
    rounds avoid re-downloading the same image."""
    if cache is None:
        cache = {}

    result: list[dict[str, Any]] = []
    for msg in messages:
        if msg.get("role") != "user" or not isinstance(msg.get("content"), list):
            result.append(msg)
            continue

        new_content: list[Any] = []
        changed = False
        for part in msg["content"]:
            resolved_parts, part_changed = _resolve_content_part(part, cache)
            new_content.extend(resolved_parts)
            changed = changed or part_changed

        result.append({**msg, "content": new_content} if changed else msg)

    return result
