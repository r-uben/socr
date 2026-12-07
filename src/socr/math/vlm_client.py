"""Shared Ollama HTTP ``/api/generate`` transport for equation VLM calls."""

from __future__ import annotations

import base64
import json
import logging
import urllib.error
import urllib.request
from collections.abc import Callable
from typing import Any

from socr.core import ollama_utils
from socr.core.ollama_utils import (
    ollama_endpoint,
    safe_host_label,
    urllib_auth_headers,
)

DEFAULT_MODEL = "qwen3-vl:30b-a3b-instruct"
DEFAULT_HOST = "http://localhost:11434"
DEFAULT_TIMEOUT = 300.0
DEFAULT_KEEP_ALIVE = "30m"
_OLLAMA_NUM_CTX = 8192


def ollama_generate(
    png_bytes: bytes,
    prompt: str,
    *,
    model: str = DEFAULT_MODEL,
    host: str = DEFAULT_HOST,
    timeout: float = DEFAULT_TIMEOUT,
    keep_alive: str = DEFAULT_KEEP_ALIVE,
    deadline_label_prefix: str = "math OCR",
    error_log_prefix: str = "math OCR call failed",
    log: logging.Logger | None = None,
    deadline_runner: Callable[..., Any] | None = None,
) -> str:
    """Send an image and prompt to Ollama ``/api/generate`` and return ``response``.

    Returns ``""`` on transport, timeout, or JSON decoding failure so callers can
    retain the crop and fail closed.
    """
    payload = json.dumps(
        {
            "model": model,
            "prompt": prompt,
            "images": [base64.b64encode(png_bytes).decode()],
            "stream": False,
            "keep_alive": keep_alive,
            "options": {"temperature": 0, "num_ctx": _OLLAMA_NUM_CTX},
        }
    ).encode()
    req = urllib.request.Request(
        ollama_endpoint(host, "/api/generate")[0],
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    # GH-976: unredirected, so a cross-origin 30x does not forward the credentials.
    for _name, _value in urllib_auth_headers(host).items():
        req.add_unredirected_header(_name, _value)

    run_with_deadline = (
        ollama_utils.call_with_total_deadline if deadline_runner is None else deadline_runner
    )
    target_logger = log if log is not None else logging.getLogger(__name__)
    try:

        def _call() -> Any:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode())

        # GH-968: urlopen's timeout is per socket op, not total.
        body = run_with_deadline(
            _call,
            timeout,
            label=f"{deadline_label_prefix} {safe_host_label(host)}/api/generate ({model})",
        )
    except (urllib.error.URLError, TimeoutError, ValueError, OSError) as exc:
        target_logger.warning("%s: %s", error_log_prefix, exc)
        return ""
    return body.get("response", "")
