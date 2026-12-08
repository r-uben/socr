"""Shared table-crop geometry constants and local VLM liveness probes.

The Stage-1 inline dual-pass table-crop extractor (``TableCropExtractor`` and
its readers) was retired in GH-1468 / W5-01; offline table re-extraction lives
in ``socr.refinalize``. This module retains the shared crop rendering/padding
constants (used by cell adjudication witnesses and Stage-2 refinalize) and the
Ollama / OpenAI-compatible generation canary probes used by cascade-halt guards.
"""

from __future__ import annotations

import logging

import httpx

from socr.core.ollama_utils import (
    DEFAULT_OLLAMA_HOST as DEFAULT_OLLAMA_HOST,
    call_with_total_deadline,
    ollama_endpoint,
    raise_for_status_redacted,
    resolve_ollama_host as resolve_ollama_host,
    safe_host_label,
)

logger = logging.getLogger(__name__)

# Crops cover a small fraction of a page, so a moderate render DPI keeps small
# table digits/parens crisp while staying fast.
DEFAULT_CROP_DPI = 250
# Padding (PDF points) around a located bbox so a rule or edge digit is never
# clipped by an off-by-a-pixel boundary.
#
# PUBLIC (GH-367): the constrained cell transcriber must crop with the SAME
# padding as the table witnesses it is adjudicating, or it is not looking at
# like for like. Sharing one constant is what makes that guarantee checkable;
# a second copy would let the two drift silently.
CROP_PADDING_PT = 6.0

# Minimum wall-clock floor (seconds) for VLM canary liveness checks.
_CROP_DEADLINE_FLOOR_S = 30.0

# Default per-request read budget -- the time the pipeline grants a VLM read
# that may itself have to load the model.
DEFAULT_READER_TIMEOUT_S = 120.0

# #987: extra time a liveness canary is allowed on top of the floor so a COLD
# model load is not read as a wedge. The local OCR model shares one GPU with the
# page judge; when the judge is a different, large model, Ollama evicts the OCR
# model and the next request to it queues behind a reload (measured ~37.5s,
# above the 30s floor; docs/log/2026-09-16_221.md). A wedge never answers at all,
# so the larger deadline only delays the verdict on a real wedge, once. Derived
# from the reader's own read budget, not a new number.
# Ollama probes ONLY: vLLM/SGLang keep one model resident and have no eviction.
CANARY_LOAD_ALLOWANCE_S = DEFAULT_READER_TIMEOUT_S


def canary_deadline() -> float:
    """Wall-clock budget of a generation canary: floor plus a cold-load allowance."""
    return _CROP_DEADLINE_FLOOR_S + CANARY_LOAD_ALLOWANCE_S


# What a liveness probe is allowed to swallow. ``httpx.InvalidURL`` is NOT an
# ``httpx.HTTPError`` — it is raised while building the request, before any
# transport runs — so a malformed host (a typo in ``OLLAMA_HOST``, an IPv6
# literal with no unambiguous reading) used to escape the probe and propagate
# out of the cascade-halt guard. That is a failure path: it must answer "not
# idle", never lose the document.
_PROBE_ERRORS = (httpx.HTTPError, httpx.InvalidURL, OSError)

# Backends served over an OpenAI-compatible HTTP API rather than by an Ollama
# daemon. Single source of truth for the cascade-halt probe so it asks the
# matching server type.
OPENAI_COMPATIBLE_BACKENDS: frozenset[str] = frozenset({"vllm", "sglang", "openai", "api"})


def _default_canary_model() -> str:
    """The model a canary probes when the caller does not name one.

    ``probe_ollama_idle``/``probe_openai_server_idle`` are called from the
    orchestrator's ``_probe_backend_idle`` with no ``model`` argument — that
    call site has no reader instance to read ``.model`` off of, only a host.
    Falling back to ``PROFILE_QWEN_LOCAL.model`` is not a guess: it is the
    repo's one supported local VLM (CLAUDE.md), the same tag every other local
    OCR call in this codebase already targets.
    """
    from socr.core.providers import PROFILE_QWEN_LOCAL

    return PROFILE_QWEN_LOCAL.model


# GH-221 review: every vision call in this codebase sends an ``images``/``image_url``
# payload (judge/ollama_judge.py, judge/table_rung_ollama.py, math/equation_latex.py,
# engines/gemini_api.py). A text-only probe exercises a different code path than
# the one that wedges, so it must send an image too: a probe that answers healthy
# for the exact failure it exists to detect is the same failure class GH-221 was
# filed to close. This is the smallest legal PNG (1x1, transparent) -- a decoded,
# fixed image so the canary payload never depends on disk state or an actual table
# crop.
_CANARY_IMAGE_B64 = (
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
)


def _ollama_generation_canary(host: str, model: str, timeout: float) -> bool:
    """GH-221: the only thing that tells "HTTP alive" from "GPU available".

    ``/api/tags`` answers instantly regardless of what the model is doing —
    the issue measured it returning 200 OK in 0.05-0.14s while the same model
    was mid-generation at 100% GPU. Ollama serialises ``/api/generate`` calls
    per model: a request sent while a prior one is still running QUEUES behind
    it rather than returning, so a single-token request (``num_predict: 1``)
    answers almost instantly on a genuinely idle backend and blocks for the
    full *timeout* on a wedged one — which is exactly the distinction
    ``/api/tags`` cannot make.

    Carries ``images`` because the workload this guards is a vision call, not a
    text one: a probe must exercise the code path it guards, or a hang localised
    to image handling could pass a text-only canary while the vision path stays
    wedged.
    """
    try:
        url, extra = ollama_endpoint(host, "/api/generate", strip_slash=True)
        resp = call_with_total_deadline(
            lambda: httpx.post(
                url,
                **extra,
                json={
                    "model": model,
                    "prompt": "ok",
                    "images": [_CANARY_IMAGE_B64],
                    "stream": False,
                    "options": {"num_predict": 1},
                },
                timeout=timeout,
            ),
            timeout,
            label=f"ollama {safe_host_label(host)} generation canary ({model})",
        )
        raise_for_status_redacted(resp)
        return True
    except _PROBE_ERRORS:
        return False


def _openai_generation_canary(
    base_url: str, model: str, timeout: float, *, require_reply: bool = False
) -> bool:
    """The OpenAI-compatible (vLLM/SGLang) sibling of ``_ollama_generation_canary``.

    Same reasoning: a chat-completion request with ``max_tokens: 1`` queues
    behind an in-flight generation on the same server rather than returning,
    so it distinguishes "the HTTP layer answers" from "the GPU can serve a new
    request within *timeout*". Carries an ``image_url`` message part for the
    same reason as the Ollama canary: the workload it guards is a vision call.
    """
    try:
        # #987 (cubic P2): a TOTAL wall-clock deadline, like the Ollama sibling. The
        # httpx timeout is per socket operation, so a server that trickles a byte
        # never trips it and would hold the calling (document) loop.
        resp = call_with_total_deadline(
            lambda: httpx.post(
                f"{base_url.rstrip('/')}/chat/completions",
                json={
                    "model": model,
                    "max_tokens": 1,
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": "ok"},
                                {
                                    "type": "image_url",
                                    "image_url": {
                                        "url": f"data:image/png;base64,{_CANARY_IMAGE_B64}"
                                    },
                                },
                            ],
                        }
                    ],
                },
                timeout=timeout,
            ),
            timeout,
            label=f"openai {safe_host_label(base_url)} generation canary ({model})",
        )
        raise_for_status_redacted(resp)
        if require_reply:
            # #1063: a 2xx is not a reading. Require a non-empty text reply.
            content = resp.json()["choices"][0]["message"]["content"]
            if not isinstance(content, str) or not content.strip():
                return False
        return True
    except (*_PROBE_ERRORS, ValueError, KeyError, IndexError, TypeError):
        return False


def probe_openai_server_idle(
    base_url: str,
    timeout: float = 5.0,
    *,
    model: str | None = None,
    generation_timeout: float | None = None,
    require_reply: bool = False,
) -> bool:
    """Return True if an OpenAI-compatible VLM server (vLLM/SGLang) can serve now.

    GH-222: the Ollama probe asks ``/api/tags``, an endpoint a vLLM server does
    not serve, so pointing it at one reports a healthy machine dead. The
    OpenAI-compatible equivalent precondition is ``/models`` under the same
    ``/v1`` base URL the VLM client already talks to.

    GH-221: ``/models`` is an HTTP-layer liveness ping, NOT a check that the
    GPU is free — a server mid-generation answers it too. Once that
    precondition passes, a minimal generation call (``_openai_generation_canary``)
    is the only thing that tells the two apart. ``generation_timeout`` defaults
    to ``_CROP_DEADLINE_FLOOR_S``, the wall-clock floor this pipeline already
    budgets. #987: NOT ``canary_deadline()`` -- the cold-load allowance exists
    because Ollama evicts models, and vLLM/SGLang keep one model resident, so a
    real wedge is reported at the floor.
    """
    try:
        resp = call_with_total_deadline(
            lambda: httpx.get(f"{base_url.rstrip('/')}/models", timeout=timeout),
            timeout,
            label=f"openai {safe_host_label(base_url)}/models probe",
        )
        raise_for_status_redacted(resp)
    except _PROBE_ERRORS:
        return False
    return _openai_generation_canary(
        base_url,
        model or _default_canary_model(),
        generation_timeout if generation_timeout is not None else _CROP_DEADLINE_FLOOR_S,
        require_reply=require_reply,
    )


def probe_ollama_idle(
    host: str | None = None,
    timeout: float = 5.0,
    *,
    model: str | None = None,
    generation_timeout: float | None = None,
) -> bool:
    """Return True if the Ollama backend can actually serve a request now.

    Used as a cascade guard after a timeout: if the backend is wedged or
    unreachable, the pipeline should not fire additional VLM calls into it.

    GH-221: an earlier version of this function was a lightweight ``/api/tags``
    ping — it did NOT check whether a generation was still running
    server-side, only that the HTTP layer answered. The issue measured that
    ping returning 200 OK in 0.05-0.14s while the model was mid-generation at
    100% GPU, so the cascade-halt guard never armed for the exact failure it
    exists to catch. ``/api/tags`` is now only the cheap precondition — an
    unreachable host still fails fast — and a minimal generation request
    (``_ollama_generation_canary``) is the evidence that actually gates the
    return value. ``generation_timeout`` defaults to ``canary_deadline()``: the
    30 s ``_CROP_DEADLINE_FLOOR_S`` plus ``CANARY_LOAD_ALLOWANCE_S`` (the 120 s
    reader timeout) for a cold model load, since Ollama evicts models (#987); no
    new threshold is invented for this probe.

    GH-222: ``host`` used to default to a hardcoded ``http://localhost:11434``,
    and the cascade call site passed nothing. On any deployment without a local
    Ollama daemon — vLLM, HPC, a remote Ollama host — this returned False
    unconditionally, forever, on a perfectly healthy machine, and a single
    timeout anywhere in the ladder truncated the document with a
    ``PARTIAL_SAVE_VLM_TIMEOUT`` that named a cause which never happened.
    ``None`` now means "resolve it" rather than "assume localhost".
    """
    resolved = resolve_ollama_host(host)
    url, extra = ollama_endpoint(resolved, "/api/tags", strip_slash=True)
    try:
        resp = call_with_total_deadline(
            lambda: httpx.get(url, **extra, timeout=timeout),
            timeout,
            label=f"ollama {safe_host_label(resolved)}/api/tags probe",
        )
        raise_for_status_redacted(resp)
    except _PROBE_ERRORS:
        return False
    return _ollama_generation_canary(
        resolved,
        model or _default_canary_model(),
        generation_timeout if generation_timeout is not None else canary_deadline(),
    )
