"""Stateless OCR-faithfulness judge.

A ``Judge`` looks at one rendered page image plus a candidate OCR transcription
and returns a ``JudgeVerdict``. It holds no state across pages — Python calls it
once per flagged page inside a bounded loop it owns itself.

The judge prompt is loaded from ``prompts/judge_page.md`` (policy as data). The
model is asked to return a small JSON verdict; ``parse_verdict`` tolerates the
usual model noise (markdown fences, leading prose) and coerces to the dataclass.
"""

from __future__ import annotations

import json
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import httpx

_PROMPT_PATH = Path(__file__).resolve().parent.parent / "prompts" / "judge_page.md"

VALID_ACTIONS = {"accept", "retry_same", "escalate_engine"}

#: Cap on a page verdict's length, in generated tokens, sent to every VLM judge
#: backend (vLLM ``max_tokens``, Ollama ``num_predict``). Derivation: the longest
#: COMPLETE verdict in 151 recorded vLLM replies (Qwen3-VL-30B-A3B-Instruct,
#: Bocconi HPC jobs 682679-682725, 2026-10-04) was 645 tokens, a 17-issue
#: rejection; the median accept is 34. 2048 leaves more than 3x headroom over
#: that maximum. Without a cap one of those replies looped on a single issue
#: for 27,201 tokens until the context ran out -- minutes of GPU on a verdict
#: that could never parse. A reply that hits the cap is a judge failure
#: (``JudgeReplyTruncatedError``), never a verdict.
JUDGE_MAX_REPLY_TOKENS = 2048

#: Issue count of the longest-by-tokens complete verdict in the 2026-10-04
#: record (151 vLLM replies; 645 tokens). Cited from
#: ``docs/log/2026-10-04_judge-reply-cap-and-tolerance.md``. The dump is not
#: on disk, so this is not "no complete verdict had more than 17 issues".
JUDGE_VERDICT_MAX_ISSUES = 17

#: Shared page-judge JSON schema. ``issues`` is last so ``maxItems`` forces
#: ``]`` and then ``}``. A cut reply is never parsed. Constrained decoding
#: overrides the prompt's key order. Both backends send this (Ollama
#: ``format``, vLLM ``response_format.json_schema``). Verified servers:
#: vLLM 0.17.1 (Rorqual cluster smoke, 0 schema rejects) and Ollama 0.40.2
#: (local schema arm). A server that 400s the schema already fail-closes
#: every page; the liveness probe is left as a listing / 1-token generate.
#: #1127: both backends send JUDGE_VERDICT_SCHEMA.
JUDGE_VERDICT_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "faithful": {"type": "boolean"},
        "suggested_action": {
            "type": "string",
            "enum": ["accept", "retry_same", "escalate_engine"],
        },
        "confidence": {"type": "number"},
        "issues": {
            "type": "array",
            "items": {"type": "string"},
            "maxItems": JUDGE_VERDICT_MAX_ISSUES,
        },
    },
    "required": ["faithful", "suggested_action", "confidence", "issues"],
    "additionalProperties": False,
}

#: OpenAI-compatible envelope for the vLLM / guided-decoding path.
JUDGE_VERDICT_RESPONSE_FORMAT: dict = {
    "type": "json_schema",
    "json_schema": {
        "name": "judge_verdict",
        "schema": JUDGE_VERDICT_SCHEMA,
        "strict": True,
    },
}


class JudgeReplyTruncatedError(RuntimeError):
    """The judge stopped at the reply-token cap, not at the end of its verdict.

    Raised by a backend when the server reports the reply was cut by the length
    limit (vLLM ``finish_reason == "length"``, Ollama ``done_reason ==
    "length"``). It is deliberately not a ``TimeoutError``: a runaway reply is a
    judge defect, and only a timeout may license #713's credentialed stand-in.
    A truncated reply is never parsed -- ``_extract_json``'s first-``{``-to-
    last-``}`` fallback could otherwise read a verdict out of a fragment.

    ``raw`` is the (cut) reply, kept for the audit record of the call (#1251); it is never parsed.
    """

    def __init__(self, message: str, raw: str = "") -> None:
        super().__init__(message)
        self.raw = raw


#: #713: exception TYPES that mean the PAGE judge never returned a verdict
#: because the call did not complete in time. ``httpx.TimeoutException`` covers
#: connect/read/write/pool timeouts from the Ollama and HTTP judge backends;
#: builtin ``TimeoutError`` covers ``socket.timeout`` and
#: ``concurrent.futures.TimeoutError`` (both aliases of it since 3.11), and
#: ``subprocess.TimeoutExpired`` covers a CLI-backed judge.
#:
#: Everything else -- a transport error that is not a timeout, an HTTP status
#: error, a decode failure, a defect in our own code -- is deliberately NOT a
#: timeout. The distinction is load-bearing: only a timeout can license #713's
#: credentialed stand-in, so widening this tuple widens what may ship.
_PAGE_JUDGE_TIMEOUT_EXCEPTIONS: tuple[type[BaseException], ...] = (
    TimeoutError,
    subprocess.TimeoutExpired,
    httpx.TimeoutException,
)


class PageJudgeTimeoutError(TimeoutError):
    """#713 round 2 (Astra P1-3): the page judge missed its wall-clock deadline.

    Raised by the orchestrator's ``_TimeoutJudge`` adapter when the inner judge
    does not answer in time. Before this the adapter turned its own deadline
    into ``AcceptDecision(accept=False, reason="judge timeout")``, so the real
    ``_phase_agentic`` loop never entered ``route_page``'s exception branch and
    the typed ``judge_outcome`` was never written on a production timeout -- the
    one path #713 exists for. A rejection is also the wrong shape for it: a
    deadline is a MISSING verdict, not a negative one.

    Subclasses ``TimeoutError`` so ``is_page_judge_timeout`` classifies it
    without a special case, and so any caller that already handled a timeout
    from an inner judge keeps handling this one.

    The message deliberately contains the word "timeout": ``_phase_agentic``'s
    cascade-halt probe scans attempt reasons for that substring to decide
    whether a wedged backend should stop the document, and that check reads the
    interpolated ``judge raised: {exc}`` text.
    """


class PageJudgeCircuitOpenError(PageJudgeTimeoutError):
    """#987: the page-judge circuit breaker is open; no call was made.

    A subclass, so routing (``is_page_judge_timeout``, ``JUDGE_OUTCOME_TIMEOUT``)
    treats it exactly as a judge timeout and the page fails closed as it does
    today. A separate type so the log can say what happened: the judge was not
    asked, it failed a liveness probe earlier in this document.
    """


def is_page_judge_timeout(exc: BaseException) -> bool:
    """Whether ``exc`` means the page judge TIMED OUT rather than misbehaved.

    Classified by exception TYPE, never by the text of the message. The judge
    guard builds its ``judge_reason`` by interpolating ``str(exc)``, and that
    string can carry any words a remote service or a model chose to emit -- a
    gate keyed on the substring "timed out" is a gate any upstream can open.
    """
    return isinstance(exc, _PAGE_JUDGE_TIMEOUT_EXCEPTIONS)


def load_judge_prompt() -> str:
    """Read the judge prompt template (policy lives in the .md, not in code)."""
    return _PROMPT_PATH.read_text(encoding="utf-8")


@dataclass
class JudgeVerdict:
    """A single-page faithfulness verdict."""

    faithful: bool
    issues: list[str] = field(default_factory=list)
    confidence: float = 0.0
    suggested_action: str = "accept"
    raw: str = ""  # raw model output, kept for the manifest journal / debugging

    @property
    def is_good(self) -> bool:
        return self.faithful


#: Longest error text kept in a judge-call record. Derivation: the reply cap
#: (``JUDGE_MAX_REPLY_TOKENS``) bounds a verdict, but an exception's text is whatever a transport
#: or a service chose to say; the type name carries the classification, the text is a hint, and a
#: record that grew with it would grow the page's side file without bound.
JUDGE_CALL_ERROR_MAX_CHARS = 500

#: #1251: the outcomes of one page-judge call, as the side file records them.
JUDGE_CALL_VERDICT = "verdict"
JUDGE_CALL_TIMEOUT = "timeout"
JUDGE_CALL_ERROR = "error"
#: The orchestrator's own wall-clock deadline hit before the call returned. The call itself may
#: still finish later and then record its own ``verdict`` row: both stay, in order.
JUDGE_CALL_DEADLINE = "deadline_exceeded"


def page_judge_prompt_sha256() -> str:
    """SHA-256 of the page-judge prompt template, read at call time: THE prompt identity, shared by
    the run manifest (``page_judge_prompt_digest``, which keys the resume ledger) and every
    judge-call record, so the two can never describe different prompts. An unreadable template
    yields a unique marker, never a digest, so nothing resumes on a prompt nobody could read."""
    import hashlib

    try:
        return hashlib.sha256(load_judge_prompt().encode("utf-8")).hexdigest()
    except OSError:
        import uuid

        return f"unreadable-page-judge-prompt:{uuid.uuid4().hex}"


def judge_call_record(
    *,
    page_num: int,
    outcome: str,
    judge: object,
    reading: str,
    verdict: JudgeVerdict | None = None,
    error: BaseException | None = None,
) -> dict:
    """One page-judge call, for ``pages/NNNNN.judge-calls`` (#1251).

    Holds what a later reader needs to audit the call without re-running it: the digest of the
    prompt template and of the reading it was shown, the model and backend, the FULL reply as the
    backend returned it (uncut) with its length, and the parsed verdict. A call that produced no
    verdict (a timeout, a crash, a reply that did not parse) says so by ``outcome`` and carries
    the exception type; it has no reply to keep."""
    import hashlib

    record: dict = {
        "page": page_num,
        "outcome": outcome,
        "judge_model": str(getattr(judge, "model", "") or ""),
        "judge_backend": type(judge).__name__,
        "prompt_sha256": page_judge_prompt_sha256(),
        "reading_sha256": hashlib.sha256((reading or "").encode("utf-8")).hexdigest(),
    }
    if verdict is not None:
        record["reply"] = verdict.raw
        record["reply_chars"] = len(verdict.raw or "")
        record["parsed"] = {
            "faithful": bool(verdict.faithful),
            "issues": list(verdict.issues),
            "confidence": verdict.confidence,
            "suggested_action": verdict.suggested_action,
        }
    if error is not None:
        record["error"] = {
            "type": type(error).__name__,
            "message": str(error)[:JUDGE_CALL_ERROR_MAX_CHARS],
        }
        # A reply that did not parse is still a reply: the backend returned it and the parser
        # refused it, so the full text is kept (the exception's own message is a cut excerpt).
        raw_reply = getattr(error, "raw", None)
        if isinstance(raw_reply, str):
            record["reply"] = raw_reply
            record["reply_chars"] = len(raw_reply)
    return record


class JudgeReplyUnparseableError(ValueError):
    """A judge's reply could not be read as a verdict. Carries the FULL reply as ``raw``: the
    backend did return it, and the audit record of the call keeps it (#1251). A ``ValueError``,
    as the parse failures always were, so no existing handler changes."""

    def __init__(self, message: str, raw: str) -> None:
        super().__init__(message)
        self.raw = raw


class Judge(Protocol):
    """Anything that can turn (page image, ocr text) into a verdict."""

    def judge(self, image_path: Path, ocr_text: str) -> JudgeVerdict: ...


#: Match either a valid JSON escape sequence (group 1) or a bare backslash
#: (group 1 is None). Judge models often quote LaTeX ("\\phi", "\pi",
#: "\underline") inside JSON strings with inconsistent escaping. Matching valid
#: escapes first prevents corrupting already-escaped ``\\phi`` into ``\\\phi``
#: and catches ``\underline`` / ``\upsilon`` (where ``\u`` is not followed by 4
#: hex digits). Structurally malformed JSON still fails strict.
_JSON_ESCAPE_TOKEN_RE = re.compile(r'\\(["\\/bfnrt]|u[0-9a-fA-F]{4})|\\')


def _sanitize_invalid_json_escapes(candidate: str) -> str:
    """Double only bare backslashes that do not start a valid JSON escape."""
    return _JSON_ESCAPE_TOKEN_RE.sub(
        lambda m: m.group(0) if m.group(1) else r"\\",
        candidate,
    )


def _json_loads_with_escape_retry(candidate: str) -> dict:
    """``json.loads(candidate)`` with one invalid-escape sanitisation retry.

    Only an ``Invalid \\escape`` or ``Invalid \\uXXXX escape`` decode error
    licenses the retry; every other decode error (and a still-broken retry)
    raises unchanged, so structurally malformed JSON stays a strict failure.
    """
    try:
        return json.loads(candidate)
    except json.JSONDecodeError as exc:
        msg = str(exc)
        if "Invalid \\escape" not in msg and "Invalid \\uXXXX escape" not in msg:
            raise
        return json.loads(_sanitize_invalid_json_escapes(candidate))


def _extract_json(text: str) -> dict:
    """Pull the first JSON object out of model output.

    Handles ```json fences and leading/trailing prose by locating the first
    balanced-looking ``{...}`` span. Raises ValueError if none parses.
    """
    stripped = text.strip()
    # Fast path: whole thing is JSON.
    try:
        return _json_loads_with_escape_retry(stripped)
    except json.JSONDecodeError:
        pass
    # Strip a ```json ... ``` fence if present.
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", stripped, re.DOTALL)
    if fence:
        return _json_loads_with_escape_retry(fence.group(1))
    # Last resort: first '{' to last '}'.
    start, end = stripped.find("{"), stripped.rfind("}")
    if start != -1 and end != -1 and end > start:
        return _json_loads_with_escape_retry(stripped[start : end + 1])
    raise ValueError(f"no JSON object found in judge output: {text[:200]!r}")


def parse_verdict(text: str) -> JudgeVerdict:
    """Parse a model response into a JudgeVerdict, coercing/validating fields.

    A reply that cannot be read raises :class:`JudgeReplyUnparseableError` holding the reply."""
    try:
        data = _extract_json(text)
        if not isinstance(data, dict):
            raise ValueError(f"judge output is not a JSON object: {text[:200]!r}")
        faithful = bool(data.get("faithful", False))
        issues = [str(i) for i in data.get("issues", []) or []]
        try:
            confidence = float(data.get("confidence", 0.0))
        except (TypeError, ValueError):
            confidence = 0.0
        confidence = max(0.0, min(1.0, confidence))
        action = data.get("suggested_action") or ("accept" if faithful else "escalate_engine")
        if action not in VALID_ACTIONS:
            action = "accept" if faithful else "escalate_engine"
    except (TypeError, ValueError) as exc:
        # Any malformed field (e.g. ``"issues": 7``) is the same unreadable reply as bad JSON:
        # the raw bytes travel with the error so the call record keeps them.
        raise JudgeReplyUnparseableError(str(exc), raw=text) from exc
    return JudgeVerdict(
        faithful=faithful,
        issues=issues,
        confidence=confidence,
        suggested_action=action,
        raw=text,
    )
