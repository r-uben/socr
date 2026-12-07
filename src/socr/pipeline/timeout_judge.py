"""Page-judge timeout, probing, and judge-call ledger helpers.

W4-03 (T1): moved verbatim out of ``UnifiedPipeline`` in ``orchestrator.py``, which
binds each helper back onto ``UnifiedPipeline`` via ``staticmethod`` / ``classmethod``.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from socr.core.result import JUDGE_OUTCOME_TIMEOUT, PageStatus
from socr.pipeline._shared import _JUDGE_CALLS_LOCK, _JUDGE_WORKER, logger
from socr.pipeline.agentic import REASON_PROVIDER_TIMEOUT

if TYPE_CHECKING:
    from socr.core.state import DocumentState


def _attempts_show_timeout(attempts) -> bool:
    """PP-0 cascade-halt trigger: did anything on this page time out?

    #987: a page-JUDGE timeout does NOT arm the halt. The judge is a different
    model on the same GPU; its timeout says nothing about the OCR VLM, and the
    canary that follows pays a cold OCR-model reload. Measured: 8 halts in 11
    papers, every one started by a judge timeout, never an OCR-rung timeout. An
    attempt typed ``JUDGE_OUTCOME_TIMEOUT`` is therefore skipped entirely (its
    reason, "judge raised: page judge timeout ...", also contains the word).
    A genuine OCR-rung timeout still arms it, even on a page whose judge also
    timed out, because that rung has its own attempt.

    History (#713 round 3), superseded for the judge half: the judge half read
    the TYPED outcome. The reason string
    is built by interpolating an arbitrary exception, so a judge raising
    builtin ``TimeoutError("timed out")`` produced "judge raised: timed out"
    -- no contiguous "timeout" -- and the wedged-backend probe was never
    armed on precisely the pages this ticket is about.

    The PROVIDER half still scans the reason: a provider timeout is recorded
    there and has nothing typed to read. Extracted from the loop so the test
    can pin THIS expression rather than a copy of it.

    Cloud-tier provider timeouts (e.g. Gemma Cloud, Gemini, Mistral, or a
    ``:cloud`` model) are excluded because the cascade-halt probe tests the
    LOCAL Ollama/vLLM backend — a remote cloud slowdown says nothing about
    local GPU health and must not halt the document as ``PARTIAL_SAVE_VLM_TIMEOUT``.
    """
    from socr.core.providers import DEFAULT_PROVIDERS, TIER_LOCAL, is_cloud_model

    def _is_cloud_attempt(att) -> bool:
        engine = getattr(att, "engine", None)
        prof = DEFAULT_PROVIDERS.get(engine) if engine is not None else None
        if prof is not None and prof.tier != TIER_LOCAL:
            return True
        if is_cloud_model(getattr(att, "model", "") or getattr(att, "provider_id", "")):
            return True
        return False

    return any(
        "timeout" in (getattr(att, "reason", "") or "")
        for att in attempts
        if getattr(getattr(att, "output", None), "judge_outcome", "") != JUDGE_OUTCOME_TIMEOUT
        and not _is_cloud_attempt(att)
    )


def _skip_reason_with_provider_error(cls, output) -> str:
    """``output.skip_reason`` with the provider's own error folded in (GH-905).

    Only for an unaccepted ERROR output with no text whose reason exists. The
    error is flattened to one line and capped at ``_SKIP_REASON_ERROR_MAX_CHARS``;
    it is not appended when the reason already carries it (a timeout's reason
    is ``provider timeout`` and its error ``qwen: timed out after Ns``: the
    reason already says so).
    """
    reason = output.skip_reason
    if not (reason and output.status is PageStatus.ERROR and output.error):
        return reason
    if reason == REASON_PROVIDER_TIMEOUT:
        return reason
    error = " ".join(str(output.error).split())
    if len(error) > cls._SKIP_REASON_ERROR_MAX_CHARS:
        error = error[: cls._SKIP_REASON_ERROR_MAX_CHARS] + "..."
    if error in reason:
        return reason
    return f"{reason}: {error}"


def _probe_judge_candidate(model: str) -> tuple[bool, str]:
    """Probe one Ollama judge candidate: ``(available, "<model>: <reason>")``.

    The reason is "" when available. Exceptions propagate to the caller.
    """
    from socr.judge.ollama_judge import OllamaVisionJudge

    candidate = OllamaVisionJudge(model=model)
    if candidate.is_available():
        return True, ""
    return False, f"{model}: {candidate.unavailable_reason}"


def _is_loopback_base_url(url: str) -> bool:
    """True when *url* targets a loopback address (local server or SSH tunnel)."""
    from urllib.parse import urlsplit

    trimmed = (url or "").strip()
    if not trimmed:
        return False
    parsed = urlsplit(trimmed if "://" in trimmed else f"http://{trimmed}")
    return (parsed.hostname or "").lower() in {"localhost", "127.0.0.1", "::1"}


def _judge_chain_has_leaf_deadline(judge) -> bool:
    cur = judge
    while cur is not None:
        if any(cls.__name__ == "_TimeoutJudge" for cls in type(cur).__mro__):
            return True
        cur = getattr(cur, "_inner", None)
    return False


def _record_page_judge_call(state: DocumentState, record: dict) -> None:
    """#1251: keep one page-judge call on its page, for ``pages/NNNNN.judge-calls``."""
    ps = state.pages.get(int(record.get("page") or 0))
    if ps is None:
        logger.warning("page-judge call for unknown page %r not recorded", record.get("page"))
        return
    token = getattr(_JUDGE_WORKER, "token", None)
    with _JUDGE_CALLS_LOCK:
        if token is not None and token.get("abandoned"):
            logger.info(
                "#1251: p%s late page-judge call not recorded (its deadline row stands)",
                record.get("page"),
            )
            return
        ps.judge_calls.append(record)


def _write_page_judge_calls(ps, pages_dir: Path, page_num: int) -> dict | None:
    """#1251: write ``pages/NNNNN.judge-calls`` (a JSON list of every page-judge call of this
    page, in order) and return the reference the sidecar keeps, or ``None`` when the page has
    no call.

    Called by every sidecar write, so the in-loop flush, the assemble flush and the final
    records flush all leave the same file: the list on ``ps`` is the whole history (a resumed
    page was loaded with the list its original run wrote). A page with no call has no file,
    and a stale one from an earlier run of the page is removed. Written atomically."""
    import json

    from socr.core.page_credential import sha256_text
    from socr.core.page_files import JUDGE_CALLS_UNRESTORED_SUFFIX, judge_calls_path

    if ps is None:
        return None
    path = judge_calls_path(pages_dir, page_num)
    with _JUDGE_CALLS_LOCK:
        calls = list(ps.judge_calls)
    lost = getattr(ps, "judge_calls_unrestored", None)
    if not calls:
        if isinstance(lost, dict):
            # The sidecar named a history that could not be read back. It is kept as it is
            # on disk (never deleted) and its reference stays, flagged: an unreadable
            # history is not the history of an unjudged page.
            return {**lost["ref"], "unavailable": lost["reason"]}
        path.unlink(missing_ok=True)
        return None
    prior: dict | None = getattr(ps, "judge_calls_prior_unavailable", None)
    if isinstance(lost, dict):
        # New calls on top of a history that could not be read: the unreadable file moves
        # aside (kept, once) and the reference says so.
        aside = path.with_name(path.name + JUDGE_CALLS_UNRESTORED_SUFFIX)
        kept = False
        if path.exists():
            # Never overwrite an unreadable history that is already aside: a second one
            # takes the next free name, so every history the sidecar refers to survives.
            n = 1
            while aside.exists():
                aside = path.with_name(f"{path.name}{JUDGE_CALLS_UNRESTORED_SUFFIX}.{n}")
                n += 1
            path.rename(aside)
            kept = True
        elif aside.exists():
            kept = True
        prior = {
            **lost["ref"],
            "reason": lost["reason"],
            "kept_as": aside.name if kept else None,
        }
        # Handled once: the unreadable file is aside, so the next flush must not treat the
        # file now at ``path`` (the new, readable one) as the unreadable history.
        ps.judge_calls_prior_unavailable = prior
        ps.judge_calls_unrestored = None
    body = json.dumps(calls, indent=2, ensure_ascii=False)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(body, encoding="utf-8")
    tmp.rename(path)
    ref = {"path": path.name, "sha256": sha256_text(body), "count": len(calls)}
    if prior is not None:
        ref["prior_unavailable"] = prior
    return ref


def _load_page_judge_calls(
    pages_dir: Path, page_num: int, ref: object
) -> tuple[list[dict], dict | None, dict | None]:
    """#1251: ``(calls, unrestored, prior)``: the calls a resumed page's original run recorded,
    ``None`` for *unrestored* and the reference's own ``prior_unavailable`` note (carried);
    or ``([], {"reason", "ref"}, ...)`` when the sidecar names a file that is missing,
    altered (digest) or unreadable. The record is never rebuilt from anything else, and the
    caller keeps the file and the reference (never deletes them)."""
    import json

    from socr.core.page_credential import sha256_text
    from socr.core.page_files import judge_calls_path

    if not isinstance(ref, dict):
        return [], None, None
    prior = ref.get("prior_unavailable")
    prior = prior if isinstance(prior, dict) else None
    try:
        body = judge_calls_path(pages_dir, page_num).read_text(encoding="utf-8")
        calls = json.loads(body)
        if ref.get("sha256") != sha256_text(body) or not isinstance(calls, list):
            raise ValueError("digest mismatch or not a list")
        return [c for c in calls if isinstance(c, dict)], None, prior
    except (OSError, ValueError) as exc:
        logger.warning(
            "#1251: p%d page-judge calls named by its sidecar could not be restored (%s); "
            "the file and its reference are kept",
            page_num,
            exc,
        )
        return [], {"reason": f"{type(exc).__name__}: {exc}"[:500], "ref": dict(ref)}, prior
