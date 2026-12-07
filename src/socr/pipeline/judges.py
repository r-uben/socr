"""Leaf and circuit-breaker page judges for the agentic router.

Split out of ``socr.pipeline.agentic`` (W2-07), bodies unchanged. Judge adapters: they
bridge the page-level loop (``route_page``) to the actual quality check.

``socr.pipeline.agentic`` re-exports every name here; import them from there.
"""

from __future__ import annotations

from collections.abc import Callable

from socr.core.providers import ProviderProfile
from socr.core.result import PageOutput, PageStatus
from socr.judge.judge import PageJudgeCircuitOpenError, is_page_judge_timeout

# The records keep the logger name they had before the split.
from socr.pipeline.agentic import AcceptDecision, PageJudge, logger


class HeuristicPageJudge:
    """Cheap, no-model judge: accept if the output passes the heuristic checker.

    The graceful fallback so the agentic loop runs anywhere, even with no VLM.

    ``sparse_ok(page_num) -> bool`` marks pages where low word count is
    expected. Without it, a correct sparse caption page is rejected at EVERY
    rung and — with uncapped escalation — deterministically walks the paid
    ladder before shipping best-effort: the judge must be sparse-aware at the
    decision point, not only in post-hoc scoring (issue #39 review).
    """

    def __init__(self, checker, sparse_ok=None) -> None:
        self._checker = checker
        self._sparse_ok = sparse_ok if sparse_ok is not None else (lambda page_num: False)

    def assess(self, output: PageOutput, provider: ProviderProfile) -> AcceptDecision:
        if output.status != PageStatus.SUCCESS or not output.text.strip():
            return AcceptDecision(accept=False, reason="empty/error output")
        from socr.audit.boilerplate import strip_leading_ocr_boilerplate

        candidate_text = strip_leading_ocr_boilerplate(output.text)
        if not candidate_text.strip():
            return AcceptDecision(accept=False, reason="empty/error output")
        check = self._checker.check(candidate_text, sparse_ok=self._sparse_ok(output.page_num))
        if check.passed:
            reason = "heuristics passed"
        else:
            reason = "; ".join(check.errors or ["heuristics failed"])
        accepted = bool(check.passed)
        if accepted and candidate_text != output.text:
            output.text = candidate_text
        return AcceptDecision(
            accept=accepted,
            reason=reason,
            confidence=output.confidence,
        )


class CircuitBreakerPageJudge:
    """Short-circuits ``inner`` to a judge TIMEOUT while ``is_open()`` (#987).

    The judge circuit breaker. Once the page judge is shown to be wedged, every
    later call raises the SAME ``PageJudgeTimeoutError`` a real deadline raises,
    instantly. ``route_page`` then types it ``JUDGE_OUTCOME_TIMEOUT`` and the page
    fails closed exactly as it does today, minus the wait. It never degrades to a
    weaker judge: a heuristic judge does not check fidelity to the page image, so
    pages it accepted would ship as passed.

    Sits at the VLM leaf, inside the deterministic native-table verifier: pages
    that verifier settles without a model never reach it and are unaffected.
    """

    def __init__(self, inner: PageJudge, is_open: Callable[[], bool]) -> None:
        self._inner = inner
        self._is_open = is_open

    @property
    def is_circuit_open(self) -> bool:
        """True when the page-judge circuit breaker has tripped open."""
        return bool(self._is_open())

    def assess(self, output: PageOutput, provider: ProviderProfile) -> AcceptDecision:
        if self._is_open():
            raise PageJudgeCircuitOpenError(
                "page judge timeout (circuit open): the judge failed a liveness probe "
                "earlier in this document; failing closed without waiting"
            )
        return self._inner.assess(output, provider)


def _judge_circuit_is_open(judge: object | None) -> bool:
    """Return True if *judge* or any wrapped ``_inner`` judge is an open ``CircuitBreakerPageJudge``.

    Production chains nest ``CircuitBreakerPageJudge`` inside
    ``SourceEvidenceTableJudge -> NativeTableVerifierJudge -> _TimeoutJudge``.
    Walking ``_inner`` lets ``route_page`` skip paid rungs immediately once the
    judge breaker has opened (0/40 judge-accepted measured on open circuits).

    Only real ``CircuitBreakerPageJudge`` instances are probed (avoiding false
    positives on duck-typed test mocks), and a raising breaker probe fails
    closed (returns ``True``) so a broken breaker cannot launch paid rungs.
    """
    seen: set[int] = set()
    cur = judge
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if isinstance(cur, CircuitBreakerPageJudge):
            try:
                if cur.is_circuit_open:
                    return True
            except Exception:
                return True
        inst_dict = getattr(cur, "__dict__", None)
        cur = inst_dict.get("_inner") if isinstance(inst_dict, dict) else None
    return False


class VLMPageJudge:
    """Judge a page by *looking* at it: render the page, ask the VLM judge whether
    the OCR faithfully represents it.

    ``render_image(page_num) -> path`` is injected so this stays decoupled from
    the document handle and testable.
    """

    def __init__(
        self,
        judge,
        render_image: Callable[[int], object],
        record_call: Callable[[dict], None] | None = None,
    ) -> None:
        self._judge = judge
        self._render_image = render_image
        # #1251: every call this judge makes is handed to this callback, reply included, so the
        # page's side file holds it. ``None`` keeps the judge usable standalone.
        self._record_call = record_call

    def _record(self, page_num: int, build_record: Callable[[], dict]) -> None:
        """Hand one call record to the recorder. The record is BUILT in here, inside the same
        fail-open boundary as the hand-over: a failure to build or keep it must never decide a
        verdict, replace a judge's own exception, or fail the page."""
        if self._record_call is None:
            return
        try:
            self._record_call(build_record())
        except Exception as exc:
            logger.warning("page-judge call record failed on p%s: %s", page_num, exc)

    def assess(self, output: PageOutput, provider: ProviderProfile) -> AcceptDecision:
        from socr.judge.judge import (
            JUDGE_CALL_ERROR,
            JUDGE_CALL_TIMEOUT,
            JUDGE_CALL_VERDICT,
            judge_call_record,
        )

        if output.status != PageStatus.SUCCESS or not output.text.strip():
            return AcceptDecision(accept=False, reason="empty/error output")
        image_path = self._render_image(output.page_num)
        try:
            verdict = self._judge.judge(image_path, output.text)
        except Exception as exc:
            self._record(
                output.page_num,
                lambda exc=exc: judge_call_record(
                    page_num=output.page_num,
                    outcome=JUDGE_CALL_TIMEOUT if is_page_judge_timeout(exc) else JUDGE_CALL_ERROR,
                    judge=self._judge,
                    reading=output.text,
                    error=exc,
                ),
            )
            raise
        self._record(
            output.page_num,
            lambda: judge_call_record(
                page_num=output.page_num,
                outcome=JUDGE_CALL_VERDICT,
                judge=self._judge,
                reading=output.text,
                verdict=verdict,
            ),
        )
        return AcceptDecision(
            accept=bool(verdict.faithful),
            reason="; ".join(verdict.issues) if verdict.issues else "faithful",
            confidence=verdict.confidence,
            raw_verdict=verdict,
        )
