"""Leaf and circuit-breaker page judges for the agentic router.

Split out of ``socr.pipeline.agentic`` (W2-07), bodies unchanged. Judge adapters: they
bridge the page-level loop (``route_page``) to the actual quality check.

``socr.pipeline.agentic`` re-exports every name here; import them from there.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Callable
from dataclasses import replace

from socr.core.providers import ProviderProfile
from socr.core.result import PageOutput, PageStatus
from socr.core.structure_selection import output_reaches_native_tail
from socr.judge.judge import PageJudgeCircuitOpenError, is_page_judge_timeout

# The records keep the logger name they had before the split.
from socr.pipeline.agentic import AcceptDecision, PageJudge, logger

# Pure cross-page boundary / header complaints that local VLM judges frequently
# hallucinate as "truncation" when an academic PDF page ends mid-sentence.
_FALSE_TRUNC_ISSUE_RE = re.compile(
    r"truncat|cut off|incomplete|mid-sentence|mid-word|mid-phrase|"
    r"final sentence|last sentence|last line|page number|running head|header|footer|author name",
    re.IGNORECASE,
)
_REAL_DEFECT_ISSUE_RE = re.compile(
    r"equation|formula|math|symbol|subscript|superscript|table|(?<!page )number|digit|"
    r"garbl|wrong|incorrect|typo|missing the entire|missing paragraph|"
    r"hallucinat|invent|repeat|loop|fraction|denominator|numerator",
    re.IGNORECASE,
)
_ALPHA_WORD_RE = re.compile(r"[A-Za-z]{3,}")
_TAUTOLOGICAL_QUOTE_PAIR_RE = re.compile(
    r"(['\"`])(?P<lhs>[^'\"`\n]+)\1\s+(?:instead of|rather than|should be)\s+\1(?P<rhs>[^'\"`\n]+)\1",
    re.IGNORECASE,
)


def _is_tautological_issue(issue: str) -> bool:
    """True when *issue* complains only of ``'X' instead of 'X'`` with byte-identical *X*."""
    matches = list(_TAUTOLOGICAL_QUOTE_PAIR_RE.finditer(issue))
    return bool(matches) and all(m.group("lhs") == m.group("rhs") for m in matches)


def _is_tautological_rejection(issues: list[str]) -> bool:
    """True when every non-empty judge issue is a pure ``'X' instead of 'X'`` self-contradiction.

    Observed on headless vLLM ``Qwen3-VL-30B-A3B-Instruct`` (e.g. GKP 2020 p. 18:
    17 lines alternating ``transcribed as '-0.83%' instead of '-0.83%'`` and
    ``'0.53' instead of '0.53'``). Any issue without an identical quoted pair --
    or any distinct pair such as ``'-0.83%' instead of '0.83%'`` or ``'no' instead
    of 'no crisis'`` -- disqualifies the override and keeps the normal verdict.
    """
    cleaned = [i.strip() for i in issues if i and i.strip()]
    return bool(cleaned) and all(_is_tautological_issue(issue) for issue in cleaned)


def _is_pure_false_truncation(issues: list[str]) -> bool:
    """True when every judge issue is purely an end-of-page truncation / header complaint."""
    cleaned = [i.strip() for i in issues if i and i.strip()]
    if not cleaned:
        return False
    return all(
        _FALSE_TRUNC_ISSUE_RE.search(issue) and not _REAL_DEFECT_ISSUE_RE.search(issue)
        for issue in cleaned
    )


def _output_reaches_native_tail(output_text: str, native_text: str) -> bool:
    """Backward-compatible alias for :func:`socr.core.structure_selection.output_reaches_native_tail`."""
    return output_reaches_native_tail(output_text, native_text)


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
        native_text_for_page: Callable[[int], str] | None = None,
        figure_only_greek_for_page: Callable[[int], frozenset[str]] | None = None,
        native_overbars_for_page: Callable[[int], Counter[str]] | None = None,
        native_fractions_for_page: Callable[[int], list] | None = None,
        native_greek_counts_for_page: Callable[[int], Counter[str]] | None = None,
        native_tail_text_for_page: Callable[[int], str] | None = None,
        formula_scan_failed_for_page: Callable[[int], bool] | None = None,
    ) -> None:
        self._judge = judge
        self._render_image = render_image
        # #1251: every call this judge makes is handed to this callback, reply included, so the
        # page's side file holds it. ``None`` keeps the judge usable standalone.
        self._record_call = record_call
        self._native_text_for_page = native_text_for_page
        self._figure_only_greek_for_page = figure_only_greek_for_page
        self._native_overbars_for_page = native_overbars_for_page
        self._native_fractions_for_page = native_fractions_for_page
        self._native_greek_counts_for_page = native_greek_counts_for_page
        self._native_tail_text_for_page = native_tail_text_for_page
        self._formula_scan_failed_for_page = formula_scan_failed_for_page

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

    def _formula_errors_and_scan_status(
        self, output: PageOutput, *, already_missing_families: tuple[str, ...] = ()
    ) -> tuple[str, bool]:
        """Return ``(formula_errors, scan_failed)`` for *output*."""
        from socr.math.fraction_lines import misplaced_in_fractions
        from socr.math.overbars import missing_overbars
        from socr.math.verify_math import latex_greek_family, missing_greek_counts
        from socr.tables.reconcile import has_authored_table_grid

        if has_authored_table_grid(output.text):
            return "", False
        errors: list[str] = []
        scan_failed = False
        if self._native_greek_counts_for_page is not None:
            try:
                greek = self._native_greek_counts_for_page(output.page_num)
            except Exception as exc:
                logger.warning("native Greek scan failed on p%s: %s", output.page_num, exc)
                greek = Counter()
                scan_failed = True
            if short := missing_greek_counts(greek, output.text):
                already = set(already_missing_families)
                kept = {
                    s: n
                    for s, n in short.items()
                    if s not in already and (latex_greek_family(s) or s) not in already
                }
                if kept:
                    counts = ", ".join(f"{s} x{n}" for s, n in sorted(kept.items()))
                    errors.append(f"Greek symbol {counts}")
        if self._native_overbars_for_page is not None:
            try:
                bars = self._native_overbars_for_page(output.page_num)
            except Exception as exc:
                logger.warning("native overbar scan failed on p%s: %s", output.page_num, exc)
                bars = Counter()
                scan_failed = True
            if missing := missing_overbars(bars, output.text):
                counts = ", ".join(f"{s} x{n}" for s, n in sorted(missing.items()))
                errors.append(f"overbar over {counts}")
        if self._native_fractions_for_page is not None:
            try:
                fractions = self._native_fractions_for_page(output.page_num)
            except Exception as exc:
                logger.warning("native fraction scan failed on p%s: %s", output.page_num, exc)
                fractions = []
                scan_failed = True
            errors += misplaced_in_fractions(fractions, output.text)
        if self._formula_scan_failed_for_page is not None:
            try:
                if self._formula_scan_failed_for_page(output.page_num):
                    scan_failed = True
            except Exception:
                scan_failed = True
        return "; ".join(errors), scan_failed

    def _formula_errors(
        self, output: PageOutput, *, already_missing_families: tuple[str, ...] = ()
    ) -> str:
        """The overbars/Greek variants *output* drops and the fractions it gets wrong, as
        ``Greek symbol varsigma x2; overbar over phi x1; fraction (M)/(M t) upside down``, or "".

        A reading that draws a table is skipped: refused, it could not ship in place of the
        garbled layer (``glyph_short_model_output``).
        """
        errors, _failed = self._formula_errors_and_scan_status(
            output, already_missing_families=already_missing_families
        )
        return errors

    def assess(self, output: PageOutput, provider: ProviderProfile) -> AcceptDecision:
        from socr.judge.judge import (
            JUDGE_CALL_ERROR,
            JUDGE_CALL_TIMEOUT,
            JUDGE_CALL_VERDICT,
            JudgeReplyUnparseableError,
            judge_call_record,
        )

        output.native_glyph_missing = ""
        output.deterministic_math_checked = False
        output.deterministic_math_failed = False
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
        cleaned_issues = [i.strip() for i in (verdict.issues or []) if i and i.strip()]
        if not verdict.faithful and not cleaned_issues and (verdict.raw or "").strip():
            exc = JudgeReplyUnparseableError(
                "judge rejected with empty issues list",
                raw=verdict.raw or "",
            )
            self._record(
                output.page_num,
                lambda exc=exc: judge_call_record(
                    page_num=output.page_num,
                    outcome=JUDGE_CALL_ERROR,
                    judge=self._judge,
                    reading=output.text,
                    error=exc,
                ),
            )
            raise exc
        if not verdict.faithful and _is_tautological_rejection(verdict.issues):
            exc = JudgeReplyUnparseableError(
                f"judge rejected with purely tautological issues: {verdict.issues[0][:160]}",
                raw=verdict.raw or "",
            )
            self._record(
                output.page_num,
                lambda exc=exc: judge_call_record(
                    page_num=output.page_num,
                    outcome=JUDGE_CALL_ERROR,
                    judge=self._judge,
                    reading=output.text,
                    error=exc,
                ),
            )
            raise exc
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
        faithful = bool(verdict.faithful)
        reason = "; ".join(verdict.issues) if verdict.issues else "faithful"
        native_text = ""
        if self._native_text_for_page is not None:
            try:
                native_text = self._native_text_for_page(output.page_num) or ""
            except Exception:
                native_text = ""
        if not faithful and native_text and _is_pure_false_truncation(verdict.issues):
            tail_native_text = ""
            if self._native_tail_text_for_page is not None:
                try:
                    tail_native_text = self._native_tail_text_for_page(output.page_num) or ""
                except Exception:
                    tail_native_text = ""
            if not tail_native_text:
                tail_native_text = native_text
            if _output_reaches_native_tail(output.text, tail_native_text):
                logger.info(
                    "p%d (%s): overriding false end-of-page truncation rejection "
                    "(output reaches native text tail)",
                    output.page_num,
                    provider.engine.value,
                )
                faithful = True
                reason = (
                    "accepted (native tail confirms cross-page boundary; "
                    "judge flagged end-of-page truncation only)"
                )
        if faithful and native_text:
            from socr.math.verify_math import (
                audit_page_math_against_native,
                rejects_reading,
            )

            math_audit = audit_page_math_against_native(output.text, native_text)
            if math_audit.missing_greek and self._figure_only_greek_for_page is not None:
                # A chart's own labels are in the text layer but not in a transcription.
                in_figures = self._figure_only_greek_for_page(output.page_num)
                math_audit = replace(
                    math_audit,
                    missing_greek=tuple(g for g in math_audit.missing_greek if g not in in_figures),
                )
            refused = rejects_reading(math_audit, native_text)
            formula_errors, scan_failed = self._formula_errors_and_scan_status(
                output, already_missing_families=math_audit.missing_greek if refused else ()
            )
            if refused:
                logger.info(
                    "p%d (%s): rejecting judge-accepted page on native math glyph mismatch: %s",
                    output.page_num,
                    provider.engine.value,
                    math_audit.summary(),
                )
                faithful = False
                reason = f"native math glyph mismatch: {math_audit.summary()}"
                if len(math_audit.missing_greek) == 1 and not math_audit.accent_swaps:
                    output.native_glyph_missing = math_audit.missing_greek[0]
            if formula_errors:
                logger.info(
                    "p%d (%s): judge-accepted page differs from the printed one in %s",
                    output.page_num,
                    provider.engine.value,
                    formula_errors,
                )
                difference = f"differs from the printed page in {formula_errors}"
                reason = f"{reason}; {difference}" if refused else difference
                faithful = False
                if not refused:
                    output.native_glyph_missing = formula_errors
                elif output.native_glyph_missing:
                    output.native_glyph_missing += f" and {formula_errors}"
            output.deterministic_math_checked = True
            output.deterministic_math_failed = bool(
                refused or math_audit.has_issues or formula_errors or scan_failed
            )
        elif not faithful and native_text:
            from socr.math.verify_math import (
                audit_page_math_against_native,
                rejects_reading,
            )

            math_audit = audit_page_math_against_native(output.text, native_text)
            fig_scan_failed = False
            if math_audit.missing_greek and self._figure_only_greek_for_page is not None:
                try:
                    in_figures = self._figure_only_greek_for_page(output.page_num)
                except Exception as exc:
                    logger.warning("figure Greek scan failed on p%s: %s", output.page_num, exc)
                    in_figures = frozenset()
                    fig_scan_failed = True
                math_audit = replace(
                    math_audit,
                    missing_greek=tuple(g for g in math_audit.missing_greek if g not in in_figures),
                )
            refused = rejects_reading(math_audit, native_text)
            formula_errors, scan_failed = self._formula_errors_and_scan_status(
                output, already_missing_families=math_audit.missing_greek if refused else ()
            )
            output.deterministic_math_checked = True
            output.deterministic_math_failed = bool(
                refused or math_audit.has_issues or formula_errors or scan_failed or fig_scan_failed
            )
        return AcceptDecision(
            accept=faithful,
            reason=reason,
            confidence=verdict.confidence,
            raw_verdict=verdict,
        )
