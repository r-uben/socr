"""Table judges that run a deterministic check before the inner page judge.

Split out of ``socr.pipeline.agentic`` (W2-07), bodies unchanged:
``_UnverifiedTableRejection`` (the shared fail-closed handling of a verifier that raised)
and ``SourceEvidenceTableJudge``.

``NativeTableVerifierJudge`` is still defined in ``socr.pipeline.agentic``:
``tests/test_gh1181_exact_pass_unjudged_clause.py`` reads that module's source to pin the
EXACT_PASS emitter, so the class moves together with that guard.

``socr.pipeline.agentic`` re-exports every name here; import them from there.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable

from socr.core.providers import ProviderProfile
from socr.core.result import (
    JUDGE_OUTCOME_SOURCE_EVIDENCE,
    JUDGE_OUTCOME_VERIFIER_ERROR,
    PageOutput,
    PageStatus,
)

# The records keep the logger name they had before the split.
from socr.pipeline.agentic import AcceptDecision, PageJudge, logger

#: GH-162: exceptions that mean the PROCESS is broken, not that this page's
#: verifier hit bad geometry. Swallowing them per-page would turn a wedged or
#: exhausted interpreter into a quiet document-wide table rejection, hiding the
#: real fault -- the same failure shape the VLM cascade-halt exists to prevent.
#: ``KeyboardInterrupt``/``SystemExit`` derive from ``BaseException`` and are
#: already outside ``except Exception``.
_VERIFIER_FATAL = (MemoryError, RecursionError)


class _UnverifiedTableRejection:
    """GH-162: shared fail-closed handling for a table verifier that raised.

    Both table judges run a deterministic verifier BEFORE an inner (VLM or
    heuristic) judge, and both promise in their docstrings that an unverifiable
    table hard-rejects rather than reaching heuristic acceptance. A raised
    verifier is the strongest form of unverifiable: no term ran, so there is no
    evidence either way.

    The rejection is deliberately shallow. It does NOT set ``status``,
    ``failure_mode`` or ``audit_passed``:

    - ``audit_passed`` is the winner-SELECTION flag, and clearing it discards
      the page's text (the #252 round-1 defect).
    - a judge decides ONE ladder rung. Whether the page ends up escalated,
      flagged, or reduced to a failed-table marker is the assembler's call,
      made once all rungs are known.

    What it does set is ``rejection_class``, so the disposition is nameable
    downstream -- and ``REJECTION_VERIFIER_ERROR`` is deliberately absent from
    ``D3_SUPERSEDING_REJECTIONS``, so a crashed verifier can never license
    shipping its table over a fail-closed floor.
    """

    def _reject_unverified(self, output: PageOutput, exc: BaseException, page_num: int):
        from socr.core.result import REJECTION_VERIFIER_ERROR

        name = type(self).__name__
        detail = f"{type(exc).__name__}: {exc}"[:500]
        logger.warning(
            "%s: verifier raised on p%d (%s); rejecting fail-closed (GH-162)",
            name,
            page_num,
            detail,
        )
        self._emit_event(
            page_num=page_num,
            kind="table_verifier_error",
            engine=output.engine or "",
            detail=(
                f"{name} verifier raised; no deterministic table term ran, so the "
                "table is unverified. Rejected fail-closed rather than delegated "
                f"to the inner judge. {detail}"
            ),
            data={
                "judge": name,
                "exception_type": type(exc).__name__,
                "rejection_class": REJECTION_VERIFIER_ERROR,
            },
        )
        output.rejection_class = REJECTION_VERIFIER_ERROR
        return AcceptDecision(
            accept=False,
            reason=f"table_verifier_error: {name} raised ({type(exc).__name__})",
            confidence=0.0,
            # #713 round 4: this call produced no verdict. Carried on the result
            # so ``route_page`` needs no inference about what the verifier did.
            judge_outcome=JUDGE_OUTCOME_VERIFIER_ERROR,
        )


def _second_reading_of(output: PageOutput):
    """#1355: the earlier disputed reading ``route_page`` attached to *output*, as the witness
    reads it; ``None`` when there is none (every reading except a paid one after a dispute)."""
    attached = output.witness_second_reading
    if attached is None:
        return None
    from socr.tables.source_evidence import (
        SecondReading,
        collect_table_tokens,
        html_table_for_check,
    )

    engine, text = attached
    tokens = collect_table_tokens(html_table_for_check(text or "")[0])
    return SecondReading(engine=engine, numeric=tokens.numeric if tokens is not None else Counter())


class SourceEvidenceTableJudge(_UnverifiedTableRejection):
    """Fail-closed source-evidence gate for VLM-emitted markdown tables (GH-90).

    Runs BEFORE the inner judge chain on ANY model output that contains markdown
    table blocks, regardless of ``PageState.has_tables``.

    Deferral is selected on the page's born-digital TRUST classification, not on
    word presence (GH-163). A trusted-native page defers to
    ``NativeTableVerifierJudge``; a page classified untrusted verifies cell
    tokens against local non-generative evidence (crop and page raster +
    optional classical OCR) EVEN IF it carries native words -- a scanned page
    with a baked-in OCR layer has words and no trustworthy reading, and its text
    layer is excluded from that evidence so it cannot corroborate the table
    under suspicion. When the classification is unavailable, word presence is
    the fallback, as before. Unsupported or unverifiable tables hard-reject
    before heuristic acceptance.
    """

    def __init__(
        self,
        inner: PageJudge,
        get_fitz_page: Callable[[int], object] | None,
        record_event: Callable[[object], None] | None = None,
        *,
        ocr_image_fn: Callable[[object], str] | None = None,
        native_trusted: Callable[[int], bool | None] | None = None,
        layer_is_evidence: Callable[[int], bool] | None = None,
    ) -> None:
        self._inner = inner
        self._get_fitz_page = get_fitz_page
        self._record_event = record_event
        self._ocr_image_fn = ocr_image_fn
        # GH-163: the page's born-digital classification. Without it the
        # verifier deferred on word PRESENCE, so a scanned page carrying a
        # baked-in OCR layer skipped the evidence check and was graded against
        # that same untrusted layer. None (no callable, or it cannot tell)
        # keeps the pre-GH-163 behaviour.
        self._native_trusted = native_trusted
        self._layer_is_evidence = layer_is_evidence

    def assess(self, output: PageOutput, provider: ProviderProfile) -> AcceptDecision:
        from socr.tables.reconcile import find_table_blocks
        from socr.tables.source_evidence import html_table_for_check, verify_scanned_table

        # #1048: HTML tables are converted to markdown for the CHECK (the shipped text is
        # untouched); one that cannot be parsed is a table the check cannot read.
        check_text, html_unparsed = html_table_for_check(output.text or "")
        if not find_table_blocks(check_text) and not html_unparsed:
            return self._inner.assess(output, provider)

        if output.status != PageStatus.SUCCESS or not output.text.strip():
            return self._inner.assess(output, provider)

        if self._get_fitz_page is None:
            return self._inner.assess(output, provider)

        page_num = output.page_num
        try:
            fitz_page = self._get_fitz_page(page_num)
            trusted: bool | None = None
            if self._native_trusted is not None:
                try:
                    trusted = self._native_trusted(page_num)
                except Exception:  # noqa: BLE001 - unknown, not untrusted
                    trusted = None
            # #1205: a separate question from ``native_trusted`` -- see
            # ``verify_scanned_table``. A source that RAISES is not a licence to use
            # the layer, so the exception arm excludes it.
            layer_ok = True
            if self._layer_is_evidence is not None:
                try:
                    layer_ok = bool(self._layer_is_evidence(page_num))
                except Exception:  # noqa: BLE001 - not a licence to trust the layer
                    layer_ok = False
            result = verify_scanned_table(
                fitz_page,
                check_text,
                ocr_image_fn=self._ocr_image_fn,
                native_trusted=trusted,
                layer_is_evidence=layer_ok,
                second_reading=_second_reading_of(output),
                engine=output.engine or "",
            )
        except _VERIFIER_FATAL:
            raise
        except Exception as exc:
            # GH-162: a raised verifier produced NO evidence, so this table is
            # unverified -- not verified-good. Delegating to an inner judge that
            # accepts would ship a generated table under a clean status, which
            # this class's docstring promises not to do. The scanned lane has no
            # native reading to fall back on, so the model output is the only
            # reading of the page and it ships on zero corroboration.
            return self._reject_unverified(output, exc, page_num)

        from socr.tables.source_evidence import REASON_NO_TABLE_BLOCKS

        # A deferral to the native verifier stands. "No markdown table to read" is not one
        # when an HTML table the check could not parse is what the candidate holds.
        if result.deferred and not (html_unparsed and result.reason == REASON_NO_TABLE_BLOCKS):
            return self._inner.assess(output, provider)

        if html_unparsed and result.verifiable and (result.passed or result.deferred):
            # The tables the check could read passed, but an HTML table it cannot read
            # remains: that table is unchecked, so the candidate is could-not-check.
            from socr.tables.source_evidence import SourceEvidenceResult

            result = SourceEvidenceResult(
                verifiable=False,
                passed=False,
                reason="an HTML table could not be parsed for checking",
            )

        if not result.verifiable or not result.passed:
            from socr.core.result import FailureMode
            from socr.tables.source_evidence import CAUSE_NO_WITNESS_BACKEND

            # #658: the gate has two fail-closed endings and they are not the
            # same finding. A missing tesseract means nothing ever read the
            # pixels, so socr holds no evidence about this table; calling that
            # HALLUCINATION accuses the model of inventing content on the sole
            # ground that the host is missing an install. The page stays
            # fail-closed either way -- unwitnessed is still unverified -- and
            # only the reason, the failure mode and one EXTRA audit event
            # change; the generic reject event below is emitted in both cases.
            no_witness = result.cause == CAUSE_NO_WITNESS_BACKEND
            self._emit_event(
                page_num=page_num,
                kind="source_evidence_table_reject",
                engine=output.engine or "",
                detail=result.reason,
                data={
                    "verifiable": result.verifiable,
                    "passed": result.passed,
                    "cause": result.cause,
                    # #1357: absent unless extra resolutions were read, so the
                    # payload of every table that took the base path is unchanged.
                    **(
                        {
                            "extra_resolutions": list(result.extra_resolutions),
                            "extra_resolution_tokens": result.extra_resolution_tokens,
                        }
                        if result.extra_resolutions
                        else {}
                    ),
                },
            )
            if no_witness:
                # A SECOND event, not a replacement for the one above: every
                # consumer of the generic reject kind (``tables_trust``'s
                # distrust set among them) must keep seeing this page, and a
                # page that lost its reject event would read as trusted. This
                # one exists so an operator can count unwitnessed pages with a
                # single grep instead of parsing a sentence.
                self._emit_event(
                    page_num=page_num,
                    kind="source_evidence_no_witness_backend",
                    engine=output.engine or "",
                    detail=result.reason,
                    data={
                        "cause": result.cause,
                        # The precise state, never a flat "absent": an OCR
                        # reader that crashed and a page that would not
                        # rasterise are both unwitnessed, and neither is fixed
                        # by installing anything.
                        "witness_state": result.witness_state,
                    },
                )
            # #1048 (owner rulings 2026-10-08 and 2026-10-12): the candidate is
            # rejected at this rung exactly as before, so the router still escalates.
            # What changes is the END of the ladder: if no rung verifies, the
            # orchestrator ships the last candidate carrying one of these fields
            # with its in-text mark instead of the failed-table marker. A table the
            # check could not examine (``verifiable`` False) records the reason in
            # ``table_unverifiable``; one the second reading disputes records EVERY
            # unsupported value in ``table_disputed`` (no cap; the mark names them
            # all). Other contradiction sources are not touched.
            if result.verifiable and not result.passed:
                output.table_disputed_values = tuple(result.disputed_values)
                output.table_disputed = ", ".join(result.disputed_values) or result.reason
            else:
                output.table_unverifiable = result.reason
            output.audit_passed = False
            output.status = PageStatus.ERROR
            # #1270: three honest causes, none of them an accusation. Nothing read the pixels;
            # a second reader read them and DISAGREED (it says nothing about which reader is
            # wrong); or the second reader could not examine the table at all. Every
            # control-flow reader of these modes tests ``WITNESS_REJECT_MODES``.
            output.failure_mode = (
                FailureMode.NO_WITNESS_BACKEND
                if no_witness
                else FailureMode.WITNESS_DISAGREES
                if result.verifiable
                else FailureMode.TABLE_UNVERIFIED_WITNESS
            )
            # #658 reviewer item 3: the ``source_evidence_table`` token in this
            # reason is a LOAD-BEARING marker, not a label -- the scanned-table
            # fail-closed floor latches on ``"source_evidence_table" in
            # att.reason`` (orchestrator ``_phase_agentic``). Renaming the
            # prefix for the no-witness ending silently stopped the floor from
            # applying to exactly these pages, which is the fail-OPEN direction.
            # The distinguishing token is ADDED inside the same prefix instead.
            from socr.routing.cascade_policy import REJECT_REASON_SOURCE_EVIDENCE_PREFIX

            marker = f"[{CAUSE_NO_WITNESS_BACKEND}] " if no_witness else ""
            return AcceptDecision(
                accept=False,
                reason=f"{REJECT_REASON_SOURCE_EVIDENCE_PREFIX} {marker}{result.reason}",
                confidence=0.0,
                # #1125-r2: source-evidence reject is not page_judge_completed
                judge_outcome=JUDGE_OUTCOME_SOURCE_EVIDENCE,
            )

        if result.corroborated_values:
            # #1355: the witness did not support these tokens itself. The sidecar field is the
            # record a reader keeps; the event is its audit-log twin (and is replayed on resume).
            from socr.tables.source_evidence import CORROBORATED_KIND

            output.table_witness_corroboration = {
                "tokens": list(result.corroborated_values),
                "corroborated_by": result.corroborated_by,
                "engine": output.engine or "",
            }
            self._emit_event(
                page_num=page_num,
                kind=CORROBORATED_KIND,
                engine=output.engine or "",
                detail=(
                    f"numeric tokens {list(result.corroborated_values)} are not supported by the "
                    "page evidence itself (it lost a sign or decimal point) and stand on the "
                    f"earlier {result.corroborated_by} reading of this page"
                ),
                data=dict(output.table_witness_corroboration),
            )

        if result.extra_resolutions:
            # #1357: the base-resolution reading left numbers unsupported and
            # further resolutions supported them. A reader of the audit log must
            # be able to tell; page status and verdict are unchanged.
            from socr.tables.source_evidence import EXTRA_RESOLUTION_KIND

            self._emit_event(
                page_num=page_num,
                kind=EXTRA_RESOLUTION_KIND,
                engine=output.engine or "",
                detail=(
                    f"numeric tokens supported by extra resolutions "
                    f"{list(result.extra_resolutions)} dpi: {result.extra_resolution_tokens}"
                ),
                data={
                    "resolutions": list(result.extra_resolutions),
                    "tokens_resolved": result.extra_resolution_tokens,
                },
            )

        if result.content_unverified:
            # Astra review round 1 (cf. #658): an event with no consumer
            # disappears. The table ships (numerics are fully corroborated) --
            # this must NOT flip ``audit_passed``, which is what selects the
            # winner -- so it becomes a STANDING, candidate-associated outcome
            # via a data field on the output itself: it survives to the
            # finalized page and the resumed sidecar (``table_label_unverified``,
            # which is what makes the warning retire automatically the day a
            # different, fully-supported candidate wins instead), feeds
            # ``TABLE_DISTRUST_KINDS`` (``tables_trust.json``), and a
            # document-metadata / CLI note (``orchestrator.py``'s
            # ``_label_unverified_note`` / ``_label_unverified_pages``).
            #
            # Astra review round 2 (P1): this used to also flip
            # ``output.status`` to WARNING right here, before the ``return``
            # below hands the SAME output to ``self._inner``. Both
            # ``HeuristicPageJudge`` and ``VLMPageJudge`` treat any non-SUCCESS
            # status as empty/error input and reject on sight -- so setting
            # WARNING at judge time rejected the very candidate this ticket
            # exists to ship. The reporting status change belongs at
            # FINALIZATION, once a page has already been selected and no judge
            # will see it again -- see ``manifest._apply_label_unverified_guard``,
            # the same pattern #658 and #165 use for a post-selection status
            # demotion. ``audit_notes`` is safe to append here: no judge reads it.
            output.table_label_unverified = result.content_unverified
            output.audit_notes.append(
                f"table label unverified by page evidence: {result.content_unverified}"
            )
            self._emit_event(
                page_num=page_num,
                kind="source_evidence_table_label_unverified",
                engine=output.engine or "",
                detail=result.content_unverified,
                data={"cause": ""},
            )

        # #1205 round 2 (Argon P1-2): this is the passing exit, and on a page whose
        # layer was EXCLUDED from the check above the evidence behind it is the pixels
        # alone. Tell the inner native verifier, which must not then convict the same
        # reading from the layer. ``deferred`` results never reach here (they returned
        # above), so this is a real reading, not an abstention.
        if not layer_ok:
            noted = getattr(self._inner, "_pixel_confirmed_candidates", None)
            if isinstance(noted, dict):
                noted[id(output)] = output
        return self._inner.assess(output, provider)

    def _emit_event(self, page_num: int, kind: str, engine: str, detail: str, data: dict) -> None:
        if self._record_event is None:
            return
        try:
            from socr.core.audit_log import AuditEvent

            self._record_event(
                AuditEvent(page_num=page_num, kind=kind, engine=engine, detail=detail, data=data)
            )
        except Exception as exc:
            logger.debug("SourceEvidenceTableJudge: failed to record audit event: %s", exc)
