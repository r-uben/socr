"""Table judges that run a deterministic check before the inner page judge.

Split out of ``socr.pipeline.agentic`` (W2-07), bodies unchanged:
``_UnverifiedTableRejection`` (the shared fail-closed handling of a verifier that raised),
``SourceEvidenceTableJudge`` and ``NativeTableVerifierJudge``.

``socr.pipeline.agentic`` re-exports every name here; import them from there.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from typing import TYPE_CHECKING

from socr.core.providers import ProviderProfile
from socr.core.result import (
    JUDGE_OUTCOME_SOURCE_EVIDENCE,
    JUDGE_OUTCOME_VERIFIER_ERROR,
    REJECTION_AMBIGUOUS_DEFERRED,
    REJECTION_JUDGE_ONLY,
    PageOutput,
    PageStatus,
)
from socr.core.verdict import EXACT_PASS_ACCEPT_REASON, NATIVE_TABLE_EXACT_PASS_KIND

# The records keep the logger name they had before the split.
from socr.pipeline.agentic import AcceptDecision, PageJudge, logger
from socr.tables.label_canonical import canonicalize_candidate
from socr.tables.reconcile import TABLE_BLANK_LINES_DROPPED_KIND, drop_blank_table_lines

if TYPE_CHECKING:
    from socr.tables.furniture import DocumentFurniture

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


class NativeTableVerifierJudge(_UnverifiedTableRejection):
    """Two-tier deterministic pre-check for born-digital table pages.

    Runs BEFORE the inner judge (VLM or heuristic) on pages where the
    born-digital detector found table-like structure (``is_table_page``
    returns True for the given page number).

    Tier 1 — Hard-fail (value_guard): the output table's numeric-token content
    does not match the native page's numeric tokens on a per-row basis (TR-4
    value-guard: row-aware multiset equality + label-binding interleaved detection).
    → Return AcceptDecision(accept=False) immediately; inner judge NOT called.

    Tier 2 — Warn-and-defer: ambiguous lane-count mismatch (paired-year
    columns, spanning headers, stub columns).
    → Record an AuditEvent, then delegate to the inner judge.

    Pages that bypass native geometry verification (non-table-classified pages,
    missing ``get_fitz_page`` callable, non-success or empty outputs, or scanned
    pages with empty ``get_text('words')``) delegate to the inner judge; any
    accepting inner decision still passes through the string-only structural
    shipping gate (``_apply_structural_gate`` with ``words=None`` and
    ``rules=None``) before shipping, preventing structurally defective tables
    from shipping.

    Args:
        inner:         The wrapped judge (VLMPageJudge or HeuristicPageJudge).
        get_fitz_page: Callable[[page_num: int]] -> fitz.Page — opens the PDF
                       page for native geometry access.  None disables the
                       verifier (safe fallback for test environments without a
                       real PDF).
        is_table_page: Callable[[page_num: int]] -> bool — True when the
                       born-digital detector found table structure on the page.
        record_event:  Callable[[AuditEvent]] — appends to state.events.
                       None silently skips audit recording (non-breaking).
        native_evidence_suspect:
                       Callable[[page_num: int]] -> bool — True when the page's
                       native text is a PRIOR OCR reading (#1156). Its numbers
                       are not evidence, so native geometry is skipped exactly
                       as on a non-table page; the string-only structural gate
                       still runs. Without this the witness could pass a
                       reading and the suspect layer then veto it on a numeric
                       multiset mismatch -- the layer under suspicion grading
                       the reading that replaced it.
    """

    def __init__(
        self,
        inner: PageJudge,
        get_fitz_page: Callable[[int], object] | None,
        is_table_page: Callable[[int], bool],
        record_event: Callable[[object], None] | None = None,
        native_evidence_suspect: Callable[[int], bool] | None = None,
        native_layer_found: Callable[[int], bool] | None = None,
    ) -> None:
        self._inner = inner
        self._get_fitz_page = get_fitz_page
        self._is_table_page = is_table_page
        self._record_event = record_event
        self._native_evidence_suspect = native_evidence_suspect
        self._native_layer_found = native_layer_found
        # #1205 round 2 (Argon P1-2), scoped to the CANDIDATE in round 3 (Argon
        # P1-2A). The outer ``SourceEvidenceTableJudge`` records here, just before it
        # delegates, that the PIXEL lane confirmed one reading -- and only when the
        # layer was EXCLUDED from that check, so the confirmation is of the pixels and
        # never of the layer agreeing with itself.
        #
        # Keyed by the candidate OBJECT, not by the page, and consumed once. Round 2
        # keyed it by page number and never cleared it, so a rung-1 confirmation
        # licensed skipping ``verify_native_table`` on an unconfirmed rung 2 -- measured:
        # the layer's own ``350`` rode in on the confirmation the true ``-350`` earned.
        # The object is HELD as the dict's value so its ``id`` cannot be reused by a
        # later candidate while the entry lives (the #1156 furniture-cache lesson), and
        # the promotion path's ``deepcopy`` is a different object, so it inherits
        # nothing.
        self._pixel_confirmed_candidates: dict[int, object] = {}
        # #988 M2: repeated word positions, scanned once per document.
        self._furniture: dict[str, DocumentFurniture] = {}

    def assess(self, output: PageOutput, provider: ProviderProfile) -> AcceptDecision:
        from socr.tables.native_verifier import (
            VerifierState,
            describe_drift,
            verify_native_table,
        )

        page_num = output.page_num

        # Only run the verifier on born-digital table pages with usable geometry.
        # Bypassing native geometry does NOT bypass the string-only structural
        # gate: an accepting inner decision still passes through
        # _apply_structural_gate with words=None and rules=None before returning.
        # #1156: a prior-OCR layer is not numeric evidence. Same branch as a
        # non-table page, so the structural gate below still runs on the text.
        #
        # Round 2 (Astra P1): dropping row-level verification is only safe when
        # something INDEPENDENT checked the table. On a page whose text is hidden
        # UNDER an opaque page-covering raster the outer SourceEvidenceTableJudge
        # reads the pixels and excludes the text layer, so it is. On any other page
        # -- which is what a DETECTION ERROR on a genuine born-digital page looks
        # like -- that judge rebuilds its evidence from the same native text, and its
        # aggregate multiset accepts two swapped values (Alpha=2.1/Beta=3.1) that
        # row-level verification rejects. Suspicion must never make the check weaker,
        # so without an independent witness the native verifier still runs.
        suspect = False
        if self._native_evidence_suspect is not None:
            try:
                suspect = bool(self._native_evidence_suspect(page_num))
            except Exception:  # a trust source that raises is not a licence to trust
                suspect = True
        # #1205 round 2 (Argon P0). Rounds 2/3 narrowed the bypass to
        # ``page_has_opaque_page_covering_raster`` on the ground that suspicion must
        # never make a check weaker: dropping row-level verification is only safe when
        # something INDEPENDENT read the pixels. That reasoning was sound about the
        # REJECTION half of this verifier and blind to the other half. ``EXACT_PASS``
        # below is an ACCEPTING exit that skips ``self._inner.assess`` entirely and
        # stamps confidence 1.0 -- so on a page whose layer is an earlier OCR run, a
        # model reading that reproduces the layer's own error is waved through by that
        # error, with no judge consulted. Measured consequence on the #1205 fixture:
        # the layer reads ``350`` where the page says ``-350``; a model that drops the
        # minus matches the layer exactly and ships at 1.0.
        #
        # So the two halves are split by the two #1156 keys:
        #
        # * a POSITIVE finding (``prior_ocr_layer`` / ``invisible_text_over_raster``)
        #   bypasses native verification altogether -- this layer is established as a
        #   previous reading, and #1202 already gives the page the pixel lane
        #   (``SourceEvidenceTableJudge``'s raster witness), the visual table ladder
        #   and the blind cell guard, so bypassing is not an absence of checking;
        # * a FAILED detection scan ("unknown") keeps row-level verification, because
        #   that page may well be genuinely born-digital and the rejection is the
        #   stronger direction -- but it may never take the ``EXACT_PASS``
        #   short-circuit, since an unknown layer may not pass a reading unjudged.
        #
        # #1202's own bypass is KEPT and this one JOINS it. Round 3 of this ticket
        # replaced it, and #1202's test caught the consequence: a page that is suspect
        # but not established, and that carries an opaque page-covering raster, had its
        # pixels read independently by the outer ``SourceEvidenceTableJudge`` -- so
        # verifying it against its own layer can only veto a reading that already has
        # a better witness. The two bypasses answer different questions and both are
        # sufficient:
        #
        # * ``layer_found`` -- the layer IS an earlier OCR run. The question itself.
        #   True on every render-mode-3 page, where the raster proxy answers False
        #   because there is no single page-covering image.
        # * the opaque raster -- something independent read these pixels. #1202's.
        #
        # ``union_suspect`` is kept for the whole method and never flipped: the union
        # is what decides whether this page's layer may author anything (#1205 round 1,
        # Argon P0 1.3). ``suspect`` below is the narrower "may verification be
        # skipped" question and IS flipped.
        union_suspect = suspect
        layer_found = False
        if self._native_layer_found is not None:
            try:
                layer_found = bool(self._native_layer_found(page_num))
            except Exception:
                # #1205 round 1 (Argon P0 2, r-uben M13): fail CLOSED. ``True`` here
                # would SKIP native verification on the strength of a failure -- the
                # page would be treated as established -- which is the opposite of the
                # rule the raster handler below follows. ``False`` leaves the page
                # unknown: it is verified, and it gets no EXACT_PASS.
                layer_found = False
        if suspect and not layer_found and self._get_fitz_page is not None:
            # Round 2/3 (Astra P1, then Argon -- the same weakening twice more):
            # coverage is not a witness. ``page_has_page_covering_raster`` is satisfied
            # by an image drawn with alpha 0, which leaves the pixels unchanged; and
            # coverage by an OPAQUE image is still satisfied by a born-digital table
            # drawn ON TOP of a background photo. The pixels are an independent reading
            # only of text that lies UNDER them.
            from socr.core.born_digital import page_has_opaque_page_covering_raster

            try:
                layer_found = bool(
                    page_has_opaque_page_covering_raster(self._get_fitz_page(page_num))
                )
            except Exception:
                # Fail closed the way that keeps MORE checking: verify natively.
                layer_found = False
            # #1203 round 2: round 1 reported this skip to the orchestrator, which keyed
            # the withhold on it plus "no witness event". Both halves were wrong. The
            # report was gated on ``_is_table_page``, which asks ``has_numeric_columns``
            # of the UNTRUSTED layer, so a layer with no numeric column silently skipped
            # the rule (Argon P1b); and "a witness ran" is not "a witness checked the
            # cells" (r-uben 1b: a witness that CONTRADICTED the model let the table
            # ship). Round 4 removed the confirmation path altogether: on these pages
            # EVERY model table is withheld by the one final gate in the orchestrator, so
            # nothing here needs to be reported and nothing about it is derived from the
            # layer.
            # (#1205: this branch keeps the answer in ``layer_found`` rather than
            # overwriting ``suspect``, because the union has to stay readable further
            # down -- same probe, same conclusion, different variable.)
        # #1205 round 2 (Argon P1-2): a reading the pixel lane has independently
        # confirmed is not the layer's to convict. Measured before the fix, through
        # ``_build_page_judge`` on a scan-failed page with no covering raster: the
        # outer judge PASSED the pixel-confirmed ``-350`` against its witness, then
        # this verifier rejected it with ``value_guard_multiset_mismatch`` on the
        # strength of the layer's ``350``.
        #
        # Deliberately NOT a blanket bypass on the union, which is what the finding's
        # literal wording would be: on a page with no opaque cover the pixels ARE the
        # layer's own ink, so dropping the row check there lets a row swap through --
        # #1156's transparent-cover and detection-error guards both measure exactly
        # that, and both go red under the blanket version. A confirmation requires a
        # reading of the pixels that EXCLUDED the layer, which those pages do not have.
        pixel_confirmed = self._pixel_confirmed_candidates.pop(id(output), None) is output
        if union_suspect and pixel_confirmed:
            decision = self._inner.assess(output, provider)
            return self._apply_structural_gate(decision, output, page_num, None, None)
        exact_pass_needs_a_judge = suspect and not layer_found
        if suspect and not layer_found:
            # Unknown, and nothing independent read these pixels: keep verifying, which
            # is the direction that cannot ship a wrong number. The EXACT_PASS guard
            # below is what stops the layer PASSING a reading on its own.
            suspect = False
        if suspect or not self._is_table_page(page_num) or self._get_fitz_page is None:
            decision = self._inner.assess(output, provider)
            return self._apply_structural_gate(decision, output, page_num, None, None)

        if output.status != PageStatus.SUCCESS or not output.text.strip():
            decision = self._inner.assess(output, provider)
            return self._apply_structural_gate(decision, output, page_num, None, None)

        try:
            fitz_page = self._get_fitz_page(page_num)
            if fitz_page is not None:
                from socr.core.margin_stamps import strip_margin_stamp_words
                from socr.tables.structure_check import words_for_table_truncation

                words = strip_margin_stamp_words(fitz_page, fitz_page.get_text("words"))
                truncation_words = words_for_table_truncation(fitz_page, words)
            else:
                words = None
                truncation_words = None
            # GH-212: the header term needs the page's drawn rules. Precompute
            # them here so structure_check stays pure and never sees a page.
            from socr.tables.locate import _horizontal_rules

            rules = _horizontal_rules(fitz_page) if fitz_page is not None else None
            furniture = self._document_furniture(fitz_page)
            # Blank rows/columns carry no content but move the header tiers and
            # every later lane; the shipped table must be the one that is checked.
            dropped = drop_blank_table_lines(output.text)
            if dropped.rows or dropped.columns:
                output.text = dropped.text
                self._emit_event(
                    page_num=page_num,
                    kind=TABLE_BLANK_LINES_DROPPED_KIND,
                    engine=output.engine or "",
                    detail=(
                        f"dropped {dropped.rows} blank row(s) and {dropped.columns} blank "
                        "column(s) from the model's table before it was checked"
                    ),
                    data={"rows_dropped": dropped.rows, "columns_dropped": dropped.columns},
                )
            vr = verify_native_table(fitz_page, output.text)
            # #1205 round 1 (Argon P0 1.3): ``_maybe_repair_collapsed_headers``
            # rewrites ``output.text`` -- the bytes that ship -- from
            # ``fitz_page.get_text("words")``. On a page whose layer may not serve as
            # evidence that is the layer AUTHORING shipped content, which is a stronger
            # act than grading one. Measured on Argon's own fixture: the scan-failed arm
            # replaced the emitted header row with words taken from the layer. The
            # UNION decides, so a failed detection scan is included; the verifier's
            # rejection power above is untouched.
            if not union_suspect:
                vr = self._maybe_repair_collapsed_headers(fitz_page, output, vr)
        except _VERIFIER_FATAL:
            raise
        except Exception as exc:
            # GH-162: supersedes the GH-200 partial hardening. That fix ran the
            # string-only grid-shape term over the inner judge's decision, which
            # caught a ragged candidate but still let a well-formed one through
            # on an accepting inner judge -- the value-guard and
            # header-attribution terms never ran. A raised verifier means no
            # deterministic term ran at all, so there is nothing to accept on.
            # The native layer still exists as a checkable reference here, which
            # is why the floor may later prefer a native reading; that is the
            # assembler's call, not this judge's.
            return self._reject_unverified(output, exc, page_num)

        # #259 round 3: the value guard found a numeric multiset mismatch but a
        # row-count discrepancy made the pairing unreliable, so it is AMBIGUOUS
        # rather than CERTAIN_FAIL. Under the owner's ruling the flagged table
        # is KEPT, which makes surfacing this mandatory rather than optional: a
        # kept table that socr privately believes contains a wrong number is
        # silent content corruption. Emitted before the tri-state dispatch so it
        # fires on every exit -- warn, row-count-warn-only, accept alike -- and
        # exactly once per assess.
        if getattr(vr, "unadjudicated_drift", None):
            self._emit_event(
                page_num=page_num,
                kind="table_value_drift_unadjudicated",
                engine=output.engine or "",
                detail=(
                    "numeric multiset mismatch detected but NOT adjudicated: the "
                    "row-count discrepancy makes per-row pairing unreliable, so it "
                    "is not a certain fail. " + describe_drift(vr.unadjudicated_drift)
                ),
                data={
                    "drifted_rows": vr.unadjudicated_drift,
                    "adjudicated": False,
                    "verifier_state": vr.state,
                },
            )

        # TR-6 tri-state dispatch based on vr.state:
        #   EXACT_PASS   → ship immediately (no inner judge needed)
        #   CERTAIN_FAIL → hard-reject
        #   AMBIGUOUS    → row-count warning and/or Tier-2 lane gap → emit event,
        #                  delegate to inner judge (ships flagged)

        # Soft row-count warning: table ships, but emit audit event before
        # delegating so the audit log + status machinery can demote to WARNING.
        if vr.row_count_warn:
            self._emit_event(
                page_num=page_num,
                kind="value_guard_row_count_warning",
                engine=output.engine or "",
                detail=vr.row_count_warn_reason,
                data={
                    "native_lane_count": vr.native_lane_count,
                    "output_col_count": vr.output_col_count,
                    "verifier_state": vr.state,
                },
            )

        if vr.hard_fail:
            # CERTAIN_FAIL: systematic label-binding or multiset mismatch → hard-reject
            if vr.drifted_rows:
                predicate = vr.drifted_rows[0].get("predicate", "value_guard")
            else:
                predicate = "value_guard"
            self._emit_event(
                page_num=page_num,
                kind="native_table_verifier_hard_fail",
                engine=output.engine or "",
                detail=vr.reason,
                data={
                    "native_lane_count": vr.native_lane_count,
                    "output_col_count": vr.output_col_count,
                    "drifted_rows": vr.drifted_rows,
                    "predicate": predicate,
                    "verifier_state": vr.state,
                },
            )
            return AcceptDecision(
                accept=False,
                reason=f"native_table_verifier: {vr.reason}",
                confidence=0.0,
            )

        if vr.warn:
            # AMBIGUOUS (Tier-2 lane-count gap): emit event, defer to inner judge
            self._emit_event(
                page_num=page_num,
                kind="native_table_verifier_warn",
                engine=output.engine or "",
                detail=vr.reason,
                data={
                    "native_lane_count": vr.native_lane_count,
                    "output_col_count": vr.output_col_count,
                    "drifted_rows": vr.drifted_rows,
                    "verifier_state": vr.state,
                },
            )
            # Defer to the inner judge — do NOT escalate here
            decision = self._inner.assess(output, provider)
            # #259 round 2: record the DISPOSITION, not just the bool.
            # ``ProviderAttempt.accepted`` is all that survives into
            # ``PageOutput`` (orchestrator: ``att.output.audit_passed =
            # att.accepted``), so downstream a CERTAIN_FAIL rejection above and
            # this ambiguous deferral look identical -- and keeping a candidate
            # the value guard positively proved wrong would corrupt the page.
            # This is the one path on which socr can say the refusal was soft:
            # the verifier reached AMBIGUOUS ("paired/spanning headers possible
            # — deferring to VLM") and the inner judge, not a deterministic
            # gate, is what refused. Marked BEFORE the structural gate runs, so
            # a gate rejection below can never be mistaken for this one.
            if not decision.accept:
                output.rejection_class = REJECTION_AMBIGUOUS_DEFERRED
            return self._apply_structural_gate(
                decision,
                output,
                page_num,
                words,
                rules,
                furniture=furniture,
                truncation_words=truncation_words,
            )

        if vr.state == VerifierState.EXACT_PASS and exact_pass_needs_a_judge:
            # #1205 round 2: the layer is "unknown" (a FAILED detection scan). Its
            # agreement with the model is not a pass -- it may be the same OCR error
            # twice -- so the one accepting exit that consults no judge is closed and
            # the inner judge decides. The verifier's REJECTION power is untouched:
            # a hard fail above still refuses, which is the direction that cannot
            # ship a wrong number.
            self._emit_event(
                page_num=page_num,
                kind="table_value_drift_unadjudicated",
                engine=output.engine or "",
                detail=(
                    "deterministic EXACT_PASS withheld: this page's text layer could "
                    "not be established as the document's own characters, so its "
                    "agreement with the reading is not a pass; deferring to the judge"
                ),
                data={"verifier_state": vr.state, "adjudicated": False},
            )
            decision = self._inner.assess(output, provider)
            return self._apply_structural_gate(
                decision,
                output,
                page_num,
                words,
                rules,
                furniture=furniture,
                truncation_words=truncation_words,
            )

        if vr.state == VerifierState.EXACT_PASS:
            # EXACT_PASS: ship immediately — no model needed
            self._emit_event(
                page_num=page_num,
                kind=NATIVE_TABLE_EXACT_PASS_KIND,
                engine=output.engine or "",
                detail="deterministic EXACT_PASS: row counts match + multiset clean",
                data={
                    "native_lane_count": vr.native_lane_count,
                    "output_col_count": vr.output_col_count,
                    "verifier_state": vr.state,
                },
            )
            decision = AcceptDecision(
                accept=True,
                # #1181 round 2: the SHARED constant, not a third spelling of this
                # string. ``core/verdict._exact_pass_unjudged_clause`` requires exact
                # equality with it -- it is how the clause knows no judge was consulted --
                # and while this was a literal here the reviewer changed it, ran the FULL
                # suite, and got 7,894 passed: the clause switched off in production with
                # CI green, and only the meter on the next corpus run would have noticed.
                reason=EXACT_PASS_ACCEPT_REASON,
                confidence=1.0,
            )
            # #245: this is the one accepting exit where no model has seen the
            # page. The gate is told so; a header-attribution abstain on this
            # path delegates to the inner judge instead of shipping at 1.0.
            return self._apply_structural_gate(
                decision,
                output,
                page_num,
                words,
                rules,
                provider=provider,
                inner_consulted=False,
                furniture=furniture,
                truncation_words=truncation_words,
            )

        # No issue detected → delegate to inner judge
        decision = self._inner.assess(output, provider)
        # #262: record the DISPOSITION here too, exactly as the warn branch
        # above does. The verifier found nothing to refute -- no multiset
        # mismatch, no lane-count gap -- so if this reading was refused, the
        # inner judge alone refused it. That is a soft refusal by the same
        # definition #259 used, and without recording it the D3 floor cannot
        # tell it from a CERTAIN_FAIL and must assume the worst. Set BEFORE
        # ``_apply_structural_gate`` so a deterministic gate rejection below is
        # never mislabelled as a judge-only one (the gate returns a rejecting
        # decision unchanged and leaves ``rejection_class`` alone).
        if not decision.accept:
            output.rejection_class = REJECTION_JUDGE_ONLY
        return self._apply_structural_gate(
            decision,
            output,
            page_num,
            words,
            rules,
            furniture=furniture,
            truncation_words=truncation_words,
        )

    def _apply_structural_gate(
        self,
        decision: AcceptDecision,
        output: PageOutput,
        page_num: int,
        words: list | None,
        rules: list[tuple[float, float, float]] | None = None,
        *,
        provider: ProviderProfile | None = None,
        inner_consulted: bool = True,
        furniture: DocumentFurniture | None = None,
        truncation_words: list | None = None,
    ) -> AcceptDecision:
        """GH-200: the winner-side structural/header check on whatever is ABOUT TO SHIP.

        Runs on every ACCEPTING path out of ``assess`` -- the early-delegation
        geometry-bypass paths (non-table page, missing ``get_fitz_page``,
        non-success/empty output, with ``words=None`` and ``rules=None``), the
        delegated-warn path, the deterministic EXACT_PASS accept, and the
        delegated-no-issue path. (Verifier exceptions are rejected fail-closed
        directly by GH-162 and do not reach the gate.) TR-3 (the multiset check
        above) proves the numbers are right; it is blind by construction to
        header loss, detached labels, and star-only row deletion (2026-08-15
        hand judgement, 4/4 damaged pages). A rejecting inner decision is
        returned unchanged -- there is nothing to gate on a page that is not
        shipping anyway.

        #245: ``inner_consulted`` says whether a model has already seen this
        page on the way here. On the EXACT_PASS path it has not. When the
        header-attribution term then ABSTAINS (borderless table, no drawn
        rule, non-unique anchor), the page is not verified -- it is
        unverifiable -- and an abstain must not ship at confidence 1.0. It is
        treated as AMBIGUOUS: the inner judge is consulted and its decision
        stands. A grounded verdict (HARD/SOFT/OK) keeps the short-circuit.

        #988 M2: pipe runs that transcribe page furniture (a site menu printed
        on every page) are left out of what is checked. When the page is
        accepted, those carrying no number are also left out of the text that
        ships, recorded as ``table_furniture_removed``; removing them is what
        lets the manifest backstop, which has no document, judge the accepted
        text the same way. A run with a number stays in the text.
        """
        if not decision.accept:
            return decision

        from socr.tables.furniture import (
            TABLE_FURNITURE_REMOVED_KIND,
            DocumentFurniture,
            strip_furniture_runs,
        )
        from socr.tables.header_attribution import HeaderVerdict
        from socr.tables.structure_check import table_header_verdicts, table_output_defect

        # #988 M2: page furniture the model wrote as a table is not judged.
        if furniture is None:
            furniture = DocumentFurniture()
        page_furniture = furniture.page_words(words)
        gated, _ = strip_furniture_runs(output.text, page_furniture)
        defect = table_output_defect(
            gated,
            words,
            rules,
            furniture.is_menu_band,
            truncation_words=truncation_words,
        )
        if not defect and words:
            verdicts = table_header_verdicts(gated, words)
            if HeaderVerdict.UNVERIFIABLE in verdicts:
                delegated = not inner_consulted and provider is not None
                # Abstain, surfaced so its firing rate is measurable rather
                # than silently swallowed (#206/#207 notation-gap risk).
                self._emit_event(
                    page_num=page_num,
                    kind="table_header_unverifiable",
                    engine=output.engine or "",
                    detail=(
                        "header-attribution geometry chain abstained"
                        + ("; delegated to inner judge (#245)" if delegated else "")
                    ),
                    data={"verdicts": [v.value for v in verdicts], "delegated": delegated},
                )
                if delegated:
                    decision = self._inner.assess(output, provider)
                    if not decision.accept:
                        # Same disposition as the warn tier: the verifier
                        # could not refute the reading, the judge refused it.
                        output.rejection_class = REJECTION_AMBIGUOUS_DEFERRED
                        return decision

        if not defect:
            shipped, removed = strip_furniture_runs(output.text, page_furniture, keep_numbered=True)
            if removed:
                output.text = shipped
                self._emit_event(
                    page_num=page_num,
                    kind=TABLE_FURNITURE_REMOVED_KIND,
                    engine=output.engine or "",
                    detail=f"left out {len(removed)} page-furniture run(s) written as a table",
                    data={"runs": removed},
                )
            return decision

        self._emit_event(
            page_num=page_num,
            kind="table_structure_failed",
            engine=output.engine or "",
            detail=defect,
            data={"defect": defect},
        )
        return AcceptDecision(
            accept=False,
            reason=f"table_structure_failed: {defect}",
            confidence=0.0,
        )

    def _document_furniture(self, fitz_page) -> DocumentFurniture:
        """#988 M2: the page's document furniture, scanned once per document.

        ``get_fitz_page`` reopens the PDF on every call, so the scan is cached
        here by file name. A scan that raises leaves the gate as it was before
        (nothing removed, every header band owed), which is the stricter side.
        """
        from socr.tables.furniture import DocumentFurniture, document_furniture

        if fitz_page is None:
            return DocumentFurniture()
        doc = fitz_page.parent
        key = str(getattr(doc, "name", "") or "")
        if key not in self._furniture:
            try:
                self._furniture[key] = document_furniture(doc)
            except _VERIFIER_FATAL:
                raise
            except Exception as exc:
                logger.debug("page furniture scan failed: %s", exc)
                self._furniture[key] = DocumentFurniture()
        return self._furniture[key]

    def _maybe_repair_collapsed_headers(self, fitz_page, output: PageOutput, vr):
        """Repair too-narrow or collapsed multi-band headers when detected."""
        from socr.tables.header_repair import repair_table_headers_on_page
        from socr.tables.native_verifier import verify_native_table
        from socr.tables.reconcile import find_table_blocks

        blocks = find_table_blocks(output.text)
        if not blocks:
            return vr

        repaired_text, repair_count = repair_table_headers_on_page(fitz_page, output.text)
        if repair_count == 0:
            return vr

        # #688: the repair produced a NEW candidate, so it crosses the same
        # boundary before anything measures it -- the verifier included.
        output.text = repaired_text
        canonicalize_candidate(output)
        repaired_text = output.text
        new_vr = verify_native_table(fitz_page, repaired_text)
        self._emit_event(
            page_num=output.page_num,
            kind="table_header_repair",
            engine=output.engine or "",
            detail=(
                f"repaired {repair_count} too-narrow or collapsed table header(s) "
                f"(cols {vr.output_col_count}→{new_vr.output_col_count})"
            ),
            data={
                "repair_count": repair_count,
                "native_lane_count_before": vr.native_lane_count,
                "output_col_count_before": vr.output_col_count,
                "output_col_count_after": new_vr.output_col_count,
                "verifier_state_after": new_vr.state,
            },
        )
        return new_vr

    def _emit_event(self, page_num: int, kind: str, engine: str, detail: str, data: dict) -> None:
        if self._record_event is None:
            return
        try:
            from socr.core.audit_log import AuditEvent

            self._record_event(
                AuditEvent(page_num=page_num, kind=kind, engine=engine, detail=detail, data=data)
            )
        except Exception as exc:
            logger.debug("NativeTableVerifierJudge: failed to record audit event: %s", exc)
