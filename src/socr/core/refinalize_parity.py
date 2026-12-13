"""W3-03: shared contracts between live runs and offline ``socr-refinalize-*`` tools."""

from __future__ import annotations

from typing import Any

from socr.core.layer_checks import drops_count_from_reason
from socr.core.marks import SCOPE_PAGE, Check, CheckResult
from socr.core.pass_trace import PageVerdict
from socr.core.result import PageStatus


def pages_not_success_note(pages: list[int]) -> str:
    """The named reason a document with otherwise clean buckets is still not COMPLETED."""
    return (
        "page(s) "
        + ", ".join(str(n) for n in pages)
        + " did not finish with status success and a passing audit"
    )


def published_audit_passed(
    status: Any, accepted: Any, verdict: PageVerdict | dict[str, Any] | None
) -> bool:
    """The PUBLISHED ``audit_passed`` label of a page sidecar (#1244 C1).

    True only when the page is SUCCESS, the winner-selection acceptance was an explicit
    ``True``, and the verdict holds no FAIL clause. UNKNOWN clauses do not block: the
    status ladder already demotes what an UNKNOWN stops being allowed to ship as SUCCESS,
    and a WARNING or ERROR page is false regardless of its clauses.

    ``accepted`` is the INTERNAL acceptance (``PageOutput.audit_passed``, the #252
    winner-selection flag, persisted as ``winning_output.audit_passed``). It is an input
    here and is never written back: resume (``_load_terminal_page``) and selection read
    the internal value, readers of the top-level key read this derivation.
    """
    if getattr(status, "value", status) != PageStatus.SUCCESS.value or accepted is not True:
        return False
    if verdict is None:
        return True
    if isinstance(verdict, PageVerdict):
        results = [c.result.value for c in verdict.clauses]
    else:
        results = [
            str(c.get("result")) for c in (verdict.get("clauses") or []) if isinstance(c, dict)
        ]
    return CheckResult.FAIL.value not in results


#: The page judge can say "faithful" of a reading that turned ``-.8`` into ``-8``; the
#: page's own characters cannot. These are the clause's two UNKNOWN reasons.
#: The audit event a document records for each page this clause FAILs (#1185).
NUMBERS_DISAGREE_KIND = "numbers_disagree_with_text_layer"
NUMBERS_DISAGREE_EVENT_DETAIL = (
    "the model reading ships a number this page's own text layer does not hold; the "
    "numbers are named in the page's mark, nothing was corrected, and the page is never "
    "counted CHECKED (#1185)"
)


def numbers_disagree_note(pages: list[int]) -> str:
    """The document's ``error`` note naming the pages this clause FAILs: written by a run
    and by ``socr-refinalize-own-text`` alike, so the two cannot word it differently."""
    return (
        "model reading ships numbers the page's own text layer does not hold on page(s) "
        + ", ".join(str(n) for n in pages)
        + " (named on each page)"
    )


#: The audit event a document records for each page ``text_layer_drops`` FAILs (#1218).
#: Its own kind and wording: it states an OMISSION, never that the reading "ships a number
#: the layer does not hold" (#1185's kind), which would be false of these pages.
NUMBERS_DROPPED_KIND = "numbers_dropped_from_reading"
NUMBERS_DROPPED_EVENT_DETAIL = (
    "the model reading omits numbers this page's own text layer prints in table rows; the "
    "mark gives their count and this event's data lists them. This check adds and withholds "
    "nothing (other checks on the page may do either), and the page is never counted "
    "CHECKED (#1218)"
)


#: #1294: the audit event a document records for each page ``text_layer_words`` FAILs, and
#: the CLI line and document note naming those pages. One definition each, so a run and a
#: re-finalize tool cannot word them differently.
WORDS_MISSING_KIND = "words_missing_from_page"
WORDS_MISSING_EVENT_DETAIL = (
    "this page ships without words its own text layer prints; the mark names them and this "
    "event's data lists them. This check adds and withholds nothing, and the page is never "
    "counted CHECKED (#1294)"
)
WORDS_MISSING_NOTE_PREFIX = "page(s) ship without words their own text layer prints"


def words_missing_event_data(page_num: int, missing) -> dict:
    """The audit event's ``data``: the page and its missing words, in layer order."""
    return {"page": page_num, "missing": list(missing or ())}


def words_missing_cli_line(pages: list[int]) -> str:
    return f"{len(pages)} {WORDS_MISSING_NOTE_PREFIX} (named on each page): {pages}"


def words_missing_note(pages: list[int]) -> str:
    return (
        WORDS_MISSING_NOTE_PREFIX
        + ": "
        + ", ".join(str(n) for n in pages)
        + " (named on each page)"
    )


#: #1306: the two page-level audit events of the damaged-layer guard, one per fact. Both are
#: replayed on resume (``orchestrator._RESUME_REPLAYED``): the first run's guard changed the
#: shipped text, a resumed page restores that text and never runs the guard again, so the
#: events are the only record of what was changed.
CONTROL_BYTES_KIND = "control_bytes_replaced"
CONTROL_BYTES_EVENT_DETAIL = (
    "control bytes of this page's own text layer shipped as U+FFFD, never deleted: a deleted "
    "minus would turn a negative number positive. The mark states the count (#1306)"
)
HIDDEN_FOOTNOTE_KIND = "hidden_footnote_stripped"
HIDDEN_FOOTNOTE_EVENT_DETAIL = (
    "the invisible tagged copy of a footnote in the page's text layer was removed because the "
    "page also carries the printed footnote with the same number and the same full text; "
    "one event per wrapper (#1306)"
)
CONTROL_BYTES_NOTE_PREFIX = "page(s) ship control characters of their own text layer as U+FFFD"


def control_bytes_cli_line(pages: list[int]) -> str:
    return f"{len(pages)} {CONTROL_BYTES_NOTE_PREFIX} (named on each page): {pages}"


def control_bytes_note(pages: list[int]) -> str:
    return (
        CONTROL_BYTES_NOTE_PREFIX
        + ": "
        + ", ".join(str(n) for n in pages)
        + " (named on each page)"
    )


#: #1218 re-finalize parity. A run appends its document events in one block and its document
#: notes in one sequence; ``socr-refinalize-own-text`` must put #1185's and #1218's at the
#: position the run gives them, not after everything the document already carries. These name
#: what a run records AFTER them. Pinned against the orchestrator's source by
#: ``test_the_after_lists_cover_what_the_orchestrator_appends_later``.
EVENT_KINDS_AFTER_NUMBERS_DROPPED = (
    # #1294: recorded right after #1218's.
    WORDS_MISSING_KIND,
    "native_garbled_math_retained",
    "native_prose_layout_retained",
    "native_numeric_defect_retained",
    "redline_unverified",
    "table_not_reconstructed_retained",
    "figure_words_unread_retained",
    "text_coverage_unknown_retained",
    "text_ink_unread_retained",
    "blank_page_retained",
    "native_only_table_distrusted",
    "flagged_model_table_kept",
    "d3_floor_model_table_kept",
    "table_region_unverifiable",
    "structure_class_model_table_kept",
    "judge_timeout_ladder_accepted",
    "page_judge_timeout_floor",
    "row_shape_not_reconcilable_text_table_floor",
    "structure_class_ladder_exhausted_floor",
    "figure_phase_failed",
    "figure_description_failed",
    "chart_region_duplicate_suppressed",
    "figure_cap_reached",
    "figure_caption_withheld_on_floor",
    "figure_description_dropped",
    "figure_recoverable_labels",
)
#: ``table_structure_failed`` is recorded earlier too; only the exact-final-body site follows.
FINAL_BODY_EVENT_SITE = "final_body"


def event_follows_numbers_dropped(event: dict) -> bool:
    """Whether a run records this event (as a dict) after its ``numbers_dropped`` one."""
    kind = event.get("kind")
    if kind in EVENT_KINDS_AFTER_NUMBERS_DROPPED:
        return True
    return (
        kind == "table_structure_failed"
        and (event.get("data") or {}).get("site") == FINAL_BODY_EVENT_SITE
    )


def event_follows_words_missing(event: dict) -> bool:
    """#1294: whether a run records this event after its ``words_missing_from_page`` one."""
    return event.get("kind") != WORDS_MISSING_KIND and event_follows_numbers_dropped(event)


def event_follows_numbers_disagree(event: dict) -> bool:
    """The same for #1185's event, which a run records just before #1218's."""
    return event.get("kind") == NUMBERS_DROPPED_KIND or event_follows_numbers_dropped(event)


#: The document note a run appends AFTER the numbers notes (``process``, exact-final-body
#: validation). Built from this constant at both ends.
INVALID_FINAL_EMISSION_NOTE_PREFIX = "invalid final table emission on page(s) "
NUMBERS_DROPPED_NOTE_PREFIX = "model reading omits numbers the page's own text layer prints"


def numbers_dropped_event_data(page_num: int, dropped) -> dict:
    """The audit event's ``data``: the page and its omitted numbers (written forms, reference
    order). One definition, so a run and ``socr-refinalize-own-text`` write the same."""
    return {"page": page_num, "dropped": list(dropped or ())}


def numbers_dropped_cli_line(pages: list[int]) -> str:
    """The CLI summary line for the pages ``text_layer_drops`` FAILs. The page carries the
    count only; the numbers are in the audit log, and this line must not say otherwise."""
    return (
        f"{len(pages)} model-read page(s) omit numbers the page's own text layer prints in "
        f"table rows (count on each page; numbers in the audit log): {pages}"
    )


def numbers_dropped_note(pages: list[int]) -> str:
    """The document's ``error`` note naming the pages ``text_layer_drops`` FAILs: written by
    a run and by ``socr-refinalize-own-text`` alike, so the two cannot word it differently."""
    return (
        NUMBERS_DROPPED_NOTE_PREFIX
        + " in table rows on page(s) "
        + ", ".join(str(n) for n in pages)
        + " (count on each page; numbers in the audit log)"
    )


#: The order ``silent_success_clauses`` emits its clauses in, as ``(check, scope kind)``.
#: Named here, beside the function that defines it, so the two cannot drift.
#:
#: ``FIGURE_TEXT`` appears TWICE and the pair is what tells the two apart: the chart lane's
#: clause is page-scoped and comes early, this lane's names a region and comes last before
#: the numbers clause.
_SILENT_SUCCESS_ORDER: tuple[tuple[Check, str], ...] = (
    (Check.EQUATION_FIDELITY, SCOPE_PAGE),
    (Check.FIGURE_TEXT, SCOPE_PAGE),
    (Check.PAGE_JUDGE, SCOPE_PAGE),
    (Check.PRIOR_OCR_LAYER, SCOPE_PAGE),
    (Check.READING_DISPUTE, SCOPE_PAGE),
    (Check.FIGURE_TEXT, "figure"),
    (Check.TEXT_LAYER_NUMBERS, SCOPE_PAGE),
    # #1218: LAST, so ``with_text_layer_numbers_clause``'s count of the clauses ahead of
    # #1185's slot is unchanged.
    (Check.TEXT_LAYER_DROPS, SCOPE_PAGE),
    # #1294: after #1218's, for the same reason: the count of clauses ahead of #1185's slot
    # is unchanged.
    (Check.TEXT_LAYER_WORDS, SCOPE_PAGE),
    # #1306: last again, for the same reason.
    (Check.CONTROL_BYTES, SCOPE_PAGE),
    (Check.NATIVE_NUMERIC_DEFECT, SCOPE_PAGE),
    (Check.REDLINE_UNVERIFIED, SCOPE_PAGE),
    # #1409: last again. Only an ORDER: no run derives this clause (it is not in
    # ``silent_success_clauses`` nor in the pass trace); ``socr-refinalize-second-reader`` adds it.
    (Check.SECOND_READER_NUMBERS, SCOPE_PAGE),
)


def in_fresh_run_order(clauses):
    """*clauses* reordered as a fresh run would emit them.

    The silent-success clauses first, in :data:`_SILENT_SUCCESS_ORDER`, then every
    status-dependent clause in the order it already had. Stable, so two clauses that rank the
    same keep their relative positions.

    For a re-finalize tool, which merges a clause into a verdict some earlier run or tool
    wrote. Inserting at a computed SLOT cannot do this: the recorded list may itself not be
    in fresh-run order (it came from another tool), and then no single insertion point gives
    the order a fresh run would (owner item 4, Fable P2). Sorting does not care how the list
    got into the state it is in.
    """
    rank = {pair: i for i, pair in enumerate(_SILENT_SUCCESS_ORDER)}

    def key(item):
        index, clause = item
        kind = str(clause.scope).split(":", 1)[0]
        return (rank.get((clause.check, kind), len(rank)), index)

    return [clause for _i, clause in sorted(enumerate(clauses), key=key)]


def persisted_dropped_numbers(events: list[dict]) -> list[str] | None:
    """The numbers of the first ``numbers_dropped`` event that lists any, else ``None``."""
    for e in events:
        dropped = (e.get("data") or {}).get("dropped")
        if e.get("kind") == NUMBERS_DROPPED_KIND and isinstance(dropped, list) and dropped:
            return list(dropped)
    return None


def _drops_clause_count(sidecar: dict) -> int | None:
    for c in (sidecar.get("verdict") or {}).get("clauses") or []:
        if c.get("check") == Check.TEXT_LAYER_DROPS.value:
            return drops_count_from_reason(c.get("reason") or "")
    return None


def resolve_dropped(
    sidecar: dict, recomputed: Any, document_data: dict | None = None
) -> tuple[list[str] | None, str]:
    """``(numbers, "")`` for the page's ``numbers_dropped`` event, or ``(None, why not)``.

    A persisted list is NEVER replaced: the first of (1) the sidecar's own event, (2) the
    document's audit event for the page, (3) a recomputation from the analysis. (2) and (3)
    are accepted only when their count equals the count the page's own clause states, so a
    reassessment that failed (an empty reference reads as ``()``) or came out different can
    neither erase nor rewrite evidence. Otherwise nothing is written and the reason is
    returned, for the caller to surface.
    """
    persisted = persisted_dropped_numbers(list(sidecar.get("audit_events") or []))
    if persisted is not None:
        return persisted, ""
    stated = _drops_clause_count(sidecar)
    if stated is None:
        return None, "the page's clause states no count to hold a list to"
    doc = (document_data or {}).get("dropped")
    if isinstance(doc, list) and len(doc) == stated:
        return list(doc), ""
    recomputed = list(recomputed or ())
    if not recomputed:
        return None, f"the clause states {stated} number(s) and the reassessment found none"
    if len(recomputed) != stated:
        return (
            None,
            f"the clause states {stated} number(s), the reassessment found {len(recomputed)}",
        )
    return recomputed, ""
