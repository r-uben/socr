"""#1145: the per-page verdict -- why a page is not CHECKED, and the marks that say so.

One ``PageVerdict`` per page, built once at the ``_select_and_finalize_page`` seam, after
every guard has had its say. **CHECKED means no non-PASS clause, which means no mark.** A
page that is not CHECKED carries one canonical line per uncovered clause, as the first
rendered block of its fragment.

Why the clauses are not derived from ``failure_mode``
----------------------------------------------------
Measured on corpus run 23117187: 322 WARNING pages carry ``failure_mode=none``,
``audit_passed=true``, ``judge_outcome=page_judge_completed``, ``judge_reason=faithful``
and ``disposition.primary_reason=accepted_output``. Nothing in the mode or the disposition
names the check that failed. 261 of them were demoted by ``_apply_chart_region_guard``,
which is *status-only* and deliberately leaves the mode alone; 30 by native glyph damage
on a winner that was already WARNING; 34 by nothing with a serialized flag at all.

So the clauses are read from the SAME per-page flags the guards read, never from the mode
the guards chose not to set. Where even those are absent, ``_fallback_clause`` fires, so a
page cannot reach the reader unmarked merely because socr failed to name its own reason.

Two deliberate differences from the guards
-----------------------------------------
1. A status-only guard returns early when the page is already WARNING for some other
   reason, so its flag goes unrecorded. ``derive_clauses`` reads the flag regardless: the
   check still did not pass, and the reader is owed both reasons, not the first one. This
   does NOT extend to a signal a ruling made report-only on measured grounds -- see the
   note where ``_native_glyph_clause`` used to be.
2. Slice 1 emits clauses only for pages already WARNING or ERROR, so CHECKED pages stay
   byte-identical. The SUCCESS-demoting classes (unverified formula readings, untranscribed
   chart values, the escalated never-judged winner) are slice 3 and enter through
   ``silent_success_clauses``, which is empty here on purpose.
"""


# This file is the compatibility surface of the W3-03 split: imports that look unused here
# are re-exports that callers and tests still reach as socr.core.verdict.<name>.
# ruff: noqa: F401

from __future__ import annotations

import logging
import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, replace
from typing import Any

from socr.core.audit_kinds import QWEN3VL_TABLE_HEADER_UNVERIFIED_KIND
from socr.core.layer_checks import (
    _COSMETIC_LAYER_FLAGS,
    _DAMAGED_LAYER_FLAGS,
    _HTML_COMMENT_RE,
    _IMAGE_LINK_RE,
    _PAGE_HEADER_RE,
    _SOCR_QUOTE_OPENINGS,
    CONTROL_BYTES_PASS_REASON,
    CONTROL_BYTES_RAW_REASON,
    CONTROL_BYTES_REASON,
    DAMAGED_LAYER_AGREES_REASON,
    DAMAGED_LAYER_PREFIX,
    DROPS_LAYER_NOT_USABLE_REASON,
    DROPS_NO_REFERENCE_REASON,
    DROPS_PASS_REASON,
    DROPS_TABLE_WITHHELD_REASON,
    FAILED_MARKER_REASON,
    LAYER_CHECK_MODES,
    LAYER_DEPENDENT_ENGINES,
    NO_NUMBER_LAYER_HAS_SOME_REASON,
    NO_NUMBER_ON_PAGE_REASON,
    NO_NUMBER_REASON,
    NO_OWN_TEXT_REASON,
    NO_PROVIDER_LADDER_REASON,
    NO_TEXT_REASON,
    NOT_A_MODEL_READING_REASON,
    NUMBER_CHECK_MODES,
    NUMBERS_PASS_REASON,
    PRIOR_OCR_AGREEMENT_EVENT_DETAIL,
    PRIOR_OCR_AGREEMENT_KIND,
    PRIOR_OCR_LAYER_NOT_EVIDENCE_REASON,
    PRIOR_OCR_MODEL_REASON,
    PRIOR_OCR_NATIVE_REASON,
    PRIOR_OCR_NO_LAYER_REASON,
    PRIOR_OCR_PASS_REASON,
    SECOND_READER_MODES,
    SHAPE_REFUSED_LAYER_AGREES_REASON,
    SHAPE_REFUSED_LAYER_PREFIX,
    TEXT_DEPENDENT_CHECKS,
    TEXT_LAYER_DROPS_MODES,
    TEXT_LAYER_DROPS_REASON,
    TEXT_LAYER_NUMBERS_MODES,
    TEXT_LAYER_WORDS_DAMAGED_REASON,
    TEXT_LAYER_WORDS_MODES,
    TEXT_LAYER_WORDS_REASON,
    WORDS_LAYER_NOT_EVIDENCE_REASON,
    WORDS_NO_LAYER_REASON,
    WORDS_NO_REFERENCE_REASON,
    WORDS_NONE_OWED_REASON,
    WORDS_PASS_COUNTED_REASON,
    WORDS_PASS_REASON,
    WORDS_TABLE_WITHHELD_REASON,
    _clean_short_layer_is_evidence,
    _digit_characters,
    _dropped_numbers_outcome,
    _flag,
    _ink_is_accounted_for,
    _is_model_reading,
    _layer_is_damaged,
    _layer_is_shape_refused,
    _missing_words_outcome,
    _name_words,
    _not_a_reading,
    _page_prints_no_number,
    _prior_ocr_layer_clause,
    _prior_ocr_layer_outcome,
    _reading_adds_nothing,
    _reading_matches_layer_exactly,
    _recorded_control_bytes_clause,
    _same_digits_and_short_tokens,
    _stripped_footnote_words,
    _table_withheld_by_socr,
    _word_layer_is_damaged,
    _words_clause,
    _words_owed,
    control_bytes_clause,
    control_bytes_outcome,
    drops_count_from_reason,
    engine_is_model_reading,
    model_reading_engines,
    output_ships_native_numeric_layer,
    page_dropped_numbers,
    page_missing_words,
    prior_ocr_layer_agreement,
    reading_numbers_text,
    text_layer_drops_clause,
    text_layer_drops_outcome,
    text_layer_numbers_clause,
    text_layer_numbers_outcome,
    text_layer_words_outcome,
)
from socr.core.marks import (
    FAMILY_COVERAGE,
    SCOPE_PAGE,
    Check,
    CheckResult,
    families_of,
    line_is_mark,
    page_failed_coverage,
    page_unchecked_clause_mark,
    parse_canonical_mark,
    region_scope,
)
from socr.core.native_numeric_defects import has_unresolved_native_numeric_defect
from socr.core.structure_selection import missing_strikethrough_redline_suspect
from socr.core.page_predicates import (
    _UNACCEPTED_OUTPUT_MARK_EXCLUDED_PROVENANCES,
    _base_engine_name,
    _is_prose_recovery_body,
    _positive_judge_refusal_evidence,
    engine_ships_native_text,
    is_page_failed_marker,
    native_math_damage_ships,
    prior_ocr_layer_found,
    retained_prior_ocr_layer,
)
from socr.core.pass_trace import (
    _CLAUSE_TRACE_RESULT,
    _ROW_BINDING_RESULTS,
    CHECKED_TEXT_CHANGED_REASON,
    PASS_TRACE_SLOTS,
    PASS_WITHOUT_DIGEST_REASON,
    PRIOR_OCR_AGREEMENT_REASON,
    REFINALIZED_CLAUSE_REMOVED_REASON,
    REFINALIZED_TEXT_CHANGED_REASON,
    RESUMED_WITHOUT_TRACE_REASON,
    ROW_BINDING_CHECK,
    ROW_BINDING_FAIL_REASON,
    ROW_BINDING_NATIVE_REASON,
    ROW_BINDING_NO_TABLE_REASON,
    ROW_BINDING_NOT_RUN_REASON,
    ROW_BINDING_OFF_TABLE_REASON,
    ROW_BINDING_PASS_REASON,
    ROW_BINDING_UNKNOWN_REASON,
    SCOPE_TABLE_ROWS,
    CheckOutcome,
    PageVerdict,
    TraceEntry,
    TraceResult,
    VerdictClause,
    _check_name,
    _found,
    _not_applicable,
    _not_run,
    _passed,
    entry_from_clause,
    independent_page_evidence,
    page_text_digest,
    reconcile_pass_trace,
    row_binding_record_entries,
    stamp_text_digest,
    table_block_digest,
    table_block_digests,
    verify_pass_digests,
    write_reconciled_trace,
)
from socr.core.refinalize_parity import (
    _SILENT_SUCCESS_ORDER,
    CONTROL_BYTES_EVENT_DETAIL,
    CONTROL_BYTES_KIND,
    CONTROL_BYTES_NOTE_PREFIX,
    EVENT_KINDS_AFTER_NUMBERS_DROPPED,
    FINAL_BODY_EVENT_SITE,
    HIDDEN_FOOTNOTE_EVENT_DETAIL,
    HIDDEN_FOOTNOTE_KIND,
    INVALID_FINAL_EMISSION_NOTE_PREFIX,
    NUMBERS_DISAGREE_EVENT_DETAIL,
    NUMBERS_DISAGREE_KIND,
    NUMBERS_DROPPED_EVENT_DETAIL,
    NUMBERS_DROPPED_KIND,
    NUMBERS_DROPPED_NOTE_PREFIX,
    WORDS_MISSING_EVENT_DETAIL,
    WORDS_MISSING_KIND,
    WORDS_MISSING_NOTE_PREFIX,
    _drops_clause_count,
    control_bytes_cli_line,
    control_bytes_note,
    event_follows_numbers_disagree,
    event_follows_numbers_dropped,
    event_follows_words_missing,
    in_fresh_run_order,
    numbers_disagree_note,
    numbers_dropped_cli_line,
    numbers_dropped_event_data,
    numbers_dropped_note,
    pages_not_success_note,
    persisted_dropped_numbers,
    published_audit_passed,
    resolve_dropped,
    words_missing_cli_line,
    words_missing_event_data,
    words_missing_note,
)
from socr.core.result import FailureMode, PageOutput, PageStatus

logger = logging.getLogger(__name__)


#: The engine label the crop-backed corrupt-math region lane stamps on its attempt
#: (``pipeline/orchestrator.py``), and the exact token
#: ``_select_page_output_tagged``'s ``CORRUPT_MATH_HYBRID`` branch tests before it
#: demotes the page (``manifest.py``). It is the one field that distinguishes
#: that branch's ``AUDIT_FAILED`` from every other page carrying the same mode.
ENGINE_NATIVE_MATH = "native+math"

#: The deterministic native-table verifier's record that it reached EXACT_PASS on this
#: page: row counts matched and every paired row's numeric multiset was clean, so
#: ``pipeline/agentic.py`` accepted the page at ``confidence=1.0`` with NO judge call.
NATIVE_TABLE_EXACT_PASS_KIND = "native_table_verifier_exact_pass"

#: The accepting decision's own reason on that path (``pipeline/agentic.py``), which
#: survives onto the shipped output as ``judge_reason`` and is the exact string the
#: acceptance meter reads (``benchmark/acceptance.py``: ``TABLE_ONLY_JUDGE_REASON_PREFIX``
#: plus ``audit_passed``). Required IN ADDITION to the event, and that is Fable's finding
#: on the diagnosis: the event is emitted BEFORE ``_apply_structural_gate``, which on a
#: header-attribution abstain delegates to the inner judge (#245) -- so a page can carry
#: the event and still ship on a model-JUDGED attempt. Keying on the event alone would
#: mark such a page with a reason that is false of it.
EXACT_PASS_ACCEPT_REASON = "native_table_verifier: EXACT_PASS"

#: One sentence, stating what was compared and what was not. It deliberately never says
#: the table was verified: the check is a per-row numeric MULTISET
#: (``tables/native_verifier.py``: ``Counter`` equality), so it is blind to which column a
#: value sits in and to which label a row carries -- measured on a synthetic page, where a
#: within-row column swap and a row-label swap both still reach EXACT_PASS.
EXACT_PASS_UNJUDGED_REASON = (
    "no judge saw this page; only the numbers within each table row were compared, "
    "not their columns or row labels, and nothing outside the table"
)

#: #1251 (C3): the reason of the ``page_judge=UNKNOWN`` clause on a model reading the page judge
#: accepted and nothing independent confirmed. Worded by what is MISSING, never by who judged:
#: on an escalated page a cloud engine read and the local model judged, so "approved by the model
#: that produced it" would be false there. Also the key that tells this clause from #1181's
#: (``EXACT_PASS_UNJUDGED_REASON``): same check, different resolvability.
JUDGE_ONLY_REASON = (
    "no independent check confirmed this reading: neither the words nor the numbers of the "
    "page were compared with the page's own text layer; verify it against the page image "
    "before citing"
)

#: #1346 (owner ruling 2026-11-16): the reason of the ``reading_dispute=UNKNOWN`` clause on a page
#: whose shipped reading came from a paid reader called after the image check disputed an
#: earlier reader's table. UNKNOWN, not FAIL: nothing was refuted about the shipped reading.
PAID_AFTER_DISPUTE_REASON = (
    "an earlier reading of this page's table was disputed by the image check; this reading "
    "was taken from a paid reader afterwards, so which reading is right was not independently "
    "confirmed"
)

#: #1359: appended to the reason above when the earlier reading showed a table that the paid
#: reading does not contain and the floor was lifted over it.
PAID_OMITS_TABLE_SUFFIX = (
    "; the earlier reading showed a table that this reading does not contain; every number of "
    "that table appears in this reading, but counts and positions were not checked"
)

#: #1513: reason for ``FailureMode.REDLINE_UNVERIFIED`` / ``Check.REDLINE_UNVERIFIED``.
REDLINE_UNVERIFIED_REASON = (
    "this page's native text layer has vector strikethrough redlines and the model "
    "reading does not encode strikethrough markup"
)

_MODE_CLAUSES: dict[FailureMode, tuple[Check, CheckResult, str]] = {
    FailureMode.NATIVE_GARBLED_MATH: (
        Check.NATIVE_GLYPHS,
        CheckResult.FAIL,
        "the native text layer garbled this page's mathematics and no reading replaced it",
    ),
    FailureMode.NATIVE_PROSE_LAYOUT_CORRUPT: (
        Check.NATIVE_COVERAGE,
        CheckResult.FAIL,
        "the native text layer has interleaved columns or struck-through redlines and no "
        "reading replaced it",
    ),
    FailureMode.REDLINE_UNVERIFIED: (
        Check.REDLINE_UNVERIFIED,
        CheckResult.FAIL,
        REDLINE_UNVERIFIED_REASON,
    ),
    FailureMode.NATIVE_MINUS_AS_DIGIT: (
        Check.NATIVE_GLYPHS,
        CheckResult.FAIL,
        "a minus sign or control byte in the native text makes a negative value unreliable",
    ),
    FailureMode.FIGURE_WORDS_UNREAD: (
        Check.FIGURE_TEXT,
        CheckResult.UNKNOWN,
        "a figure crop on this page contains words no reader transcribed",
    ),
    FailureMode.TABLE_NOT_RECONSTRUCTED: (
        Check.TABLE_STRUCTURE,
        CheckResult.FAIL,
        "a table on this page was flattened to prose and its grid was not reconstructed",
    ),
    FailureMode.MODEL_OUTPUT_FLAGGED: (
        Check.NATIVE_TABLE_VERIFIER,
        CheckResult.FAIL,
        "no table-ladder rung accepted this page's table and the model reading still ships",
    ),
    FailureMode.NATIVE_TABLE_STRUCTURE_FAILED: (
        Check.TABLE_STRUCTURE,
        CheckResult.FAIL,
        "this page's native table structure could not be read",
    ),
    FailureMode.TABLE_EMISSION_INVALID: (
        Check.TABLE_STRUCTURE,
        CheckResult.FAIL,
        "a table on this page cannot be represented faithfully and was withheld",
    ),
    FailureMode.NATIVE_INVISIBLE_TEXT_SCAN: (
        Check.NATIVE_COVERAGE,
        CheckResult.UNKNOWN,
        "what ships is a scan's invisible baked-in OCR layer, which socr did not verify",
    ),
    FailureMode.INVISIBLE_SCAN_UNREAD: (
        Check.NATIVE_COVERAGE,
        CheckResult.FAIL,
        "this scan's invisible OCR layer is unusable and no model reading was accepted",
    ),
    FailureMode.NATIVE_TEXT_SHREDDED: (
        Check.NATIVE_COVERAGE,
        CheckResult.FAIL,
        "this page's rotated native text extracted as one glyph per line, not as a reading",
    ),
    FailureMode.TEXT_INK_UNREAD: (
        Check.NATIVE_COVERAGE,
        CheckResult.FAIL,
        "text-like ink on this page has no visible text layer over it",
    ),
    FailureMode.TEXT_COVERAGE_UNKNOWN: (
        Check.NATIVE_COVERAGE,
        CheckResult.UNKNOWN,
        "the text-coverage check on this page could not run or could not decide",
    ),
    FailureMode.PAGE_NOT_PROCESSED_AFTER_HALT: (
        Check.PAGE_PROCESSED,
        CheckResult.UNKNOWN,
        "the page loop halted before reaching this page, so no per-page pass ran on it",
    ),
    FailureMode.TABLE_REJECTED: (
        Check.SOURCE_EVIDENCE,
        CheckResult.FAIL,
        "both table-ladder rungs looked at this page's table and refused it",
    ),
    FailureMode.TABLE_UNVERIFIED: (
        Check.SOURCE_EVIDENCE,
        CheckResult.UNKNOWN,
        "the table ladder ran out of witnesses on this page without reaching a verdict",
    ),
    #: #1203. UNKNOWN, not FAIL: nothing refused this table. It is withheld because
    #: nothing available on this host compares its cells against a second reading, and
    #: the model's reading is retained in the sidecar for #1208 to release.
    FailureMode.TABLE_WITHHELD_UNCONFIRMED: (
        Check.SOURCE_EVIDENCE,
        CheckResult.UNKNOWN,
        "this page's table is withheld until an independent reader confirms its cells",
    ),
    #: #1270. FAIL: a second reader DID read this page's pixels and its numbers disagree
    #: with the table. The wording must not say which reader is wrong: the witness is a
    #: classical OCR engine and misreads dense tables, so this is not a finding against the
    #: model (it was labelled ``hallucination`` until #1270, 85 of 90 pages).
    FailureMode.WITNESS_DISAGREES: (
        Check.SOURCE_EVIDENCE,
        CheckResult.FAIL,
        "a second reader of this page's image disagrees with its table numbers; "
        "which reader is wrong is not decided",
    ),
    #: #1270. UNKNOWN: the second reader could not examine this table, so nothing was
    #: contradicted and nothing was confirmed.
    FailureMode.TABLE_UNVERIFIED_WITNESS: (
        Check.SOURCE_EVIDENCE,
        CheckResult.UNKNOWN,
        "a second reader of this page's image could not examine its table, so the "
        "table's numbers are unchecked",
    ),
    FailureMode.MODEL_TABLE_OVER_FAILED_FLOOR: (
        Check.NATIVE_TABLE_VERIFIER,
        CheckResult.FAIL,
        "a model table ships here over a native floor that failed verification",
    ),
    FailureMode.STRUCTURE_CLASS_LADDER_EXHAUSTED: (
        Check.NATIVE_TABLE_VERIFIER,
        CheckResult.FAIL,
        "every rung of the table ladder was exhausted without accepting this page's grid",
    ),
    #: #1145 slice 3. The row that makes the demotion idempotent: on the first pass the
    #: clause comes from the lane's attach EVENT, and from here on every later pass, which
    #: is what ``_rewrite_all_fragments`` does to every page at assemble. Same check, same
    #: result, same reason -- so the verdict a re-finalized page publishes is the verdict
    #: it already had.
    #: #1145 slice 3 (chart). Same purpose as the equation row below: the clause comes from
    #: the lane's event on the first pass and from here on every later one.
    FailureMode.VISUAL_VALUES_UNTRANSCRIBED: (
        Check.FIGURE_TEXT,
        CheckResult.UNKNOWN,
        "this page's chart ships as an image and the labels and values drawn in it were "
        "never transcribed -- read them off the image before citing",
    ),
    #: #1187 is deliberately ABSENT from this map, and that is the fix rather than an
    #: omission. These rows exist for a lane whose per-page state does not survive a resume,
    #: so the clause must be rebuilt from the mode. This lane's state DOES survive
    #: (``unshipped_figure_unlocated`` is a persisted sidecar key, restored by the resume
    #: path), so ``_unshipped_figure_clauses`` re-derives the real clause on every pass. A row
    #: here would be a SECOND, page-scoped clause about the same fact -- which is what the
    #: shared ``VISUAL_VALUES_UNTRANSCRIBED`` row produced on the second pass, saying the
    #: page's chart ships as an image on a page that shipped none (Argon P0-3, reproduced).
    #: #1181. Same purpose as the two rows above: the clause comes from the EXACT_PASS
    #: audit event on the first pass and from here on every later one, so a re-finalized
    #: page publishes the verdict it already had. The wording must not imply the table was
    #: verified -- see ``_exact_pass_unjudged_clause``.
    FailureMode.MODEL_OUTPUT_UNJUDGED: (
        Check.PAGE_JUDGE,
        CheckResult.UNKNOWN,
        EXACT_PASS_UNJUDGED_REASON,
    ),
    #: #1251 (C3): same purpose as the row above, for the judge-approved model reading that no
    #: independent check confirmed.
    FailureMode.READING_UNCORROBORATED: (
        Check.PAGE_JUDGE,
        CheckResult.UNKNOWN,
        JUDGE_ONLY_REASON,
    ),
    #: #1346: same purpose as the rows above, for the paid reading taken after a dispute.
    FailureMode.PAID_READING_AFTER_DISPUTE: (
        Check.READING_DISPUTE,
        CheckResult.UNKNOWN,
        PAID_AFTER_DISPUTE_REASON,
    ),
    FailureMode.EQUATION_FIDELITY_UNVERIFIED: (
        Check.EQUATION_FIDELITY,
        CheckResult.UNKNOWN,
        "an equation reading was attached from a crop and its mathematics was never "
        "verified against the page -- only its LaTeX syntax was checked",
    ),
    FailureMode.HEADER_BINDING_UNVERIFIED: (
        Check.TABLE_LABEL,
        CheckResult.UNKNOWN,
        "socr could not confirm which column a header on this page binds to",
    ),
    FailureMode.ROW_SHAPE_NOT_RECONCILABLE_TEXT_TABLE: (
        Check.TABLE_STRUCTURE,
        CheckResult.FAIL,
        "this page's text-table rows could not be reconciled to one grid shape",
    ),
    FailureMode.JUDGE_TIMEOUT_LADDER_ACCEPTED: (
        Check.PAGE_JUDGE,
        CheckResult.UNKNOWN,
        "the page-level judge never returned a verdict; only this page's tables were checked",
    ),
    FailureMode.PAGE_JUDGE_TIMEOUT: (
        Check.PAGE_JUDGE,
        CheckResult.UNKNOWN,
        "the page judge did not finish, so the bytes that ship were never accepted",
    ),
    FailureMode.PAGE_JUDGE_EXCEPTION: (
        Check.PAGE_JUDGE,
        CheckResult.UNKNOWN,
        "the page judge crashed, so the bytes that ship were never accepted",
    ),
    FailureMode.NATIVE_UNTRUSTED_JUDGE_TIMEOUT: (
        Check.PAGE_JUDGE,
        CheckResult.UNKNOWN,
        "the page judge timed out on the model read, and the native text is not trusted",
    ),
    FailureMode.UNREADABLE_INPUT: (
        Check.UNREADABLE_INPUT,
        CheckResult.FAIL,
        "no page of this document could be loaded",
    ),
    #: #1156: without this row the demoted page carried a second, bogus banner saying
    #: ``unknown=UNKNOWN`` beside the clause that already named the reason.
    FailureMode.PRIOR_OCR_LAYER_UNVERIFIED: (
        Check.PRIOR_OCR_LAYER,
        CheckResult.UNKNOWN,
        PRIOR_OCR_NATIVE_REASON,
    ),
}


def _chart_region_clause(p: Any) -> VerdictClause | None:
    """``_apply_chart_region_guard``'s own flags (manifest.py:4467).

    261 of the 322 ``failure_mode=none`` WARNING pages on run 23117187 are this one guard.
    It is status-only by design, so the mode says nothing and these flags are the record.
    """
    if _flag(p, "chart_region_render_failed"):
        reason = "a chart region on this page could not be rendered"
    elif _flag(p, "chart_region_placement_unresolved"):
        reason = "a chart region on this page sits at a position socr could not establish"
    elif _flag(p, "chart_region_inventory_failed"):
        reason = "socr could not inventory this page's chart regions"
    else:
        return None
    return VerdictClause(Check.CHART_REGION, CheckResult.FAIL, SCOPE_PAGE, reason)


#: The only checks the chart floor may state about a page. ``chart_region`` per region,
#: and ``native_coverage`` for text of the page that did not ship. Anything else from that
#: attribute is a bug at the writer, so it is dropped and logged rather than published.
_CHART_FLOOR_CHECKS: frozenset = frozenset({Check.CHART_REGION, Check.NATIVE_COVERAGE})


def _chart_floor_clauses(p: Any) -> list[VerdictClause]:
    """#1155: every outcome the chart floor RECORDED on this page.

    Separate from ``_chart_region_clause`` above, and deliberately: that one reads
    ``_apply_chart_region_guard``'s page-level flags and says one page-scoped thing. These
    are per REGION, and they come from the region results themselves
    (``figures.chart_witness.region_clause_records``) -- the same records the page's own
    lines are rendered from, so the line and the clause cannot disagree.

    Why it is needed: the first version of that lane wrote a mark per region into the page
    and recorded nothing, so all 12 finalized verdicts carried ZERO ``chart_region``
    clauses while the Markdown showed one per region. Both reviewers found it, and both
    said the same thing -- a rendered mark string is not the machine-readable evidence.

    Round 4 (Astra P2) widened it from the per-region records to EVERY record the lane
    writes, because the page-scoped ``native_coverage=FAIL`` line -- the withheld prose
    runs, and the reading-order refusal -- had exactly the same gap: the page said it in
    Markdown and its terminal JSON carried no such clause. The withheld-runs line fires on
    all 12 real Fed pages where the refusal fires on none, so recording only the one a
    reviewer named would have left the commoner case unrecorded.

    Reachability is POSITIVE, not a flag over a class: the attribute exists only on a page
    whose bare whole-page marker was actually replaced by a chart body. A page that never
    reached that branch has nothing here and derives exactly what it derived before, which
    is why this cannot move the meter for the lanes that share this module. A record whose
    check is not one this lane may state is ignored rather than trusted: the attribute is
    written by one caller, and a clause saying otherwise would be a bug there, not a fact
    about this page.
    """
    records = getattr(p, "chart_floor_clauses", None)
    # A LIST or TUPLE, positively: ``p`` is a stand-in object in much of the suite, and a
    # bare ``Mock`` hands back another ``Mock`` for any attribute. Iterating that would
    # raise inside the verdict seam for every page in those tests, and a ``MagicMock``
    # would iterate as EMPTY and read as "no clauses" -- which is the vacuous shape this
    # repo keeps finding. Neither is a record.
    if not isinstance(records, (list, tuple)):
        return []
    clauses: list[VerdictClause] = []
    for record in records:
        if not isinstance(record, dict):
            continue
        try:
            clause = VerdictClause.from_dict(record)
        except Exception:
            logger.warning("#1155: unreadable chart-floor region record %r", record)
            continue
        if clause.check not in _CHART_FLOOR_CHECKS:
            logger.warning("#1155: chart-floor record states a check it may not: %r", record)
            continue
        if clause.check is Check.CHART_REGION and clause.scope == SCOPE_PAGE:
            # A chart_region clause must name WHICH region: a page-scoped one would
            # impugn every region, including the ones this lane did represent.
            logger.warning("#1155: chart-floor region record with no region: %r", record)
            continue
        clauses.append(clause)
    return clauses


def _table_label_clause(output: PageOutput) -> VerdictClause | None:
    """``_apply_label_unverified_guard``'s field (manifest.py:4212), #659.

    NOT serialized on the sidecar, which is why a resumed page must take its PUBLISHED
    verdict rather than a recomputed one -- see ``manifest`` and the resume gate.
    """
    if not getattr(output, "table_label_unverified", False):
        return None
    return VerdictClause(
        Check.TABLE_LABEL,
        CheckResult.UNKNOWN,
        SCOPE_PAGE,
        "a table label on this page could not be confirmed against the page",
    )


def _qwen3vl_distrust_active(event_kinds: frozenset[str], page_events: Any = ()) -> bool:
    """Whether the qwen3vl header distrust is ACTIVE on this page's history.

    From *ordered* page events when given: the distrust kind activates it, and a later
    whole-page unanimous ``TABLE_TWO_READER_VERIFIED`` event (no dissenting readers, no
    table scope -- the same whole-page scope :func:`tables_trust.is_active_table_resolver`
    resolves) deactivates it. A dissenting or table-scoped verified event does not.
    From the bare kind SET, order is unknowable, so mere presence counts: that is the
    fallback for callers that carry no ordered history.
    """
    if not page_events:
        return QWEN3VL_TABLE_HEADER_UNVERIFIED_KIND in event_kinds
    from socr.core.tables_trust import (
        TABLE_TWO_READER_VERIFIED_KIND,
        is_active_table_resolver,
    )

    active = False
    for ev in page_events:
        kind = getattr(ev, "kind", "") if not isinstance(ev, dict) else (ev.get("kind") or "")
        if kind == QWEN3VL_TABLE_HEADER_UNVERIFIED_KIND:
            active = True
        elif (
            kind == TABLE_TWO_READER_VERIFIED_KIND
            and active
            and is_active_table_resolver(_as_event(ev))[0]
        ):
            active = False
    return active


def _as_event(ev: Any) -> Any:
    """An audit-event object from a dict, so :func:`is_active_table_resolver` reads it."""
    if isinstance(ev, dict):
        from socr.core.audit_log import AuditEvent

        return AuditEvent(
            page_num=int(ev.get("page_num") or 0),
            kind=str(ev.get("kind") or ""),
            data=dict(ev.get("data") or {}),
        )
    return ev


def _qwen3vl_table_header_clauses(
    output: PageOutput, event_kinds: frozenset[str], page_events: Any = ()
) -> tuple[VerdictClause, ...]:
    """GH-1500: table-scoped clauses for unverified standalone ``qwen3vl`` tables."""
    if not _qwen3vl_distrust_active(event_kinds, page_events):
        return ()
    text = output.text or ""
    if not text.strip() or is_page_failed_marker(text):
        return ()
    from socr.core.finalization import qwen3vl_table_count

    table_count = qwen3vl_table_count(text)
    if not table_count:
        return ()
    return tuple(
        VerdictClause(
            Check.TABLE_STRUCTURE,
            CheckResult.UNKNOWN,
            region_scope("table", idx),
            "standalone qwen3vl table output has unverified column/header alignment; "
            "verify against the page image before citing",
        )
        for idx in range(1, table_count + 1)
    )


def _scanned_figure_clause(p: Any) -> VerdictClause | None:
    if not _flag(p, "scanned_figure_render_failed"):
        return None
    return VerdictClause(
        Check.FIGURE_TEXT,
        CheckResult.UNKNOWN,
        SCOPE_PAGE,
        "this scanned page names a figure whose image could not be rendered",
    )


def _unshipped_figure_clauses(p: Any) -> list[VerdictClause]:
    """#1187: one clause per figure this page NAMES and socr could neither show nor locate.

    Status-INDEPENDENT (it lives in ``silent_success_clauses``) because the pages it is for
    ship SUCCESS: on run 23319732 all 3,082 model-read pages count CHECKED while 142 of them
    name a figure they do not show, 39 of which this lane cannot give a picture. A clause that
    only fired on an already-demoted page would be blind to exactly that population.

    Records in, clauses out. The orchestrator writes the captions; the lane's own module
    renders them into clause records, and ``_apply_verdict_marks`` renders the page's lines
    from those -- one source, so the line and the record cannot disagree (#1155's lesson).

    ``isinstance`` rather than truthiness: ``p`` is a stand-in object in much of the suite,
    and a bare ``Mock`` hands back another ``Mock`` for any attribute, which would iterate
    as a non-empty sequence of ``Mock``s here -- while a ``MagicMock`` iterates as EMPTY and
    reads as "no clauses", the vacuous shape this repo keeps finding.
    """
    captions = getattr(p, "unshipped_figure_unlocated", None)
    if not isinstance(captions, (list, tuple)) or not captions:
        return []
    from socr.figures.unshipped_figures import clause_records

    page_num = int(getattr(p, "page_num", 0) or 0)
    kind = getattr(p, "unshipped_figure_kind", "")
    clauses: list[VerdictClause] = []
    for record in clause_records(
        page_num, tuple(str(c) for c in captions), str(kind) if isinstance(kind, str) else ""
    ):
        try:
            clauses.append(VerdictClause.from_dict(record))
        except Exception:
            logger.warning("#1187: unreadable unshipped-figure record %r", record)
    return clauses


#: #1270 class 1: the mark of a page whose private-use codepoints are bullet or dingbat glyphs
#: (``private_use_bullets_only``: the scan found none in a maths-font span). It states only the
#: glyphs; it makes no claim about maths fonts or about what else was checked.
BULLET_GLYPHS_REASON = "private-use bullet or dingbat glyphs in this page's native text layer"


def _native_glyph_clause(
    p: Any, output: PageOutput, provenance: Any = None
) -> VerdictClause | None:
    """``native_glyphs=FAIL`` from the PUA class -- and NOT from the math-font class.

    The two signals are routinely confused and only one belongs here. An earlier draft of
    this file removed the clause entirely, citing #140's report-only ruling and its 36.1%
    trigger rate (``docs/log/2026-09-02_p4m-trigger-rates.md``). That ruling is about
    ``has_math_font_typesetting``: 36.1% of the free lane, with an ~8% slice the region
    locator can never clear, which is why ``_apply_math_font_unrecovered_guard`` only
    appends a note. This clause reads ``has_unmapped_math_glyphs``, the PUA class, measured
    in the same document at **2.4%** -- positively damaged glyphs in the shipped text, which
    ``_apply_unresolved_math_guard`` already demotes on its own account. Removing it cost
    the 30 pages measured on run 23117187 a true reason and gave them
    ``unknown=UNKNOWN`` ("socr did not record which check failed") instead, which is worse
    for the reader and is not what the design says.

    ``FAIL``, not ``UNKNOWN`` (Argon's finding 3): the glyph check RAN and found damage in
    the bytes that ship, exactly as ``NATIVE_GARBLED_MATH`` did. ``UNKNOWN`` would tell the
    reader the check never decided.

    Only reached on a page that is already WARNING or ERROR: ``derive_clauses`` returns
    before this for a SUCCESS page, so the clause can never demote one.
    """
    if not _flag(p, "has_unmapped_math_glyphs"):
        return None

    if not native_math_damage_ships(output, provenance):
        # The accounting describes the NATIVE text. When a model reading replaced it, the
        # page owes that damage nothing: it takes the shipping reading's own status. Reusing
        # #1005's predicate rather than restating it -- the guard this clause mirrors
        # (``_apply_unresolved_math_guard``) gates on the same call, and it is not a
        # one-liner: an unknown ending and every ending that may carry native bytes answer
        # True, and a MODEL body that still carries private-use codepoints answers True too,
        # so it errs toward keeping the warning. Measured: 7 corpus pages with a qwen winner
        # were being told their mathematics is unrecovered PUA while a model reading ships.
        return None
    if _flag(p, "private_use_bullets_only"):
        # #1270 class 1: the scan found no private-use codepoint in a maths-font span, so the
        # claim "unrecovered mathematics" is not established. Same check, result and scope as
        # for any other private-use page (the page keeps its status): only the words change.
        return VerdictClause(
            Check.NATIVE_GLYPHS, CheckResult.FAIL, SCOPE_PAGE, BULLET_GLYPHS_REASON
        )
    return VerdictClause(
        Check.NATIVE_GLYPHS,
        CheckResult.FAIL,
        SCOPE_PAGE,
        "private-use codepoints in this page's native text layer are unrecovered mathematics",
    )


def _judge_refusal_clause(output: PageOutput, provenance: Any = None) -> VerdictClause | None:
    """``page_judge=FAIL``, from the ONE predicate that decides a judge refusal.

    ``_positive_judge_refusal_evidence`` is CALLED, never restated. It is subtler than it
    looks -- ``judge_accepted is True`` vetoes a stale ``rejection_class`` (#1129) -- and a
    second copy of that rule here would drift from it and lose exactly that nuance.

    This is also why ``AUDIT_FAILED`` is NOT a ``page_judge`` row in ``_MODE_CLAUSES``.
    That mode is a catch-all: ``_select_page_output_tagged``'s corrupt-math branch stamps
    it with no judge involved at all, so reading it as a refusal told the reader the page
    judge rejected bytes it had never seen. Measured on the P6 corpus, page 11
    (``hybrid_clean``): ``audit_passed=False``, ``rejection_class=""``, no
    ``judge_accepted``, no ``judge_outcome`` -- no refusal, and #1129's own banner stays
    silent on it for that reason.
    """

    if not _positive_judge_refusal_evidence(output):
        return None
    if provenance in _UNACCEPTED_OUTPUT_MARK_EXCLUDED_PROVENANCES:
        # ``FAIL`` would be a FALSE statement here, and this is why the clause needs the
        # ending and not only the output. These endings REBUILD the shipped body -- the
        # #649/#652 prose recovery ships the page's own text layer -- and then copy the
        # refused MODEL attempt's ``judge_accepted`` / ``rejection_class`` onto it
        # (``manifest.py``, the prose-recovery branch). So the refusal evidence is
        # real, but it is about bytes that did not ship. #1142 skips its banner on exactly
        # this set for exactly this reason; the clause had no provenance input and so wrote
        # "the page judge did not accept the bytes that ship" above both recovery banners.
        #
        # UNKNOWN rather than silence, because something true is left to say: no judge ever
        # looked at what shipped. That is the state the reader needs, and it is the same
        # distinction ``FAIL`` versus ``UNKNOWN`` carries everywhere else in this module --
        # the check decided against the page, or the check never decided.
        return VerdictClause(
            Check.PAGE_JUDGE,
            CheckResult.UNKNOWN,
            SCOPE_PAGE,
            "the bytes that ship were rebuilt after the judge ran and were never judged",
        )
    return VerdictClause(
        Check.PAGE_JUDGE,
        CheckResult.FAIL,
        SCOPE_PAGE,
        "the page judge did not accept the bytes that ship",
    )


def _corrupt_math_hybrid_clause(output: PageOutput) -> VerdictClause | None:
    """``equation_fidelity=FAIL`` for the corrupt-math hybrid winner.

    The ``CORRUPT_MATH_HYBRID`` ending ships native text with spliced region readings and
    demotes to ``AUDIT_FAILED`` when the attempt carried no mode of its own. What failed
    is the mathematics, not the page judge: a LaTeX candidate passed a syntax gate, which
    is not a proof that it says what the crop says (#165's own wording). 1,118 pages of
    run 23117187 are this class -- the largest single clause in the design table -- so
    naming it ``page_judge`` would mislabel the biggest group.
    """
    if output.failure_mode is not FailureMode.AUDIT_FAILED:
        return None
    if (getattr(output, "engine", "") or "") != ENGINE_NATIVE_MATH:
        return None
    return VerdictClause(
        Check.EQUATION_FIDELITY,
        CheckResult.FAIL,
        SCOPE_PAGE,
        "a corrupt equation candidate ships on this page without a verified reading",
    )


def _mode_entry(output: PageOutput) -> tuple[Check, CheckResult, str] | None:
    """``_MODE_CLAUSES``'s row for *output*, with #1262's reason for a model winner."""
    entry = _MODE_CLAUSES.get(output.failure_mode)
    if (
        entry is not None
        and output.failure_mode is FailureMode.PRIOR_OCR_LAYER_UNVERIFIED
        and _is_model_reading(output)
    ):
        return (entry[0], entry[1], PRIOR_OCR_MODEL_REASON)
    return entry


def _mode_clause(output: PageOutput) -> VerdictClause | None:
    entry = _mode_entry(output)
    if entry is None:
        return None
    check, result, reason = entry
    return VerdictClause(check, result, SCOPE_PAGE, reason)


def _fallback_clause(output: PageOutput) -> VerdictClause:
    """The fail-closed clause: not CHECKED, and nothing named why.

    34 of the 322 pages reach this on today's corpus. Deleting it is a mutant the suite
    must kill: without it a page whose reason socr cannot name ships with no mark at all,
    which is the whole defect this ticket removes.
    """
    return VerdictClause(
        Check.UNKNOWN_CHECK,
        CheckResult.UNKNOWN,
        SCOPE_PAGE,
        f"socr did not confirm this page and did not record which check failed "
        f"(status {output.status.value}, failure mode {output.failure_mode.value})",
    )


#: Every event kind that records "a model's reading of an equation crop was spliced into
#: this page's text", across BOTH seams that do it.
#:
#: ``equation_region_reading_attached`` is the P4-R region lane's. ``equation_latex_accepted``
#: is the legacy ``--detect-equations --recover-clean-equations`` seam's
#: (``_attach_equation_latex_sidecars``), which splices readings the same way and emits no
#: attach event -- so keying on the first alone let every page of that seam escape the
#: clause. 0 corpus pages, because those flags are off by default, and covered anyway: the
#: cost is one more member of a frozenset, and the alternative is a known silent gap waiting
#: for someone to turn the flags on.
#:
#: Both are in ``EQUATION_LANE_EVENT_KINDS``, the replay allowlist, so both survive a resume
#: rather than disappearing with the audit log -- which is why the clause may key on them at
#: all. The region kind already was; ``equation_latex_accepted`` was NOT, and the first draft
#: of this comment asserted it before anyone checked. Adding it is a fix in its own right --
#: by that set's own docstring a missing kind "disappears from ``audit_log.json`` the moment
#: the page resumes", which was already true for that seam and independent of #1145 -- and
#: #1145 makes it load-bearing, because a clause whose evidence is dropped on resume would
#: silently un-demote the page on the next run.
EQUATION_READING_ATTACHED_KINDS: frozenset[str] = frozenset(
    {"equation_region_reading_attached", "equation_latex_accepted"}
)
#: Kept as a name for the region lane's kind specifically, since tests and the log refer to
#: it, and it is the one the 399 measured pages carry.
EQUATION_READING_ATTACHED_KIND = "equation_region_reading_attached"


#: Clauses that can NEVER be resolved by reprocessing the page, because the check does not
#: exist to be run. Keyed on ``(check, result)``, and the RESULT is load-bearing -- keying on
#: the check alone was a bug that
#: ``test_agentic_corrupt_math_flag_uses_region_recovery_not_whole_page`` caught:
#:
#: * ``equation_fidelity=UNKNOWN`` is slice 3's clause: a reading was attached and the lane
#:   validates LaTeX syntax only, with ``semantic_fidelity_verified`` a hardcoded ``False``.
#:   No run can do better, so re-OCR produces the same reading and the same clause.
#: * ``equation_fidelity=FAIL`` is slice 1's corrupt-math hybrid: the mathematics is DAMAGED
#:   and unrecovered. A run with a provider available, or a recovery lane that succeeds, can
#:   genuinely fix it -- and that test pins that such a page must re-OCR rather than skip.
#:
#: That is the general rule for this set, not a special case: UNKNOWN means no check decided,
#: FAIL means one did and found something wrong, and something wrong may be fixable.
#:
#: Read by the resume gate (``_resume_verdict_is_permanently_unverifiable``) to let such a
#: page skip-and-keep instead of being re-OCR'd on every resume for ever. Deliberately small
#: and enumerated, and NOT "every UNKNOWN clause": a judge that timed out may well answer
#: next time, and admitting those would turn a narrow content exception into a general
#: "WARNING pages resume" rule.
#: Failure modes a page can never shed by being reprocessed, because the check they name
#: has nothing to run. Keyed on the MODE rather than on the clause, and the chart slice is
#: why: ``figure_text=UNKNOWN`` is produced by THREE sources -- this lane, the
#: ``FIGURE_WORDS_UNREAD`` mode, and the scanned-figure flag -- and only this one is
#: unresolvable. A reader that could not transcribe a figure crop today may succeed next
#: run, so admitting ``(figure_text, UNKNOWN)`` as a pair would have let those pages skip
#: for ever. The mode is already the field that explains the status (that is why the
#: demotion records one), so it is the right key for "can this status ever be resolved".
#:
#: Deliberately small and enumerated. ``AUDIT_FAILED`` and the judge-timeout modes are
#: absent on purpose: a judge may answer next time, and admitting those would turn a narrow
#: content exception into a general "WARNING pages resume" rule.
PERMANENTLY_UNRESOLVABLE_MODES: frozenset[FailureMode] = frozenset(
    {
        FailureMode.EQUATION_FIDELITY_UNVERIFIED,
        FailureMode.VISUAL_VALUES_UNTRANSCRIBED,
        # #1187 round 4: a figure the page names and socr could not SHOW is deterministic
        # under the same input and fingerprint -- the same locator on the same PDF gives the
        # same answer -- so re-reading the page cannot resolve it and the per-page ledger
        # should restore it. Round 2 left this out and every page the lane marked was re-OCR'd
        # on every partial-document resume, for ever (Fable P1-1 / Argon P1-C, reproduced).
        # ``FIGURE_RENDER_FAILED`` is deliberately NOT here: that one is a render failure a
        # re-run may fix, which is what Argon's round-2 P0-3 asked for.
        FailureMode.FIGURE_NOT_SHOWN,
        # #1185: no own text layer, or no number in the reading. The check that could
        # resolve it is a second, independent reader (#1208), which does not exist yet;
        # when it does, the source digest in the run fingerprint re-OCRs the page anyway.
        FailureMode.NUMBERS_UNCHECKED,
        # #1185, and Argon's plan review: a disagreement is permanent for the SAME input
        # and config too. The same fingerprint re-reads the same page into the same
        # numbers, so reprocessing it on every resume would never converge (#1192's
        # argument). A changed model or prompt changes the fingerprint and re-reads it.
        FailureMode.NUMBERS_DISAGREE_WITH_TEXT_LAYER,
        # #1218: the same page and config re-read give the same omission.
        FailureMode.NUMBERS_DROPPED_FROM_READING,
        # #1294: the same page and config produce the same shipped words.
        FailureMode.WORDS_MISSING_FROM_PAGE,
        # #1306: the same layer holds the same control bytes.
        FailureMode.CONTROL_BYTES_REPLACED,
        # #1409: only ``socr-refinalize-second-reader`` runs the second reader; a run that
        # re-read the page could not repeat the check and would ship it unmarked again.
        FailureMode.NUMBERS_DISAGREE_WITH_SECOND_READER,
        FailureMode.SECOND_READER_UNUSABLE,
        # #1251: re-reading cannot produce an independent check the layer does not offer, and
        # the reading is not deterministic, so re-reading would only change shipped text.
        FailureMode.READING_UNCORROBORATED,
        # #1346: re-reading would pay the paid reader again for a reading that may differ.
        FailureMode.PAID_READING_AFTER_DISPUTE,
    }
)

#: Checks whose clause a REPROCESS could still resolve, so a page carrying one must never
#: be admitted to the resume skip-and-keep exception however its mode reads.
#:
#: #1181, found by Fable on this diff. The mode-only test above rests on a reachability
#: argument -- "a page carrying one of these modes cannot also be carrying a clause from
#: another source" -- which held while each silent-SUCCESS class was the only one on its
#: page. #1181 adds a third class whose resolvability DIFFERS: a judge may run on a later
#: pass, so its page must stay eligible for reprocessing (see ``MODEL_OUTPUT_UNJUDGED``).
#: A results page with a table and a display equation under ``--detect-equations`` carries
#: both clauses, and ``_merge_clause``'s mode arbitration records the EQUATION mode, which
#: IS permanent -- so the page was skip-and-kept for ever with its table still unjudged.
#: Measured through the seam: ``_resume_verdict_is_permanently_unverifiable`` returned True.
#: This is the clause-level check the chart slice deleted as unreachable, restored to
#: exactly the one case that reaches it.
REPROCESSABLE_CLAUSE_CHECKS: frozenset[Check] = frozenset({Check.PAGE_JUDGE})


def clause_is_reprocessable(clause: VerdictClause) -> bool:
    """Could re-reading the page resolve *clause*? Every ``page_judge`` clause but #1251's: that
    one says no independent check exists for this reading, which a re-read of the same page
    under the same layer and config cannot change (it can only change the shipped text)."""
    return clause.check in REPROCESSABLE_CLAUSE_CHECKS and clause.reason != JUDGE_ONLY_REASON


#: The chart lane's record that the values drawn in a chart were never transcribed.
#:
#: Keyed on this event ALONE, not on ``chart_asset_page`` beside it, and that is a checked
#: decision rather than a simplification: ``chart_asset_page`` is NOT in the resume replay
#: allowlist, so a predicate requiring it would lose the clause on every resumed page. On
#: run 23192118 the two agree exactly (1,353 pages, every one with a ``chart_asset``
#: winner), and this event is the one that states what the clause states -- a page whose
#: visual values went untranscribed owes the reader that sentence whichever lane shipped it.
VISUAL_VALUES_UNTRANSCRIBED_KIND = "visual_values_not_transcribed"


def _chart_values_clause(event_kinds: frozenset[str]) -> VerdictClause | None:
    """``figure_text=UNKNOWN`` on a page whose chart ships as an image, untranscribed.

    The chart lane routes such a page to an image asset on purpose -- that is the lane
    working, not failing -- but the numbers a reader would cite are then present only as
    pixels. Measured on run 23192118: 1,353 pages carry the event, 210 shipping SUCCESS
    with no mark anywhere (demoted here) and 1,143 already WARNING (which slice 1 marks and
    which now gain this second, true clause).

    UNKNOWN, not FAIL: nothing read the chart and found it wrong; nothing read it at all.
    """
    return _chart_values_outcome(event_kinds).clause


CHART_VALUES_NOT_APPLICABLE_REASON = (
    "no chart of this page shipped as an image with its values untranscribed"
)
EQUATION_NOT_APPLICABLE_REASON = "no equation reading was attached to this page"
EXACT_PASS_NOT_APPLICABLE_REASON = (
    "this page was not accepted by the deterministic table verifier without a judge "
    "(this entry does not say whether a judge ran)"
)


def _chart_values_outcome(event_kinds: frozenset[str]) -> CheckOutcome:
    """:func:`_chart_values_clause` with its outcome. The check is keyed on the chart lane's
    event alone, so it can find a problem and can never PASS: nothing reads the values."""
    if VISUAL_VALUES_UNTRANSCRIBED_KIND not in event_kinds:
        return _not_applicable(Check.FIGURE_TEXT, CHART_VALUES_NOT_APPLICABLE_REASON)
    return _found(
        VerdictClause(
            Check.FIGURE_TEXT,
            CheckResult.UNKNOWN,
            SCOPE_PAGE,
            "this page's chart ships as an image and the labels and values drawn in it were "
            "never transcribed -- read them off the image before citing",
        )
    )


def _equation_fidelity_clause(event_kinds: frozenset[str]) -> VerdictClause | None:
    """``equation_fidelity=UNKNOWN`` on a page that shipped an attached equation reading.

    UNKNOWN, not FAIL, and that is the whole character of this clause: the lane does not
    check. ``semantic_fidelity_verified`` is a literal ``False`` in two event payloads
    (``orchestrator.py:3538`` and ``:4377``) -- never computed, never varying, and not a
    field on ``PageOutput`` at all. It records that the validation scope is
    ``latex_syntax_only``: a LaTeX candidate passed a syntax gate, which is not a proof that
    it says what the crop says. So the mathematics on these pages is unverified by
    construction, and FAIL would assert a check decided against them when none ran.

    Keyed on the EVENT, not on the ``native+equations`` engine label, though the two agree
    on every page of run 23192118 (403 of 403). The event is the lane's own record of what
    it did; the engine label is a routing artefact that a future lane could set or not set
    for unrelated reasons. Measured: 403 pages carry the event -- 399 shipping SUCCESS, which
    this clause demotes, and 4 already WARNING, which slice 1 marks.
    """
    return _equation_fidelity_outcome(event_kinds).clause


EQUATION_LANE_OFF_REASON = (
    "no equation-reading lane was enabled on this run, so no equation reading could be attached"
)


def _equation_fidelity_outcome(
    event_kinds: frozenset[str],
    providers_available: bool = True,
    equation_lane_enabled: bool = True,
) -> CheckOutcome:
    """:func:`_equation_fidelity_clause` with its outcome. Model-dependent (a reading of a crop
    is what the lane attaches), and it can never PASS: the lane checks LaTeX syntax only."""
    if not (event_kinds & EQUATION_READING_ATTACHED_KINDS):
        if not providers_available:
            return _not_run(
                Check.EQUATION_FIDELITY,
                f"{NO_PROVIDER_LADDER_REASON}: no equation reading could be attached",
            )
        if not equation_lane_enabled:
            return _not_run(Check.EQUATION_FIDELITY, EQUATION_LANE_OFF_REASON)
        return _not_applicable(Check.EQUATION_FIDELITY, EQUATION_NOT_APPLICABLE_REASON)
    return _found(
        VerdictClause(
            Check.EQUATION_FIDELITY,
            CheckResult.UNKNOWN,
            SCOPE_PAGE,
            "an equation reading was attached from a crop and its mathematics was never "
            "verified against the page -- only its LaTeX syntax was checked",
        )
    )


def _exact_pass_unjudged_clause(
    output: PageOutput, event_kinds: frozenset[str]
) -> VerdictClause | None:
    """``page_judge=UNKNOWN`` on a page the deterministic table verifier shipped unjudged.

    #1181. On the EXACT_PASS accept no judge is called at all, so the page ships SUCCESS,
    ``audit_passed=true``, ``verdict.clauses=[]`` and no mark, while everything outside its
    tables is unexamined. Measured on run 23319732: 5 pages of 17,091 ship on this path --
    3 of them SUCCESS and unmarked, which is the whole of the acceptance meter's
    ``table_only_acceptance`` class -- and 5 of 5 carry content outside their tables.

    UNKNOWN, not FAIL: nothing read the caption or the prose and found it wrong; nothing
    read it. Two conditions, both required: the lane's own event, and the accepting reason
    that proves no judge was consulted (see ``EXACT_PASS_ACCEPT_REASON``).

    **Every page accepted through that exit, with no further predicate**, and that is the
    ruling (owner/orchestrator 2026-10-16) after Fable argued it twice. An earlier version
    fired only when the page shipped non-blank content outside its table syntax. Three
    reasons it is gone. The acceptance meter flags EVERY bypassed SUCCESS page
    (``benchmark/acceptance.rule_qwen``: bypassed and ``audit_passed`` -> a violation), so
    the predicate left exactly the hole the meter exists to catch. The binding of values to
    columns and row labels is unchecked on ALL of these pages, table-only ones included,
    because the oracle that could refute it (``tables/binding.py``) is reached only from
    the table-ladder path, which ran on none of the 5 in run 23319732. And 5 of 5 carry
    content outside their tables, so the predicate's negative branch had no corpus
    instance: code no page exercises is code to delete. The mark's wording is true of a
    table-only page unchanged.
    """
    return _exact_pass_unjudged_outcome(output, event_kinds).clause


def _exact_pass_unjudged_outcome(output: PageOutput, event_kinds: frozenset[str]) -> CheckOutcome:
    """:func:`_exact_pass_unjudged_clause` with its outcome. Keyed on the lane's event and the
    accepting reason, so it can find the unjudged accept and can never PASS."""
    if NATIVE_TABLE_EXACT_PASS_KIND not in event_kinds:
        return _not_applicable(Check.PAGE_JUDGE, EXACT_PASS_NOT_APPLICABLE_REASON)
    if (getattr(output, "judge_reason", "") or "").strip() != EXACT_PASS_ACCEPT_REASON:
        return _not_applicable(Check.PAGE_JUDGE, EXACT_PASS_NOT_APPLICABLE_REASON)
    return _found(
        VerdictClause(
            Check.PAGE_JUDGE,
            CheckResult.UNKNOWN,
            SCOPE_PAGE,
            EXACT_PASS_UNJUDGED_REASON,
        )
    )


def _paid_after_dispute_clause(output: PageOutput) -> VerdictClause | None:
    """#1346 (owner ruling 2026-11-16): ``reading_dispute=UNKNOWN`` on a page whose shipped
    reading came from a paid reader called after the image check disputed an earlier reader's
    table.

    ALWAYS, even when the paid reading passes every check: the checks compare it with a witness
    that has already been wrong about this page, so a pass does not say which reading is right.
    UNKNOWN, not FAIL: nothing was refuted about this reading.

    Keyed on the typed flag the paid attempt carries onto its output, so it is derived again on
    every later pass and after a sidecar round trip. Not fired on an ERROR page: there the paid
    reading did not ship (the table was withheld or the page failed), the page is already
    marked, and a clause there would describe a reading that did not ship.
    """
    if not output.paid_after_witness_dispute:
        return None
    if output.status not in (PageStatus.SUCCESS, PageStatus.WARNING):
        return None
    reason = PAID_AFTER_DISPUTE_REASON
    if output.paid_reading_omits_disputed_table:
        reason += PAID_OMITS_TABLE_SUFFIX
    return VerdictClause(Check.READING_DISPUTE, CheckResult.UNKNOWN, SCOPE_PAGE, reason)


def page_word_check_record(output: PageOutput, p: Any) -> dict | None:
    """#1294: what the words check did on this page, PASS or not, for the page's sidecar.

    ``{"compared": owed words, "missing": missing words}``, or ``None`` when the check did
    not apply (:func:`page_missing_words`). A clean page thereby shows it was checked,
    rather than only that nothing was found (fix-plan rule: a check records its passes).
    """
    missing = page_missing_words(output, p)
    if missing is None:
        return None
    return {"compared": _words_owed(output, p), "missing": len(missing)}


def text_layer_words_clause(output: PageOutput, p: Any) -> VerdictClause | None:
    """#1294: FAIL naming the words when :func:`page_missing_words` finds any (UNKNOWN on a
    damaged layer, :func:`_word_layer_is_damaged`); else nothing."""
    missing = page_missing_words(output, p)
    if not missing:
        return None
    return _words_clause(missing, p)


def silent_success_clauses(
    output: PageOutput, p: Any, event_kinds: frozenset[str] = frozenset()
) -> tuple[VerdictClause, ...]:
    """Slice 3: clauses that DEMOTE a page which would otherwise ship SUCCESS.

    Each of these DEMOTES as well as marks, because a page whose check never ran is not a
    page socr confirmed, and the status is what every other consumer reads. Slice 3 equation
    ships the first: unverified attached equation readings. The untranscribed chart labels
    and values (#1150) and the escalated never-judged winner follow in their own slices, as
    does the judge-crashed winner whose ``audit_passed`` stayed True (measured 0 pages, and
    the hole confirmed at the seam -- see the slice-2 log).
    """
    numbers = text_layer_numbers_clause(output, p)
    drops = text_layer_drops_clause(output, p)
    words = text_layer_words_clause(output, p)
    control = control_bytes_clause(output, p)
    numeric_defect = None
    if output_ships_native_numeric_layer(output, p) and has_unresolved_native_numeric_defect(p):
        findings = getattr(p, "native_numeric_defects", ()) or ()
        demonstrated = isinstance(findings, (list, tuple)) and any(
            (d.get("disposition") if isinstance(d, dict) else getattr(d, "disposition", None))
            == "unresolved"
            for d in findings
        )
        numeric_defect = VerdictClause(
            Check.NATIVE_NUMERIC_DEFECT,
            CheckResult.FAIL if demonstrated else CheckResult.UNKNOWN,
            SCOPE_PAGE,
            "the retained native text has an unresolved numeric defect"
            if demonstrated
            else "the native numeric defect scan failed",
        )
    redline_unverified = None
    if missing_strikethrough_redline_suspect(p, output):
        redline_unverified = VerdictClause(
            Check.REDLINE_UNVERIFIED,
            CheckResult.FAIL,
            SCOPE_PAGE,
            REDLINE_UNVERIFIED_REASON,
        )
    clauses = (
        *_clauses_ahead_of_text_layer_numbers(output, p, event_kinds),
        *((numbers,) if numbers is not None else ()),
        *((drops,) if drops is not None else ()),
        *((words,) if words is not None else ()),
        *((control,) if control is not None else ()),
        *((numeric_defect,) if numeric_defect is not None else ()),
        *((redline_unverified,) if redline_unverified is not None else ()),
    )
    # #1251: LAST, and only on a page the other checks leave SUCCESS: a page that already carries
    # a clause is already demoted and marked, and a second line would say nothing new.
    # #1346: the reading-dispute clause does not count as "already marked" here. It says which
    # READING shipped, and says nothing about whether the page text was independently checked,
    # so it must not hide #1251's clause on a page that has no such evidence.
    judge_only = (
        _judge_only_clauses(output, p, event_kinds)
        if all(c.check is Check.READING_DISPUTE for c in clauses)
        else ()
    )
    return (*clauses, *judge_only)


# --- the page judge is not a check (#1251, C3) --------------------------------------------


def _judge_only_clauses(
    output: PageOutput, p: Any, event_kinds: frozenset[str]
) -> tuple[VerdictClause, ...]:
    """``page_judge=UNKNOWN`` on a model reading that would ship SUCCESS with no independent check.

    #1251. Every defective model page the four auditors found had been judged faithful by a
    model call on the same page, so the acceptance carries no information: it may warn or reject
    (untouched), it does not confirm. The predicate keys on the ABSENCE of evidence, not on any
    judge field: ANY model reading that would ship SUCCESS (an accepted judge outcome, an empty
    one, a crop-patched re-judge, no judge field at all) needs the digest-verified independent
    evidence on the shipped text (:func:`independent_page_evidence`), or it gets the clause. It
    reads no judge reason. Fires on a page still SUCCESS, or on one this clause itself demoted
    (every later pass derives it again, like #1181's).

    Not fired when #1181 owns the page (its table-exact accept without a judge). A page the
    judge refused is not SUCCESS and carries its own refusal clause.
    """
    if not (
        output.status is PageStatus.SUCCESS
        or output.failure_mode is FailureMode.READING_UNCORROBORATED
    ):
        return ()
    if not _is_model_reading(output):
        return ()
    if _exact_pass_unjudged_outcome(output, event_kinds).clause is not None:
        return ()
    text = output.text or ""
    entries = [
        stamp_text_digest(o.entry, text)
        for o in pass_trace_outcomes(output, p, event_kinds, providers_available=True)
    ]
    return _judge_only_clause_on(entries, text)


def _judge_only_clause_on(entries: Iterable[TraceEntry], text: str) -> tuple[VerdictClause, ...]:
    """The one clause, when *entries* (a pass trace) hold no independent evidence on *text*."""
    if independent_page_evidence(entries, text):
        return ()
    return (VerdictClause(Check.PAGE_JUDGE, CheckResult.UNKNOWN, SCOPE_PAGE, JUDGE_ONLY_REASON),)


def is_judge_only_clause(clause: VerdictClause) -> bool:
    return clause.check is Check.PAGE_JUDGE and clause.reason == JUDGE_ONLY_REASON


def with_judge_only_clause(
    published: PageVerdict,
    output: PageOutput,
    old_checks: Any,
    event_kinds: frozenset[str] = frozenset(),
    recomputed: tuple[TraceEntry, ...] = (),
    row_binding_records: Any = None,
) -> PageVerdict:
    """*published* (the verdict an OFFLINE tool is about to write) with #1251's clause as a live
    run of this code derives it, from the trace the tool will write.

    The same predicate as :func:`_judge_only_clauses` (accepted model reading, no #1181 clause,
    :func:`independent_page_evidence`), evaluated on :func:`reconcile_pass_trace` of
    *old_checks* with the tool's *recomputed* checks and *row_binding_records*, stamped with the
    text it ships. A sidecar with no readable trace has none to reconcile: the tool's own
    *recomputed* outcomes are then the whole evidence, and with none the page has none.

    A live run gives the clause only to a page the other checks leave SUCCESS. So when the
    verdict carries any other clause the judge-only one is dropped (the page's mode is then
    re-chosen by the seam, as a fresh run chooses it); when it carries none and the clause is
    already there, or evidence exists, the verdict is returned as it stands (an offline tool
    never lifts a mark).
    """
    text = output.text or ""
    others = tuple(c for c in published.clauses if not is_judge_only_clause(c))
    # #1346: a reading-dispute clause is not a reason to drop (or to withhold) the judge-only one.
    if any(c.check is not Check.READING_DISPUTE for c in others):
        if len(others) == len(published.clauses):
            return published
        return replace(published, clauses=others)
    if len(others) != len(published.clauses):  # the judge-only clause: already there
        return published
    # A page the dispute clause alone demoted is WARNING, but is what a fresh run would still
    # have checked for #1251's clause while it was SUCCESS.
    demoted_by_dispute = (
        bool(others) and output.failure_mode is FailureMode.PAID_READING_AFTER_DISPUTE
    )
    if output.status is not PageStatus.SUCCESS and not demoted_by_dispute:
        return published
    if not _is_model_reading(output):
        return published
    if _exact_pass_unjudged_outcome(output, event_kinds).clause is not None:
        return published
    reconciled = reconcile_pass_trace(
        old_checks,
        published,
        row_binding_records=row_binding_records,
        recomputed=recomputed,
        text=text,
    )
    if reconciled is None:
        entries = [stamp_text_digest(e, text) for e in recomputed]
    else:
        from socr.core.pass_trace import trace_from_dicts

        entries = list(trace_from_dicts(reconciled) or ())
    clauses = _judge_only_clause_on(entries, text)
    if not clauses:
        return published
    return replace(published, clauses=tuple(in_fresh_run_order((*others, *clauses))))


def resumed_verdict_with_judge_only_clause(
    published: PageVerdict,
    output: PageOutput,
    replay: tuple[TraceEntry, ...] | None,
    event_kinds: frozenset[str] = frozenset(),
) -> PageVerdict:
    """A resumed page's *published* verdict, with #1251's clause when the trace it will WRITE
    holds no independent evidence of the text it ships.

    A terminal resumed page takes its published verdict (:func:`build_page_verdict`), and an
    EMPTY published verdict on a SUCCESS page used to win over the trace. The trace written for
    that page is *replay* (the entries its sidecar carries; none when the sidecar recorded no
    trace, which writes every slot NOT_RUN), each PASS kept only when it names the text that
    ships (:func:`verify_pass_digests`). So the clause is derived from that written trace, the
    same predicate a live run applies, and a missing, stale or wrong-text PASS in a sidecar
    cannot ship SUCCESS. Every other published clause is kept as it stands: a verdict that
    carries any clause is returned unchanged (the page is already demoted and marked).
    """
    if published.clauses or output.status is not PageStatus.SUCCESS:
        return published
    if not _is_model_reading(output):
        return published
    exact = _exact_pass_unjudged_outcome(output, event_kinds).clause
    if exact is not None:
        # #1181 applies: the clause a live run derives is DERIVED here, not assumed to have been
        # published. An empty published verdict must never leave a model reading SUCCESS with no
        # clause and no evidence.
        return replace(published, clauses=(exact,))
    clauses = _judge_only_clause_on(replay or (), output.text or "")
    if not clauses:
        return published
    return replace(published, clauses=clauses)


ROW_BINDING_NOT_SHIPPED_REASON = (
    "the table this record is about does not ship in the output (socr withheld or replaced "
    "it, or the page ships another text), so its binding says nothing about the shipped page"
)


def row_binding_outcomes(output: PageOutput, p: Any) -> list[CheckOutcome]:
    """One outcome per table of the SHIPPED text for the row-binding check.

    A PASS may exist only for a table that ships: the record is stated (PASS for bound, FAIL for
    contradicted, UNKNOWN for unverifiable) only when the output is a model reading, is not a
    failure marker and the record's ``table_index`` names one of the table blocks the shipped
    text holds. Every table block that ships with no record is NOT_RUN. A record whose table
    does not ship (a page-granular withhold, a late demotion to a marker) is NOT_RUN with the
    reason, at the table's own scope. A page that ships no table is NOT_APPLICABLE, and so is a
    native text (the check binds model-read tables). A bound table never reads as a page pass."""
    from socr.tables.reconcile import find_table_blocks

    raw = getattr(p, "row_binding", None)
    records = raw if isinstance(raw, dict) else {}
    text = output.text or ""
    blocks = len(find_table_blocks(text))
    reading = _is_model_reading(output) and not is_page_failed_marker(text)
    shipped_reading_tables = blocks if reading else 0
    entries: dict[str, TraceEntry] = {}
    for table_id, record in sorted(records.items(), key=lambda kv: str(kv[0])):
        stated = row_binding_record_entries({table_id: record})
        if not stated:
            continue
        scope = stated[0].scope
        ordinal = int(scope.split(":", 1)[1])
        if 1 <= ordinal <= shipped_reading_tables:
            entries.setdefault(scope, stated[0])
        else:
            entries.setdefault(
                scope,
                TraceEntry(
                    ROW_BINDING_CHECK, TraceResult.NOT_RUN, scope, ROW_BINDING_NOT_SHIPPED_REASON
                ),
            )
    for k in range(1, blocks + 1):
        scope = region_scope("table", k)
        if scope in entries:
            continue
        entries[scope] = (
            _not_run(ROW_BINDING_CHECK, ROW_BINDING_NOT_RUN_REASON, scope).entry
            if reading
            else _not_applicable(ROW_BINDING_CHECK, ROW_BINDING_NATIVE_REASON, scope).entry
        )
    if not entries:
        return [_not_applicable(ROW_BINDING_CHECK, ROW_BINDING_NO_TABLE_REASON)]
    return [CheckOutcome(e) for _, e in sorted(entries.items(), key=_scope_order)]


def _scope_order(item: tuple[str, TraceEntry]) -> tuple[str, int]:
    kind, _, ordinal = item[0].partition(":")
    return kind, int(ordinal) if ordinal.isdigit() else 0


def pass_trace_outcomes(
    output: PageOutput,
    p: Any,
    event_kinds: frozenset[str] = frozenset(),
    providers_available: bool = True,
    equation_lane_enabled: bool = True,
) -> list[CheckOutcome]:
    """Every check this module can state an outcome for, on this page, in a fixed order."""
    return [
        text_layer_numbers_outcome(output, p, providers_available),
        text_layer_drops_outcome(output, p, providers_available),
        text_layer_words_outcome(output, p),
        control_bytes_outcome(output, p),
        _prior_ocr_layer_outcome(output, p),
        _equation_fidelity_outcome(event_kinds, providers_available, equation_lane_enabled),
        _chart_values_outcome(event_kinds),
        _exact_pass_unjudged_outcome(output, event_kinds),
        *row_binding_outcomes(output, p),
    ]


def build_pass_trace(
    output: PageOutput,
    p: Any,
    verdict: PageVerdict,
    event_kinds: frozenset[str] = frozenset(),
    providers_available: bool = True,
    replay: tuple[TraceEntry, ...] | None = None,
    resumed_without_trace: bool = False,
    equation_lane_enabled: bool = True,
) -> tuple[TraceEntry, ...]:
    """The page's pass trace: every verdict clause, plus each other check's own outcome.

    * *replay* (a terminal page restored from a sidecar that carries a trace) keeps its entries:
      a resumed page does not run its checks again, so recomputing would invent outcomes for a
      run that did not happen. Only the clauses of *verdict* are overlaid on it (each replaces
      the replayed entry of its check and scope), because the verdict is the authority for what
      was found and a resumed page can be demoted after the original run (the fail-closed
      branch of :func:`build_page_verdict`, a late assemble guard): the trace never says PASS
      beside a clause of the same check.
    * Every clause of *verdict* is an entry (FAIL or UNKNOWN), including the status-dependent
      ones and the fail-closed fallback: the verdict is the authority for what was found.
    * Every other check contributes the outcome it reported itself. A check that found a
      clause the verdict does not carry (a published verdict, a patched check) is kept as the
      finding it is (FAIL or UNKNOWN), as :func:`reconcile_pass_trace` keeps a recomputed one: the
      check's slot never disappears, so a live run and an offline tool state the same trace.
      The clauses of the verdict itself always win over any entry of their own check and scope.
    * *resumed_without_trace* (a restored page whose sidecar predates the trace): the clauses
      stand and every other slot is NOT_RUN with :data:`RESUMED_WITHOUT_TRACE_REASON`.

    No entry is ever derived from the absence of a clause. Guard-derived clauses (chart
    region, native glyphs, table label, the judge refusal) keep no record of having run, so
    they appear only when they fire.
    """
    entries: dict[tuple[str, str], TraceEntry] = {}
    if replay is not None:
        entries.update({(e.check, e.scope): e for e in replay})
    for clause in verdict.clauses:
        entries[(_check_name(clause.check), clause.scope)] = entry_from_clause(clause)
    if replay is None and resumed_without_trace:
        from socr.tables.reconcile import find_table_blocks

        slots = list(PASS_TRACE_SLOTS)
        # The row-binding slots are the tables the shipped text holds, not an invented page slot.
        slots += [
            (ROW_BINDING_CHECK, region_scope("table", k))
            for k in range(1, len(find_table_blocks(output.text or "")) + 1)
        ]
        for check, scope in slots:
            entries.setdefault(
                (check, scope),
                TraceEntry(check, TraceResult.NOT_RUN, scope, RESUMED_WITHOUT_TRACE_REASON),
            )
    elif replay is None:
        for outcome in pass_trace_outcomes(
            output, p, event_kinds, providers_available, equation_lane_enabled
        ):
            entries.setdefault(
                (outcome.entry.check, outcome.entry.scope),
                stamp_text_digest(outcome.entry, output.text or ""),
            )
    # Whatever the entry's source, a PASS stays only for the text that ships now.
    checked = verify_pass_digests(entries.values(), output.text or "")
    return tuple(sorted(checked, key=lambda e: (e.check, e.scope)))


def rerun_text_dependent_checks(
    output: PageOutput, p: Any, old_raw: Any = None
) -> tuple[TraceEntry, ...]:
    """Outcomes of :data:`TEXT_DEPENDENT_CHECKS` on *output*, for an offline tool that rebuilt the
    page state *p* the way a fresh run holds it (the *recomputed* argument of
    :func:`reconcile_pass_trace`). The provider state is not on the page: it is read off the old
    trace (a model-dependent entry that says there was no ladder), so a no-provider run keeps its
    NOT_RUN reason and is not rewritten as NOT_APPLICABLE."""
    from socr.core.pass_trace import trace_from_dicts

    old = trace_from_dicts(old_raw) or ()
    providers_available = not any(NO_PROVIDER_LADDER_REASON in e.reason for e in old)
    return tuple(
        o.entry
        for o in pass_trace_outcomes(output, p, providers_available=providers_available)
        if o.entry.check in TEXT_DEPENDENT_CHECKS
    )


def _clauses_ahead_of_text_layer_numbers(
    output: PageOutput, p: Any, event_kinds: frozenset[str]
) -> tuple[VerdictClause, ...]:
    clauses = (
        _equation_fidelity_clause(event_kinds),
        _chart_values_clause(event_kinds),
        _exact_pass_unjudged_clause(output, event_kinds),
        _prior_ocr_layer_clause(output, p),
        _paid_after_dispute_clause(output),
        # #1187 (merge with #1185): INSIDE the ahead tuple, not after the numbers clause.
        # This tuple is the single ordering authority -- ``with_text_layer_numbers_clause``
        # slots #1185's clause by the COUNT of what precedes it -- so a lane that derived its
        # clauses anywhere else would make a re-finalized page's marks sit in a different
        # order from a fresh run's. The two lanes are independent and BOTH may mark one page:
        # a figure this page names and does not show, and numbers its text layer disputes,
        # are different facts and neither undoes the other.
        *_unshipped_figure_clauses(p),
    )
    return tuple(clause for clause in clauses if clause is not None)


def with_text_layer_numbers_clause(
    published: PageVerdict,
    clause: VerdictClause,
    output: PageOutput,
    p: Any,
    event_kinds: frozenset[str],
) -> PageVerdict:
    """*published* (a verdict written without #1185) with *clause* where a run of this code
    puts it: after the silent-success clauses that precede it in
    :func:`silent_success_clauses`, before every status-dependent one. Those precede it by
    COUNT, not by check: a status clause about the same check replaces a silent one in
    place (``_merge_clause``), so the slot is the silent clause's whatever its wording.
    *p* and *event_kinds* are what the writing run saw (Argon, PR #1219 review: appending
    put the mark below Tealbook p125's chart mark, unlike a fresh run).

    It assumes the run derived the silent-success clauses this code derives. A run older
    than one of them (run 23319732 predates #1181's ``page_judge`` clause) published fewer,
    so on a page that also carries a status clause the slot is one late; at most the 5
    EXACT_PASS pages of that run (Fable, round-2 review P2-3)."""
    ahead = len(_clauses_ahead_of_text_layer_numbers(output, p, event_kinds))
    clauses = published.clauses
    return replace(published, clauses=(*clauses[:ahead], clause, *clauses[ahead:]))


def derive_clauses(
    output: PageOutput,
    p: Any,
    provenance: Any = None,
    event_kinds: frozenset[str] = frozenset(),
    page_events: Any = (),
) -> tuple[VerdictClause, ...]:
    """Every check that did not pass on this page, from the fields that record it.

    The fail-closed fallback is NOT added here. It belongs after suppression, because a
    page that already carries a specific legacy disclosure must not also be told it is
    ``unknown`` -- see ``build_page_verdict``.
    """
    # The status-INDEPENDENT clauses first. These were SUCCESS-only in the first draft of
    # slice 3, and that was wrong in a way the seam's own idempotence test caught: the
    # demotion makes the page WARNING, so on the next pass -- and
    # ``_rewrite_all_fragments`` re-runs this seam over every page at assemble -- the clause
    # was not re-derived, nothing else named a check, and the FAIL-CLOSED FALLBACK fired.
    # The page's line still said ``equation_fidelity=UNKNOWN`` while its sidecar verdict
    # had become ``unknown=UNKNOWN``: the mark and the record disagreeing about the same
    # page, which is the exact conflation of "what is true" with "what is written" that
    # ``build_page_verdict`` and ``marks_to_write`` were split apart to prevent.
    #
    # The fact these clauses state is true whatever the status says -- an unverified
    # equation reading shipped on this page -- so they are derived for every status. A
    # CHECKED page stays byte-identical because it has none of them; a page already WARNING
    # for another reason gains a second, true clause, which §1 of the design asks for
    # explicitly ("the reader is owed both reasons, not the first one").
    clauses: list[VerdictClause] = list(silent_success_clauses(output, p, event_kinds))
    if output.status is PageStatus.SUCCESS:
        return tuple(clauses)

    qwen3vl_clauses = _qwen3vl_table_header_clauses(output, event_kinds, page_events)
    qwen3vl_explained_unverified = (
        bool(qwen3vl_clauses)
        and p is not None
        and output.failure_mode is FailureMode.TABLE_UNVERIFIED
        and getattr(p, "table_ladder_disposition", None) is not FailureMode.TABLE_UNVERIFIED
    )
    for clause in (
        None if qwen3vl_explained_unverified else _mode_clause(output),
        _corrupt_math_hybrid_clause(output),
        _judge_refusal_clause(output, provenance),
        _native_glyph_clause(p, output, provenance),
        _chart_region_clause(p),
        _table_label_clause(output),
        _scanned_figure_clause(p),
        *_chart_floor_clauses(p),
        *qwen3vl_clauses,
    ):
        if clause is None:
            continue
        clauses = _merge_clause(clauses, clause, output)
    return tuple(clauses)


def _merge_clause(
    clauses: list[VerdictClause], clause: VerdictClause, output: PageOutput
) -> list[VerdictClause]:
    """Add *clause*, collapsing it with any existing clause about the same (check, region).

    One line per (check, region): two sources naming the same failed check on the same
    region must not give the reader two lines about one thing.

    **Which one survives is decided by the page's recorded MODE, not by arrival order**, and
    that is a correction. The rule used to be "the first wins, and the order is from most
    specific to least" -- which held while the status-dependent clauses came first, and
    then slice 3 put the silent-success clauses at the front of the list and silently
    inverted it. Fable found the consequence on the 388 ``figure_words_unread`` chart pages:
    the chart clause REPLACED #1053's reason, so the page's line said "this page's chart
    ships as an image" while its recorded mode still said ``figure_words_unread`` -- the mark
    and the record contradicting each other about the same page, on 388 pages, while the log
    claimed they each gained a second reason.

    So the mode arbitrates. It is the field that explains the status (that is why the
    demotion records one), so the clause whose wording the mode vouches for is the one the
    reader should see; an incoming clause replaces an existing one only when the mode names
    the incoming one's text and not the existing one's. Where the mode names neither, the
    first still wins, which preserves the old most-specific-first behaviour for the
    mode-table clauses that are all that can reach that case.
    """
    for index, existing in enumerate(clauses):
        if existing.check is not clause.check or existing.scope != clause.scope:
            continue
        entry = _mode_entry(output)
        mode_reason = entry[2] if entry is not None else None
        if mode_reason is not None and clause.reason == mode_reason != existing.reason:
            # The page's own mode names the INCOMING clause's wording and not the one
            # already here. Replace, so the line agrees with the record.
            return [*clauses[:index], clause, *clauses[index + 1 :]]
        return clauses
    return [*clauses, clause]


def _covered_checks(
    leading: list[str], page_num: int, ships_nothing_else: bool
) -> tuple[set[Check], set[tuple[Check, str]]]:
    """What the marks ALREADY at the top of this page state, in two parts.

    The first set is the checks a LEGACY line states. Those are region-blind: every legacy
    family states a page-level or single-table fact and none carries a region ordinal, so
    the caller cannot know which table one is about, and a clause whose scope names a region
    is therefore never suppressed by them.

    The second set is the exact ``(check, scope)`` pairs the CANONICAL lines state, read off
    the lines themselves. A canonical line names one check about one region and may suppress
    only that pair -- it used to be mapped to ``frozenset(Check)``, which let the first line
    written to a two-clause page silence the second.
    """
    covered: set[Check] = set()
    pairs: set[tuple[Check, str]] = set()
    matched_any = False
    for line in leading:
        for family in families_of(line, page_num):
            matched_any = True
            if family == "canonical_unchecked":
                parsed = parse_canonical_mark(line, page_num)
                if parsed is not None:
                    pairs.add(parsed)
            elif family == "page_failed":
                covered |= page_failed_coverage(ships_nothing_else)
            else:
                covered |= FAMILY_COVERAGE.get(family, frozenset())
    if matched_any:
        # ANY disclosure at the top supersedes the fail-closed "no reason was recorded"
        # line. The fallback means socr could not name the failed check in its own fields;
        # a legacy mark has already named something to the reader, so adding a generic
        # line above a specific one is strictly worse for them -- and for a
        # ``[page N failed: …]`` body it is harmful, since a line above the marker stops
        # the page reading as one. The verdict still RECORDS the fallback clause; only its
        # line is withheld, which is why this lives in emission and not in derivation.
        covered.add(Check.UNKNOWN_CHECK)
    return covered, pairs


#: #1187's two modes. Both are recorded for a figure a page names and does not show, and
#: both are explained by the same ``figure_text`` clause; they differ only in whether the
#: outcome can change on a later run (see ``PERMANENTLY_UNRESOLVABLE_MODES``).
_FIGURE_LANE_MODES: frozenset[FailureMode] = frozenset(
    {FailureMode.FIGURE_NOT_SHOWN, FailureMode.FIGURE_RENDER_FAILED}
)


def _status_is_explained(
    output: PageOutput,
    p: Any,
    provenance: Any,
    event_kinds: frozenset[str],
    clauses: tuple[VerdictClause, ...],
) -> bool:
    """Does anything in this page's record name WHY its status is not SUCCESS?

    Not "are there clauses". A silent-success clause says something true about the page but
    nothing about its status -- it would be there on a SUCCESS page too -- so it cannot
    discharge the fail-closed duty on its own. That was the hole: a page demoted by a
    status-only guard that names nothing (``_apply_ditto_guard``) plus an attach event came
    out with exactly ``{equation_fidelity=UNKNOWN}``, the fallback stayed silent, and the
    page then looked entirely unresolvable to the resume exception.

    Two things can explain the status, and the first is why the demotion records a mode:

    * the failure MODE maps to a check. This covers the ticket's own demotion on every pass
      after the first -- the mode clause may be DEDUPED away as a duplicate of the
      silent-success clause, which is correct for emission and would be wrong to read as
      "nothing explains the status", so the mode is asked directly rather than inferred
      from the surviving clause list;
    * a clause came from somewhere other than the silent-success set -- a flag, the judge,
      the ladder.
    """
    if _MODE_CLAUSES.get(output.failure_mode) is not None:
        return True
    if output.failure_mode is FailureMode.NATIVE_NUMERIC_DEFECT:
        return any(c.check is Check.NATIVE_NUMERIC_DEFECT for c in clauses)
    # #1187: the one demotion whose mode deliberately has no ``_MODE_CLAUSES`` row, because
    # its lane's state survives a resume and so the real clause is re-derived every pass (see
    # the note where the row would be). The status is explained when that clause is present --
    # asked here rather than given a row, because a row would publish a SECOND, page-scoped
    # clause about the same fact. Without this the fail-closed fallback fired on a page whose
    # reason WAS named, which is the hole this helper exists to close, not to open.
    # BOTH of this lane's modes, not just the first (round 5, Argon P1-2b). The two were
    # split apart so a deterministic outcome could be permanent while a transient crop
    # failure is retried; they are explained by the SAME clause, and naming one of them here
    # made the other's page gain the fail-closed ``unknown`` clause on the second pass --
    # measured: pass 1 ``[figure_text, text_layer_numbers]``, pass 2 the same plus
    # ``unknown``, with the page's bytes unchanged. The record and the marks disagreeing
    # about one page is the exact conflation ``build_page_verdict`` exists to prevent.
    if output.failure_mode in _FIGURE_LANE_MODES:
        return any(
            c.check is Check.FIGURE_TEXT and str(c.scope).startswith("figure:") for c in clauses
        )
    # #1185: a mode whose clause wording names the page's own numbers cannot sit in
    # ``_MODE_CLAUSES`` (a fixed reason there would REPLACE the named one in
    # ``_merge_clause``). It is explained when the clause it records is present.
    #
    # Two independent early returns, deliberately: a page can carry BOTH a figure it does not
    # show and numbers its layer disputes, and the mode records only the one that demoted it
    # first. Each asks about its own clause, so neither lane's answer depends on the other's.
    check = LAYER_CHECK_MODES.get(output.failure_mode)
    if check is not None and any(c.check is check for c in clauses):
        return True
    status_free = set(silent_success_clauses(output, p, event_kinds))
    return bool([c for c in clauses if c not in status_free])


def build_page_verdict(
    page_num: int,
    output: PageOutput,
    p: Any,
    published: PageVerdict | None = None,
    provenance: Any = None,
    event_kinds: frozenset[str] = frozenset(),
    page_events: Any = (),
) -> PageVerdict:
    """What is TRUE about this page: every check that did not pass.

    Deliberately independent of what is already written on the page. An earlier draft
    reduced the verdict by the marks already at the top, which made the verdict of a
    re-finalized page come out EMPTY -- the page kept its mark while its sidecar said
    CHECKED, and the resumed re-flush differed from the first flush byte for byte
    (``test_sidecar_bytes_unchanged_after_resumed_run_reflushes``). Suppression belongs to
    the mark EMISSION, not to the verdict: see :func:`marks_to_write`.

    ``published`` is the verdict a previous run wrote to this page's sidecar. When present
    it WINS, because two clause inputs do not survive a resume --
    ``PageOutput.table_label_unverified`` is not serialized, and slice 3's escalation
    predicate reads ``p.attempts``, which resume rebuilds as the single frozen winner. A
    recomputed verdict would silently drop them and the page would come back from a resume
    looking cleaner than it left. This mirrors the existing rule that a restored page keeps
    the base disposition its original run published.
    """
    if published is not None:
        derived_qwen3vl = (
            _qwen3vl_table_header_clauses(output, event_kinds, page_events)
            if output.status is not PageStatus.SUCCESS
            else ()
        )
        if published.clauses or output.status is PageStatus.SUCCESS:
            if derived_qwen3vl:
                merged = list(published.clauses)
                for clause in derived_qwen3vl:
                    merged = _merge_clause(merged, clause, output)
                return replace(published, page_num=page_num, clauses=tuple(merged))
            return replace(published, page_num=page_num)
        # A published verdict that says CHECKED on a page that is NOT SUCCESS cannot both
        # be true. "Not SUCCESS means at least one clause" is the invariant the whole
        # ticket rests on, and it must hold by construction here rather than depend on
        # resume rule (a) having refused every sidecar that could carry such a pair -- a
        # rule in another module, which a future skip path could widen without ever
        # touching this file. So the page falls through to the fail-closed clause and the
        # reader is told the page is unconfirmed, which is the conservative direction.
        # #1506 item 3: a derived qwen3vl clause already explains a WARNING whose mode is
        # the qwen guard's TABLE_UNVERIFIED -- the fail-closed clause would only repeat
        # "something failed" beside the specific reason, so it is not added.
        qwen_explains_warning = (
            bool(derived_qwen3vl)
            and output.status is PageStatus.WARNING
            and output.failure_mode is FailureMode.TABLE_UNVERIFIED
        )
        if not qwen_explains_warning:
            logger.warning(
                "#1145: p%d carried a published verdict with no clause while shipping %s; "
                "falling back to the fail-closed clause",
                page_num,
                output.status.value,
            )
        fallback_clauses: list[VerdictClause] = (
            [] if qwen_explains_warning else [_fallback_clause(output)]
        )
        for clause in derived_qwen3vl:
            fallback_clauses = _merge_clause(fallback_clauses, clause, output)
        return PageVerdict(page_num=page_num, clauses=tuple(fallback_clauses))
    clauses = derive_clauses(output, p, provenance, event_kinds, page_events=page_events)
    # Fail-closed: the page is not CHECKED and nothing in the clause set names WHY ITS
    # STATUS IS WHAT IT IS. 34 pages of run 23117187 reach this. Deleting it is a mutant the
    # suite must kill.
    #
    # The condition is "no clause explains the status", not "no clauses at all", and the
    # difference is a hole this ticket opened and Fable found. Slice 3 derives the
    # silent-success clauses for EVERY status (it had to -- see the idempotence finding in
    # the slice-3 log), so a page demoted by a STATUS-ONLY guard that sets no failure mode
    # -- ``_apply_ditto_guard`` is one, and it names no check anywhere -- and which also
    # carries an attach event came out with exactly ``{equation_fidelity=UNKNOWN}``. Not
    # empty, so the fallback stayed silent, and the page then looked to
    # ``_resume_verdict_is_permanently_unverifiable`` like a page whose every clause is
    # unresolvable: restored for ever under a reason that is not the one that demoted it,
    # where before this ticket it was re-OCR'd. 0 corpus pages and plainly reachable.
    #
    # A silent-success clause says something true about the page but nothing about its
    # STATUS -- it would be there on a SUCCESS page too. So it cannot discharge the
    # fail-closed duty, and the status still needs a reason.
    if output.status is not PageStatus.SUCCESS and not _status_is_explained(
        output, p, provenance, event_kinds, clauses
    ):
        clauses = (*clauses, _fallback_clause(output))
    return PageVerdict(page_num=page_num, clauses=clauses)


def marks_to_write(
    verdict: PageVerdict,
    leading: list[str],
    ships_nothing_else: bool,
) -> list[str]:
    """Which of the verdict's lines this page still needs at the top.

    A clause a mark already at the top STATES is not written again -- that keeps the
    reader's page to one disclosure per fact, and keeps an already-marked page
    byte-identical. A clause scoped to a REGION is never suppressed: no legacy mark carries
    a region ordinal, so a withheld Table 1's marker must not be read as covering a
    rendered, corrupted Table 2 (measured: 192 pages ship prose beside such a marker).

    Idempotent by construction, and NOT because a canonical line covers everything -- it
    covers exactly the ``(check, scope)`` it names, which is what round 2 corrected. On a
    second pass each line already written is in *leading*, ``parse_canonical_mark`` reads
    its own pair back off it, and so every clause already disclosed is suppressed by its own
    line and nothing is written. That is why ``leading_mark_blocks`` must return EVERY
    leading mark line rather than the first block: with per-pair coverage, a second clause
    whose line sat in the second block would otherwise be re-emitted on every pass.
    """
    covered, pairs = _covered_checks(leading, verdict.page_num, ships_nothing_else)
    wanted = [
        c
        for c in verdict.clauses
        if (c.check, c.scope) not in pairs and (c.scope != SCOPE_PAGE or c.check not in covered)
    ]
    ordered = sorted(wanted, key=lambda c: (c.check.value, c.scope))
    return [c.mark(verdict.page_num) for c in ordered]
