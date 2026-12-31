"""Per-document execution ledger + reproducibility manifest.

A manifest records, for every page of a document, (a) an *input fingerprint*
that captures everything determining what the output should be, and (b) a
*blob_ref* pointing at the frozen winning ``PageOutput`` in the content-addressed
``BlobStore``.

Two distinct jobs, deliberately not conflated (this was the load-bearing
correction from the design review):

  - **Replay** = reconstruct the document by fetching cached blobs. NO engine is
    invoked, so output is bit-identical regardless of VLM non-determinism or
    provider model drift. This is what ``socr replay`` does.
  - **Invalidation** = decide whether a cached page is still trustworthy. The
    fingerprint covers the rendered-image hash (not just PDF bytes — a renderer
    upgrade changes pixels), render params, engine id + model version, prompt
    template, and the normalizer/assembly versions. If any component changes, the
    fingerprint changes and the entry is known-stale; a fresh ``socr agent`` run
    can re-OCR only those pages.

The manifest is a plain JSON file; the blobs live in the BlobStore. Together they
are the corpus's reproducible record.
"""

# This file is the compatibility surface of the W3-02 split: an import that looks unused
# here is a re-export that callers and tests still reach as socr.core.manifest.<name>.
# ruff: noqa: F401

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import shutil
from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field, replace
from enum import Enum
from pathlib import Path

from ocr_output_contract import (
    PAGE_MARKER_RE,
    assemble_pages,
    run_fingerprint,
    split_native_pages,
)

from socr.core.cache import BlobStore
from socr.core.document import DocumentHandle
from socr.core.marks import (
    CANONICAL_MARK_RE,
    DISPUTED_TABLE_MARK_RE,
    leading_mark_blocks,
    DOCUMENT_FAILED_MARK_RE,
    PAGE_UNCHECKED_MARK_RE,
    SOCR_MARKER_RE,
    UNACCEPTED_OUTPUT_MARK_RE,
    UNVERIFIED_TABLE_MARK,
    UNVERIFIED_TABLE_MARK_RE,
    row_binding_unverifiable_table_mark,
    Check,
    CheckResult,
    is_canonical_mark,
    parse_canonical_mark,
)
from socr.core.page_predicates import (
    BORN_DIGITAL_KEEP_SENTENCES_FLAG,
    BORN_DIGITAL_NATIVE_TEXT_FLAG,
    BORN_DIGITAL_PROSE_RECOVERED_FLAG,
    NATIVE_TEXT_FLAGS,
    PROSE_RECOVERED_FLAGS,
    PROSE_RECOVERY_FLAGS,
    SCANNED_NATIVE_TEXT_FLAG,
    SCANNED_PROSE_RECOVERED_FLAG,
    SelectionProvenance,
    _KEEP_SENTENCES_PROSE_RECOVERY_TAIL,
    _MODEL_READING_PROVENANCES,
    _NATIVE_TEXT_LANES,
    _NATIVE_TEXT_TAIL,
    _PAGE_FAILED_ANY_RE,
    _PAGE_FAILED_IMAGE_RE,
    _PROSE_RECOVERY_TAIL,
    _UNACCEPTED_OUTPUT_MARK_EXCLUDED_PROVENANCES,
    _base_engine_name,
    _is_prose_recovery_body,
    _positive_judge_refusal_evidence,
    d3_superseded_note,
    engine_ships_native_text,
    is_page_failed_marker,
    judge_timeout_note,
    native_math_damage_ships,
    prior_ocr_layer_found,
    retained_prior_ocr_layer,
    socr_marker,
)
from socr.core.result import (
    JUDGE_OUTCOME_COMPLETED,
    JUDGE_OUTCOME_EXCEPTION,
    JUDGE_OUTCOME_SOURCE_EVIDENCE,
    JUDGE_OUTCOME_TIMEOUT,
    JUDGE_OUTCOME_VERIFIER_ERROR,
    REJECTION_AMBIGUOUS_DEFERRED,
    REJECTION_JUDGE_ONLY,
    REJECTION_VERIFIER_ERROR,
    WITNESS_REJECT_MODES,
    FailureMode,
    PageOutput,
    PageStatus,
)
from socr.core.native_paragraphs import NativeVocabulary, reflow_native_prose
from socr.core.native_numeric_defects import has_unresolved_native_numeric_defect
from socr.core.verdict import PRIOR_OCR_MODEL_REASON, PRIOR_OCR_NATIVE_REASON
from socr.core.pass_trace import TraceEntry
from socr.core.verdict import (
    ENGINE_NATIVE_MATH,
    JUDGE_ONLY_REASON,
    PageVerdict,
    build_page_verdict,
    build_pass_trace,
    marks_to_write,
    resumed_verdict_with_judge_only_clause,
)
from socr.core.state import DocumentState, PageState, layer_is_admissible_evidence

# W3-02: the modules split out of this file. Every name they define is re-exported
# here, so ``socr.core.manifest.<name>`` is the same object it always was.
from socr.core.disposition import (
    FinalizedPageRecord,
    PageDisposition,
    PageEnding,
    PagePrimaryReason,
    _FinalizedPageRecord,
    _PROVENANCE_TO_DISPOSITION,
    provenance_to_disposition,
)
from socr.core.manifest_ledger import (
    ASSEMBLY_VERSION,
    AssetRef,
    MANIFEST_SCHEMA_VERSION,
    Manifest,
    ManifestEntry,
    NORMALIZER_VERSION,
    PAGE_TIMING_EXCLUSIVE_KEYS,
    PageFingerprint,
    _WholeDoc,
    _whole_doc_page_texts,
    coerce_page_timings,
    compute_image_hash,
    exclusive_timings_sum,
    rollup_page_timings,
)
from socr.core.structure_selection import (
    D3_SUPERSEDING_REJECTIONS,
    REGION_COVERAGE_MIN_SHARE,
    RowShapeOutcome,
    _ALPHA_TAIL_WORD_RE,
    _COVERAGE_IMAGE_REF_RE,
    _COVERAGE_PAGE_MARK_RE,
    _DETERMINISTIC_REJECT_REASON_PREFIXES,
    _MIN_DAMAGED_FLOOR_ALPHA_CHAR_RATIO,
    _MIN_DAMAGED_FLOOR_WORD_RECALL,
    _STRIKETHROUGH_MARKUP_RE,
    _TRAILING_DOWNLOAD_FOOTER_RE,
    _append_row_corroboration_event_if_changed,
    _apply_row_corroboration_disclosure,
    _candidate_passes_damaged_floor_gates,
    _collapsed,
    _corroborated_table_block_digests,
    _corroborated_tables_digest,
    _coverage_parts,
    _coverage_parts_to_carry,
    _credential_sha256_text,
    _grid_authored_attempt,
    _grid_reading_attempt,
    _grid_shaped_attempt,
    _invisible_text_suspect,
    _model_attempt_ran,
    _native_text_with_appends,
    _per_block_corroboration_evidence,
    _reconcile_saved_body_corroboration,
    _row_corroborated_grid_winner,
    _row_corroboration_scan,
    _row_shape_reconciliation,
    _splice_unverified_row_markers,
    _strict_grid_authored_pool,
    _table_block_layout,
    _truncated_candidate_events,
    _truncated_grid_reading_ids,
    _union_bbox,
    coverage_parts,
    corrupt_math_hybrid_eligible,
    d3_floor_kept_model_output,
    d3_no_model_reading,
    detector_boxes_complete,
    figure_words_unread_suspect,
    flagged_model_page_output,
    garbled_math_suspect,
    glyph_short_model_output,
    glyph_short_reading_may_ship,
    damaged_native_reading_may_ship,
    judge_rejected_model_output,
    missing_glyph_phrase,
    native_blocks_corrupt_math_hybrid,
    native_has_positive_glyph_or_byte_damage,
    strip_trailing_download_footer,
    unrecovered_corrupt_math_suspect,
    kept_table_flag_note,
    kept_table_grid_defect,
    minus_as_digit_suspect,
    missing_strikethrough_redline_suspect,
    native_prose_layout_suspect,
    output_encodes_strikethrough,
    output_reaches_native_tail,
    table_not_reconstructed_suspect,
    text_coverage_unknown_suspect,
    text_ink_unread_suspect,
)
from socr.core.credential_admission import (
    CREDENTIAL_BLOCKING_EVENT_KINDS,
    CREDENTIAL_NON_BLOCKING_EVENT_KINDS,
    _MISSING_JUDGE_VERDICT_OUTCOMES,
    _credential_admission_refusal,
    credentialed_judge_timeout_winner,
    judge_timeout_candidate,
    native_untrusted_judge_timeout,
    page_judge_timeout_attempt,
    reading_digests,
    rejection_of_reading,
    restored_credentialed_judge_timeout_winner,
    superseding_rejection,
)
from socr.core.prose_floor import (
    CHART_FLOOR_EMPTY_BODY,
    CHART_FLOOR_NO_BBOXES,
    CHART_FLOOR_NO_PANELS,
    CHART_FLOOR_PAGE_ROTATED,
    CHART_FLOOR_PANELS_READ,
    CHART_FLOOR_PROBE_FAILED,
    CHART_FLOOR_PROBE_NOT_RUN,
    CHART_FLOOR_PROBE_UNAVAILABLE,
    FLOOR_LINE_ORDER_NOTE,
    LINE_ORDER_NOTICE,
    PRIOR_OCR_MARK_REASON,
    PRIOR_OCR_MODEL_MARK_REASON,
    SCANNED_PROSE_RECOVERED_NOTE,
    _IMAGE_REF_PATH_RE,
    _LINES_WITHHELD_MARK,
    _LINE_WITHHELD_MARK,
    _NATIVE_BLOCK_ACTIVE,
    _NATIVE_INLINE_ACTIVE,
    _ORDERED_LIST_MARKER_RE,
    _PITCH_FLOAT_REL_TOL,
    _RECOVERED_FURNITURE_RE,
    _TABLE_EMISSION_FAILED_RE,
    _TABLE_EVENT_PREFIXES,
    _WITNESS_CACHE,
    _WITNESS_CACHE_DOCUMENTS,
    _all_native_text,
    _band_centre_in,
    _band_line,
    _body_has_born_digital_banner,
    _document_witness,
    _each_table_box_sane,
    _escaped_native_line,
    _is_restored_prose_recovery,
    _is_stored_pre_1270_floor,
    _native_order_boxes,
    _native_order_prose_body,
    _native_text_line_body,
    _order_tokens,
    _page_flags_a_table,
    _page_prose_partition,
    _prose_follows_native_order,
    _record_chart_floor_abstention,
    _record_chart_floor_probe,
    _restored_floor_body_holds,
    _row_pitch,
    _structure_outside_boxes,
    _table_bbox_sane,
    _table_continuation_lines,
    _without_floor_credential,
    _witness_lookup_failed,
    boxless_failed_table_text,
    floor_page_image_ref,
    has_line_order_notice,
    native_prose_floor_text,
    native_region_text,
    native_text_flag,
    no_table_detection,
    page_failed_marker,
    page_image_link,
    page_saw_an_unplaced_table,
    page_ships_its_own_page_image,
    prior_ocr_masked_body,
    prose_recovered_flag,
    prose_recovery_is_born_digital,
    reading_holds_a_table,
    table_bbox_sanity_verdict,
    table_floor_credential_holds,
    table_floor_digest_of,
)
from socr.core.finalization import (
    DISPUTED_TABLE_MARK_VALUE_CAP,
    QWEN3VL_TABLE_HEADER_UNVERIFIED_DETAIL,
    QWEN3VL_TABLE_HEADER_UNVERIFIED_KIND,
    SAVED_FLOOR_BODY_REJECTED,
    _FIGURE_PRESENCE_CROP_KINDS,
    _FIGURE_PRESENCE_RENDER_FAILED_KIND,
    _FIGURE_PRESENCE_SHIPPED_KIND,
    _FIGURE_RENDER_FAILED_KIND,
    _HTML_TABLE_TAG_RE,
    _TABLE_EPOCH_RESET_KINDS,
    qwen3vl_table_count,
    _FIGURE_RENDER_FAILED_KINDS,
    _FIGURE_UNCAPTIONED_LOST_KIND,
    _HTML_TABLE_CLOSE_RE,
    _HTML_TABLE_OPEN_RE,
    _HTML_TAG_IN_REASON_RE,
    _IMAGE_ONLY_LINE_RE,
    _JUDGE_REFUSAL_NO_REASON_RECORDED,
    _KEPT_JUDGE_REJECTION_FAILURE_MODE_PROVENANCES,
    _LADDER_TERMINAL_FAILURE_MODES,
    _MARKER_FAMILY_REASONS,
    _PAGE_TOP_BANNER_RES,
    _UNACCEPTED_OUTPUT_MARK_REASON_CAP,
    _VERDICT_DERIVED_MODES,
    _a_floor_set_this_mode,
    _append_qwen3vl_table_header_event,
    _apply_chart_region_guard,
    _apply_damaged_layer_guard,
    _apply_ditto_guard,
    _apply_halt_unprocessed_guard,
    _apply_label_unverified_guard,
    _apply_line_order_note,
    _apply_math_font_unrecovered_guard,
    _apply_native_paragraphs,
    _apply_qwen3vl_table_header_guard,
    _apply_scanned_figure_guard,
    _apply_table_emission_guard,
    _apply_unaccepted_output_mark,
    _apply_unresolved_math_guard,
    _apply_unshipped_figure_guard,
    _apply_unverified_table_mark,
    _certified_floor_bodies,
    _disputed_mark_values,
    _failure_mode_for_kept_judge_rejection,
    _finalize_best_output_unverified,
    _has_independent_two_reader_table_verification,
    _is_bare_floor_body,
    _is_standalone_qwen3vl_lane,
    _neutralise_unaccepted_mark_reason,
    _ordered_page_marks,
    _page_num_of,
    _record_rejected_saved_body,
    _recovery_facts_of_saved_body,
    _same_body_modulo_marks,
    _shipped_marker_reason,
    _split_page_top_banners,
    _stamp_kept_judge_rejection_failure_mode,
    _table_start_lines,
    _unaccepted_mark_reason_from_output,
    _warn_audit_failed_success_status,
    _with_page_top_banners,
    _writer_bodies,
    disputed_table_mark,
    page_unchecked_mark,
    recertify_floor_body,
    unaccepted_output_mark,
    without_page_top_banners,
)

logger = logging.getLogger(__name__)


def _reaches_structure_class_branch(p) -> bool:
    """Whether ``_winning_page_output`` would actually reach the S1
    structure-class branch for this page, mirroring EVERY precondition that
    branch sits behind, in the SAME order, rather than a subset of them.

    BLOCKING 2 on #269: the prior version reproduced only the early-return
    short-circuit and then unconditionally returned True -- so a page whose
    ``best_output`` was never a clean non-native pass (e.g. any AUDIT_FAILED
    or born-digital-with-no-native-text page) satisfied this gate regardless
    of ``is_structure_class()``, born-digital status, or whether the D3/#263
    fail-closed floors or #259's flagged-model substitution actually fired
    first. Concrete fallout: a PROSE page with a refused model GFM landed in
    ``structure_class_model_pages`` and flipped the document to
    AUDIT_FAILED while ``_winning_page_output`` shipped native SUCCESS and
    never entered the S1 branch at all; a D3-floor page's bucket claimed a
    model grid shipped when the real winner was the fail-closed ERROR
    marker; a #259 page's bucket described the undemoted attempt rather
    than the ``replace()`` copy that actually ships.

    Fixed by walking the SAME branches ``_winning_page_output`` walks, in
    the same order, so a caller outside that function (the document-level
    buckets in ``_phase_assemble``) cannot disagree with what the manifest
    actually ships. ``_winning_page_output`` itself now calls this function
    for its own S1 entry-point check instead of duplicating it inline, so
    the two cannot drift apart again.
    """
    if p.best_output and p.best_output.audit_passed:
        winning_engine = p.best_output.engine or ""
        native_distrusted = winning_engine.startswith("native") and (
            p.is_structure_class()
            or getattr(p, "native_table_unverifiable", False)
            or getattr(p, "native_table_structure_defective", False)
            or getattr(p, "native_table_header_unattributed", False)
        )
        native_text_shredded = winning_engine.startswith(_NATIVE_TEXT_LANES) and getattr(
            p, "native_rotated_text_shredded", False
        )
        # #1156: the page's text layer is an EARLIER OCR run. It may ship -- under a mark
        # -- but never as a clean pass, which is what this short-circuit would make it.
        #
        # Scoped to ``_NATIVE_TEXT_LANES`` for the reason stated directly above, which
        # round 1 proved applies here too (Grok 2): this clause lived in
        # ``native_distrusted``, gated on the ``native`` prefix alone, and the chart lane's
        # engine is ``chart_asset`` -- so a passing chart winner on a flagged page returned
        # here with the whole layer as its body. The chart lane ships ``native_text``, so a
        # flag about ``native_text`` has to cover it.
        prior_ocr_layer_in_a_native_lane = winning_engine.startswith(
            _NATIVE_TEXT_LANES
        ) and prior_ocr_layer_found(p)
        # GH-671: a judge-cleared but TRUNCATED best_output (ends mid-emission,
        # per ``_truncated_grid_reading_ids``) is a non-native distrust case
        # this predicate's original three conditions never covered -- it is
        # not native, so ``native_distrusted``/``native_text_shredded`` cannot
        # fire, and the resume flag is unrelated. Mirrors
        # ``_select_page_output_tagged``'s own gate exactly so the two never
        # disagree on when this branch is reachable (see this function's own
        # docstring).
        best_output_truncated = id(p.best_output) in _truncated_grid_reading_ids(p)
        # MAJOR 7(b): resume collapses ``p.attempts`` to the single frozen
        # winner (``_restore_terminal_page_state``), so a resumed run's own
        # attempt list can no longer prove a non-native rung authored a grid
        # on the run that actually produced this winner. The persisted flag
        # (set at flush time, restored on resume -- see ``PageState``) is
        # this predicate's only source of truth for that case; a live run
        # never sets it, so it is inert everywhere else.
        if not (
            native_distrusted
            or native_text_shredded
            or prior_ocr_layer_in_a_native_lane
            or best_output_truncated
            or getattr(p, "structure_class_model_kept_on_resume", False)
        ):
            return False
    # Everything below mirrors, in order, the preconditions
    # ``_winning_page_output`` itself checks before reaching the S1 branch:
    # born-digital native text (the branch's own containing ``if``), the
    # TR-3 D3 fail-closed floor, the #263 rotated-shredded floor, and #259's
    # flagged-model substitution. Any one of these means the S1 branch is
    # never reached for this page -- a different, earlier return ships.
    if not (p.is_born_digital and p.native_text):
        return False
    # #1266 commit 3 / merge gate: mirrors the D3 entry (no attempt needed; a failed table
    # with no model reading enters too).
    if p.native_table_structure_failed and (
        getattr(p, "native_table_unverifiable", False)
        or getattr(p, "native_table_header_unattributed", False)
        or d3_no_model_reading(p)
    ):
        return False
    if getattr(p, "native_rotated_text_shredded", False):
        return False
    if flagged_model_page_output(p) is not None:
        return False
    if not p.is_structure_class():
        return False
    return any(not (a.engine or "").startswith("native") for a in p.attempts)


def _structure_class_truncated_candidates(p) -> tuple[tuple[str, str], ...]:
    """TICKET-A2 (#645): ``(engine, candidate_id)`` pairs dropped as truncated
    for this page's S1 branch, in candidate order.

    Each dropped candidate gets a stable ``candidate_id`` (attempt slot plus
    content digest) so two distinct same-engine attempts that both truncate
    keep separate drop events while repeated ``_select_page_output_tagged``
    calls deduplicate cleanly.
    """
    if not _reaches_structure_class_branch(p):
        return ()
    truncated_ids = _truncated_grid_reading_ids(p)
    if not truncated_ids:
        return ()
    attempt_slots = {id(att): f"attempt:{idx}" for idx, att in enumerate(p.attempts)}
    seen: set[int] = set()
    dropped: list[tuple[str, str]] = []
    for out in [p.best_output, *p.attempts]:
        if out is None or id(out) in seen or not _grid_reading_attempt(out):
            continue
        seen.add(id(out))
        if id(out) in truncated_ids:
            slot = attempt_slots.get(id(out), "best_output")
            digest = hashlib.sha256((out.text or "").encode("utf-8")).hexdigest()[:16]
            dropped.append((out.engine or "", f"{slot}:{digest}"))
    return tuple(dropped)


def structure_class_truncated_engines(p) -> tuple[str, ...]:
    """TICKET-A2 (#645): engines dropped as truncated for this page's S1
    branch, in candidate order, for the caller's ``candidate_truncated``
    audit event.

    Mirrors ``structure_class_grid_corroboration``'s own gate
    (``_reaches_structure_class_branch``) so the two functions describe the
    same page consistently. Empty when nothing was dropped -- including the
    "every candidate truncates" case, where TICKET-A2 says nothing is dropped
    by design.
    """
    return tuple(engine for engine, _ in _structure_class_truncated_candidates(p))


def structure_class_grid_corroboration(p):
    """TICKET-A1b (#634): the ``(RowCorroboration, region_kind, coverage_share)``
    detail behind ``structure_class_grid_winner``'s corroboration-fallback
    winner, for the caller's per-row surfacing (markdown splice + audit
    event). ``region_kind`` is ``"bbox_union"`` or ``"page"`` (round 2:
    which region the winner was actually scored against, after the
    coverage-based widening check); ``coverage_share`` is the bbox union's
    own pre-widen ``native_numeric_rows / total`` ratio, or ``None`` if the
    winning candidate had no numeric body rows to divide by.

    ``None`` unless ``structure_class_grid_winner`` actually shipped a
    fallback candidate -- mirrors its own gating (``_reaches_structure_class_branch``,
    empty strict pool) so the two functions can never disagree about which
    page this applies to.
    """
    if not _reaches_structure_class_branch(p):
        return None
    if _strict_grid_authored_pool(p):
        return None
    corroborated = _row_corroborated_grid_winner(p)
    if corroborated is None:
        return None
    _out, rc, region_kind, coverage_share = corroborated
    return rc, region_kind, coverage_share


def structure_class_text_table_declined(p) -> bool:
    """TICKET (#714) round 2: did the numeric-row corroboration route turn a
    candidate away because the page is a TEXT table it cannot speak for?

    True when this page reaches the structure-class branch, the strict
    grid-authored pool is empty (so the corroboration fallback is the route
    that would have run), that route seated no winner, and at least one
    candidate which HAD cleared A1a's row corroboration was declined with
    ``RowShapeOutcome.NOT_RECONCILABLE_TEXT_TABLE``.

    Clearing A1a first is what makes this a distinct fact rather than a
    restatement of "nothing corroborated". A candidate with no bindable
    numeric rows at all never reaches the row-shape check: A1a returns
    ``clears=None`` and it is dropped earlier, so the page floors under the
    ordinary exhausted reason, which is the truthful one for it. What this
    predicate names is narrower and is the case Astra measured: a text-bearing
    table whose small numeric subset DOES corroborate, so the route would have
    admitted it, while nothing in that evidence speaks to its prose cells.

    Read by ``_select_page_output_tagged``'s floor to stamp the page's own
    ``FailureMode.ROW_SHAPE_NOT_RECONCILABLE_TEXT_TABLE`` and selection tag,
    so an operator reads "this page needs a page acceptance or a table
    credential" instead of "every model failed".
    """
    if not _reaches_structure_class_branch(p):
        return False
    if _strict_grid_authored_pool(p):
        return False
    scan = _row_corroboration_scan(p)
    if scan is None:
        return False
    scored, declined = scan
    if scored:
        return False
    return any(outcome is RowShapeOutcome.NOT_RECONCILABLE_TEXT_TABLE for _out, outcome in declined)


def structure_class_grid_winner(p) -> PageOutput | None:
    """S1 case (i): the grid-authoring model attempt a structure-class page ships.

    Ranks every qualifying attempt by ``(audit_passed, confidence,
    word_count)`` and takes the best -- MAJOR 4 on #269: the prior version
    walked ``reversed(p.attempts)`` and took the LAST qualifying one, so a
    refused earlier attempt with a better reading could lose to a later,
    worse one purely by ladder position (and if native would have beaten
    that worse grid, shipping it is a text regression the 7/8 measurement
    does not license). ``best_output`` is checked first regardless -- the
    agentic scorer already judged it the most trustworthy attempt, a
    judgement rather than an ordering, and #259's own tie-break defers to it
    the same way.

    Returned UNCHANGED, body untouched, flagged only per its own status (S1
    spec, verbatim) -- unlike the #259 branch, S1 case (i) does not demote on
    a copy, because there is no binder yet (R2) to justify a stronger warning
    than whatever the ladder's own routing already left on the attempt. This
    function mutates nothing either way: ``audit_passed`` is the
    winner-SELECTION flag, not a page-quality flag, and flipping it on the
    stored attempt discards the page (the #252 round-1 defect).

    TICKET-A1b (#634) case (i)-b: when the strict pool above is empty, falls
    back to ``_row_corroborated_grid_winner`` -- a candidate the strict pool
    discarded but whose rows measurably reproduce the native page, per
    A1a's row-corroboration check. Consult
    ``structure_class_grid_corroboration(p)`` for the detail behind that
    winner (share, unbound rows) when this returns one.
    """
    if not _reaches_structure_class_branch(p):
        return None
    strict_pool = _strict_grid_authored_pool(p)
    if strict_pool:
        if p.best_output in strict_pool:
            return p.best_output
        return max(strict_pool, key=lambda out: (out.audit_passed, out.confidence, out.word_count))
    corroborated = _row_corroborated_grid_winner(p)
    return corroborated[0] if corroborated is not None else None


def structure_class_floor_applies(p) -> bool:
    """S1/P2 case (iii): whether the structure-class branch demotes THIS
    page's winner to the fail-closed floor (ERROR/audit_passed=False).

    Exported so ``_phase_assemble``'s document-level buckets (``pages_ok``,
    the audit log, the CLI summary) can see this demotion too. Nothing in
    ``_score_per_page``'s upstream scoring touches ``p.best_output`` for this
    case -- a clean-looking, unflagged native table is exactly what that
    scorer misses (the 2026-08-20 measurement: the winner-side chain up to
    this point -- ``native_verifier``, ``source_evidence``, header anchors --
    compares numeric multisets, blind to binding loss) -- so
    ``p.best_output.audit_passed`` stays True and a bucket keyed off it alone
    would silently miss the page. CLAUDE.md: a failure must surface at every
    level, not just one.

    ``_reaches_structure_class_branch`` is the single unified gate (BLOCKING 2
    on #269) and already checks ``is_structure_class()`` and R3 (at least one
    non-native model rung ran -- inlined as its own final ``return``, not a
    separate named predicate) itself, in the same order ``_winning_page_output``
    does -- this function's own job is only to ask whether that gate passes and
    no attempt authored a usable grid (``structure_class_grid_winner`` returns
    ``None``).
    """
    if not _reaches_structure_class_branch(p):
        return False
    return structure_class_grid_winner(p) is None


def chart_floor_replacement(state, page_num: int, p, *, marker_line: str, png_ref: str):
    """#1155: a LAZY builder for the chart body a floored page ships.

    Returns a zero-argument callable, or ``None`` when this page is not one the
    chart reader can speak for. The floor invokes the callable only once it has
    decided the page would otherwise ship the bare whole-page marker, and only
    after its /Rotate guard -- so a page taking any other branch renders no crop
    and writes no file. The first version rendered eagerly at the call site, before
    those checks (#1155 PR 1 review, Astra 1 / Argon 1).

    The prose comes from ``native_prose_floor_text`` with the page's CHART regions
    added to the withheld boxes, so nothing drawn inside a chart can ship as loose
    text. The crops are rendered once here and passed in, so the picture a mark
    claims is one that exists on disk.
    """
    try:
        from socr.core.pdf import open_pdf
        from socr.figures.chart_reader import read_chart_page
        from socr.tables.reconstruct import chart_region_bboxes
    except Exception:  # pragma: no cover - import guard
        return None

    # Round 2 (Argon 3) / round 4 (Argon 2): a page whose winner is ALREADY a finalized
    # prose recovery is not a page shipping a bare marker -- re-finalizing it through
    # this lane recomputed a body from ``native_words``, which a restored page does not
    # carry, and so dropped its prose, its banner and its d3 ref.
    #
    # Round 2 returned ``None`` here, which was WORSE than the bug it fixed: the caller
    # reads ``chart_floor is None`` as "this page has no chart body" and returns the bare
    # whole-page marker, so the frozen recovery was erased rather than merely recomputed
    # (measured by Argon on 2015-09-17 p22: the note, the banner and all four crops gone,
    # ``scanned_prose_recovered`` True -> False). The #649 round-2 ruling is that the
    # FROZEN RESULT STANDS, and ``_select_page_output_tagged``'s D3 branch implements it
    # by keeping ``p.best_output.text`` (see the ``d3_text = best_output_text`` arm).
    # This lane now does the same thing, with the same credential:
    # ``_is_restored_prose_recovery`` requires both the typed field this module sets and
    # this module's own banner in the bytes, neither of which a model attempt can forge.
    if _restored_floor_body_holds(p, page_num):
        frozen = (p.best_output.text or "") if getattr(p, "best_output", None) else ""
        if not frozen:
            # No bytes to keep: fall through to the caller's bare marker rather than
            # return a builder that would hand it an empty body.
            return None
        return lambda: frozen

    pdf_path = getattr(getattr(state, "handle", None), "path", None)
    if pdf_path is None:
        _record_chart_floor_probe(p, {"outcome": CHART_FLOOR_PROBE_UNAVAILABLE})
        return None
    try:
        with open_pdf(pdf_path) as doc:
            if page_num - 1 >= doc.page_count:
                _record_chart_floor_probe(p, {"outcome": CHART_FLOOR_PROBE_UNAVAILABLE})
                return None
            bboxes = list(chart_region_bboxes(doc[page_num - 1]))
            if not bboxes:
                # #1269: the census can disagree with the production boxer (framed
                # thin-stroke clusters); record what it said, None if it raised.
                try:
                    from socr.figures.extractor import has_chart_marks

                    census = bool(has_chart_marks(doc[page_num - 1]))
                except Exception:
                    census = None
                _record_chart_floor_probe(
                    p, {"outcome": CHART_FLOOR_NO_BBOXES, "census_chart_marks": census}
                )
                return None
            reading = read_chart_page(doc[page_num - 1], bboxes, page_num=page_num)
    except Exception:
        logger.warning("#1155: chart floor probe failed for p%d", page_num, exc_info=True)
        _record_chart_floor_probe(p, {"outcome": CHART_FLOOR_PROBE_FAILED})
        return None
    if not reading.panels:
        _record_chart_floor_probe(
            p,
            {
                "outcome": CHART_FLOOR_NO_PANELS,
                "regions": len(bboxes),
                "refusals": {str(i): r for i, r in sorted(reading.refusals.items())},
            },
        )
        return None
    _record_chart_floor_probe(
        p,
        {
            "outcome": CHART_FLOOR_PANELS_READ,
            "regions": len(bboxes),
            "panels": len(reading.panels),
        },
    )

    def _build() -> str | None:
        from socr.figures.chart_regions import render_chart_region_crops
        from socr.figures.chart_witness import floor_replacement_body

        recovered = native_prose_floor_text(
            p,
            page_num,
            marker_line=marker_line,
            png_ref=png_ref,
            extra_withheld_boxes=bboxes,
        )
        # #1144 round 5's gate, on the prose itself and before any mark is added:
        # recovered text that does not follow the page's own reading order is not
        # this page's prose, and must not ship however well the chart read.
        order_refused = False
        if recovered and not _prose_follows_native_order(
            recovered, getattr(p, "native_text", "") or ""
        ):
            recovered = ""
            order_refused = True
        figures_dir = getattr(state, "figures_dir", None)
        # Rendered ONCE per page. Selection runs again on a re-finalize and on a
        # resume -- and even when a ``saved_text`` override is about to discard
        # its result -- so without this the crops are re-rendered each time
        # (Astra 3). The renderer is deterministic, so a repeat produced the same
        # bytes under the same names; what it wasted was the work and the writes.
        pictures = getattr(p, "chart_floor_pictures", None)
        if pictures is None:
            pictures = {}
            if figures_dir is not None:
                try:
                    for asset in render_chart_region_crops(pdf_path, page_num, bboxes, figures_dir):
                        index = int(getattr(asset, "region_index", 0))
                        if getattr(asset, "rendered", False):
                            pictures[index] = f"![chart region {index}]({asset.rel_path})"
                        else:
                            pictures[f"error:{index}"] = (
                                getattr(asset, "error", "") or "render failed"
                            )
                except Exception as exc:
                    logger.warning("#1155: crop render failed for p%d: %s", page_num, exc)
            try:
                p.chart_floor_pictures = pictures
            except Exception:  # pragma: no cover - a read-only stand-in in tests
                pass
        # Round 2 (Argon 4): the prose lane marks EVERY withheld run, which on these
        # pages is 3-6 identical failure blocks plus the page image each time. Say it
        # once, page-scoped, and carry the image once.
        from socr.figures.chart_witness import (
            clause_mark,
            collapse_withheld_runs,
            order_refused_record,
            region_clause_records,
        )

        prose, withheld_record, page_image = collapse_withheld_runs(
            recovered or "", marker_line, png_ref, page_num
        )
        if order_refused:
            # Round 2 (Astra P1): the refusal above set ``recovered = ""``, and the
            # full-page image was embedded in that string -- so a page whose prose was
            # refused shipped chart crops and NOTHING to read its text from, beside no
            # statement that any text had been withheld. The image is the page's backup
            # and does not depend on the prose being accepted; the refusal gets its own
            # page-scoped line, because this lane may not withhold a page's whole text
            # silently. ``collapse_withheld_runs`` cannot speak for this case: it was
            # handed the emptied string, so it counted no runs and returned no image.
            page_image = png_ref or None
            withheld_record = order_refused_record()
        # Round 4 (Astra P2): ONE list of records for everything this lane states about
        # the page -- the per-region outcomes and the page-scoped coverage failure -- so
        # that the page's lines and the page's verdict are rendered and recorded from the
        # same objects. Round 3 recorded the regions only, and the page-scoped line
        # existed as a string nothing could read back.
        # #1184 PR 2: the gate needs this document's OWN projection table, which
        # is printed on another page, and the variable this figure is about,
        # which its caption names. Both are read HERE rather than beside the
        # chart reading above, so the builder stays lazy: a page that never
        # reaches this branch pays nothing for them (#1155 round 4).
        decisions: dict = {}
        try:
            from socr.core.pdf import open_pdf as open_witness_pdf
            from socr.figures.chart_witness import (
                WITHHELD_NO_VARIABLE,
                PanelDecision,
                decide_panel,
                figure_variable,
            )

            panels = (reading.panels or {}).items()
            with open_witness_pdf(pdf_path) as witness_doc:
                variable = figure_variable(witness_doc[page_num - 1])
            if not variable:
                # No variable, no binding, so no counts whatever the document
                # holds: scanning it for a table is pure cost here (PR #1199
                # review). The reason still has to name the CAPTION as what is
                # missing -- saying the document carries no table would be
                # false of a document that does.
                decisions = {
                    index: PanelDecision(False, WITHHELD_NO_VARIABLE) for index, _ in panels
                }
            else:
                witness = _document_witness(pdf_path, page_num)
                decisions = {
                    index: decide_panel(
                        panel,
                        witness,
                        variable,
                        region_index=index,
                        region_count=len(bboxes),
                    )
                    for index, panel in panels
                }
        except Exception:
            # No witness means no counts, never counts without one. The reason
            # has to say THAT, not the old "not yet wired to an output path",
            # which stopped being true when the counts went on (PR #1199).
            logger.warning("#1184: witness lookup failed for p%d", page_num, exc_info=True)
            decisions = {index: _witness_lookup_failed() for index in (reading.panels or {})}
        region_records = region_clause_records(
            page_num,
            region_pictures=pictures,
            reading=reading,
            region_count=len(bboxes),
            decisions=decisions,
        )
        lane_records = [*region_records, *([withheld_record] if withheld_record else [])]
        try:
            body = floor_replacement_body(
                None,
                page_num,
                prose,
                region_pictures=pictures,
                reading=reading,
                region_count=len(bboxes),
                extra_marks=([clause_mark(page_num, withheld_record)] if withheld_record else []),
                page_image=page_image,
                region_records=region_records,
                decisions=decisions,
            )
        except Exception:
            logger.warning("#1155: chart body build failed for p%d", page_num, exc_info=True)
            return None
        if not body:
            return None
        # Round 2 (both seats): the per-region outcomes RECORDED, not only rendered. The
        # verdict seam reads them back (``core.verdict._chart_floor_clauses``) and
        # publishes them on the sidecar, so a consumer learns per region what this page
        # did and did not check without parsing the page's mark strings. Written only
        # once a body exists, so the record cannot claim regions for a page that kept
        # its bare marker.
        try:
            p.chart_floor_clauses = tuple(lane_records)
        except Exception:  # pragma: no cover - a read-only stand-in in tests
            pass
        return body

    return _build


def structure_class_floor_text(
    p,
    page_num: int,
    *,
    chart_floor: Callable[[], str | None] | None = None,
    chart_floor_offered: bool = True,
) -> str:
    """P2 / GH-317 / GH-520: fail-closed text for an exhausted structure-class page.

    Every table on the page becomes the standard unverifiable-table marker plus
    the ``d3_floor_png_ref``. The page's prose survives ONLY when the page's
    tables can be enumerated independently of the parser that produced them;
    otherwise the whole page becomes the marker and no native byte ships.

    #1266 B1: it serves TWO endings. The S1 structure-class ending, and the TR-3 D3
    regional ending (``SelectionProvenance.UNVERIFIABLE_TABLE_NATIVE``), whose
    ``splice_all_table_regions`` / ``splice_failed_table_regions`` calls it replaced. That
    ending is born-digital only, so it always takes the geometry floor below; each caller
    records the recovery on its own ``PageOutput`` (``scanned_prose_recovered`` plus the
    audit note) from the banner in what this returns. The GH-520 history that follows is
    the S1 ending's; on born-digital pages the splice it describes is retired (#1266).

    Why the guard is what it is
    ---------------------------
    Cold review rounds 1 and 2, finding 1. Round 1 shipped a regional splice via
    ``splice_all_table_regions``, which proves only that it replaced every block
    ITS OWN PARSER could find -- so a page with two detected tables, one emitted
    as valid GFM and the other collapsed to ragged lines, replaced the parseable
    one and shipped the collapsed one inside text labelled "preserved prose".
    Round 1's fix required coverage against ``native_table_region_count`` /
    ``native_table_region_identities``, which does not close it: those are
    recorded by ``_verify_regions`` over ``table_regions``, and ``table_regions``
    is built only from SUCCESSFUL reconstructions. A sibling that failed
    reconstruction is absent from the count, so the check agrees with the very
    parser it is meant to audit.

    P2 therefore removed the splice entirely and accepted the cost -- the page's
    prose -- as a known limitation, pending an independent signal.

    GH-520 records that signal: ``detected_table_count`` / ``detected_table_bboxes``
    come from ``find_tables()`` at detection time, before reconstruction runs, so
    a table that failed to parse is still counted. The splice returns behind it.

    What the guard requires
    -----------------------
    All four of these, or the whole page floors:

    * at least one table was detected -- a zero count is no evidence, not a
      licence (a borderless table seen only by the lane-cooccupancy pass
      contributes no bbox and is not counted at all, so zero is common);
    * every detected table has a usable bbox
      (``count == len(bboxes)``) -- a table nobody can point at cannot be shown
      to be covered;
    * **every detected table was successfully reconstructed**
      (``native_table_region_count == count``);
    * the parser found exactly that many blocks
      (``len(find_table_blocks(text)) == count``).

    The third condition is the one that carries the argument, and it is the
    exact inversion of round 1's mistake. Round 1 compared the parser's region
    count against ITSELF, which is circular. Comparing it against the DETECTION
    count is not: it asks "did reconstruction produce a region for every table
    the detector found", and a sibling that collapsed makes the two disagree.

    Without it, counting blocks is not enough (cubic P1 on #571): a page with
    two detected tables, one of them collapsed and never parsed, plus an
    unrelated pipe-shaped prose block, has two parsed blocks and two detected
    tables. The counts match by coincidence, the splice replaces the two blocks
    it can see, and the collapsed table ships as preserved prose -- round 1's
    bug exactly. That is why an earlier draft of this docstring was wrong to say
    equal counts establish "no detected table is missing from the parser's block
    list". They do not. The reconstruction-count agreement does.

    What it still does not claim
    ----------------------------
    Block *i* is not proven to be the text of bbox *i*. A markdown block carries
    no geometry, so the ordering is document order and nothing verifies the
    pairing. The guard does not need that pairing: it establishes that every
    detected table has a reconstructed region AND that the parser sees exactly
    as many blocks as there are tables, and ``splice_all_table_regions``
    then replaces every block it finds. Which marker landed on which table is
    not a property anything downstream reads.
    """
    # #1156 round 1 (r-uben 1b, the cell the Fed run hits): prose recovery ships the
    # page's own ``native_text`` around the table markers, and on a flagged page that text
    # is an EARLIER OCR run -- measured on gh520's own two-table fixture, the recovered
    # prose carried "3 to 3 Y, per cent" and "$400 million", byte-identical to the
    # unflagged page apart from the banner. The owner's interim rule is that such a page
    # ships no prior-layer text and no numbers, so the recovery is refused here and the
    # page keeps the whole-page marker plus its image. The table marker and the image are
    # unaffected, which is what keeps this narrow: only the prose is withheld.
    #
    # Grok measured the SAME path and saw a whole-page marker; both are right. Recovery
    # only runs when the GH-520 guard passes (count > 0, boxes == count, a sane bbox, a
    # parsed block per table). Guard fails -> marker, which is what Grok hit; guard passes
    # -> prose, which is what r-uben hit, and what a real minutes page with parseable
    # tables does.
    if prior_ocr_layer_found(p):
        # ``prose_recovery=False`` is NOT the lever here: that flag only governs what the
        # REFUSAL path returns, so a page whose GH-520 guard PASSES splices its prose
        # whatever it is set to (measured: the flagged and unflagged arms were identical
        # with it off). The whole-page marker plus the page image is what this helper
        # already ships whenever isolation is unprovable, so returning it here introduces
        # no new ending -- it withholds the prose and keeps the marker and the image.
        d3_marker = f"[page {page_num} failed: unverifiable table — see image]"
        png_ref = getattr(p, "d3_floor_png_ref", "")
        return f"{d3_marker}\n\n{png_ref}" if png_ref else d3_marker
    # #1266 replay. A page rebuilt from its sidecar has boxes but no ``native_words``
    # (a live-run cache, #652 P2a), so the geometry below cannot be recomputed and must not
    # be re-decided. When the persisted winner IS this lane's own born-digital recovery --
    # the typed credential ``_is_restored_prose_recovery`` checks, not forgeable by a model
    # attempt -- the frozen body stands, byte for byte. Only the born-digital banner is
    # replayed here; a scan recovery keeps today's behaviour. With neither words nor a
    # frozen recovery the call below fails CLOSED (whole-page marker).
    if not (getattr(p, "native_words", None) or []) and _restored_floor_body_holds(p, page_num):
        frozen = (p.best_output.text or "") if getattr(p, "best_output", None) else ""
        if frozen and _body_has_born_digital_banner(frozen, page_num):
            return frozen
    born_digital = bool(getattr(p, "is_born_digital", False))
    return table_floor_text_for_source(
        p,
        page_num,
        getattr(p, "native_text", "") or "",
        prose_recovery=True,
        chart_floor=chart_floor,
        # #1266 review: Argon #4 asked that keep-sentences require ADMISSIBLE layer evidence
        # (``prior_ocr_layer_suspect``, the union that includes a FAILED scan). That is
        # OVERRULED by #1156's recorded exception: "unknown is not a finding", so on a failed
        # scan alone the page keeps its layer's prose under the mark (0 of 318 probe pages).
        # The owner's keep-sentences scope excludes only POSITIVE prior-OCR pages, which
        # ``prior_ocr_layer_found`` already sent to the whole-page marker above. So every
        # other born-digital page, suspect or not, takes the same lane: the GH-520 splice is
        # retired (keeping it for a suspect page would keep the leak #1266 removes), the
        # shared gate applies, and the body is keep-sentences.
        geometry_floor=born_digital,
        # #1269 x #1266: only the S1 ending offers a chart floor. The D3 ending and the
        # withheld-table floor never do, so they must not record that one declined.
        chart_floor_offered=chart_floor_offered,
    )


def withheld_table_floor_text(
    p, page_num: int, *, recovery: bool = True, fallback_marker: str | None = None
) -> str:
    """#1266 merge gate: what ships when a page's table is WITHHELD. Never a text splice.

    The shared floor for every caller that withholds a table outside the two #1266 endings:
    the TABLE_WITHHELD ladder guard, the nothing-produced ending, and #1271's row-binding
    early return. Each used ``table_floor_text_for_source`` with ``geometry_floor=False``,
    i.e. the GH-520 text splice over some text (a model winner's, or ``native_text``): the
    parsed GFM blocks became markers and every other line shipped, so a parsed grid beside
    an un-parsed ``Loose 7.7 8.8`` row shipped the loose row (Astra, PR #1273 gate, P0).

    * A born-digital page with no POSITIVE prior-OCR finding, and ``recovery`` True: the
      #1266 geometry floor, exactly ``structure_class_floor_text`` (shared gate,
      keep-sentences body, banner, marker plus page image; the frozen typed replay when the
      words are gone and the winner is this lane's own recovery; otherwise fail closed).
      This does not substitute the page's text for a model's reading: it WITHHOLDS the
      reading and ships the page's own words under the floor banner, as ending A does once
      every rung has failed.
    * Every other page (a scan, a positive prior-OCR finding, ``recovery`` False) and every
      page the floor itself refuses: the whole-page marker -- *fallback_marker* when given,
      else the unverifiable-table marker plus the page image.

    The caller records a recovery on its output from the banner in what this returns
    (``_is_prose_recovery_body``), as the two endings do.
    """
    d3_marker = f"[page {page_num} failed: unverifiable table — see image]"
    png_ref = getattr(p, "d3_floor_png_ref", "") or ""
    whole_page = (
        fallback_marker
        if fallback_marker is not None
        else (f"{d3_marker}\n\n{png_ref}" if png_ref else d3_marker)
    )
    if not recovery or not getattr(p, "is_born_digital", False) or prior_ocr_layer_found(p):
        return whole_page
    body = structure_class_floor_text(p, page_num, chart_floor_offered=False)
    return body if _is_prose_recovery_body(body, page_num) else whole_page


def table_floor_text_for_source(
    p,
    page_num: int,
    source_text: str,
    *,
    fallback_marker: str | None = None,
    prose_recovery: bool = False,
    chart_floor: Callable[[], str | None] | None = None,
    geometry_floor: bool = False,
    chart_floor_offered: bool = True,
    refusals: list[str] | None = None,
) -> str:
    """The GH-520 coverage check plus splice, over ANY source.

    #1266: ``geometry_floor=True`` is the BORN-DIGITAL structure-class floor. It RETIRES the
    GH-520 text splice: ``splice_all_table_regions`` replaces only the parsed GFM blocks, so
    every un-parsed table line shipped verbatim (2002-12-10 greenbook-part1 p10: header words
    and 16 one-token rows inside the box; 2002-09-24 greenbook-part2 p94: 9 data rows below a
    header-only box). With the flag set this function never splices: it takes the recovery
    lane (``prose_recovery`` must be True or the page is the whole-page marker), behind the
    shared geometry gate in ``_refused``. ``source_text`` is not consulted in that mode.
    The same flag selects the body rule (``keep_sentences``): a band outside every box ships
    unless it is mostly numerals.
    Default False keeps every other caller byte-for-byte as before.

    #1266 merge gate: the only remaining caller is ``structure_class_floor_text``. The P1
    withhold guard and the nothing-produced ending described below no longer splice; they
    call ``withheld_table_floor_text``. The history is kept for the conditions' rationale.

    Factored out of ``structure_class_floor_text`` for P1's withhold path,
    which must splice the SELECTED output's text -- a model winner, not
    necessarily the native layer. Substituting ``p.native_text`` there would
    ship a different page's bytes than the one selection chose.

    B1 / #591 extended this to a fifth call site (the ``page_failed`` ending,
    ``_select_page_output_tagged``'s no-text-anywhere fallback) via
    ``fallback_marker``: that caller wants its own whole-page marker text
    (``page_failed_marker``, "no usable OCR output") on a guard failure, not
    this function's D3-style "unverifiable table" default -- the page may
    have failed for a reason that has nothing to do with a table at all.
    Every early return below uses it in place of the D3 marker when given;
    the SPLICE itself is unaffected (the D3 marker still stamps each
    covered table region, unchanged, because the guard passed there).

    The conditions themselves are unchanged and unweakened: they are the
    argument, and ``structure_class_floor_text``'s docstring is where that
    argument lives. ``_table_bbox_sane`` (B1) adds two more: a bbox that is
    structurally not the table it claims to bound (too small or too large)
    fails closed the same as an uncovered or unreconstructed one.
    """
    d3_marker = f"[page {page_num} failed: unverifiable table — see image]"
    png_ref = getattr(p, "d3_floor_png_ref", "")
    whole_page = (
        fallback_marker
        if fallback_marker is not None
        else (f"{d3_marker}\n\n{png_ref}" if png_ref else d3_marker)
    )

    def _refuse(reason: str) -> str:
        """The whole-page marker, with the reason recorded when the caller asked (#1261).

        ``refusals`` is a replay hook: a measurement passes a list and reads back which gate
        refused each page, so a gate is relaxed against the recorded reasons rather than a
        guess. Production callers pass nothing and nothing is recorded.
        """
        if refusals is not None:
            refusals.append(reason)
        return whole_page

    def _refused() -> str:
        """#1144: what ships when the GH-520 splice is refused.

        The splice needs each detected table paired with a parsed block, and on
        a page where reconstruction produced no region at all (Coca-Cola CDP
        2022 p77: ``native_table_region_count == 0`` against two detected
        tables) no pairing exists, so it is refused -- correctly. Until now the
        refusal also destroyed the page's PROSE, which no table ever touched:
        p77 shipped ~100 bytes of marker in place of 1,053 exact characters.

        ``native_prose_floor_text`` is the owner's own mechanism for exactly
        that (#649 / #652, ratified 2026-09-10), and it needs no pairing: it
        withholds by the page's own baseline bands, and since #1144 by the
        page's detected table BOXES as well, so no table content ships as loose
        text. It is offered only to the NATIVE caller (``prose_recovery=True``
        from ``structure_class_floor_text``). P1's withhold path passes a model
        winner's text and must not reach it -- shipping a model's prose from a
        floored page is the design the owner closed unmerged in PR #1047.
        """
        if not prose_recovery:
            return _refuse("no_prose_recovery")
        # #1144: a page whose native table lane GH-147 refused for rotation has
        # a ``get_text()`` order that is not its reading order, so this lane's
        # "prose" is confetti. Measured on GH-147's own rotated fixture, which
        # recovered "content despite / genuine / grid / sentence a / as rotated"
        # -- and whose ``native_rotated_text_shredded`` is False, so #263's
        # guard does not cover it. The bare marker is the honest floor there.
        if getattr(p, "native_table_lane_refused_rotated", False) or getattr(
            p, "native_rotated_text_shredded", False
        ):
            return _refuse("rotated_lane")
        # #1144 (owner ruling, 2026-10-15): the recovery runs ONLY when the page
        # has at least one detected table box.
        #
        # What withholds table content here is the box rule in
        # ``partition_prose_bands`` -- the band's numeral count cannot see a
        # table whose cells are words ("Yes"/"No", a fixed-effects row), so the
        # BOX is the only thing standing between such a table and shipping as
        # loose text with its columns collapsed. With no box the rule is not
        # merely weaker, it is absent.
        #
        # Measured on run 23192118's 808 structure-class floors: of the 674
        # pages the ungated recovery gave prose to, 430 (64%) had
        # ``detected_table_count == 0``, and 41 of those shipped a flattened
        # categorical row -- "Call FE Yes Yes Yes Yes Yes"
        # (gow_larcker_zakolyukina p53), "Date fixed effects No Yes No Yes No"
        # (binsbergen_grotteria p59). 41 is a floor: the detector behind it
        # requires two adjacent Yes/No tokens and sees nothing of a table whose
        # cells are other short words. socr's own GH-520 note already says a
        # borderless table "contributes no bbox and is not counted at all, so
        # zero is common", so this is the normal case, not a corner.
        #
        # The boxes themselves are the predicate, not ``detected_table_count``:
        # they are what the withholding rule consumes, and resume clears both
        # together when the geometry is unusable (``orchestrator.py:15054``).
        # A page with no box keeps today's bare marker plus page image -- no
        # worse than main, and fail-closed.
        # #1144 round 7 (repo reviewer, raised three times; cubic P1 4284621795).
        # This asked only "is the box list non-empty", which FAILS OPEN on the
        # very disagreement that routes a page here: ``_refused()`` is reached
        # from ``len(detected_bboxes) != detected_count`` below, so a page with
        # count=2 and ONE box arrives with a non-empty list and its unboxed
        # table's word cells ship as prose. ``_detect_table_regions``'s own
        # contract is to fail closed when the two disagree, and GH-520 already
        # requires ``count == len(bboxes)`` for the splice; the recovery lane
        # needs the same, because the box rule can only withhold what a box
        # covers.
        _boxes = getattr(p, "detected_table_bboxes", None) or []
        _count = getattr(p, "detected_table_count", 0)
        if not detector_boxes_complete(p):
            # #1155: a page with no usable table box withheld EVERYTHING --
            # prose, pictures and the chart reading alike -- and 9 Fed SEP pages
            # shipped 103 characters of marker and nothing else. When the chart
            # READER can speak for the page, it recovers prose through this same
            # #1144 lane with the chart regions added to the withheld boxes, and
            # ships the chart's pictures and one mark per region.
            #
            # Round 2 (Astra 2, Argon 2, P0): the first version returned a body
            # built from ``native_text`` VERBATIM here, which on a chart page is
            # the chart's own y-axis ticks and shredded bin labels -- measured as
            # 149 loose numeric lines on 2010-04-28 p15, and on 2015-09-17 p22 a
            # dump of every bin endpoint from -0.37 to 4.37 -- shipped beside a
            # mark saying values were not shipped. It also fired BEFORE the
            # /Rotate guard below and on partial inventories. Both are fixed by
            # going through ``_chart_prose_floor`` AFTER that guard, with the
            # chart regions as withheld boxes: nothing inside a chart region can
            # ship as loose text, by geometry rather than by pattern.
            # Round 2 (Astra P1, Argon 2): a PARTIAL inventory is not an absence of
            # tables. ``_count=2`` with one box means a table box is MISSING, and the
            # chart boxes cannot protect a table nobody drew a box around -- an
            # unboxed row of word cells then ships as loose prose. The chart floor is
            # offered only where there is no table evidence at all. Measured: all 12
            # real Fed SEP pages this lane reaches have ``_count == 0`` and no boxes,
            # so this costs none of them; both reviewers' partial-inventory cases were
            # CONSTRUCTED states, not pages in either corpus.
            if _count != 0 or _boxes:
                return _refuse("boxes_incomplete")
            if chart_floor is None:
                # #1269 records why the chart floor kept the bare marker. A caller that never
                # offers a chart floor (``chart_floor_offered=False``: the #1266 D3 ending and
                # ``withheld_table_floor_text``) has no chart decision to explain.
                if chart_floor_offered:
                    _record_chart_floor_abstention(p)
                return _refuse("no_boxes_no_chart_floor")
            if int(getattr(p, "page_rotation", 0) or 0) % 360 != 0:
                # Same refusal the normal lane makes below, applied before the
                # chart lane too: on a /Rotate page the box coordinates and the
                # word coordinates are in different spaces.
                return _refuse("rotated_page")
            # The order gate is applied INSIDE the builder, to the recovered prose
            # alone. It cannot be applied here: this body leads with socr's own
            # canonical mark lines, which are not page content and which the gate
            # does not recognise, so gating the assembled body refuses every page
            # and the lane never fires.
            chart_body = chart_floor()
            if not chart_body:
                _record_chart_floor_abstention(p, empty_body=True)
                return _refuse("chart_floor_empty")
            # Record that this body came from the chart floor, so the generic
            # chart-preservation pass skips it: that pass anchors crops on the
            # in-chart words this lane deliberately withheld (Argon 3).
            try:
                p.chart_floor_body = True
                p.chart_floor_body_this_selection = True
            except Exception:  # pragma: no cover - a read-only stand-in in tests
                pass
            return chart_body
        # #1144 round 4, P0 (Fable, PR #1158). ``native_words`` are
        # ``get_text("words")`` -- UNROTATED coordinates -- while
        # ``detected_table_bboxes`` come from ``find_tables()`` in ROTATED ones.
        # On a /Rotate 90 page the box rule therefore compares two different
        # spaces and matches nothing, and the reproduction ships the Yes/No grid
        # as prose: boxes at x=516..626, the answers at x=400. Both rotation
        # flags above stay False because the TEXT is upright; only the page is
        # turned. 31 of run 23192118's 808 structure-class floors are /Rotate 90
        # (pdflscape appendix tables), 15 of them with a box.
        #
        # Refusing, not transforming. ``page.rotation_matrix`` would map the
        # words into the boxes' space and is the better answer, but it is a new
        # geometry path on a lane whose whole purpose is to not ship table
        # content, and it is #1159's to make. Until then these pages keep the
        # marker plus picture -- no worse than main.
        if int(getattr(p, "page_rotation", 0) or 0) % 360 != 0:
            return _refuse("rotated_page")
        # #1144 round 4's two-column refusal lived here and is GONE. It asked
        # ``reconstruct.page_column_gutter`` whether a prose band straddled the
        # page's own gutter -- a proxy for "would this band weld two columns".
        # Round 5's order gate below asks the question directly, against the
        # page's own reading order, and measurement says the proxy adds nothing:
        # over all 808 structure-class floors of run 23192118, the gutter check
        # refuses ZERO pages the order gate would not. Two predicates for one
        # property is the shape that drifts, so the proxy goes and the direct
        # test stays. (It was also only partial: a full-width line makes the
        # gutter detector fail closed by design, so jorda p9 passed it.)
        if geometry_floor:
            # #1266 shared gate, BEFORE recovery. A box whose own content fails the sanity
            # check is not the table it claims to bound (p94: a header-only box), and table
            # structure printed OUTSIDE every box is a table no box protects. Both ship the
            # whole-page marker and the page image, never text. Missing evidence is not a
            # pass: ``_each_table_box_sane`` and ``_structure_outside_boxes`` both fail closed
            # without words.
            if not _each_table_box_sane(p):
                return _refuse("box_unsane")
            if _structure_outside_boxes(p):
                return _refuse("structure_outside")
        recovered = native_prose_floor_text(
            p,
            page_num,
            marker_line=d3_marker,
            png_ref=png_ref,
            keep_sentences=geometry_floor,
        )
        if not recovered:
            return _refuse("no_recoverable_prose")
        # #1144 round 5: the last word belongs to the page's own reading order.
        native_text = getattr(p, "native_text", "") or ""
        if not _prose_follows_native_order(recovered, native_text):
            # #1261: the bands body welded columns. On the born-digital geometry floor the
            # SAME shippable words are re-emitted in the layer's own line order, after the
            # box sanity and structure-outside gates above have already passed. It is
            # held to the same order gate; a page it cannot satisfy keeps the whole-page marker.
            if geometry_floor:
                in_order = _native_order_prose_body(
                    p, page_num, marker_line=d3_marker, png_ref=png_ref
                )
                if in_order and _prose_follows_native_order(in_order, native_text):
                    return in_order
                # #1374 (owner ruling): the band order cannot be confirmed, so the words ship
                # in the order the PDF layer stores them, every box still withheld, the page
                # still marked, and a body that cannot satisfy the same order check keeps the
                # whole-page marker.
                line_order = _native_order_prose_body(
                    p, page_num, marker_line=d3_marker, png_ref=png_ref, table_span=False
                )
                if line_order and _prose_follows_native_order(line_order, native_text):
                    return line_order
            return _refuse("order_gate")
        return recovered

    if geometry_floor:
        # #1266: the splice is retired on this lane (docstring above).
        return _refused()

    source_text = source_text or ""
    if not source_text.strip():
        return _refused()

    detected_count = getattr(p, "detected_table_count", 0)
    detected_bboxes = getattr(p, "detected_table_bboxes", []) or []
    if type(detected_count) is not int or detected_count <= 0:
        return _refused()
    if len(detected_bboxes) != detected_count:
        return _refused()
    # Every detected table reconstructed. Not circular: the count on the right
    # comes from the detector, not from the parser being audited (cubic P1 on
    # #571 -- block counting alone is satisfied by coincidence).
    if getattr(p, "native_table_region_count", 0) != detected_count:
        return _refused()

    from socr.tables.reconcile import find_table_blocks

    blocks = find_table_blocks(source_text)
    if len(blocks) != detected_count:
        return _refused()

    if not _table_bbox_sane(p):
        return _refused()

    spliced = splice_all_table_regions(source_text, d3_marker, png_ref)
    return spliced if spliced else _refused()


def _select_page_output(
    state: DocumentState,
    page_num: int,
    whole_doc: _WholeDoc | None = None,
) -> PageOutput:
    """The PageOutput that should be frozen for this page.

    Thin wrapper over :func:`_select_page_output_tagged` that drops the
    selection provenance tag. Byte-identical to the pre-R7 function for every
    caller; callers that need to know WHICH ending shipped call the tagged
    form rather than re-deriving it.
    """
    return _select_page_output_tagged(state, page_num, whole_doc)[0]


def _select_page_output_tagged(
    state: DocumentState,
    page_num: int,
    whole_doc: _WholeDoc | None = None,
    *,
    text_will_be_overridden: bool = False,
) -> tuple[PageOutput, SelectionProvenance]:
    """The PageOutput that should be frozen for this page.

    Mirrors ``DocumentState.text`` selection: a passing OCR best_output wins;
    otherwise born-digital native text; otherwise text recovered from a
    whole-document CLI attempt (split on ``## Page N``); otherwise the best
    attempt we have. Native and whole-doc fallbacks are wrapped in a synthetic
    PageOutput so the manifest always records real content, never an empty page.

    The whole-doc fallback carries the CHOSEN attempt's real ``engine`` and
    ``audit_passed``/status — a blob that FAILED audit is frozen as
    ``AUDIT_FAILED`` / ``audit_passed=False``, never fabricated as SUCCESS.
    """
    p = state.pages[page_num]
    # GH-271: the corrupt-equation lane intentionally remains non-passing because
    # syntax validation cannot establish mathematical fidelity.  It is nonetheless
    # the selected region hybrid: substituting ``p.native_text`` here would erase
    # the retained crop and restore the known-corrupt glyphs.  This narrow field is
    # set only by that lane; it is not a general licence to keep rejected outputs.
    math_hybrid = getattr(p, "corrupt_math_hybrid", None)
    math_hybrid_blocked_by_table = bool(
        p.is_structure_class()
        or p.native_table_structure_failed
        or getattr(p, "native_table_unverifiable", False)
        or getattr(p, "native_table_structure_defective", False)
        or getattr(p, "native_table_header_unattributed", False)
        or getattr(p, "scanned_table_evidence_failed", False)
    )
    if (
        math_hybrid is not None
        and not getattr(p, "native_rotated_text_shredded", False)
        and not math_hybrid_blocked_by_table
        # #1156 round 1: the routing gate in ``_is_corrupt_math_recovery_page`` already
        # keeps a flagged page out of this lane, so in a fresh run ``math_hybrid`` is never
        # set on one. This is the second site, for state that did not come from this run's
        # routing: a resume restores ``corrupt_math_hybrid`` from a sidecar written before
        # that gate existed, and the grid test found the layer shipping from here. The page
        # then falls through to the floor, which costs the retained crop on such a page and
        # is the safe direction -- the crop is recoverable by re-reading, a wrong number is
        # not.
        and not prior_ocr_layer_found(p)
        and corrupt_math_hybrid_eligible(p, table_flattened=table_not_reconstructed_suspect(p))
        and math_hybrid in p.attempts
        and (math_hybrid.engine or "") == ENGINE_NATIVE_MATH
    ):
        return replace(
            math_hybrid,
            status=PageStatus.WARNING,
            audit_passed=False,
            failure_mode=(
                FailureMode.AUDIT_FAILED
                if math_hybrid.failure_mode is FailureMode.NONE
                else math_hybrid.failure_mode
            ),
        ), SelectionProvenance.CORRUPT_MATH_HYBRID
    if p.best_output and p.best_output.audit_passed:
        # A passing NATIVE best_output that also carries a table-distrust flag
        # is a CONTRADICTION, and the contradiction must lose to the flag
        # rather than short-circuit past it. Two independent ways to reach it:
        #
        # * GH-151 B1: the flag is set AFTER best_output was assigned, so a
        #   page slips through with audit_passed=True -- the PP-7-R1 shape,
        #   where a flag the manifest does not read re-stamps SUCCESS and makes
        #   the gate inert.
        # * #214: the resume ledger's fingerprint has no source-version
        #   component, so a page marked terminal SUCCESS by an older build is
        #   restored verbatim, carrying audit_passed=True next to the flag.
        #
        # Falling through re-demotes it through the normal path below. A
        # passing NON-native best_output is unaffected and returns immediately.
        winning_engine = p.best_output.engine or ""
        native_distrusted = winning_engine.startswith("native") and (
            # S1/C1: a structure-class page's native reading may NEVER author
            # the grid, unconditionally -- not only when a distrust flag
            # happened to catch it. Subsumes the three flags below for any
            # page they could ever be set on, kept as an explicit OR for
            # pages this predicate reaches by some path C2 does not cover.
            p.is_structure_class()
            or getattr(p, "native_table_unverifiable", False)
            or getattr(p, "native_table_structure_defective", False)
            or getattr(p, "native_table_header_unattributed", False)
            # #913: a native winner whose text layer reads a minus as "2" (or whose scan
            # failed) must not short-circuit to a clean pass. There is no other text to
            # ship under --native-only, so it falls through to the native fallback below:
            # same text, WARNING, never clean SUCCESS.
            or minus_as_digit_suspect(p)
            or _invisible_text_suspect(p)
            or garbled_math_suspect(p)
            or unrecovered_corrupt_math_suspect(p)
            or native_prose_layout_suspect(p)
        )
        # #263: same contradiction, for a rotated page whose native layer is
        # confetti -- but scoped to ``_NATIVE_TEXT_LANES`` rather than the
        # ``native`` prefix. The table flags above are about a native TABLE
        # reconstruction, which only the native lane performs; this flag is
        # about ``native_text`` itself, and the chart lane ships that too.
        # Without the wider scope, ``--native-only`` routed the page to the
        # chart lane and its passing winner returned here before the
        # fail-closed floor below could run.
        native_text_shredded = winning_engine.startswith(_NATIVE_TEXT_LANES) and getattr(
            p, "native_rotated_text_shredded", False
        )
        # #1156: the page's text layer is an EARLIER OCR run. It may ship -- under a mark
        # -- but never as a clean pass, which is what this short-circuit would make it.
        #
        # Scoped to ``_NATIVE_TEXT_LANES`` for the reason stated directly above, which
        # round 1 proved applies here too (Grok 2): this clause lived in
        # ``native_distrusted``, gated on the ``native`` prefix alone, and the chart lane's
        # engine is ``chart_asset`` -- so a passing chart winner on a flagged page returned
        # here with the whole layer as its body. The chart lane ships ``native_text``, so a
        # flag about ``native_text`` has to cover it.
        prior_ocr_layer_in_a_native_lane = winning_engine.startswith(
            _NATIVE_TEXT_LANES
        ) and prior_ocr_layer_found(p)
        # GH-671: a judge-cleared but TRUNCATED best_output (ends mid-emission)
        # must not win by this short-circuit either -- it is a non-native
        # distrust case neither flag above catches, and the S1 branch below
        # (reached only when this short-circuit does NOT fire) is exactly
        # where ``_strict_grid_authored_pool`` already drops a truncated
        # candidate in favour of a complete one from the wider pool. Mirrors
        # ``_reaches_structure_class_branch``'s own gate so the two agree on
        # reachability (see that function's docstring).
        best_output_truncated = id(p.best_output) in _truncated_grid_reading_ids(p)
        if not (
            native_distrusted
            or native_text_shredded
            or prior_ocr_layer_in_a_native_lane
            or best_output_truncated
        ):
            # GH-994: a flattened-table flag demotes the selected native/chart winner IN
            # PLACE. Its exact bytes ship (a re-derived fallback would keep only a
            # prefix-extending append, and could drop e.g. a ``native+equations`` body);
            # only status and failure mode change. ``audit_passed`` is the winner-selection
            # flag and stays as it was.
            winner = p.best_output
            # #1552: a ``chart_asset`` winner ships ``native_text`` alongside its chart
            # PNG, so native-text distrust predicates must demote it IN PLACE (keeping
            # ``engine="chart_asset"`` and the chart image ref intact, never clean SUCCESS).
            if (
                winning_engine.startswith(_NATIVE_TEXT_LANES)
                and not winning_engine.startswith("native")
                and winner.status is PageStatus.SUCCESS
            ):
                _chart_native_mode: FailureMode | None = None
                if _invisible_text_suspect(p):
                    _chart_native_mode = FailureMode.NATIVE_INVISIBLE_TEXT_SCAN
                elif minus_as_digit_suspect(p):
                    _chart_native_mode = FailureMode.NATIVE_MINUS_AS_DIGIT
                elif garbled_math_suspect(p) or unrecovered_corrupt_math_suspect(p):
                    _chart_native_mode = FailureMode.NATIVE_GARBLED_MATH
                elif native_prose_layout_suspect(p):
                    _chart_native_mode = FailureMode.NATIVE_PROSE_LAYOUT_CORRUPT
                if _chart_native_mode is not None:
                    winner = replace(
                        winner,
                        status=PageStatus.WARNING,
                        failure_mode=(
                            _chart_native_mode
                            if winner.failure_mode is FailureMode.NONE
                            else winner.failure_mode
                        ),
                    )
            # A numeric defect concerns the native reading, not the selection of its
            # bytes. Keep modifications such as in-place equation crops intact.
            if (
                has_unresolved_native_numeric_defect(p)
                and winning_engine.startswith(_NATIVE_TEXT_LANES)
                and winner.status is PageStatus.SUCCESS
            ):
                winner = replace(
                    winner,
                    status=PageStatus.WARNING,
                    failure_mode=(
                        FailureMode.NATIVE_NUMERIC_DEFECT
                        if winner.failure_mode is FailureMode.NONE
                        else winner.failure_mode
                    ),
                )
            if (
                table_not_reconstructed_suspect(p)
                and winning_engine.startswith(_NATIVE_TEXT_LANES)
                and winner.status is PageStatus.SUCCESS
            ):
                winner = replace(
                    winner,
                    status=PageStatus.WARNING,
                    failure_mode=(
                        FailureMode.TABLE_NOT_RECONSTRUCTED
                        if winner.failure_mode is FailureMode.NONE
                        else winner.failure_mode
                    ),
                )
            # #1053: same in-place demotion for a figure crop holding no native word.
            if (
                figure_words_unread_suspect(p)
                and winning_engine.startswith(_NATIVE_TEXT_LANES)
                and winner.status is PageStatus.SUCCESS
            ):
                winner = replace(
                    winner,
                    status=PageStatus.WARNING,
                    failure_mode=(
                        FailureMode.FIGURE_WORDS_UNREAD
                        if winner.failure_mode is FailureMode.NONE
                        else winner.failure_mode
                    ),
                )
            # #1050: uncovered text-like ink, or the check could not decide.
            if (
                (text_ink_unread_suspect(p) or text_coverage_unknown_suspect(p))
                and winning_engine.startswith(_NATIVE_TEXT_LANES)
                and winner.status is PageStatus.SUCCESS
            ):
                winner = replace(
                    winner,
                    status=PageStatus.WARNING,
                    failure_mode=(
                        (
                            FailureMode.TEXT_COVERAGE_UNKNOWN
                            if text_coverage_unknown_suspect(p)
                            else FailureMode.TEXT_INK_UNREAD
                        )
                        if winner.failure_mode is FailureMode.NONE
                        else winner.failure_mode
                    ),
                )
            # #1513: a model reading winning on a strikethrough page without encoding
            # strikethrough markup must demote to WARNING while preserving text.
            if (
                missing_strikethrough_redline_suspect(p, winner)
                and winner.status is PageStatus.SUCCESS
            ):
                winner = replace(
                    winner,
                    status=PageStatus.WARNING,
                    failure_mode=(
                        FailureMode.REDLINE_UNVERIFIED
                        if winner.failure_mode is FailureMode.NONE
                        else winner.failure_mode
                    ),
                )
            return winner, SelectionProvenance.PASSING_BEST_OUTPUT
    # GH-90: scanned-table fail-closed floor.  When the source-evidence gate
    # rejected a VLM-emitted markdown table on a scan, shipping the fluent
    # hallucination is worse than an explicit failure marker — same D3 pattern.
    if (
        not p.is_born_digital
        and getattr(p, "scanned_table_evidence_failed", False)
        and bool(p.attempts)
    ):
        d3_marker = f"[page {page_num} failed: unverifiable table — see image]"
        png_ref = getattr(p, "d3_floor_png_ref", "")

        # B1 (#591): GH-520's four-condition coverage guard
        # (table_floor_text_for_source) cannot apply to this branch -- its
        # first condition requires detected_table_count > 0, but a page
        # reaches here (``not p.is_born_digital``) precisely because native
        # table DETECTION found nothing on it (measured: Fed 1989-11-14 p3,
        # detected_table_count=0, 0 detected bboxes) -- there is no detected
        # geometry to reconcile splice_all_table_regions's blocks against.
        #
        # #652 round 10 (Astra's ruling, 2026-09-10): NO attempt is spliced
        # here at all. The mechanical check that used to stand in for the
        # missing geometry -- does the attempt's vocabulary overlap the page's
        # native words? -- was a corroboration guard, and #652 is the record of
        # it failing that job in six different shapes. The last one closes the
        # question rather than narrowing it again: a page in this branch is
        # here BECAUSE something flagged a table on it, and a native layer with
        # no printed numeral and no detected bbox does not establish that the
        # table is absent -- a text-only Bank/Status table has neither, and its
        # own institution names were vouching for an invented sentence beside
        # the marker. Nothing available on this page distinguishes a table's
        # vocabulary from its prose's, so the attempt is refused without
        # consulting it: an OCR attempt whose audit already flagged
        # HALLUCINATION ships no prose from this branch.
        #
        # This costs the page no TEXT. What the branch ships is #649's native
        # recovery just below -- the page's own trusted text layer, flagged,
        # with every withheld band replaced in place by the marker -- or the
        # bare marker where even that cannot be proven. What is refused is the
        # MODEL's wording, which is the only thing the corroboration check ever
        # authorised. Model-prose salvage on such a page needs independent
        # source evidence for the region AND its transcription (#707), not
        # another vocabulary or geometry threshold.
        d3_text = None
        best_output_text = (p.best_output.text or "") if p.best_output else ""

        # #649: no attempt could be spliced -- on this page's own fixture
        # because the attempt emitted the table as column runs and authored no
        # markdown table at all, so there was no block to work around. The
        # marker then shipped ALONE and took the page's prose with it. Recover
        # that prose from the page's own trusted text layer instead, with the
        # withheld numeric bands replaced in place by the same marker. Returns
        # None whenever it cannot prove what it would be shipping, which
        # leaves the bare marker exactly as before.
        prose_recovered = False
        if d3_text is None and _restored_floor_body_holds(p, page_num):
            # #649 round 2 (Astra): a page RESTORED from its terminal sidecar
            # has already shipped this recovery, and the words it was built
            # from are gone -- ``native_words`` is a live-run cache the sidecar
            # deliberately does not carry. Recomputing therefore returned None
            # and the finalized body was replaced by the bare marker: a
            # transient missing cache erased text that had already shipped.
            # The frozen result stands. It is not recomputed and not
            # second-guessed; the evidence that it IS this lane's own output
            # is the audit note socr wrote on it, which a model attempt cannot
            # forge, plus the banner in the bytes.
            d3_text = best_output_text
            prose_recovered = True
        if d3_text is None:
            d3_text = native_prose_floor_text(p, page_num, marker_line=d3_marker, png_ref=png_ref)
            prose_recovered = d3_text is not None

        if d3_text is None:
            d3_text = f"{d3_marker}\n\n{png_ref}" if png_ref else d3_marker

        source = p.best_output
        return PageOutput(
            page_num=page_num,
            text=d3_text,
            status=PageStatus.ERROR,
            engine=source.engine if source else "qwen",
            audit_passed=False,
            judge_reason=getattr(source, "judge_reason", "") or "" if source else "",
            judge_outcome=getattr(source, "judge_outcome", "") or "" if source else "",
            judge_accepted=getattr(source, "judge_accepted", None) if source else None,
            rejection_class=getattr(source, "rejection_class", "") or "" if source else "",
            # #649: the recovery is a fact about what shipped, so it is
            # recorded where the corpus reads it, not only in the bytes. The
            # page stays ERROR with its own failure mode either way -- prose
            # coming back does not mean the table was read.
            audit_notes=([SCANNED_PROSE_RECOVERED_NOTE] if prose_recovered else []),
            # The credential the restore path actually reads (see
            # ``_is_restored_prose_recovery``). The note above is for readers;
            # this is for the machine, and only this module sets it.
            scanned_prose_recovered=prose_recovered,
            # #1266: typed provenance for the TABLE_WITHHELD guard's keep-as-is shortcut.
            table_floor_body=True,
            table_floor_digest=table_floor_digest_of(d3_text),
            # #658: this branch REBUILDS the shipped output from scratch, so a
            # fixed HALLUCINATION here overwrote the honest attempt-level reason
            # and the sidecar the corpus actually reads still said the model
            # invented the table. The floor is unchanged -- same marker text,
            # same ERROR, same provenance -- only the recorded cause follows the
            # page's own flag.
            # #1203 adds the third cause. The two-way choice called a table a
            # fabrication whenever no witness was MISSING -- including the case where a
            # witness read the pixels and AGREED, and the table is withheld only because
            # nothing compared its cells. That page's record accused the model of a
            # contradiction that never happened.
            failure_mode=(
                FailureMode.NO_WITNESS_BACKEND
                if getattr(p, "scanned_table_no_witness", False)
                else FailureMode.TABLE_WITHHELD_UNCONFIRMED
                if getattr(p, "scanned_table_withheld_unconfirmed", False)
                else FailureMode.TABLE_UNVERIFIED_WITNESS
                if getattr(p, "scanned_table_witness_unverifiable", False)
                # #1270: a page whose own sidecar stored ``hallucination`` for THIS floor was
                # written before the label was split. Resume does not re-label it: the stored
                # mode is what that run recorded, and the page keeps it.
                else FailureMode.HALLUCINATION
                if _is_stored_pre_1270_floor(source, d3_marker)
                else FailureMode.WITNESS_DISAGREES
            ),
        ), SelectionProvenance.UNVERIFIABLE_TABLE_SCANNED
    if p.is_born_digital and p.native_text:
        # TR-3: D3 fail-closed floor.  When the OCR ladder failed for a table
        # page AND the per-region geometry verifier flagged a hard-fail
        # (geometry_impossible_collapse), shipping the collapsed native text
        # risks a plausible-but-wrong artifact (silent column-shift or merged
        # rows).  The panel verdict Q1=D3: "ship neither flawed table — emit an
        # explicit failed-table marker; route the region to the image-asset lane."
        # A wrong/shifted number is worse than an obviously-missing one.
        if (
            p.native_table_structure_failed
            and (
                getattr(p, "native_table_unverifiable", False)
                # GH-200: TR-3 is blind by construction to header loss (the
                # 2026-08-15 hand judgement: 4/4 damaged pages). A header-only
                # defect satisfies native_table_structure_failed but never
                # native_table_unverifiable, so without this OR it fell
                # through to the native_is_fallback WARNING branch below and
                # SHIPPED the header-destroyed native table text.
                or getattr(p, "native_table_header_unattributed", False)
                # #1266 merge gate (Finding 18): a failed native table with NO model
                # reading takes this floor too, instead of shipping the failed grid through
                # the native fallback. Pages with a model attempt route exactly as before.
                or d3_no_model_reading(p)
            )
            # #1266 commit 3: deliberately NOT gated on ``bool(p.attempts)``, following
            # GH-195 and #263's shredded floor below. The defect is found during native
            # extraction, on a page that may never reach the OCR ladder (a providerless run,
            # ``--native-only``, a provider outage); with the attempt gate such a page fell
            # past this floor and past S1 to ``_native_text_with_appends`` and shipped the
            # damaged table's native bytes (Astra review 3, P1 #1). With no attempt there is
            # no model reading to keep, so the #262 check below returns None and the floor
            # fires.
        ):
            # #262: unless some attempt did author a grid, in which case the
            # failed-table marker would be the lossier outcome. This D3-specific
            # decision stays before the broader S1 structure-class branch; the
            # latter's reachability predicate mirrors this precondition order.
            kept_model = d3_floor_kept_model_output(p)
            if kept_model is not None:
                # The marker carried a PNG of the page so a human could SEE the
                # table it refused to transcribe. That backstop matters MORE
                # here, not less: what ships in the marker's place is a grid
                # every rung refused, and the image is the only way a reader can
                # check it. Kept text = model reading + in-body flag + the same
                # image ref the floor would have shipped.
                kept_text = kept_model.text.rstrip()
                kept_text = f"{kept_text}\n\n{d3_superseded_note(page_num)}\n"
                png_ref = getattr(p, "d3_floor_png_ref", "")
                if png_ref:
                    kept_text = f"{kept_text}\n{png_ref}\n"
                return replace(
                    kept_model,
                    text=kept_text,
                    status=PageStatus.WARNING,
                    audit_passed=False,
                    failure_mode=FailureMode.MODEL_TABLE_OVER_FAILED_FLOOR,
                ), SelectionProvenance.UNVERIFIABLE_TABLE_MODEL_KEPT

            # TR-3: D3 fail-closed floor. #1266 B1 (owner ruling 2026-11-05): this ending
            # takes the SAME born-digital geometry floor as the structure-class ending
            # (``structure_class_floor_text``), not a text splice.
            #
            # Until #1266 this branch spliced ``native_text`` around the markers --
            # ``splice_all_table_regions`` on a header-unattributed page (GH-375),
            # ``splice_failed_table_regions`` over the TR-3 ordinals otherwise. Both replace
            # only the PARSED GFM blocks they are pointed at, so every un-parsed table line
            # (header words, rows the parser never grouped) shipped verbatim beside the marker.
            # Measured on the 539 scored Fed pages of this ending (#1266 PART2): 503 pages
            # leaked table lines, 4,498 of them bearing a printed value. The geometry floor
            # withholds by the detected BOXES and the page's own word bands (shared gate,
            # keep-sentences body): 5 leaking pages and one value line (a footnote) remain.
            #
            # Price the owner accepted: the floor withholds EVERY detected box, including a
            # table TR-3 verified (a VERIFIED sibling's GFM no longer ships), because no
            # ordinal->box mapping is safe (83/537 pages match by y0 order). Keeping verified
            # siblings is a separate per-region follow-up, not this ending.
            #
            # ``structure_class_floor_text`` also carries the two arms this branch needs:
            # a POSITIVE prior-OCR finding (#1156) returns the whole-page marker plus image,
            # exactly what this branch shipped for it before; and a page restored from its
            # sidecar without ``native_words`` replays its own frozen born-digital recovery
            # (typed credential + banner) instead of recomputing, and fails closed otherwise.
            # The chart floor is not offered here (``chart_floor=None``): this ending was
            # never a chart lane.
            d3_text = structure_class_floor_text(p, page_num, chart_floor_offered=False)
            # Recorded the way the S1 structure-class ending records it, from the same
            # evidence (the banner in what shipped): without the typed field a restored page
            # could not replay the recovery (``_is_restored_prose_recovery``) and the
            # document note and CLI recovery lines would stay silent about this page.
            prose_recovered = _is_prose_recovery_body(d3_text, page_num)
            return PageOutput(
                page_num=page_num,
                text=d3_text,
                status=PageStatus.ERROR,
                engine="native",
                audit_passed=False,
                audit_notes=([SCANNED_PROSE_RECOVERED_NOTE] if prose_recovered else []),
                scanned_prose_recovered=prose_recovered,
                # #1266: typed provenance for the TABLE_WITHHELD guard's keep-as-is shortcut.
                table_floor_body=True,
                table_floor_digest=table_floor_digest_of(d3_text),
                failure_mode=FailureMode.NATIVE_TABLE_STRUCTURE_FAILED,
            ), SelectionProvenance.UNVERIFIABLE_TABLE_NATIVE

        # #263: rotated-shredded fail-closed floor. The native layer of a
        # rotated page can come back as one glyph run per line -- 177 chars
        # over 47 lines on the reference page, 32 of them two characters or
        # fewer. Those fragments are not a reading of the page: two independent
        # judges rated the shipped output unusable, and the caption they
        # encode is only recoverable by reversing and re-joining them, which
        # is a repair this floor deliberately does not attempt (a wrong
        # reading is worse than a missing one). So the page ships the marker
        # plus the page image, exactly like the D3 table floor above.
        #
        # Deliberately NOT gated on ``bool(p.attempts)``, following the GH-195
        # precedent immediately below: the damage is found during native
        # extraction, on a page that may never reach the OCR ladder at all
        # (``--native-only``), and the attempt gate would leave exactly those
        # pages stamped SUCCESS over confetti.
        if getattr(p, "native_rotated_text_shredded", False):
            shred_marker = f"[page {page_num} failed: rotated text extraction shredded — see image]"
            shred_png = getattr(p, "rotated_shred_png_ref", "")
            return PageOutput(
                page_num=page_num,
                text=f"{shred_marker}\n\n{shred_png}" if shred_png else shred_marker,
                status=PageStatus.ERROR,
                engine="native",
                audit_passed=False,
                failure_mode=FailureMode.NATIVE_TEXT_SHREDDED,
            ), SelectionProvenance.ROTATED_TEXT_SHREDDED

        # #1156 Part B, the owner's ruling (2026-10-17, until a second reader can confirm
        # these pages): a page whose text layer is an EARLIER OCR run, and for which no
        # reading was accepted (rejected, or none ever ran), keeps that layer's PROSE --
        # under its mark, every number withheld, the page image beside it, the original
        # retained in the sidecar. It replaces both floors below for every such page
        # whose layer reads; what decides is whether the layer READS, not which detector
        # found the page (orchestrator, 2026-10-19: #1027's delete is replaced too).
        #
        # * Same gate as Part A's floor: a POSITIVE finding by either route, never a
        #   failed scan alone (suspicion grants no subtraction), and a structure-class
        #   page stays S1's -- tables never ship as loose text.
        # * Built ONCE from the retained original (``prior_ocr_masked_body``), never from
        #   text socr has finalised, so a re-finalisation and a resume compute the same
        #   bytes and the same count.
        # * A layer in which no word survives the shred rule falls through to the floors
        #   below unchanged: that is #1027's own case.
        # * A page on which the run SAW a table it could not place (a refused scanned
        #   table, a caption with no detected grid) keeps its floor: nothing locates the
        #   table inside the layer, so its rows would ship as loose text, which the
        #   withhold rules (#1144/#1155) never allow. 17 of the 239 #1027 pages in the
        #   Fed calibration run carry such an event.
        # * The lookahead declines on a structure-class page whose model table was kept
        #   flagged, or on which no model ran; the table gate below reads ``has_tables``
        #   itself, so such a page keeps its floor (Argon, diff review).
        if (
            prior_ocr_layer_found(p)
            and not _reaches_structure_class_branch(p)
            and not page_saw_an_unplaced_table(state, page_num)
        ):
            masked_body, withheld = prior_ocr_masked_body(p)
            if masked_body:
                return PageOutput(
                    page_num=page_num,
                    text=masked_body,
                    status=PageStatus.WARNING,
                    engine="native",
                    audit_passed=False,
                    failure_mode=FailureMode.PRIOR_OCR_LAYER_UNVERIFIED,
                    numbers_withheld=withheld,
                ), SelectionProvenance.PRIOR_OCR_LAYER_MASKED

        # #1027: invisible-OCR-layer floor. A scan whose native text is an invisible
        # baked-in OCR layer (render mode 3 over a page-sized raster) is known garbage:
        # words one letter per line, axis ticks scattered as stray numbers. When the
        # model ladder RAN and accepted no reading, shipping either the rejected
        # reading (below, as a flagged model output) or the layer (the native fallback
        # further down) ships a wrong number where a missing one is the honest outcome.
        # So the page ships the marker plus the page image, exactly like the rotated
        # floor above. ``audit_passed`` stays False, so a resume re-OCRs it.
        #
        # Scoped, on purpose: (a) ``invisible_text_over_raster`` only -- a FAILED scan
        # means "unknown", not "known garbage", and keeps the native fallback; (b) a
        # non-native attempt must exist -- with no provider or under --native-only the
        # layer is the only text and #961 documents it as retained WARNING; (c) a
        # structure-class page is S1's to decide.
        if (
            getattr(p, "invisible_text_over_raster", False)
            and _model_attempt_ran(p)
            and not _reaches_structure_class_branch(p)
        ):
            invisible_png = getattr(p, "invisible_scan_png_ref", "")
            # The image is conditional (needs figure saving and a successful render), so the
            # marker only points at it when one was written.
            invisible_marker = (
                f"[page {page_num} failed: invisible OCR layer unread — see image]"
                if invisible_png
                else f"[page {page_num} failed: invisible OCR layer unread — not transcribed, see PDF page {page_num}]"
            )
            return PageOutput(
                page_num=page_num,
                text=f"{invisible_marker}\n\n{invisible_png}"
                if invisible_png
                else invisible_marker,
                status=PageStatus.WARNING,
                engine="native",
                audit_passed=False,
                failure_mode=FailureMode.INVISIBLE_SCAN_UNREAD,
            ), SelectionProvenance.INVISIBLE_SCAN_UNREAD

        # #1156, the owner's interim ruling (2026-10-17): a page whose text layer is an
        # EARLIER OCR run, and for which no reading of the page was accepted, ships the
        # page image plus its mark -- no prior-layer text and no numbers. #1027's floor,
        # widened to the family the drawing-order detector found. The layer itself is
        # retained in the page sidecar (``prior_ocr_layer_text``), unshipped, so Part B
        # can recover its prose by re-finalizing from it with no re-OCR; the interim
        # exists because a layer whose numbers are wrong ("3 Y," where the page reads
        # 3 1/2) cannot ship numbers until something has read the page to compare.
        #
        # Scoped to POSITIVE detection by the #1156 route, on purpose, three times over:
        #
        # (a) ``prior_ocr_layer`` only, never ``prior_ocr_layer_scan_failed``. A failed
        #     scan is "unknown", and suspicion must never grant deletion rights: the
        #     flag still marks the page and keeps the document out of SUCCESS, which are
        #     additions, while this branch is a subtraction.
        # (b) EITHER positive route, #1156's or #961's. Round 1 (Grok 1, r-uben 1a): this
        #     used to exclude ``invisible_text_over_raster`` to keep #1027's territory
        #     intact, and the two exclusions left a hole between them -- #1027's floor
        #     needs ``_model_attempt_ran``, so a page flagged by BOTH routes with no model
        #     attempt fell through both and the native fallback shipped the whole layer.
        #     Measured at ``process()`` on a real JSTOR scan under ``--native-only``:
        #     4,252 bytes of the earlier layer, every numeral, no marker at all. #1027's
        #     pages are still byte-for-byte because its branch is tried FIRST and keeps
        #     its own attempt gate; this one now takes only what that branch declines.
        # (c) a structure-class page is S1's to decide, exactly as above.
        #
        # Unlike #1027 this is NOT gated on ``_model_attempt_ran``: the ruling names
        # "rejected, or never ran (no provider, --native-only)" together, because a layer
        # nothing has checked is equally unchecked when nothing tried.
        if (
            getattr(p, "prior_ocr_layer", False) or getattr(p, "invisible_text_over_raster", False)
        ) and not _reaches_structure_class_branch(p):
            # Round 2 (r-uben 8), round 3 (r-uben should-fix 1): the marker must
            # describe the body it SHIPS WITH, and both come from ONE helper so they
            # cannot drift apart.
            prior_png = floor_page_image_ref(p)
            ships_an_image = bool(prior_png)
            # The image is conditional (needs figure saving and a successful render), so
            # the marker only points at it when one was written.
            # ``failed: `` is NOT decoration: ``is_page_failed_marker`` is the ONE shared
            # recogniser every consumer reads the ending from, and it anchors on that
            # prefix. Without it (Argon, Part A review) this body was invisible to
            # ``failed_pages`` in ``_phase_assemble``, so a floored page with a rejected
            # model attempt landed in ``native_fallback_pages`` -- a list whose whole
            # meaning is "the page shipped its native text because OCR never passed" --
            # on a page where the native text is precisely what was withheld. The
            # prefix also makes the body a member of ``_MARKER_FAMILY_REASONS``, so the
            # reason is read from the SHIPPED BYTES rather than from provenance alone.
            prior_marker = (
                f"[page {page_num} failed: earlier OCR, not re-read — see image]"
                if ships_an_image
                else (
                    f"[page {page_num} failed: earlier OCR, not re-read — not "
                    f"transcribed, see PDF page {page_num}]"
                )
            )
            return PageOutput(
                page_num=page_num,
                text=f"{prior_marker}\n\n{prior_png}" if prior_png else prior_marker,
                status=PageStatus.WARNING,
                engine="native",
                audit_passed=False,
                failure_mode=FailureMode.PRIOR_OCR_LAYER_UNVERIFIED,
            ), SelectionProvenance.PRIOR_OCR_LAYER_UNREAD

        # #259: a flagged-but-PRESENT model output stays the winner. Placed
        # AFTER the D3 floor above so a hard-fail still fails closed, and before
        # the native fallback below, which is the substitution being fixed.
        # Demotion is by ``status``/``failure_mode`` on a COPY -- selection is
        # settled at this point, and ``audit_passed`` on the frozen record keeps
        # the resume ledger re-OCRing the page exactly as the native fallback did.
        flagged_model = flagged_model_page_output(p)
        if flagged_model is not None:
            kept_text = flagged_model.text
            note = kept_table_flag_note(state, page_num, kept_text)
            if note:
                kept_text = f"{kept_text.rstrip()}\n\n{note}\n"
            return replace(
                flagged_model,
                text=kept_text,
                status=PageStatus.WARNING,
                audit_passed=False,
                failure_mode=(
                    FailureMode.MODEL_OUTPUT_FLAGGED
                    if flagged_model.failure_mode is FailureMode.NONE
                    else flagged_model.failure_mode
                ),
            ), SelectionProvenance.FLAGGED_MODEL_KEPT

        # S1: the general structure-class case (C2, tables only). Originally
        # scoped to "tables or equations"; BLOCKING 1 on #269's review found
        # this forced every equation-only page through a check
        # (``_grid_authored_attempt``) that asks for a markdown TABLE grid --
        # meaningless for an equation reading, which authors no grid at all.
        # That produced both directions of harm: a correct native equation
        # transcription got wrongly demoted to WARNING purely because no
        # attempt authored a *table* grid on a page that was never going to
        # have one, and a model attempt whose text coincidentally matched the
        # grid-shape check (stray pipe characters near a matrix or an
        # absolute-value bar) could ship over a fine native reading with
        # nothing to actually verify it. Narrowed to ``bool(p.has_tables)`` in
        # ``PageState.is_structure_class`` -- equation pages keep their
        # pre-existing native-fallback/R3 behaviour, untouched by S1.
        # Every branch above this point already handles the pages where a
        # native-distrust flag positively fired (the scanned floor, TR-3's D3
        # floor, #263's rotated-shredded floor, #259's flagged-model
        # substitution) -- what reaches here is the 2026-08-20 measurement's
        # actual bug: 7 of 8 losing pages set NO distrust flag at all,
        # because the winner-side chain up to this point (native_verifier,
        # source_evidence, header anchors) compares numeric multisets, and a
        # flattened table is multiset-identical to a correct one (that chain
        # was blind to the only thing broken). C1's rule is unconditional for
        # a structure-class page: native may not author the GRID, flag or no
        # flag -- WHEN a candidate to select between exists.
        #
        # R3 in its own words: "a structure-class page must run at least one
        # model rung before selection, or C1's rule has nothing to select
        # between." That is a guarantee about the 2-candidate case this
        # initiative measures (default agentic mode, where routing is now
        # fixed to always try a rung on a structure-class page -- see
        # ``_is_trusted_native_without_ocr``). It is explicitly NOT a mandate
        # to punish a page that never had a candidate to begin with:
        # ``--native-only``'s table-only OCR bypass is deliberately
        # unchanged by S1 (the spec's own "Open, needs the owner" question),
        # and GH-211 / GH-195-198 both have pre-existing, deliberately-tested
        # coverage of a clean structure-class native page shipping SUCCESS
        # when no OCR ladder ever ran for it at all -- there is nothing here
        # for C1 to have picked over. Gated on an attempt that is NOT itself
        # native-labelled (``native``, ``native+math``, ...): those exist
        # without any external rung ever having run, so their presence alone
        # must not trip this branch either.
        if _reaches_structure_class_branch(p):
            truncated_candidates = _structure_class_truncated_candidates(p)
            if truncated_candidates:
                state.events.extend(
                    _truncated_candidate_events(
                        page_num, truncated_candidates, existing_events=state.events
                    )
                )
            grid_winner = structure_class_grid_winner(p)
            if grid_winner is not None:
                # TICKET-A1b (#634) case (i)-b: this winner came from the
                # row-corroboration fallback (the strict grid-authored pool
                # was empty), so the doubt this candidate still carries must
                # be made visible before it ships -- per-row markers in the
                # text itself and an audit event naming the header and the
                # counts, not just a silent pass through the same two
                # endings case (i) uses.
                corroboration_detail = structure_class_grid_corroboration(p)
                if corroboration_detail is not None:
                    corroboration, region_kind, coverage_share = corroboration_detail
                    grid_winner = _apply_row_corroboration_disclosure(
                        state,
                        page_num,
                        grid_winner,
                        corroboration,
                        region_kind,
                        coverage_share,
                        emit_event=not text_will_be_overridden,
                    )
                    # TICKET-A1c (#641): a corroboration-fallback winner never
                    # cleared the strict grid-authored pool, so nothing ever
                    # verified its HEADER binding -- only A1a's row check ran,
                    # and that check is blind to header/column identity by
                    # construction (it compares ordered NUMBER runs, not
                    # labels). The "clean pass ships untouched" rule two
                    # paragraphs below is stated for an ORDINARY grid-authored
                    # winner, whose header attribution the strict pool gate
                    # itself already vetted -- it does not hold for this
                    # candidate regardless of its own ``audit_passed``. Ship
                    # WARNING / ``HEADER_BINDING_UNVERIFIED`` unconditionally
                    # (never the undemoted PASSING ending) so a clean-passing
                    # corroboration winner cannot ship as a silent SUCCESS --
                    # exactly the gap A1b's own review left open.
                    header_text = "\n".join(
                        line
                        for layout in _table_block_layout(grid_winner.text or "")
                        for line in layout["header_lines"]
                    )
                    kept_text = grid_winner.text
                    note = kept_table_flag_note(state, page_num, kept_text)
                    if note:
                        kept_text = f"{kept_text.rstrip()}\n\n{note}\n"
                    return replace(
                        grid_winner,
                        text=kept_text,
                        status=PageStatus.WARNING,
                        audit_passed=False,
                        failure_mode=FailureMode.HEADER_BINDING_UNVERIFIED,
                        table_corroboration={
                            "engine": grid_winner.engine or "",
                            "bound": corroboration.bound,
                            "total": corroboration.total,
                            "share": corroboration.share,
                            "extra_numbers": list(corroboration.extra_numbers),
                            "skipped_native_rows": corroboration.skipped_native_rows,
                            "unbound_rows": [list(idxs) for idxs in corroboration.unbound_rows],
                            "corroboration_region": region_kind,
                            "coverage_share": coverage_share,
                            "header_text": header_text,
                            "tables_sha256": _corroborated_tables_digest(grid_winner.text or ""),
                            "table_block_sha256s": list(
                                _corroborated_table_block_digests(grid_winner.text or "")
                            ),
                            **(
                                {"per_block_evidence": _per_block}
                                if (
                                    _per_block := _per_block_corroboration_evidence(
                                        state, page_num, grid_winner.text or "", region_kind
                                    )
                                )
                                else {}
                            ),
                        },
                    ), SelectionProvenance.STRUCTURE_CLASS_GRID_CORROBORATED
                # (i) a grid-authoring model attempt from ``p.attempts``, body
                # untouched, flagged only per its own status (S1 spec,
                # verbatim) WHEN it is a clean pass. MAJOR 7(a) on #269: a
                # ``grid_winner`` accepted only via the
                # ``REJECTION_AMBIGUOUS_DEFERRED`` allowlist
                # (``_grid_authored_attempt``) is a SOFT reject, not a clean
                # one -- shipping it unchanged left the page SUCCESS /
                # failure_mode NONE while the document-level bucket flipped
                # to AUDIT_FAILED, a direct contradiction at two different
                # surfaces of the SAME page. Demoted via a ``replace()`` copy
                # exactly like #259 does immediately above: status /
                # failure_mode on the COPY, never ``audit_passed`` on the
                # stored attempt (the #252 round-1 defect). A clean pass
                # (``audit_passed`` already True) ships exactly as before --
                # this adds nothing on top of an ordinary passing attempt.
                if grid_winner.audit_passed:
                    if (
                        missing_strikethrough_redline_suspect(p, grid_winner)
                        and grid_winner.status is PageStatus.SUCCESS
                    ):
                        grid_winner = replace(
                            grid_winner,
                            status=PageStatus.WARNING,
                            failure_mode=(
                                FailureMode.REDLINE_UNVERIFIED
                                if grid_winner.failure_mode is FailureMode.NONE
                                else grid_winner.failure_mode
                            ),
                        )
                    return grid_winner, SelectionProvenance.STRUCTURE_CLASS_GRID_PASSING
                kept_text = grid_winner.text
                note = kept_table_flag_note(state, page_num, kept_text)
                if note:
                    kept_text = f"{kept_text.rstrip()}\n\n{note}\n"
                # #1156 round 2 (Argon 1, the third S1 branch): this ships the MODEL's
                # disputed grid, not the layer, so principle 2 is already satisfied -- no
                # prior-layer number reaches the page. What the owner's 2026-10-12 ruling
                # also requires of a disputed scanned table is a PAGE-IMAGE LINK beside the
                # mark, and this branch carried the marks without one. On a page whose text
                # layer is an earlier OCR run that link is the only way a reader can check
                # a disputed number at all: the layer cannot serve as the check, which is
                # the whole premise of this issue. Added only on a flagged page, so every
                # other disputed grid ships byte-for-byte as before.
                if prior_ocr_layer_found(p):
                    _prior_png = floor_page_image_ref(p)
                    if _prior_png and _prior_png not in kept_text:
                        kept_text = f"{kept_text.rstrip()}\n\n{_prior_png}\n"
                return replace(
                    grid_winner,
                    text=kept_text,
                    status=PageStatus.WARNING,
                    audit_passed=False,
                    failure_mode=(
                        FailureMode.MODEL_OUTPUT_FLAGGED
                        if grid_winner.failure_mode is FailureMode.NONE
                        else grid_winner.failure_mode
                    ),
                ), SelectionProvenance.STRUCTURE_CLASS_GRID_FLAGGED
            # #713 (Astra, 2026-09-10): a candidate whose PAGE judge TIMED OUT
            # was never refused by anything -- the verdict is missing, not
            # negative -- so ``_grid_authored_attempt`` above discards it and the
            # floor below claims "every usable grid candidate was refused or
            # absent", which is false. Admitted here, AFTER the strict pool and
            # A1b's corroboration fallback have both had their say, and only
            # against a credential that positively proves the table judge ladder
            # accepted EVERY table this candidate emits, bound to these exact
            # bytes (see ``credentialed_judge_timeout_winner``).
            #
            # Shipped as a demoted COPY, never promoted: ``audit_passed`` stays
            # False and the status is WARNING under its own failure mode. What
            # passed is the TABLE evidence; the page-level check remains
            # INCOMPLETE, and nothing here says the prose around the tables was
            # verified, because nothing verified it.
            # #713 round 2 (Astra P1-1): FIRST, the page restored from the
            # ledger. Its body already carries the disclosure notes, so the fresh
            # admission below -- which verifies unfinalized candidate bytes and
            # then appends those notes -- can neither verify it nor rebuild it
            # without duplicating them. Ships verbatim, byte-identical to the run
            # that minted it.
            restored = restored_credentialed_judge_timeout_winner(state, p, page_num)
            if restored is not None:
                return restored, SelectionProvenance.STRUCTURE_CLASS_JUDGE_TIMEOUT_RESTORED
            credentialed = credentialed_judge_timeout_winner(state, p, page_num)
            if credentialed is not None:
                kept_text = credentialed.text
                note = kept_table_flag_note(state, page_num, kept_text)
                if note:
                    kept_text = f"{kept_text.rstrip()}\n\n{note}\n"
                kept_text = f"{kept_text.rstrip()}\n\n{judge_timeout_note(page_num)}\n"
                return replace(
                    credentialed,
                    text=kept_text,
                    status=PageStatus.WARNING,
                    audit_passed=False,
                    failure_mode=FailureMode.JUDGE_TIMEOUT_LADDER_ACCEPTED,
                ), SelectionProvenance.STRUCTURE_CLASS_JUDGE_TIMEOUT_CREDENTIALED

            # (iii) no attempt authored a grid (R3's model-rung guarantee
            # found nothing usable, or -- under --native-only -- no rung ran
            # at all). P2 / GH-317: ship the fail-closed floor -- the whole-page
            # failed-table marker plus the rendered PNG ref. No native byte
            # ships: the region count that would license a regional splice
            # is produced by the same parser it would validate (cold review
            # round 2), so isolation is unprovable and the page fails closed.
            #
            # #713: the floor still ships, but it stops lying about WHY. When the
            # only grid candidate carries the typed page-judge timeout and no
            # credential cleared it, "every usable grid candidate was refused or
            # absent" is not what happened -- nothing looked. That page fails
            # closed under ``PAGE_JUDGE_TIMEOUT`` and its own selection tag, so
            # the reason is legible at page status, in the sidecar, in the
            # document-level buckets and on the CLI, and an operator reads
            # "re-run me" instead of "every model failed".
            #
            # #714 round 2: and it stops lying about a THIRD why. When the only
            # corroborating candidate is a text-bearing table, the numeric-row
            # route declined it because that route's evidence cannot speak for
            # prose cells -- numeric-row reconciliation is INAPPLICABLE to this
            # candidate. That is a statement about this one comparison, not
            # about the page: a judge elsewhere may well have rejected the same
            # candidate on its own grounds, and this reason does not deny it.
            # That page
            # fails closed under ``ROW_SHAPE_NOT_RECONCILABLE_TEXT_TABLE`` and
            # its own tag, and an operator reads "this needs a page acceptance
            # or a table credential", not "every model failed".
            #
            # Precedence when both hold: the timeout. The recovery for a
            # declined text table IS a completed page acceptance, and a timed-out
            # page judge is precisely what denied it -- so the timeout is both
            # the earlier cause and the one whose remedy (re-run the judge)
            # subsumes the other's.
            timed_out = page_judge_timeout_attempt(p) is not None
            text_table_declined = not timed_out and structure_class_text_table_declined(p)
            floor_text = structure_class_floor_text(
                p,
                page_num,
                chart_floor=(
                    None
                    if text_will_be_overridden
                    else chart_floor_replacement(
                        state,
                        page_num,
                        p,
                        marker_line=page_failed_marker(page_num),
                        png_ref=getattr(p, "d3_floor_png_ref", "") or "",
                    )
                ),
            )
            # #1144 round 4, P1 (Fable). The D3 lane records its recovery on the
            # output (``audit_notes`` plus ``scanned_prose_recovered``) and this
            # branch did not, so for every page #1144 adds the sidecar said
            # ``scanned_prose_recovered=null``, ``audit_notes=[]``, the document
            # note and the CLI line were silent, and
            # ``_is_restored_prose_recovery`` was False on the page's own output
            # -- which made the "every banner form accepted" fix inert exactly
            # where it was added. Only the BYTES distinguished a recovered-prose
            # ERROR from a bare-marker ERROR. Recorded the same way, from the
            # same evidence: whether what shipped carries the recovery banner.
            prose_recovered = _is_prose_recovery_body(floor_text, page_num)
            return PageOutput(
                page_num=page_num,
                text=floor_text,
                status=PageStatus.ERROR,
                engine="native",
                audit_passed=False,
                audit_notes=([SCANNED_PROSE_RECOVERED_NOTE] if prose_recovered else []),
                scanned_prose_recovered=prose_recovered,
                # #1266: typed provenance for the TABLE_WITHHELD guard's keep-as-is shortcut.
                table_floor_body=True,
                table_floor_digest=table_floor_digest_of(floor_text),
                failure_mode=(
                    FailureMode.STRUCTURE_CLASS_LADDER_EXHAUSTED
                    if not (timed_out or text_table_declined)
                    else (
                        FailureMode.PAGE_JUDGE_TIMEOUT
                        if timed_out
                        else FailureMode.ROW_SHAPE_NOT_RECONCILABLE_TEXT_TABLE
                    )
                ),
            ), (
                # Written "base case first" so the tag order in this expression
                # matches ``SelectionProvenance``'s declaration order, which the
                # R7 drift guard requires of every ending in the cascade.
                SelectionProvenance.STRUCTURE_CLASS_FLOOR
                if not (timed_out or text_table_declined)
                else (
                    SelectionProvenance.STRUCTURE_CLASS_PAGE_JUDGE_TIMEOUT_FLOOR
                    if timed_out
                    else SelectionProvenance.STRUCTURE_CLASS_TEXT_TABLE_FLOOR
                )
            )

        # A reading short of one Greek family beats a native layer known to be garbled.
        # Status and mark only, like the flagged model above: ``audit_passed`` stays False,
        # so the resume ledger still re-reads the page.
        glyph_short = glyph_short_model_output(p)
        if glyph_short is not None:
            return replace(
                glyph_short,
                status=PageStatus.WARNING,
                audit_passed=False,
                failure_mode=(
                    FailureMode.AUDIT_FAILED
                    if glyph_short.failure_mode is FailureMode.NONE
                    else glyph_short.failure_mode
                ),
            ), SelectionProvenance.GLYPH_SHORT_MODEL_KEPT

        # A completed VLM-refused non-table reading that passes all deterministic
        # completeness, heuristic, and math/formula checks beats falling back onto a
        # native layer carrying positive glyph, sign, or control-byte corruption.
        # Ships WARNING / audit_passed=False under #1129's unaccepted disclosure.
        judge_rejected_kept = judge_rejected_model_output(
            p, table_flattened=table_not_reconstructed_suspect(p)
        )
        if judge_rejected_kept is not None:
            return replace(
                judge_rejected_kept,
                status=PageStatus.WARNING,
                audit_passed=False,
                failure_mode=(
                    FailureMode.AUDIT_FAILED
                    if judge_rejected_kept.failure_mode is FailureMode.NONE
                    else judge_rejected_kept.failure_mode
                ),
            ), SelectionProvenance.JUDGE_REJECTED_MODEL_KEPT

        # An enhancement page (native layer known deficient) whose recovery was
        # tried and never passed ships native text
        # as a FALLBACK, not a success: flagged WARNING / audit_passed=False
        # so the manifest and run summary stop stamping silent reversions as
        # passing pages.
        # Union of every table-distrust flag: #211's TR-3 unverifiable mark and
        # GH-151 B1's grid-shape / header flags all demote the same way.
        native_table_defect = (
            p.native_table_structure_failed
            or getattr(p, "native_table_unverifiable", False)
            or getattr(p, "native_table_structure_defective", False)
            or getattr(p, "native_table_header_unattributed", False)
        )
        native_is_fallback = (
            p.needs_ocr_enhancement
            or native_table_defect
            or p.chart_asset_render_failed  # PP-7: render failure must stay WARNING
        ) and bool(p.attempts)
        # GH-195: a text-strategy grid that had to be REJECTED for destroying a
        # native numeric token demotes the page too. Deliberately NOT gated on
        # ``p.attempts``: the rejection happens during native extraction, on a
        # page that may never reach the OCR ladder at all, so the existing
        # conjunction would leave exactly those pages stamped SUCCESS.
        #
        # This is a status-only demotion of an output that is ALREADY the
        # selected winner — the text is the lossless word-geometry rebuild and is
        # unchanged. It is not the #252 mistake of flipping ``audit_passed`` on
        # ``best_output``, which is the winner-SELECTION flag and would discard a
        # page; by this point selection is settled and this synthetic output is
        # what ships either way.
        grid_rejected = bool(getattr(p, "text_grid_rejected", False))
        # GH-994: a flattened table with no selected winner (no best_output, no attempts)
        # reaches this synthetic page. Status-only: the text is unchanged and
        # ``audit_passed`` stays as the other causes leave it, so a flagged page is never
        # NATIVE_CLEAN / SUCCESS here.
        table_flattened = table_not_reconstructed_suspect(p)
        # #960: garbled math ships demoted whether or not a recovery attempt ran (a
        # providerless run, or a ladder that never started, leaves no attempts).
        garbled_math = garbled_math_suspect(p)
        unrecovered_corrupt_math = (not native_is_fallback) and unrecovered_corrupt_math_suspect(p)
        # #1503: same for corrupt native prose layout (strikethrough redlines or
        # interleaved two-column prose).
        native_prose_layout = native_prose_layout_suspect(p)
        numeric_defect = has_unresolved_native_numeric_defect(p)
        # #1050: a structure-class page skips the passing-best_output
        # short-circuit (native is distrusted for the GRID) and lands here.
        # Coverage flags must demote this synthetic SUCCESS the same way.
        coverage_unread = text_ink_unread_suspect(p) or text_coverage_unknown_suspect(p)
        native_demoted = (
            native_is_fallback
            or grid_rejected
            or table_flattened
            or garbled_math
            or unrecovered_corrupt_math
            or native_prose_layout
            or numeric_defect
            or coverage_unread
        )
        # #1004: the model read was never judged (page judge timeout) and the native layer
        # is known bad. Demote by status and failure mode only: ``audit_passed`` selects
        # the winner and is left exactly as the fallback leaves it.
        judge_timeout_native = native_is_fallback and native_untrusted_judge_timeout(p)
        # GH-211 MAJOR-1: never ship the frozen ``p.native_text`` snapshot when a
        # native attempt carries content appended after extraction (GH-36b's
        # equation sidecar). See ``_native_text_with_appends``: it reads from
        # ``attempts``, which survives both ``apply_result``'s audit_passed gate
        # and ``_score_per_page``'s explicit ``best_output = None`` on demotion.
        # Reading ``best_output`` here instead would drop the sidecar on the
        # deterministic --native-only path, which is exactly the path this
        # ticket is about.
        # #1266 merge gate round 2: a FAILED native table with no model reading and no
        # complete detector box no longer ships its native grid here; it ships the
        # KEEP-SENTENCES body (``boxless_failed_table_text``). Box-backed pages took D3.
        boxless_failed = bool(
            p.native_table_structure_failed
            and not _model_attempt_ran(p)
            and not detector_boxes_complete(p)
        )
        fallback_text = (
            boxless_failed_table_text(p, page_num)
            if boxless_failed
            else _native_text_with_appends(p)
        )
        boxless_recovered = boxless_failed and _is_prose_recovery_body(fallback_text, page_num)
        if boxless_failed:
            native_demoted = True
        if not boxless_failed and (text_ink_unread_suspect(p) or text_coverage_unknown_suspect(p)):
            from socr.core.text_coverage import (
                uncovered_text_marker,
                uncovered_text_marker_no_image,
            )

            mark = uncovered_text_marker(page_num)
            no_img = uncovered_text_marker_no_image(page_num)
            bo_text = (p.best_output.text or "") if p.best_output is not None else ""
            have = fallback_text or ""
            carried = _coverage_parts_to_carry(bo_text, have)
            if carried:
                # #1050 step 2: the decorated text carries recovered blocks and
                # region pictures, and a step-2 block sits BEFORE the mark when
                # it was placed in reading order. Slicing from the mark onward
                # dropped exactly those, and the page shipped with neither the
                # words nor the image. Carry every coverage part the frozen
                # native snapshot lacks instead, keeping the equation sidecar
                # (or any later native append) that lives in ``have``.
                # Reading-order placement is NOT preserved here: this is the
                # fallback, and the parts land at the page tail.
                fallback_text = have.rstrip() + "\n\n" + "\n\n".join(carried)
                if not fallback_text.endswith("\n"):
                    fallback_text += "\n"
            elif mark not in have and no_img not in have and not _coverage_parts(bo_text):
                # apply never saved a crop. Selection stays pure: the
                # no-image mark goes on the returned text only.
                fallback_text = have.rstrip() + "\n\n" + no_img + "\n"
        return PageOutput(
            page_num=page_num,
            text=fallback_text,
            status=PageStatus.WARNING if native_demoted else PageStatus.SUCCESS,
            engine="native",
            audit_passed=not (native_is_fallback or grid_rejected or boxless_failed),
            # #1266: the box-less route's floor body is recorded like the endings' bodies.
            audit_notes=([SCANNED_PROSE_RECOVERED_NOTE] if boxless_recovered else []),
            scanned_prose_recovered=boxless_recovered,
            table_floor_body=boxless_failed,
            table_floor_digest=(table_floor_digest_of(fallback_text) if boxless_failed else ""),
            # GH-151 B1: the attempt-level PageOutput this synthetic page
            # replaces already carries FailureMode.NATIVE_TABLE_STRUCTURE_FAILED
            # (set at ``_score_per_page`` / the native ship sites) -- but that
            # attempt is not reachable here (best_output was cleared when it
            # was demoted). Re-derive the failure mode from the same flags
            # rather than silently defaulting to NONE, so the shipped page
            # matches the ticket's doneWhen at the surface that actually ships.
            failure_mode=(
                FailureMode.NATIVE_UNTRUSTED_JUDGE_TIMEOUT
                if judge_timeout_native
                else FailureMode.NATIVE_TABLE_STRUCTURE_FAILED
                if native_table_defect and (native_is_fallback or boxless_failed)
                # #1027: the invisible-scan cause outranks the minus-as-digit one;
                # the "2"-for-minus scan fires on that same garbage layer, so
                # naming it first misreports why the page is not trusted.
                else (
                    FailureMode.NATIVE_INVISIBLE_TEXT_SCAN
                    if native_is_fallback and _invisible_text_suspect(p)
                    else (
                        FailureMode.NATIVE_MINUS_AS_DIGIT
                        if native_is_fallback and minus_as_digit_suspect(p)
                        else (
                            FailureMode.NATIVE_GARBLED_MATH
                            if garbled_math
                            else FailureMode.NATIVE_NUMERIC_DEFECT
                            if numeric_defect
                            else (
                                FailureMode.NATIVE_GARBLED_MATH
                                if unrecovered_corrupt_math
                                else (
                                    FailureMode.NATIVE_PROSE_LAYOUT_CORRUPT
                                    if native_prose_layout
                                    else (
                                        FailureMode.TABLE_NOT_RECONSTRUCTED
                                        if table_flattened
                                        else (
                                            FailureMode.TEXT_COVERAGE_UNKNOWN
                                            if text_coverage_unknown_suspect(p)
                                            else (
                                                FailureMode.TEXT_INK_UNREAD
                                                if text_ink_unread_suspect(p)
                                                else FailureMode.NONE
                                            )
                                        )
                                    )
                                )
                            )
                        )
                    )
                )
            ),
        ), (
            SelectionProvenance.NATIVE_UNTRUSTED_JUDGE_TIMEOUT
            if judge_timeout_native
            else (
                SelectionProvenance.NATIVE_FALLBACK
                if native_demoted
                else SelectionProvenance.NATIVE_CLEAN
            )
        )
    # Whole-document CLI path: recover this page's text from the split markdown.
    # Consulted BEFORE a FAILED per-page best_output so a whole-doc attempt that
    # carries real content for this page is not shadowed (the prior ordering left
    # whole-doc recovery dead-coded behind any non-None best_output).
    #
    # #881: NOT for a page MuPDF could not load. The section is a split of one blob on
    # ``## Page N`` headers; for a page whose own load failed, its alignment is not
    # trustworthy (the blob may have been produced from a repaired tree where page
    # numbers shifted), so shipping it under this page's number as SUCCESS/WARNING
    # could misattribute content. The load error takes precedence and the text is
    # dropped rather than kept under ERROR: kept text would still be reachable by
    # every reader of the page's output, and "ERROR with content" is not a state
    # the downstream status buckets distinguish from a winner.
    if (
        whole_doc
        and not getattr(p, "load_error", "")
        and page_num in whole_doc.texts
        and whole_doc.texts[page_num].strip()
    ):
        # A blob that FAILED audit is frozen with audit_passed=False and a
        # non-SUCCESS status (WARNING: content present, audit not passed) so the
        # manifest never fabricates known-bad output as a passing page. An
        # EMPTY section in the split (``## Page N`` headers with nothing
        # between) falls through to the attempts/marker logic below instead of
        # shipping a silent empty page stamped with the blob's passing audit.
        whole_out = PageOutput(
            page_num=page_num,
            text=whole_doc.texts[page_num],
            status=PageStatus.SUCCESS if whole_doc.audit_passed else PageStatus.WARNING,
            engine=whole_doc.engine,
            audit_passed=whole_doc.audit_passed,
        )
        if (
            missing_strikethrough_redline_suspect(p, whole_out)
            and whole_out.status is PageStatus.SUCCESS
        ):
            whole_out = replace(
                whole_out,
                status=PageStatus.WARNING,
                failure_mode=FailureMode.REDLINE_UNVERIFIED,
            )
        return whole_out, SelectionProvenance.WHOLE_DOC_SECTION
    # A failed per-page attempt (content present, audit not passed) beats an
    # empty page so the manifest preserves what little we have.
    if p.best_output:
        return p.best_output, SelectionProvenance.BEST_OUTPUT_UNVERIFIED
    # The documented-but-previously-missing fallback: when scoring/judging
    # cleared ``best_output`` and repair produced nothing, the rejected text
    # still lives in ``attempts``. Ship it flagged rather than erasing the
    # page (the silent-empty-page failure mode).
    attempt = p.best_attempt
    if attempt is not None:
        return PageOutput(
            page_num=page_num,
            text=attempt.text,
            status=PageStatus.WARNING,
            engine=attempt.engine,
            audit_passed=False,
            failure_mode=attempt.failure_mode,
            # GH-158: this page's text was produced by a model, and rebuilding
            # the output here dropped every field saying WHICH one -- so the
            # rejected-but-shipped page fingerprinted with no model identity and
            # a model swap could not invalidate it. The engine name alone does
            # not distinguish two tags of the same engine. (The whole-document
            # branch above has the same shape, but ``_WholeDoc`` carries no
            # provider fields to forward; that is a wider change and is not
            # silently claimed fixed here.)
            provider_id=attempt.provider_id,
            provider_model=attempt.provider_model,
            provider_backend=attempt.provider_backend,
            judge_reason=getattr(attempt, "judge_reason", "") or "",
            judge_outcome=getattr(attempt, "judge_outcome", "") or "",
            judge_accepted=getattr(attempt, "judge_accepted", None),
            rejection_class=getattr(attempt, "rejection_class", "") or "",
            error=attempt.error or "",
        ), SelectionProvenance.BEST_ATTEMPT_FLAGGED
    # Nothing anywhere produced text: ship an EXPLICIT failure marker, never
    # a silent gap between page headers.
    #
    # #1266 merge gate: B1 / #591 kept ``native_text`` prose here behind the GH-520 text
    # splice, which ships every line outside the parsed GFM blocks (Fable/Astra, PR #1273:
    # 0 firings on the Fed run). The splice is gone and this ending ships the whole-page
    # marker, always. Round 2 (Fable P2) removed the inert recovery call that replaced it:
    # this ending is reached with native text only on a NON-born-digital page (the native
    # branch returns first otherwise), and the withheld-table floor whole-pages those, so
    # the "prose kept" branch could never be taken.
    whole_page_marker = page_failed_marker(page_num)
    # #881: a page MuPDF could not load has no text because it was never read,
    # which is a different fact from "every engine failed" and must say so on
    # the page itself, not only in a log.
    _load_error = getattr(p, "load_error", "") or ""
    return PageOutput(
        page_num=page_num,
        text=whole_page_marker,
        status=PageStatus.ERROR,
        engine="",
        failure_mode=FailureMode.UNREADABLE_INPUT if _load_error else FailureMode.NONE,
        error=f"page could not be loaded: {_load_error}" if _load_error else "",
        audit_passed=False,
    ), SelectionProvenance.NO_TEXT_MARKER


_select_page_output_with_provenance = _select_page_output_tagged


def _apply_ladder_disposition_guard(output: PageOutput, page_num: int, p) -> PageOutput:
    """Enforce the table-judge ladder's page-level disposition (GH-353 C3).

    ``_select_page_output_tagged`` has many endings, and several of them --
    the native-only reconstruction chief among them (the ``NATIVE_CLEAN``
    ending) -- ship plain SUCCESS / ``audit_passed=True`` whenever no OTHER
    distrust flag happened to fire on THIS page. The ladder's REJECTED /
    UNVERIFIED verdict is judged AFTER routing (B1, not yet wired), so no
    cascade branch above can see it and a rejected table could otherwise be
    reconstructed as clean SUCCESS downstream of selection. Read via
    ``getattr`` with no default flag on ``PageState`` yet -- B1 owns adding
    and setting the attribute; until then this is inert for every page.

    Semantics: a REJECTED/UNVERIFIED candidate can still lose SELECTION to a
    better attempt -- this guard never touches which text ships, only the
    PAGE's final status/audit flag. What it forbids is the page regaining
    SUCCESS while its disposition says otherwise. An output already demoted
    for some other, more specific reason keeps that reason; the disposition's
    own failure mode is written only when nothing more specific already
    explains the demotion (e.g. GH-226's table-emission guard, applied first,
    wins on its own more precise diagnosis).
    """
    disposition = getattr(p, "table_ladder_disposition", None)
    if disposition not in _LADDER_TERMINAL_FAILURE_MODES:
        return output

    if disposition is FailureMode.TABLE_WITHHELD:
        # P1 (owner ruling Q2). REJECTED and UNVERIFIED are LABELS: the text
        # ships, demoted. WITHHELD is not -- the readers refused this table
        # and a blind cell transcription read different tokens out of the
        # same cells (a blind MISMATCH, per GH-575), so its bytes do not
        # ship at all.
        #
        # Rewritten HERE, in the guard that already runs before
        # ``finalized_page_records`` / ``canonical_page_texts``, so the saved
        # .md, the page fragment, the sidecar's winning_output, the manifest
        # blob and replay all see the same bytes.
        #
        # #1266 merge gate (Astra, PR #1273, P0): this used to SPLICE the selected
        # output's text (often a model reading) behind GH-520's coverage conditions, and
        # the splice ships every line outside the parsed GFM blocks -- a parsed grid plus
        # an un-parsed ``Loose 7.7 8.8`` row shipped the row. It now takes the shared
        # withheld-table floor (``withheld_table_floor_text``): the born-digital geometry
        # floor, else the whole-page marker plus image. That is not a substitution of the
        # page's text for the reading the selector chose: the reading is WITHHELD, and
        # what ships is the page's own words under the floor banner, the same floor
        # ending A ships once every rung has failed. 0 firings on the Fed run (census).
        text = output.text or ""
        from socr.tables.reconcile import find_table_blocks

        # A page that ALREADY shipped the fail-closed floor (an ending reached the same
        # page first, or this guard on an earlier finalize) carries no table bytes; its
        # body is final. Re-deriving it would recompute from state a resumed page may no
        # longer carry (transform once, from source, before marks), so only the label
        # changes.
        #
        # #1266 merge gate (Astra round 2, P0): the shortcut used to trust the marker
        # SUBSTRING, so a selected model reading that printed the marker line beside an
        # un-parsed ``Loose 7.7 8.8`` row skipped all withholding. It now requires the
        # typed credential ``table_floor_body``, which only socr's floor writers set and no
        # text can carry. Marker text without it is withheld like any other reading.
        already_withheld = table_floor_credential_holds(output) and not find_table_blocks(text)
        if already_withheld:
            return replace(
                output,
                status=PageStatus.ERROR,
                audit_passed=False,
                failure_mode=disposition,
                table_corroboration=None,
            )
        floor_text = withheld_table_floor_text(p, page_num)
        # Recorded the way the two #1266 endings record it, from the banner in what ships.
        prose_recovered = _is_prose_recovery_body(floor_text, page_num)
        notes = [n for n in (output.audit_notes or []) if n != SCANNED_PROSE_RECOVERED_NOTE]
        if prose_recovered:
            notes.append(SCANNED_PROSE_RECOVERED_NOTE)
        return replace(
            output,
            text=floor_text,
            status=PageStatus.ERROR,
            audit_passed=False,
            failure_mode=disposition,
            audit_notes=notes,
            scanned_prose_recovered=prose_recovered,
            table_corroboration=None,
            # #1266: typed provenance for the TABLE_WITHHELD guard's keep-as-is shortcut.
            table_floor_body=True,
            table_floor_digest=table_floor_digest_of(floor_text),
        )

    if output.audit_passed:
        return replace(
            output,
            status=PageStatus.WARNING,
            audit_passed=False,
            failure_mode=disposition,
        )
    # HEAD's condition, restored (cold review round 2, finding 2). Widening this
    # to ``or output.failure_mode in _LADDER_TERMINAL_FAILURE_MODES`` overwrites an
    # already-recorded terminal with a different one -- an output carrying
    # TABLE_REJECTED on a page whose ladder disposition is TABLE_UNVERIFIED came
    # out TABLE_UNVERIFIED -- which changes the shipped output, the sidecar, the
    # manifest blob and the retry semantics. Stage A/B preserves behaviour.
    if output.failure_mode is FailureMode.NONE:
        return replace(output, failure_mode=disposition)
    return output


def _warn_success_status_for_verdict(output: PageOutput, clauses=(), kind: str = "") -> PageOutput:
    """SUCCESS becomes WARNING for a page with an unresolved check. Nothing else moves.

    ``audit_passed`` is deliberately left alone. It is not a spare "is this page fine"
    boolean: ``audit_passed=False`` is winner-SELECTION input (#1129 reads it as part of
    refusal evidence, and `_warn_audit_failed_success_status` keys on it), and flipping it
    to flag a page makes assemble discard that page's text. The status is the demotion
    surface; the clause is the reason.

    The failure MODE is set when the page has none, so the demotion explains itself. Not
    cosmetic: a status-only demotion left the page indistinguishable from one demoted by a
    guard that names nothing, and then re-running this seam over it (which
    ``_rewrite_all_fragments`` does to every page at assemble) could not tell whether the
    silent-success clause justified the status or whether the status was unexplained -- so
    either the fail-closed fallback fired on a page whose reason WAS named, breaking
    idempotence, or it stayed silent on a page whose reason was not, which is the hole
    Fable found. An existing, more specific mode is never overwritten: it says more.
    """
    mode = (
        _verdict_demotion_mode(clauses, kind)
        if output.failure_mode is FailureMode.NONE
        else output.failure_mode
    )
    return replace(output, status=PageStatus.WARNING, failure_mode=mode)


def _verdict_demotion_mode(clauses, kind: str = "") -> FailureMode:
    """The mode that records WHY a silent-success clause demoted this page.

    One row per silent-success class, keyed on the clause so the mode and the clause cannot
    drift apart. ``NONE`` for anything unmapped, which leaves the page demoted with its
    reason carried by the clause alone -- the state this helper exists to avoid, so a class
    added without a row here is caught by the idempotence test rather than shipped.
    """
    by_check = {
        Check.EQUATION_FIDELITY: FailureMode.EQUATION_FIDELITY_UNVERIFIED,
        Check.FIGURE_TEXT: FailureMode.VISUAL_VALUES_UNTRANSCRIBED,
        # #1181: the EXACT_PASS accept, where no judge was called at all. ``PAGE_JUDGE``
        # is shared with the judge-refusal and judge-timeout clauses, and that is safe
        # here only because those are status-DEPENDENT: ``derive_clauses`` returns before
        # them on a SUCCESS page, so the only ``PAGE_JUDGE`` clause that can reach this
        # map is the silent-success one. A future silent-success clause on the same check
        # would need its own key, not this row.
        Check.PAGE_JUDGE: FailureMode.MODEL_OUTPUT_UNJUDGED,
        Check.PRIOR_OCR_LAYER: FailureMode.PRIOR_OCR_LAYER_UNVERIFIED,
        # #1218: FAIL is the only result the clause emits, so the check alone maps it.
        Check.TEXT_LAYER_DROPS: FailureMode.NUMBERS_DROPPED_FROM_READING,
        # #1294: FAIL and UNKNOWN both say words are missing; one mode.
        Check.TEXT_LAYER_WORDS: FailureMode.WORDS_MISSING_FROM_PAGE,
        # #1306: FAIL is the only result the clause emits.
        Check.CONTROL_BYTES: FailureMode.CONTROL_BYTES_REPLACED,
        Check.NATIVE_NUMERIC_DEFECT: FailureMode.NATIVE_NUMERIC_DEFECT,
        Check.REDLINE_UNVERIFIED: FailureMode.REDLINE_UNVERIFIED,
    }
    #: #1187: the one place two silent-success classes share a CHECK and must not share a
    #: mode. The chart lane's clause is page-scoped and means "a picture shipped without its
    #: values"; this lane's names a region (``figure:N``) and means "the page does not show
    #: this figure whole". Keyed on the scope's kind, which the clause already carries, so no
    #: new field is invented to tell them apart. Round 1 shared the chart row, which recorded
    #: something false about the page and dragged in ``PERMANENTLY_UNRESOLVABLE_MODES``
    #: (Argon P0-3, reproduced).
    by_scope_kind = {("figure", Check.FIGURE_TEXT): FailureMode.FIGURE_NOT_SHOWN}
    # #1185: one check, two modes -- a FAIL names numbers a new reading may fix; an
    # UNKNOWN has nothing to compare against until #1208.
    by_result = {
        (Check.TEXT_LAYER_NUMBERS, CheckResult.FAIL): FailureMode.NUMBERS_DISAGREE_WITH_TEXT_LAYER,
        (Check.TEXT_LAYER_NUMBERS, CheckResult.UNKNOWN): FailureMode.NUMBERS_UNCHECKED,
        # #1409: FAIL names rows that differ from a second reading; UNKNOWN had no usable one.
        (
            Check.SECOND_READER_NUMBERS,
            CheckResult.FAIL,
        ): FailureMode.NUMBERS_DISAGREE_WITH_SECOND_READER,
        (Check.SECOND_READER_NUMBERS, CheckResult.UNKNOWN): FailureMode.SECOND_READER_UNUSABLE,
    }

    def _mode_of(clause) -> FailureMode | None:
        scoped = by_scope_kind.get((str(clause.scope).split(":", 1)[0], clause.check))
        if scoped is not None:
            # #1187 round 4: which of the lane's two modes depends on WHY the figure is not
            # shown, which the clause cannot say and the page state can. A located region
            # whose crop failed to save is transient and must be retried on resume; the other
            # outcomes are deterministic and must not be.
            if scoped is FailureMode.FIGURE_NOT_SHOWN and kind in _FIGURE_RENDER_FAILED_KINDS:
                return FailureMode.FIGURE_RENDER_FAILED
            return scoped
        # #1251: same check as #1181's unjudged accept, different mode (resumability differs),
        # told apart by the clause's own reason, which is the constant this module emits.
        if clause.check is Check.PAGE_JUDGE and clause.reason == JUDGE_ONLY_REASON:
            return FailureMode.READING_UNCORROBORATED
        return by_check.get(clause.check) or by_result.get((clause.check, clause.result))

    # A FAIL outranks an UNKNOWN, whatever the clause order (Argon P0-A). A FAIL means a check
    # RAN and the page did not pass it -- "numbers a new reading may fix" -- and an UNKNOWN
    # means it could not run. Taking the first clause let this lane's UNKNOWN shadow #1185's
    # FAIL on a page carrying both, and made the recorded mode depend on which re-finalize
    # tool ran first, which in turn decided whether a resume restored the page or re-read it.
    # Canonical order first, so the answer is a function of the clause SET and not of the
    # order a particular writer happened to leave them in. Two clauses of the same result
    # would otherwise be a tie broken by list position, which is the whole of Argon P0-A.
    from socr.core.verdict import in_fresh_run_order

    clauses = tuple(in_fresh_run_order(tuple(clauses)))
    for wanted in (CheckResult.FAIL, CheckResult.UNKNOWN):
        for clause in clauses:
            if clause.result is not wanted:
                continue
            if clause.check is Check.READING_DISPUTE:
                continue
            mode = _mode_of(clause)
            if mode is not None:
                return mode
    # #1346: the reading-dispute clause records which READING shipped, not why the text is
    # unchecked, so it names the mode only when no other clause does: it never replaces a
    # mode a page would have carried without it.
    if any(c.check is Check.READING_DISPUTE for c in clauses):
        return FailureMode.PAID_READING_AFTER_DISPUTE
    return FailureMode.NONE


def apply_verdict_marks(
    output: PageOutput,
    p,
    page_num: int,
    published: PageVerdict | None = None,
    provenance: SelectionProvenance | None = None,
    event_kinds: frozenset[str] = frozenset(),
    page_events: tuple = (),
) -> tuple[PageOutput, PageVerdict]:
    """The verdict seam, for a tool outside ``core`` that re-finalizes a finished page
    (``refinalize/own_text.py``, #1185): the SAME function a run uses, so the
    page's mark, status and failure mode are what a run of this code writes."""
    return _apply_verdict_marks(
        output, p, page_num, published, provenance, event_kinds, page_events
    )


def _apply_verdict_marks(
    output: PageOutput,
    p,
    page_num: int,
    published: PageVerdict | None = None,
    provenance: SelectionProvenance | None = None,
    event_kinds: frozenset[str] = frozenset(),
    page_events: tuple = (),
) -> tuple[PageOutput, PageVerdict]:
    """#1145: build this page's verdict and put its marks first on the page.

    Runs at the ``_select_and_finalize_page`` seam, after every guard, so the fragments,
    the final ``.md``, the manifest and a resume all see one text (the #1048/#1129 pattern).

    Two things keep CHECKED pages byte-identical:

    * the gate is the UNCOVERED-mark list, never the clause list. A WARNING page whose
      leading block already states its only clause has a NON-empty clause list and must
      still emit nothing -- gating on the clauses would run ``_with_page_top_banners``
      over it and renormalise separators it was not asked to touch.
    * a CHECKED page has no clause at all, so ``replace`` is never reached.
    """
    text = output.text or ""
    leading, _ = _split_page_top_banners(text)
    verdict = build_page_verdict(
        page_num=page_num,
        output=output,
        p=p,
        published=published,
        provenance=provenance,
        event_kinds=event_kinds,
        page_events=page_events,
    )
    # #1145 slice 3: a clause on a SUCCESS page DEMOTES it.
    #
    # Only ``silent_success_clauses`` can produce one -- ``derive_clauses`` returns before
    # everything else for a SUCCESS page -- so "clauses and still SUCCESS" is exactly the
    # silent-SUCCESS case and nothing else reaches here. The demotion is the point, not a
    # side effect: the mark tells a reader, and the STATUS is what every other consumer
    # reads (the library's `unverified` curation, `table_counts`' `verified_text`, the
    # review HTML, the CLI counters). Marking without demoting would leave all of them
    # calling the page clean.
    #
    # The demotion RECORDS its reason as a failure mode (see
    # ``_warn_success_status_for_verdict``). An earlier draft of this made it status-only,
    # leaving the page WARNING with mode NONE, and this comment said so; that was wrong and
    # Fable's round 1 on PR #1171 showed why. A status-only demotion is indistinguishable
    # from one by a guard that names nothing, so a later pass over the page can neither
    # tell which clause justified the status nor keep the verdict stable -- and such a page
    # was admitted to the resume exception under a reason that was not the one that demoted
    # it. An existing, more specific mode is never overwritten.
    if verdict.clauses and output.status is PageStatus.SUCCESS:
        output = _warn_success_status_for_verdict(
            output, verdict.clauses, str(getattr(p, "unshipped_figure_kind", "") or "")
        )
    elif (
        verdict.clauses
        and output.failure_mode in _VERDICT_DERIVED_MODES
        and not _a_floor_set_this_mode(output)
    ):
        # #1187 round 4 (Argon P0-A): the page is ALREADY demoted, and by a mode this chooser
        # owns -- which means an earlier pass over the same page recorded it from a SMALLER
        # clause set. Re-finalizing with the full set must give the mode a fresh run gives,
        # or the recorded mode depends on which re-finalize tool ran first, and with it
        # whether a resume restores the page or re-reads it (the two lanes' modes differ in
        # ``PERMANENTLY_UNRESOLVABLE_MODES``). Only modes this function produces are
        # recomputed: a mode a GUARD set is more specific and is never overwritten -- which
        # is what ``_a_floor_set_this_mode`` is for (round 5).
        _recomputed = _verdict_demotion_mode(
            verdict.clauses, str(getattr(p, "unshipped_figure_kind", "") or "")
        )
        if _recomputed is not FailureMode.NONE and _recomputed is not output.failure_mode:
            output = replace(output, failure_mode=_recomputed)
    # ``is_page_failed_marker`` is exactly "the body is a marker plus at most one image"
    # (GH-371), which is what decides whether a ``[page N failed: …]`` line speaks for the
    # whole page or only for the table it stands in place of.
    marks = [
        m
        for m in marks_to_write(
            verdict, leading_mark_blocks(text, page_num), is_page_failed_marker(text)
        )
        if m not in leading
    ]
    if not marks:
        return output, verdict
    if is_page_failed_marker(text):
        # NEVER put a line above a whole-page failure marker. ``is_page_failed_marker``
        # tests the FIRST line (GH-371), so a line above it makes the page stop reading as
        # a marker to every consumer -- selection's disposition classifier, the scanned
        # figure guard, the resume gate. The page is already MARKED by that marker, and
        # ``page_failed_coverage`` says so, so this is belt-and-braces: it holds even if a
        # future clause is scoped to a region and so escapes suppression.
        return output, verdict
    banners, body = _split_page_top_banners(text)
    # Canonical lines go AFTER any banner already at the top, not above it. #1129's
    # ``> [page unaccepted: …]`` is the specific headline for a judge refusal and its
    # contract (docs/OUTPUT.md, and its own tests) is that it is the page's FIRST line; the
    # canonical clause line is the general form and must not displace it. Both land in the
    # same leading block, so the page is MARKED either way -- the meter asks that the first
    # rendered BLOCK be all marks, not that one particular line be first.
    #
    # The canonical lines among them are then put in ONE order (``_ordered_page_marks``),
    # so a page re-finalized by two tools reads the same whichever ran first.
    return (
        replace(
            output, text=_with_page_top_banners(body, _ordered_page_marks(banners, marks, page_num))
        ),
        verdict,
    )


def _select_and_finalize_page(
    state: DocumentState,
    page_num: int,
    whole_doc: _WholeDoc | None = None,
    saved_text: str | None = None,
) -> _FinalizedPageRecord:
    """Select and finalize a single page through guards, producing one authoritative record.

    Performs, in order:
      1. _select_page_output_with_provenance (the unchanged 16-way selector)
      2. Optional saved-body text replacement
      3. _apply_table_emission_guard
      4. _apply_ladder_disposition_guard
      5. _apply_unresolved_math_guard
      6. _apply_math_font_unrecovered_guard (note-only, no demotion -- see its docstring)
      7. _apply_label_unverified_guard
      7b. _apply_qwen3vl_table_header_guard (GH-1500)
      8. _apply_ditto_guard
      9. _apply_chart_region_guard
      9b. _apply_scanned_figure_guard (#1030)
      9b2. _apply_unshipped_figure_guard (#1187)
      9c. _apply_native_paragraphs (#1074)
      9d. _apply_unverified_table_mark (#1048)
      9e. _apply_unaccepted_output_mark (#1129)
      9e2. _apply_damaged_layer_guard (#1306)
      9e3. _apply_line_order_note (#1374)
      9f. _apply_verdict_marks (#1145) -- LAST, so the verdict sees the final bytes and
          every mark an earlier step already put at the top.
      10. Disposition construction from the guarded output and provenance.
    """
    # Round 2 (Argon 3): when a saved body is going to replace the selected text, the
    # selection's SIDE EFFECTS still ran -- the chart floor rendered crops that were
    # then discarded. Telling selection that its text will be overridden lets the
    # chart floor decline before it renders. The override itself is unchanged and
    # still has the last word.
    # #1269: the chart-floor record describes the bytes of THIS selection. With no saved
    # body, selection recomputes from source, so a record left by an earlier finalize in
    # this process (an in-loop flush, before a repair or judge changed the page) may
    # describe bytes that are no longer there: reset it, and the floor branch sets it
    # again only if it declines again. With a saved body, selection's floor result is
    # discarded, so whatever the seam writes on that path is undone: the prior record is
    # snapshotted and put back after selection (nothing invented, nothing overwritten),
    # then kept only if the saved bytes are still the bare floor body (below).
    _floor_page = state.pages.get(page_num)
    _prior_abstention = getattr(_floor_page, "chart_floor_abstention", None)
    try:
        if _floor_page is not None:
            _floor_page.chart_floor_probe = None
            if saved_text is None:
                _floor_page.chart_floor_abstention = None
                _floor_page.chart_floor_body_this_selection = False
    except Exception:  # pragma: no cover - a read-only stand-in in tests
        pass
    output, provenance = _select_page_output_with_provenance(
        state, page_num, whole_doc, text_will_be_overridden=saved_text is not None
    )
    if saved_text is not None:
        try:
            if _floor_page is not None:
                _floor_page.chart_floor_abstention = _prior_abstention
        except Exception:  # pragma: no cover - a read-only stand-in in tests
            pass
        _selected_text = output.text or ""
        _shipped_text = saved_text
        if output.table_floor_body:
            # #1266 round 5: this page's selection is a floor. The saved bytes keep the
            # credential only when they ARE a certified floor body: the freshly selected one
            # (``_same_body_modulo_marks``), or the body this page's last fresh finalize
            # certified (``certified_floor_text`` -- the #1155 chart floor declines under a
            # saved body, so its recomputation is not the chart body). Anything else is not a
            # body a floor wrote, and the recomputed floor ships instead: never the saved text.
            _own_ref = getattr(_floor_page, "d3_floor_png_ref", "") or ""
            if _same_body_modulo_marks(saved_text, _selected_text, page_num, _own_ref) or any(
                _same_body_modulo_marks(saved_text, b, page_num, _own_ref)
                for b in _certified_floor_bodies(_floor_page, page_num)
            ):
                output = replace(
                    output, text=saved_text, table_floor_digest=table_floor_digest_of(saved_text)
                )
                output = _recovery_facts_of_saved_body(output, saved_text, page_num)
            else:
                _shipped_text = _selected_text
                _record_rejected_saved_body(state, page_num, saved_text)
        else:
            _own_ref = getattr(_floor_page, "d3_floor_png_ref", "") or ""
            if _floor_page is not None and any(
                _same_body_modulo_marks(saved_text, b, page_num, _own_ref)
                for b in _certified_floor_bodies(_floor_page, page_num)
            ):
                # P0-7: on a TABLE_WITHHELD page, select_page_winner returns a
                # non-floor output and _apply_ladder_disposition_guard applies
                # the floor later. Restore the floor credential here when
                # saved_text matches a writer-certified floor body so the guard
                # below keeps the recertified chart/figure crop intact.
                output = replace(
                    output,
                    text=saved_text,
                    table_floor_body=True,
                    table_floor_digest=table_floor_digest_of(saved_text),
                )
                output = _recovery_facts_of_saved_body(output, saved_text, page_num)
            else:
                output = replace(output, text=saved_text)
                output = _recovery_facts_of_saved_body(output, saved_text, page_num)
                output = _reconcile_saved_body_corroboration(
                    state, page_num, output, _selected_text, saved_text
                )
        # #1269: the abstention must describe the bytes that ship. A saved body keeps
        # an existing record only when it is still the bare floor body (see
        # ``_is_bare_floor_body``) and the chart floor did not replace the page in the
        # last selection. ``chart_floor_body_this_selection`` is used, not
        # ``chart_floor_body``: that #1155 flag is set once and never cleared, so a stale
        # True would erase a valid abstention. Any other saved text is a different
        # decision, and the record would describe bytes that are not there. Selection
        # itself recorded nothing on this path.
        if _floor_page is not None and getattr(_floor_page, "chart_floor_abstention", None):
            if not _is_bare_floor_body(
                _shipped_text, page_num, getattr(_floor_page, "d3_floor_png_ref", "") or ""
            ) or getattr(_floor_page, "chart_floor_body_this_selection", False):
                try:
                    _floor_page.chart_floor_abstention = None
                except Exception:  # pragma: no cover - a read-only stand-in in tests
                    pass
    output = _apply_table_emission_guard(output, page_num)
    p = state.pages.get(page_num)
    if p is not None:
        output = _apply_ladder_disposition_guard(output, page_num, p)
    # #1266 round 3: past the two guards that may rewrite the body, the floor credential
    # must still certify these exact bytes, or it is dropped.
    if output.table_floor_body and not table_floor_credential_holds(output):
        output = _without_floor_credential(output)
    if p is not None:
        output = _apply_unresolved_math_guard(output, p, provenance)
        output = _apply_math_font_unrecovered_guard(output, p)
    output = _apply_label_unverified_guard(output)
    output = _apply_qwen3vl_table_header_guard(output, page_num, state=state)
    output = _apply_ditto_guard(output, page_num)
    if p is not None:
        # Last of the three status-only guards. Order among them is immaterial --
        # each only ever turns SUCCESS into WARNING and none of them upgrades --
        # but it is fixed here so the chain reads in one direction.
        output = _apply_chart_region_guard(output, p)
        output = _apply_halt_unprocessed_guard(output, p)
        output = _apply_scanned_figure_guard(output, p)
        output = _apply_unshipped_figure_guard(output, p)
        # #1156 Part B: the masked layer ships exactly as built from the retained original.
        # The reflow rebuilds lines from the page's native geometry, which carries the
        # UNMASKED layer, and a re-finalisation of a finished run has no geometry at all.
        if provenance is not SelectionProvenance.PRIOR_OCR_LAYER_MASKED:
            output = _apply_native_paragraphs(output, p, state.native_vocabulary)
        output = _apply_unverified_table_mark(output, p)
    output = _apply_unaccepted_output_mark(output, provenance, p)
    # #1306 step 9e2: control bytes become U+FFFD and a hidden footnote duplicate goes, BEFORE
    # the verdict reads the bytes, so the words check and the control-byte clause see what ships.
    output = _apply_damaged_layer_guard(output, p)
    # #1374 step 9e3: a line-order floor body is recorded from its own bytes (additive).
    output = _apply_line_order_note(output, page_num)
    # #1145 step 9f. A resumed page takes the verdict its original run PUBLISHED: two
    # clause inputs (``table_label_unverified``; slice 3's escalation predicate, which
    # reads ``p.attempts``) do not survive a resume, and recomputing would drop them, so
    # the page would come back from a resume looking cleaner than it left.
    _page_event_kinds = frozenset(
        getattr(ev, "kind", "") for ev in state.events if getattr(ev, "page_num", None) == page_num
    )
    # #1506 item 3: the page's own events IN ORDER (the same filter the kind set uses).
    # The verdict derives the qwen3vl distrust from their order, so a later unanimous
    # re-verification clears an old distrust event.
    _page_events = tuple(ev for ev in state.events if getattr(ev, "page_num", None) == page_num)
    # #1251: a resumed page's published verdict is completed from the trace this pass will
    # WRITE (its replay, digest-verified), never trusted when empty over a trace with no evidence.
    _published = getattr(p, "published_verdict", None)
    _replay = getattr(p, "published_checks", None)
    _replay = _replay if isinstance(_replay, tuple) else None
    if _published is not None:
        _published = resumed_verdict_with_judge_only_clause(
            _published, output, _replay, _page_event_kinds
        )
    output, verdict = _apply_verdict_marks(
        output,
        p,
        page_num,
        published=_published,
        # #1145 slice 3: the KINDS of this page's audit events, which is where the lanes
        # record what they did. ``state.events`` is document-level, so the page's own are
        # filtered here with the same predicate the sidecar writer uses (``ev.page_num``).
        event_kinds=_page_event_kinds,
        # #1506 item 3: the ordered events for the distrust derivation ONLY -- the
        # qwen3vl clause needs to know whether a later unanimous re-verification
        # cleared an old distrust. Still event objects, not run state: the verdict
        # reads only their ``kind`` and ``data``.
        page_events=_page_events,
        # #1145 round 2: the ENDING, not only the output. Two clauses are about who authored
        # the shipped bytes -- a judge refusal recorded on a body the judge never saw, and
        # native glyph damage on a page a model reading replaced -- and neither can be
        # decided from the output alone.
        provenance=provenance,
    )

    # #713: stamp the finalized body's digest onto the credential, HERE, after
    # every guard above has had its say. The credential's ``candidate_sha256``
    # binds the bytes the table ladder judged; those deliberately predate the
    # disclosure notes selection appends and any rewrite a guard performs, so
    # they cannot check the body that actually ships. Resume verifies the
    # fragment on disk against this digest, and stamping it any earlier would
    # record a body that a later guard could still change -- which is precisely
    # the "vouches for bytes that are not there" failure the credential exists
    # to prevent.
    if (
        output.failure_mode is FailureMode.JUDGE_TIMEOUT_LADDER_ACCEPTED
        and output.table_acceptance_credential is not None
    ):
        output = replace(
            output,
            table_acceptance_credential={
                **output.table_acceptance_credential,
                "finalized_sha256": _credential_sha256_text(output.text or ""),
            },
        )

    text = (output.text or "").strip()

    # The BASE disposition -- what this page would be called if nothing about the
    # final bytes said otherwise. A page restored from a terminal sidecar takes the
    # base its ORIGINAL run published, because resume rebuilds ``p.attempts`` as the
    # single frozen winner and recomputing here would answer a question about the
    # reconstruction rather than about the run that shipped the bytes.
    #
    # This is a base, and only a base (cold review round 3). It is applied HERE,
    # before the byte-derived classification below, so a guard that rewrote the
    # CURRENT shipped bytes still wins: a restored value may stabilise a resume that
    # changed nothing, and may never outrank what the page actually ships now.
    base = provenance_to_disposition(provenance)
    restored = getattr(p, "resumed_disposition", None) if p is not None else None
    if restored:
        try:
            base = PageDisposition.from_dict(restored)
        except (KeyError, ValueError, TypeError):
            logger.debug("P6: unreadable persisted disposition on p%d; recomputing", page_num)

    withheld = (
        p is not None and getattr(p, "table_ladder_disposition", None) is FailureMode.TABLE_WITHHELD
    )
    if withheld and base.primary_reason is not PagePrimaryReason.STRUCTURE_CLASS:
        # P1 (owner ruling Q2). Named BEFORE the byte-derived branches below,
        # because those cannot see this cause. A whole-page withhold falls into
        # the generic marker family (SHIPPED_FAILURE_MARKER, "socr cannot say
        # which lane"), and a REGIONAL withhold is not a marker page at all --
        # it would keep selection's own base, publishing a page whose table was
        # deliberately removed as an ordinary accepted model output. socr knows
        # exactly why these bytes look like this, so it says so.
        #
        # A page that ALSO shipped the structure-class floor is the exception
        # above: it keeps ``STRUCTURE_CLASS``, which is the more specific
        # diagnosis (no attempt authored a grid at all) and -- load-bearing --
        # is what the resume gate reads to refuse the content-terminal skip for
        # a floored page. The failure mode still says TABLE_WITHHELD, and the
        # page still lands in the withheld bucket and note, both of which read
        # ``PageState.table_ladder_disposition`` first.
        disposition = PageDisposition(
            ending=PageEnding.FAIL_CLOSED_MARKER,
            primary_reason=PagePrimaryReason.TABLE_JUDGE_WITHHELD,
        )
    elif _TABLE_EMISSION_FAILED_RE.fullmatch(text):
        # The emission guard's own rewrite outranks whatever branch selected the
        # page: the body it replaced is gone, and the defect it names is the most
        # specific true statement about what shipped.
        disposition = PageDisposition(
            ending=PageEnding.FAIL_CLOSED_MARKER,
            primary_reason=PagePrimaryReason.INVALID_TABLE_EMISSION,
        )
    elif is_page_failed_marker(text):
        # Any OTHER recognised whole-page marker. When selection already knew the
        # page was fail-closed its reason is kept -- it is strictly more specific
        # than the family the bytes can reveal. When it did not, the bytes win and
        # the reason names the marker.
        disposition = (
            base
            if base.ending is PageEnding.FAIL_CLOSED_MARKER
            else PageDisposition(
                ending=PageEnding.FAIL_CLOSED_MARKER,
                primary_reason=_shipped_marker_reason(text),
            )
        )
    else:
        disposition = base

    # #1266 round 3: what remains between the check above and here is socr's own
    # deterministic finalisation (marks, #1074 re-flow), so a credential that held there is
    # re-bound to the bytes that actually ship -- the bytes the sidecar and the fragment carry.
    if output.table_floor_body:
        output = replace(output, table_floor_digest=table_floor_digest_of(output.text))
    # #1266 round 5: remember the floor body this FRESH pass certified, so the saved-body pass
    # that follows can recognise its own bytes (runtime only, like ``native_words``).
    if saved_text is None and p is not None:
        try:
            p.certified_floor_text = output.text if output.table_floor_body else ""
        except Exception:  # pragma: no cover - a read-only stand-in in tests
            pass

    # #1183: the pass trace, from the FINAL bytes and verdict. A terminal page restored from a
    # sidecar that carries a trace replays it unchanged; one whose sidecar predates the trace
    # states every check NOT_RUN. Only a page this run read computes its checks.
    checks = build_pass_trace(
        output,
        p,
        verdict,
        event_kinds=_page_event_kinds,
        providers_available=bool(getattr(state, "agentic_ladder", None)),
        equation_lane_enabled=bool(getattr(state, "equation_lane_enabled", False)),
        replay=_replay,
        resumed_without_trace=_replay is None and getattr(p, "published_verdict", None) is not None,
    )
    return _FinalizedPageRecord(
        output=output,
        disposition=disposition,
        selection_provenance=provenance,
        verdict=verdict,
        checks=checks,
    )


def refinalize_unshipped_figure_page(output: PageOutput, p, page_num: int, published=None):
    """#1187: apply this lane's two finalisation steps to an ALREADY-SELECTED page.

    The public seam ``socr-refinalize-unshipped-figures`` uses, because ``pipeline`` may not
    import ``core``'s private names (``test_package_layering``) -- and because the ORDER of the
    two steps is part of the contract: the guard appends the crop, then the verdict seam reads
    the final bytes and puts any mark above them. ``_select_and_finalize_page`` applies the same
    two in the same order, which is what makes a re-finalized page byte-identical to a page a
    live run produced.

    No selection runs here: the page's winner was decided by the run that shipped it, and this
    lane never changes it.
    """
    output = _apply_unshipped_figure_guard(output, p)
    return _apply_verdict_marks(output, p, page_num, published=published)


def finalized_page_record(
    state: DocumentState,
    page_num: int,
    whole_doc: _WholeDoc | None = None,
    saved_text: str | None = None,
) -> FinalizedPageRecord:
    """Select and finalize a single page through guards, producing one authoritative record."""
    return _select_and_finalize_page(state, page_num, whole_doc=whole_doc, saved_text=saved_text)


def page_disposition(
    state: DocumentState,
    page_num: int,
    whole_doc: _WholeDoc | None = None,
) -> PageDisposition:
    """Public, finalization-aware page outcome (ending + normalized primary cause)."""
    return _select_and_finalize_page(state, page_num, whole_doc=whole_doc).disposition


def finalized_page_records(
    state: DocumentState,
    saved_body: str | None = None,
) -> list[_FinalizedPageRecord]:
    """Compute exactly one finalized page record per page in one pass."""
    saved_pages = split_native_pages(saved_body) if saved_body is not None else None
    whole_doc = _whole_doc_page_texts(state)
    records: list[_FinalizedPageRecord] = []
    for page_num in range(1, state.handle.page_count + 1):
        saved_text = (
            saved_pages[page_num - 1]
            if saved_pages is not None and page_num - 1 < len(saved_pages)
            else None
        )
        record = _select_and_finalize_page(
            state,
            page_num,
            whole_doc=whole_doc,
            saved_text=saved_text,
        )
        records.append(record)
    return records


def _winning_page_output(
    state: DocumentState,
    page_num: int,
    whole_doc: _WholeDoc | None = None,
) -> PageOutput:
    """Select and final-validate the exact page text that will ship."""
    return _select_and_finalize_page(state, page_num, whole_doc=whole_doc).output


def finalized_page_outputs(
    state: DocumentState,
    saved_body: str | None = None,
) -> list[PageOutput]:
    """Page outputs matching the exact body that ships, with final guards."""
    return [rec.output for rec in finalized_page_records(state, saved_body=saved_body)]


def _strip_leading_page_marker(text: str) -> str:
    """Drop a leading ``## Page N`` header from a per-page text, if present.

    A page's recovered text may already carry its own ``## Page N`` header (e.g.
    a whole-doc CLI blob split back into pages, or a page that came from a CLI
    that emitted the canonical header). ``assemble_pages`` re-adds the canonical
    header, so stripping a pre-existing leading marker prevents a DOUBLE header
    (``## Page 1\\n\\n## Page 1\\n\\n...``) and keeps the marker count == pages.
    """
    stripped = text.lstrip()
    m = PAGE_MARKER_RE.match(stripped)
    if m:
        return stripped[m.end() :].lstrip("\n")
    # #1185: a page mark put at the top of such a page sits ABOVE its own header, which
    # then survived and doubled the canonical one (found by the conformance check in
    # ``test_assemble_writes_canonical_metadata``). Any mark can cause it; #1185 marks far
    # more model-read pages, so it surfaced there. The marks stay first; only the
    # header under them goes.
    banners, body = _split_page_top_banners(stripped)
    if banners:
        m = PAGE_MARKER_RE.match(body.lstrip())
        if m:
            return _with_page_top_banners(body.lstrip()[m.end() :].lstrip("\n"), banners)
    return text


def canonical_page_texts(
    state: DocumentState,
    records: list[FinalizedPageRecord] | None = None,
) -> list[str]:
    """Per-page winning texts for the document, length == ``handle.page_count``.

    The SINGLE source of truth for both the saved ``.md`` body and the manifest
    blobs, so the saved document and ``replay`` are bit-consistent. Each entry is
    the winning page's text selected exactly as :func:`_winning_page_output`
    selects it (passing OCR > native > best attempt > whole-doc split), with any
    pre-existing leading ``## Page N`` header stripped so ``assemble_pages`` adds
    exactly one canonical header per page. ``split_native_pages`` round-trips it.
    """
    outputs = (
        [rec.output for rec in records] if records is not None else finalized_page_outputs(state)
    )
    return [_strip_leading_page_marker(page.text) for page in outputs]


def page_asset_refs(text: str, doc_dir: Path) -> list[AssetRef]:
    """The asset records ``build_manifest`` would write for a page with this text.

    #1187 round 2 (Argon P1-3a): the public name, because a re-finalize tool in ``pipeline``
    attaches an image to a page and must record it the same way a live run would, and
    ``pipeline`` may not import ``core``'s private names (``test_package_layering``). One
    implementation, so a tool-written asset and a run-written asset cannot disagree.
    """
    return _local_page_asset_refs(text, doc_dir)


def _local_page_asset_refs(text: str, doc_dir: Path) -> list[AssetRef]:
    """Content-hash every LIVE local image link a page's saved text makes.

    Reuses the chart-region module's own markdown scanner (``live_image_tokens`` +
    ``markdown_literal_context``) rather than a second regex -- a hand-rolled one
    here could disagree with the one that actually embeds/reconciles figure links
    about what counts as an image, which is exactly the two-scanner drift this
    repo's fence/comment handling already learned to avoid once.

    A destination that is not a local file (a URL, a data: URI, a bare anchor) is
    skipped -- there is nothing on disk to verify. A destination that IS local but
    missing at build time is logged and skipped too: the manifest can only record
    provenance for bytes that exist, and "never recorded" is a distinct, honest
    state from "recorded and later went missing" (see ``stale_assets``). A
    destination that resolves outside ``doc_dir`` is also skipped and logged --
    manifest asset paths are doc-dir-relative by construction; one that escapes it
    cannot be a real figure/chart/equation crop this run wrote.
    """
    if not text:
        return []
    from socr.figures.chart_regions import live_image_tokens, markdown_literal_context

    doc_dir = doc_dir.resolve()
    lines = text.split("\n")
    literal_lines, ranges = markdown_literal_context(lines)
    assets: list[AssetRef] = []
    seen: set[str] = set()
    for idx, line in enumerate(lines):
        if idx in literal_lines:
            continue
        for _start, _end, dest in live_image_tokens(line, ranges.get(idx, [])):
            dest = dest.strip()
            if not dest or "://" in dest or dest.startswith("data:") or dest.startswith("#"):
                continue
            if dest in seen:
                continue
            seen.add(dest)
            asset_path = (doc_dir / dest).resolve()
            try:
                asset_path.relative_to(doc_dir)
            except ValueError:
                logger.warning(
                    "manifest: page asset %r resolves outside doc_dir (%s); omitted "
                    "from provenance",
                    dest,
                    doc_dir,
                )
                continue
            if not asset_path.is_file():
                logger.warning(
                    "manifest: page references asset %r but %s does not exist; omitted "
                    "from provenance",
                    dest,
                    asset_path,
                )
                continue
            try:
                content_hash = hashlib.sha256(asset_path.read_bytes()).hexdigest()
            except OSError as exc:
                logger.warning("manifest: could not hash asset %r (%s); omitted", dest, exc)
                continue
            assets.append(AssetRef(logical_path=dest, content_hash=content_hash))
    return assets


def build_manifest(
    state: DocumentState,
    blobs: BlobStore,
    *,
    dpi: int | None = None,
    fingerprint_inputs: dict[str, tuple[str, str, str | None, str | None]] | None = None,
    saved_body: str | None = None,
    records: list[FinalizedPageRecord] | None = None,
    doc_dir: Path | None = None,
) -> Manifest:
    """Freeze a completed ``DocumentState`` into (manifest, cached blobs).

    For each page: select the winning PageOutput, store it in the BlobStore, and
    record a fingerprinted ManifestEntry pointing at it. The rendered-image hash
    is computed only for pages that were actually OCR'd (an engine touched the
    raster); native-text pages don't depend on rasterization.

    ``fingerprint_inputs`` maps an engine name to its RESOLVED run determinants
    ``(model, backend, task, prompt)`` (computed by the orchestrator from the
    live config). When present, the page's ``prompt_hash`` is the contract's
    :func:`run_fingerprint` of those determinants AND ``model_version`` is taken
    from the resolved model — so a model/backend/task/prompt swap invalidates
    the cache, across configurable-model engines AND the consensus producer.
    Without it, the per-engine ``EngineResult.model_version`` is used as before.

    ``saved_body`` is the FINAL ``## Page N`` markdown actually written to disk
    (post strip-phantom-images / figure-embed). When given, each page blob's
    TEXT is taken from splitting that saved body, so ``replay`` reproduces the
    on-disk document bit-for-bit instead of diverging via pre-transform state.
    The fingerprint/engine metadata still comes from the winning PageOutput.

    ``records`` is the optional internal finalization snapshot. The assemble
    phase passes the records it already computed for the exact saved body so
    manifest construction cannot select or guard those pages a second time.
    Direct callers omit it and get one record per page from
    :func:`finalized_page_records`, using the same seam.

    ``doc_dir`` is the directory the page's image links are relative to (where
    ``manifest.json`` itself is written). When given, every page's frozen text is
    scanned for live local image links and each is recorded as an
    :class:`AssetRef` (GH-170) -- content hash + doc-dir-relative logical path.
    Omitted (``None``), no asset provenance is recorded, matching a pre-GH-170
    manifest; callers that never had a doc dir to give (most direct/test callers)
    get the old behaviour unchanged.
    """
    handle = state.handle
    dpi = dpi if dpi is not None else 200
    fingerprint_inputs = fingerprint_inputs or {}
    saved_pages: list[str] | None = None
    if saved_body is not None:
        saved_pages = split_native_pages(saved_body)
        if len(saved_pages) != handle.page_count:
            logger.warning(
                "manifest: saved body split into %d page(s) but the document has "
                "%d page(s); replay may diverge from the saved .md",
                len(saved_pages),
                handle.page_count,
            )
    has_page_timings = any(getattr(ps, "timings_s", None) for ps in state.pages.values())
    manifest = Manifest(
        pdf_filename=handle.filename,
        pdf_file_hash=handle.file_hash,
        page_count=handle.page_count,
        render_dpi=dpi,
        agentic_ladder=state.agentic_ladder if state.agentic_ladder else None,
        agentic_judge_model=getattr(state, "agentic_judge_model", ""),
        timings_s=rollup_page_timings(state) if has_page_timings else None,
        gemini_run_stats=getattr(state, "gemini_run_stats", None),
        paid_disabled=getattr(state, "paid_disabled", None),
    )
    # Recover/finalize every exact page body once so the manifest, cache and
    # replay cannot diverge from the saved Markdown or its failure status. The
    # assemble phase supplies its already-finalized snapshot; direct callers
    # use this function as the single computation seam.
    frozen_records = records if records is not None else finalized_page_records(state, saved_body)
    if len(frozen_records) != handle.page_count:
        raise ValueError(
            "manifest finalization records must contain exactly one record per page "
            f"(got {len(frozen_records)}, expected {handle.page_count})"
        )
    whole_doc = _whole_doc_page_texts(state)
    # Validate the recovered split count against the real page count: a mismatch
    # (the '---'-only legacy case, or dropped/merged markers) would silently
    # freeze trailing pages empty or drop extras. Log loudly rather than corrupt.
    if whole_doc is not None and len(whole_doc.texts) != handle.page_count:
        logger.warning(
            "manifest: whole-doc split yielded %d page(s) but the document has "
            "%d page(s) (engine=%s); trailing pages may be empty or extras dropped",
            len(whole_doc.texts),
            handle.page_count,
            whole_doc.engine,
        )
    # Model version per engine, so a model swap/drift invalidates the fingerprint.
    from socr.core.verdict import prior_ocr_layer_agreement as _prior_ocr_agreement

    model_versions = {r.engine: r.model_version for r in state.engine_runs if r.model_version}
    for page_num in range(1, handle.page_count + 1):
        record = frozen_records[page_num - 1]
        page = record.output
        blob_ref = blobs.put_page(page)
        image_hash = ""
        if page.engine and page.engine != "native":
            image_hash = compute_image_hash(handle, page_num, dpi)

        # Resolve the run determinants for this page's engine (consensus-aware).
        base_engine = _base_engine_name(page.engine)
        determinants = fingerprint_inputs.get(base_engine) or fingerprint_inputs.get(page.engine)
        # GH-158: the page's OWN resolved model is the last fallback, and until
        # now it was not consulted at all. An agentic page carries
        # ``provider_model`` (it is already written into the journal two blocks
        # below), yet the fingerprint took the model only from the caller's
        # ``fingerprint_inputs`` or from a doc-level ``EngineResult`` -- neither
        # of which exists on a per-page provider run. So a page whose model was
        # recorded correctly still fingerprinted with ``model_version=""``, and
        # swapping the model tag left ``replay`` believing the cached page was
        # still valid. Reading it from the page cannot invent identity: it is
        # empty exactly when the page had no model (a native page), which is the
        # honest value there -- no sentinel string, because "no model ran" and
        # "the model is called n/a" must not be the same record.
        # The page's OWN resolved model outranks every engine-level source
        # (cubic P2 on #507). ``determinants`` and ``EngineResult.model_version``
        # describe what was CONFIGURED for an engine; ``provider_model`` records
        # what actually ran on this page. An agentic run can escalate a single
        # page to a different rung, and taking the configured value there would
        # fingerprint the page under a model that never read it -- the precise
        # failure this ticket is named for.
        page_model = getattr(page, "provider_model", "") or ""
        prompt_hash = ""
        if page.engine == "native":
            # A native page had NO model, and every source below describes some
            # other engine's model (cubic P2 on #507). On a mixed document the
            # OCR engine's `EngineResult.model_version` is populated, so without
            # this the native pages were stamped with a model that never read
            # them -- erasing the very distinction this ticket argues the empty
            # value exists to preserve. Short-circuit before any of them.
            model_version = ""
        elif determinants is not None:
            model, backend, task, prompt = determinants
            model_version = (
                page_model
                or model
                or model_versions.get(base_engine)
                or model_versions.get(page.engine, "")
            )
            prompt_hash = run_fingerprint(model_version, backend, task, prompt)
        else:
            model_version = (
                page_model or model_versions.get(base_engine) or model_versions.get(page.engine, "")
            )

        fp = PageFingerprint(
            pdf_file_hash=handle.file_hash,
            page_num=page_num,
            render_dpi=dpi,
            engine=page.engine,
            model_version=model_version,
            image_hash=image_hash,
            prompt_hash=prompt_hash,
        )
        _judge_model = getattr(state, "agentic_judge_model", "")
        journal = [
            {
                "engine": a.engine,
                "provider_id": getattr(a, "provider_id", ""),
                "model": getattr(a, "provider_model", ""),
                "backend": getattr(a, "provider_backend", ""),
                "cost_usd": a.cost_usd,
                "accepted": a.audit_passed,
                "confidence": a.confidence,
                "failure_mode": a.failure_mode.value,
                # GH-169: skip_reason first (the rung was never tried), then the
                # judge's verdict, then the failure mode. Previously a rejected
                # non-empty attempt fell straight through to the mode and read
                # "none".
                "reason": (
                    getattr(a, "skip_reason", "")
                    or getattr(a, "judge_reason", "")
                    or a.failure_mode.value
                ),
                "judge_model": _judge_model,
                "llm_input_tokens": getattr(a, "llm_input_tokens", None),
                "llm_output_tokens": getattr(a, "llm_output_tokens", None),
            }
            for a in state.pages[page_num].attempts
        ]
        page_assets = _local_page_asset_refs(page.text, doc_dir) if doc_dir is not None else []
        manifest.entries[page_num] = ManifestEntry(
            page_num=page_num,
            blob_ref=blob_ref,
            fingerprint=fp,
            journal=journal,
            disposition=record.disposition,
            assets=page_assets,
            floor_line_order_body=has_line_order_notice(page.text, page_num),
            prior_ocr_layer_agreement=_prior_ocr_agreement(page, state.pages[page_num]),
        )
    return manifest


def replay(manifest: Manifest, blobs: BlobStore) -> str:
    """Reconstruct the document markdown purely from cached blobs.

    Invokes NO engine. Raises KeyError if a referenced blob is missing (a broken
    or partially-deleted cache), which is preferable to silently emitting a
    document with holes.

    Joined with the contract's ``assemble_pages`` (``## Page N`` headers), the
    SAME assembler socr uses for the saved ``.md`` body, so replay output is
    canonical and consistent with the document written to disk.
    """
    texts: list[str] = []
    for page_num in range(1, manifest.page_count + 1):
        entry = manifest.entries.get(page_num)
        if entry is None:
            raise KeyError(f"manifest has no entry for page {page_num}")
        page = blobs.get_page(entry.blob_ref)
        texts.append(page.text)
    return assemble_pages(texts)


def stale_pages(manifest: Manifest, blobs: BlobStore) -> list[int]:
    """Pages whose referenced blob is missing from the cache (need re-OCR)."""
    return [
        pn
        for pn in range(1, manifest.page_count + 1)
        if pn not in manifest.entries or not blobs.has(manifest.entries[pn].blob_ref)
    ]


@dataclass(frozen=True)
class AssetIntegrityIssue:
    """One recorded visual asset that failed verification against *doc_dir*."""

    page_num: int
    logical_path: str
    kind: str  # "missing" or "modified" -- distinct operator actions (GH-170)
    detail: str


def stale_assets(manifest: Manifest, doc_dir: Path | str) -> list[AssetIntegrityIssue]:
    """Recorded visual assets that are missing or corrupted under *doc_dir*.

    *doc_dir* is the directory the manifest's asset ``logical_path``s are
    relative to -- for a saved manifest this is ``manifest_path.parent`` (where
    ``manifest.json`` and ``figures/`` live side by side).

    A page's ``entry.assets`` is empty on a manifest predating GH-170
    (or a page with no images), and an empty list here reports NO issues --
    "nothing was ever recorded to check" is a distinct state from "checked and
    found intact", and this function deliberately cannot tell the two apart from
    an empty list alone. It is honest about what it verifies: only assets this
    manifest actually promised.

    Distinguishes "missing" (no file at the recorded path) from "modified" (a
    file is there but its content hash no longer matches) because they call for
    different operator action -- restore/relocate the file vs. investigate what
    overwrote it.
    """
    doc_dir = Path(doc_dir).resolve()
    issues: list[AssetIntegrityIssue] = []
    for page_num in range(1, manifest.page_count + 1):
        entry = manifest.entries.get(page_num)
        if entry is None:
            continue
        for asset in entry.assets:
            asset_path = (doc_dir / asset.logical_path).resolve()
            if not asset_path.is_file():
                issues.append(
                    AssetIntegrityIssue(
                        page_num=page_num,
                        logical_path=asset.logical_path,
                        kind="missing",
                        detail=f"no file at {asset_path}",
                    )
                )
                continue
            try:
                actual_hash = hashlib.sha256(asset_path.read_bytes()).hexdigest()
            except OSError as exc:
                issues.append(
                    AssetIntegrityIssue(
                        page_num=page_num,
                        logical_path=asset.logical_path,
                        kind="missing",
                        detail=f"unreadable at {asset_path}: {exc}",
                    )
                )
                continue
            if actual_hash != asset.content_hash:
                issues.append(
                    AssetIntegrityIssue(
                        page_num=page_num,
                        logical_path=asset.logical_path,
                        kind="modified",
                        detail=(
                            f"content hash mismatch at {asset_path} "
                            f"(expected {asset.content_hash[:12]}…, got {actual_hash[:12]}…)"
                        ),
                    )
                )
    return issues


def copy_page_assets(
    manifest: Manifest, source_dir: Path | str, dest_dir: Path | str
) -> list[Path]:
    """Copy every recorded visual asset from *source_dir* to *dest_dir*.

    Preserves each asset's ``logical_path`` relative to *dest_dir*
    (e.g. ``figures/figure_1_page3.png``), so a document replayed to a
    directory OTHER than the manifest's own no longer ships a relative image
    link that resolves to nothing there (GH-170 acceptance #3: "replay to
    another directory copies assets or rewrites paths"). A no-op when the two
    directories are the same path.

    Callers are expected to have already run :func:`stale_assets` against
    *source_dir* and refused to proceed on any issue -- this function does not
    re-verify content, it only relocates already-verified bytes.
    """
    source_dir = Path(source_dir).resolve()
    dest_dir = Path(dest_dir).resolve()
    copied: list[Path] = []
    if source_dir == dest_dir:
        return copied
    seen: set[str] = set()
    for page_num in range(1, manifest.page_count + 1):
        entry = manifest.entries.get(page_num)
        if entry is None:
            continue
        for asset in entry.assets:
            if asset.logical_path in seen:
                continue
            seen.add(asset.logical_path)
            src = source_dir / asset.logical_path
            dst = dest_dir / asset.logical_path
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)
            copied.append(dst)
    return copied


def splice_all_table_regions(
    page_text: str,
    marker_line: str,
    png_ref: str = "",
) -> str | None:
    """Replace every parsed markdown table, preserving surrounding prose.

    GH-90 scanned floor distrusts every model table. GH-375 native D3 floor
    does the same when ``native_table_header_unattributed`` is set: that flag
    is page-level, so no table on the page can be named as clean. Isolation
    here is the parser's own block list — ordinals are not drawn from a
    second enumeration, so an equal-count swap cannot arise.

    Returns None when no table block can be identified (caller falls back to
    the whole-page marker).
    """
    from socr.tables.reconcile import find_table_blocks

    if not page_text:
        return None
    blocks = find_table_blocks(page_text)
    if not blocks:
        return None
    return splice_failed_table_regions(
        page_text,
        failed_ordinals=list(range(len(blocks))),
        expected_count=len(blocks),
        marker_line=marker_line,
        png_ref=png_ref,
    )


def splice_failed_table_regions(
    page_text: str,
    failed_ordinals: list[int],
    expected_count: int,
    marker_line: str,
    png_ref: str = "",
    region_identities: list[str] | None = None,
) -> str | None:
    """Replace only failed markdown-table blocks in page text, preserving surrounding prose.

    GH-371: when the D3 fail-closed floor (or GH-90 scanned floor) fires on a
    native table region, preserve the page's surrounding prose by splicing out only
    the failed table blocks instead of replacing the entire page with a marker.

    Args:
        page_text: Full page markdown text containing tables and prose.
        failed_ordinals: Zero-based ordinal indices of table blocks to remove.
        expected_count: Expected number of markdown table blocks in the text.
        marker_line: The visible failed-table marker to insert (e.g.
            "[page N failed: unverifiable table — see image]").
        png_ref: Optional full-page PNG reference (e.g. "![ref](figures/p1.png)").
            Included only once, at the first failed position (in document order).
        region_identities: Optional per-ordinal fingerprints of the y0-sorted
            native regions (``table_grid_identity`` of each region's grid).
            When supplied, each parsed block must match the corresponding
            identity; an equal-count swap fails closed to None.

    Returns:
        Spliced text with failed blocks removed and markers inserted, or None if
        validation fails (empty ordinals, count mismatch, out-of-range/duplicate
        ordinals, identity mismatch, or no parsed tables). Fail-closed: any
        ambiguity returns None.
    """
    from socr.tables.reconcile import find_table_blocks, table_grid_identity

    if type(expected_count) is not int or expected_count <= 0:
        return None

    if not failed_ordinals or not isinstance(failed_ordinals, list):
        return None

    if any(type(ordinal) is not int for ordinal in failed_ordinals):
        return None

    if len(failed_ordinals) != len(set(failed_ordinals)):
        return None

    if any(ordinal < 0 or ordinal >= expected_count for ordinal in failed_ordinals):
        return None

    blocks = find_table_blocks(page_text)
    if len(blocks) != expected_count:
        # Identity assumption: ordinal N in the caller's region enumeration
        # (born_digital's y0-sorted table_regions) names the Nth markdown table
        # block that find_table_blocks parses out of the assembled text. Count
        # equality is the first check tying the two enumerations together — a
        # divergence (a region emitted without pipes, prose that parses as a
        # table) normally breaks the count and lands here (fail closed).
        return None

    if region_identities is not None:
        # GH-375: count equality cannot see a permutation. When the caller
        # captured per-region fingerprints, require a 1:1 match against the
        # parsed blocks; a swap of two different tables fails closed.
        if (
            not isinstance(region_identities, list)
            or len(region_identities) != expected_count
            or any(type(item) is not str for item in region_identities)
            or any(
                table_grid_identity(block.grid) != ident
                for block, ident in zip(blocks, region_identities, strict=True)
            )
        ):
            return None

    lines = page_text.splitlines(keepends=True)

    first_failed_ordinal = min(failed_ordinals)
    for ordinal in sorted(failed_ordinals, reverse=True):
        block = blocks[ordinal]
        start_line = block.start
        end_line = block.end

        replacement = marker_line
        if ordinal == first_failed_ordinal and png_ref:
            replacement = f"{marker_line}\n\n{png_ref}"

        lines[start_line : end_line + 1] = [f"{replacement}\n"]

    result = "".join(lines).rstrip() + "\n"
    return result
