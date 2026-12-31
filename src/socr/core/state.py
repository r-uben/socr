"""Central document state blackboard for the OCR pipeline.

DocumentState is the single mutable data structure that accumulates results
as a document flows through pipeline stages (born-digital detection, primary
engine, fallback engines, reconciliation, figure extraction).

Design principles:
  - DUMB DATA: no pipeline logic, no audit rules, no engine calls.
  - The orchestrator calls an engine, gets an EngineResult, then merges it
    via ``state.apply_result(result)``.
  - All attempts are stored per page for reconciliation / voting.
  - ``best_output`` is auto-selected naively (first passing attempt); the
    reconciler will override it later.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from socr.core.born_digital import DocumentAssessment
from socr.core.document import DocumentHandle
from socr.core.native_numeric_defects import has_unresolved_native_numeric_defect
from socr.core.native_paragraphs import NativeVocabulary, native_vocabulary
from socr.core.result import DocumentStatus, EngineResult, FailureMode, PageOutput


def canonical_native_text(text: str | None, identities: list[str]) -> tuple[str | None, list[str]]:
    """#688: the native candidate's table labels, canonicalised.

    Returns the text to use and the region identities that go with it. Regions
    already cross this boundary during extraction, so for a current assessment
    this is a no-op; it stays as the backstop for a page whose text reaches
    ingestion by another door.

    The identities are the reason this cannot simply rewrite the text.
    ``_verify_regions`` hashes each region during extraction, and D3's regional
    splice matches those hashes against the page's parsed blocks 1:1 -- rewrite
    one side only and every region fails to match, so the floor drops a healthy
    sibling table and ships the whole-page marker. So: rebuild the identities
    through a PROVEN mapping (same block count, and the recorded identities are
    exactly this text's blocks, in order), or leave the text alone. Never
    rewrite one side, never bypass the match.

    Imported lazily so ``socr.core.state`` keeps no import-time dependency on
    the table package (which pulls PyMuPDF through ``socr.tables.locate``).
    """
    if not text:
        return text, identities
    from socr.tables.label_canonical import canonicalize_table_labels
    from socr.tables.reconcile import find_table_blocks, table_grid_identity

    canonical = canonicalize_table_labels(text)[0]
    if canonical == text or not identities:
        return canonical, identities
    before = [table_grid_identity(b.grid) for b in find_table_blocks(text)]
    after = [table_grid_identity(b.grid) for b in find_table_blocks(canonical)]
    if before != list(identities) or len(after) != len(before):
        logger.debug("native label canonicalisation abstains: region identities are unmappable")
        return text, identities
    return canonical, after


logger = logging.getLogger(__name__)


def layer_is_admissible_evidence(ps) -> bool:
    """#1156: may this page's own text layer be used as EVIDENCE about a reading?

    Principle 1 of the round-2 rule, one layer deeper than the corroboration it first
    closed. On a page whose text layer is an EARLIER OCR run, that layer is not the
    document's characters: it may not pass a reading, corroborate one, credential one, or
    convict one. Round 3 (Argon 2.1/2.4) found both directions still live in the
    table-judge chain -- a credential minted over a VISUAL rejection on the layer's
    geometry, and a correct ``-350`` withheld because the layer had dropped the minus.

    Takes the UNION (``prior_ocr_layer_suspect``, scan-failed included): "unknown" is not
    a reason to trust the words either. Unresolved native numeric defects and failed
    numeric scans likewise make the layer inadmissible. Refusing evidence is never destructive -- the
    consumer behaves exactly as it does on a page with NO text layer, which is the state
    every one of them already handles, so each abstains into a path it already has.

    This is the shared predicate, not a per-call-site check: the sources that consult it
    are listed in ``docs/log/2026-10-17_1156-part-a.md``, so a new consumer has one place
    to look. They are pinned by BEHAVIOUR, in
    ``tests/test_gh1156_evidence_guards.py`` -- an earlier enumerating test counted this
    function's name in the module source, which is grep rather than behaviour and let a
    guard that crashed the whole table ladder pass (round 4). The readers the log lists as
    NOT gated are tracked in GitHub issue #1205.
    """
    return not (
        getattr(ps, "prior_ocr_layer_suspect", False) or has_unresolved_native_numeric_defect(ps)
    )


@dataclass
class PageState:
    """Per-page processing state (1-indexed)."""

    page_num: int
    #: #881: why MuPDF could not load this page; empty for every loadable page.
    #: A non-empty value means the page was never read and ships as a FAILED
    #: ``UNREADABLE_INPUT`` page -- it must never be routed, rendered or judged.
    load_error: str = ""
    #: #1100: no text layer and no ink. Set each run by the blank-page gate; a
    #: SUCCESS page with ``engine="blank"`` is the durable signal on resume.
    is_blank: bool = False
    #: GH-995: the page loop halted (PARTIAL_SAVE_VLM_TIMEOUT) before reaching this page.
    #: Set by ``_phase_agentic``; the page ships demoted and non-terminal so a re-run
    #: reprocesses it. Not persisted: a resumed page is, by definition, one that ran.
    not_processed_after_halt: bool = False
    is_born_digital: bool = False
    native_text: str | None = None
    #: #688: the extractor's bytes before label canonicalisation. Provenance
    #: only -- nothing routes, ships or verifies from it; ``native_text`` is
    #: the candidate. Kept so the raw reading of the text layer stays
    #: recoverable when the two differ.
    native_text_raw: str | None = None
    needs_ocr_enhancement: bool = False  # native layer has a known deficiency
    #: #1267: see ``PageAssessment.refused_for_spacing_alone``. Runtime only: the check that reads
    #: it does not run again on a restored page.
    refused_for_spacing_alone: bool = False
    #: #1270 class 3: see ``PageAssessment.layer_refused_for_shape_alone``. Runtime only: the
    #: verdict that reads it is DERIVED on a fresh run and PUBLISHED (and kept) on a resume.
    layer_refused_for_shape_alone: bool = False
    has_tables: bool = False  # page contains table-like structures
    has_figures: bool = False  # page contains embedded raster images
    has_equations: bool = False  # page contains math/equations
    #: #140: the font-metadata signal alone (`_detect_math_fonts`), a strict
    #: subset of `has_equations`. See `PageAssessment.has_math_font_typesetting`
    #: in born_digital.py -- this is the flag the #140 audit gates on.
    has_math_font_typesetting: bool = False
    has_corrupt_math: bool = False  # native equation glyphs are positively font-corrupted
    has_unmapped_math_glyphs: bool = False  # PUA glyphs in native layer -> silent math-glyph loss
    #: #1270 class 1: see ``PageAssessment.private_use_bullets_only``. Persisted (sparse) with the flag.
    private_use_bullets_only: bool = False
    #: #136: text layer shows COSMETIC encoding corruption (lost spaces, fused
    #: words) in the flag band. Content is trustworthy; the mark exists so the page
    #: is never *silently* relied on. Digit corruption never sets this — that class
    #: is routed to OCR at detection.
    has_encoding_hygiene_suspect: bool = False
    #: #217: the page's symbol font shipped no ToUnicode map and at least one
    #: glyph it draws has no verified recovery, so those characters are still
    #: whatever the extractor produced. Unlike the cosmetic class above this one
    #: CAN be a digit or an operator -- an unrecovered minus is a sign flip -- so
    #: the page must never be silently trusted.
    has_unrecovered_symbol_glyphs: bool = False
    #: #913: minus signs still extracted as the digit "2" after #217's repair, and
    #: whether that scan failed (unknown, treated as a hit). See
    #: ``glyph_recovery.count_minus_as_digit_hits``.
    minus_as_digit_hits: int = 0
    minus_as_digit_scan_failed: bool = False
    native_numeric_defects: list[dict] = field(default_factory=list)
    native_numeric_defect_scan_failed: bool = False
    #: #1185: the page's text layer, read on every page (``PageAssessment.own_layer_text``).
    #: The reference a model reading's numbers are compared with; in memory only.
    own_layer_text: str = ""
    #: #1218: table-row numbers the layer prints; see
    #: ``PageAssessment.own_layer_drop_reference``. Empty = not checked. In memory only.
    own_layer_drop_reference: str = ""
    #: #1294: words the layer owes a shipped page, and its chart/image words; see
    #: ``PageAssessment.own_layer_word_reference``. Empty = not checked. In memory only.
    own_layer_word_reference: str = ""
    own_layer_figure_words: str = ""
    #: #1510: short labels inside the page's chart and image boxes (``CPI``, ``M2``),
    #: owed when no figure picture ships. Empty = not checked. In memory only.
    own_layer_figure_short_tokens: str = ""
    #: TeX ligature split fragments (``e``:``ective``); in memory only.
    own_layer_split_fragments: str = ""
    #: #1306: the glyphs the page paints, from ``PageAssessment.painted_layer_text``; ``None`` =
    #: not read. The evidence that a footnote wrapper in the layer is hidden text. In memory.
    painted_layer_text: str | None = None
    #: #990: control characters before a digit in the native text; see ``PageAssessment``.
    control_byte_digit_hits: int = 0
    control_byte_scan_failed: bool = False
    #: #961: invisible text over a page-sized raster (scan with baked-in OCR), and whether
    #: that scan failed (unknown, treated as a hit). See ``BornDigitalDetector``.
    invisible_text_over_raster: bool = False
    invisible_text_scan_failed: bool = False
    #: #1156: the page's text layer is a PRIOR OCR reading, not the document's own text, so
    #: nothing native on it is trustworthy evidence. Kept separate from
    #: ``invisible_text_over_raster`` on purpose: that flag alone grants #1027 the right to
    #: DELETE the native text, and suspicion must never grant deletion rights.
    prior_ocr_layer_suspect: bool = False
    #: #1156: the drawing-order route's own verdict and whether it failed (unknown, which
    #: feeds suspicion). Kept beside #961's pair so each route stays separately visible.
    prior_ocr_layer: bool = False
    prior_ocr_layer_scan_failed: bool = False
    #: #1203: the page's own text layer when ``native_text`` is empty because an early
    #: born-digital rejection fired. Retained unshipped, for the sidecar only.
    prior_ocr_layer_text: str = ""
    #: #1156 Part B, THE SEAM for #1208: a second, independent reader's agreement with
    #: the retained layer, as ``tables.prior_ocr_mask.independently_confirmed_positions``
    #: reads it. Nothing writes it yet, so every number of a masked layer is withheld.
    #: A writer must also persist it to the sidecar and restore it on resume, or a
    #: re-finalisation from the sidecar masks what the live run unmasked.
    reading_agreement: dict = field(default_factory=dict)
    #: #1156 Part B: whether the run saw a table on this page, answered once by
    #: ``manifest.page_saw_an_unplaced_table`` and then reused, so later events cannot
    #: flip the page's ending between two finalisations of the same run.
    prior_ocr_table_seen: bool | None = None
    #: #1203 round 1 (owner ruling 2026-10-18): the model's table, kept UNSHIPPED when the
    #: ruling withheld it because nothing could witness it. The ruling's own words: "the
    #: model's table stays in the sidecar, so a later second reader can release it by
    #: re-finalizing, with no new OCR" -- and the sidecar otherwise keeps only an attempt
    #: SUMMARY (engine, accepted, reason), never the attempt's text, so without this the
    #: withheld reading was gone for good. Same shape as ``prior_ocr_layer_text``: written
    #: only where it exists, never read as evidence, never shipped.
    withheld_table_text: str = ""
    #: #1218 merge gate: the page's ``numbers_dropped_from_reading`` audit events as its
    #: sidecar recorded them, restored on resume. Assembly holds a recomputed list to these
    #: (``core.verdict.resolve_dropped``) so a failed reassessment cannot erase the
    #: original list of a page whose restored verdict still carries the FAIL clause.
    persisted_numbers_dropped_events: list[dict] = field(default_factory=list)
    #: #1294: the page's ``words_missing_from_page`` audit events and its ``text_layer_words``
    #: record as its sidecar recorded them, restored on resume. The words reference lives in
    #: memory only, so a resumed run whose page analysis cannot rebuild it must keep these
    #: rather than write an empty list or drop the record.
    persisted_words_missing_events: list[dict] = field(default_factory=list)
    persisted_text_layer_words: dict | None = None
    #: #1306: what the damaged-layer guard did to this page's shipped text, set at the
    #: finalisation seam (``manifest._apply_damaged_layer_guard``) and read there by the verdict
    #: clause and by the audit events. Runtime only: a resumed page takes its mark from the
    #: published verdict and its events from the replayed sidecar events, so a field that is
    #: empty in a new process loses nothing.
    #: ``{"U+0003": 2}``: the control bytes replaced by U+FFFD, by code point.
    control_bytes_replaced: dict[str, int] = field(default_factory=dict)
    #: One ``StrippedFootnote.to_dict()`` per hidden footnote wrapper removed, and the words
    #: those wrappers held (excused from the words check's reference, which holds them too).
    hidden_footnotes_stripped: list[dict] = field(default_factory=list)
    hidden_footnote_words: str = ""
    #: #960: the non-zero garbled-math signal counts and whether that scan failed (unknown,
    #: treated as a hit). See ``born_digital.GarbledMathSignals``.
    garbled_math_signals: dict[str, int] = field(default_factory=dict)
    garbled_math_scan_failed: bool = False
    #: Runtime-only: True if any PDF formula geometry scan (overbars/fractions/Greek) raised.
    formula_scan_failed: bool = False
    #: Runtime-only: native text stripped of perpendicular margin stamps & download footers.
    native_tail_text: str = ""
    #: #1503: vector strikethrough hits, interleaved two-column prose switches, and whether
    #: that scan failed (unknown, treated as a hit). See ``core/native_prose_layout.py``.
    native_strikethrough_hits: int = 0
    native_interleaved_columns: int = 0
    native_prose_layout_scan_failed: bool = False
    #: GH-64: this page fell to native (``has_tables`` False, no lane reuse
    #: across data rows) but the restored pre-PP-6 heuristic
    #: (``_detect_columnar_numbers``) still recognises the borderless
    #: label|value shape ``has_numeric_columns`` structurally cannot reach
    #: (one numeric lane per row, gate requires >= 3). Audit-only, reports
    #: never demotes -- see ``PageAssessment.possible_table_structure_not_reconstructed``.
    possible_table_structure_not_reconstructed: bool = False
    #: GH-994: caption plus table structure on a page detection found no table on; see
    #: ``PageAssessment.table_not_reconstructed``. Recomputed each run, not replayed.
    table_not_reconstructed: bool = False
    #: #1053: a figure crop on this page holds no native word, so its words are unread. Set by
    #: the chart-asset lane each run; not replayed (a WARNING page is never resumed as terminal).
    figure_words_unread: bool = False
    #: #1050: ink-vs-layer coverage on a trusted-native page. ``passed`` /
    #: ``flagged`` / ``unknown``. Runtime; a WARNING page is never resumed as
    #: terminal SUCCESS.
    text_coverage_verdict: str = ""
    #: #1378: ``text_coverage.CoveragePage.ink_fully_accounted`` -- no raster, no drawing, and no
    #: glyph-sized ink outside the layer. Stricter than ``passed``; absent means not shown.
    text_ink_fully_accounted: bool = False
    #: #1381: ``CoveragePage.hidden_layer_ink_accounted`` -- every glyph-sized ink component of a
    #: scan lies under a character box of its invisible layer. Absent means not shown.
    text_hidden_layer_ink_accounted: bool = False
    #: #1381: a slice of the page's own layer was appended to the shipped text after the reading
    #: (the equation sidecar block). Such a text is not an independent reading of the page.
    layer_text_spliced: bool = False
    #: A nonempty native slice was actually included in a post-reading splice.
    native_text_spliced: bool = False
    text_ink_unread: bool = False
    text_coverage_unknown: bool = False
    #: #165: sparse, span-level coverage evidence from whichever recovery lane
    #: actually ran on this page, recorded AFTER the splice so it describes what
    #: went into the body rather than what a model returned. Read only by
    #: ``socr.math.accounting.unresolved_math_detail``; ``None`` means "no lane
    #: recorded coverage", which is UNKNOWN and therefore unresolved -- never
    #: "nothing was damaged" (that is ``has_unmapped_math_glyphs``).
    math_recovery_evidence: dict | None = None
    #: #140: sparse, region-level coverage evidence from whichever equation
    #: lane (P4-R region lane or the legacy detect/recover-clean-equations
    #: seam) actually attempted this page's math-font typesetting, recorded
    #: after the lane's own attach/reject verdicts. Read only by
    #: ``socr.math.accounting.math_font_unrecovered_detail``; ``None`` means
    #: "no lane recorded coverage" -- unresolved, not "no math-font damage"
    #: (that is ``has_math_font_typesetting and not has_corrupt_math``).
    equation_region_evidence: dict | None = None
    attempts: list[PageOutput] = field(default_factory=list)  # all engine attempts
    best_output: PageOutput | None = None  # selected/reconciled best
    #: #1145: the ``PageVerdict`` this page's ORIGINAL run wrote to its sidecar, set only
    #: by the resume reader. When present the seam uses it instead of recomputing: two
    #: clause inputs do not survive a resume (``PageOutput.table_label_unverified`` is not
    #: serialized; slice 3's escalation predicate reads ``attempts``, which resume rebuilds
    #: as the single frozen winner), so a recomputed verdict would silently drop them.
    #: Typed ``Any`` to keep this module free of a ``core.verdict`` import.
    published_verdict: Any = None
    #: #1183: the pass trace (a tuple of ``core.pass_trace.TraceEntry``) this page's ORIGINAL
    #: run wrote to its sidecar, set only by the resume reader, ``None`` when the sidecar
    #: carries none. A terminal resumed page REPLAYS it unchanged: its checks do not run again.
    published_checks: Any = None
    #: #1251: every page-judge call made for this page, in the order they happened (dicts of
    #: ``judge.judge.judge_call_record``). Appended by the judge itself, possibly from the deadline
    #: worker's thread; a resumed page holds the list its original run wrote. Written to
    #: ``pages/NNNNN.judge-calls`` by the sidecar writer and NOT part of the run fingerprint.
    judge_calls: list[dict] = field(default_factory=list)
    #: #1251: set when the sidecar named a judge-calls file that could not be restored (missing,
    #: altered, unreadable): ``{"reason": ..., "ref": <the sidecar's reference>}``. The file and
    #: the reference are then KEPT by the writer with a flag, never deleted: an unreadable history
    #: is not the history of an unjudged page.
    judge_calls_unrestored: dict | None = None
    #: #1251: the note a sidecar's ``judge_calls`` reference carried about an earlier unreadable
    #: history (``prior_unavailable``), carried forward so a later flush does not drop it.
    judge_calls_prior_unavailable: dict | None = None
    #: #1346: the kept judge-timeout candidate a resume re-judges was a paid reading taken after
    #: a witness dispute (its sidecar says so). Set by ``_load_rejudge_candidate``, read by
    #: ``_rejudge_kept_candidate`` so the re-judged output carries the flag its first run had.
    rejudge_candidate_after_dispute: bool = False
    #: GH-271: the corrupt-equation lane (default on) produced a region hybrid
    #: that must ship even though it remains WARNING/audit_passed=False (syntax
    #: is not a mathematical-fidelity oracle). Read only by final winner selection.
    corrupt_math_hybrid: PageOutput | None = None
    judge_rejected: bool = False  # VLM judge rejected the best output
    #: GH-225: how many image references on this page had no provenance in
    #: the source document and were removed. Non-zero demotes the DOCUMENT
    #: to AUDIT_FAILED; the page itself keeps its cleaned text and ships.
    fabricated_image_refs: int = 0
    #: GH-195: this page had >=1 text-strategy table grid rejected because a
    #: lane boundary split a native numeric token. The word-geometry rebuild
    #: is lossless, so the page keeps its text — but it is demoted to WARNING
    #: and the document to AUDIT_FAILED, because the issue requires the
    #: rejection to surface at page and document status, not only in a log.
    text_grid_rejected: bool = False
    #: GH-418 step 1: one record per word the word-geometry rowizer dropped
    #: further than the snap radius from every column lane, on a table that
    #: shipped. No cell is changed by this -- the word was already gone
    #: before this ticket; the record is the visibility. Carried from
    #: ``PageAssessment.orphan_word_drops`` (``apply_born_digital``); empty on
    #: a page with no drops, or where no table shipped from the rowizer.
    orphan_word_drops: list[dict] = field(default_factory=list)
    #: #263: rotated page whose native layer is confetti (one glyph run per
    #: extracted line). Set once in ``apply_born_digital`` from the assessment
    #: flag of the same name, never re-derived. Read by
    #: ``manifest._winning_page_output``, which ships a failure marker instead
    #: of the fragments -- unreadable fragments under a SUCCESS are exactly the
    #: silent loss the cardinal rule forbids.
    native_rotated_text_shredded: bool = False
    #: #1144: GH-147 A2 refused this page's native table lane because its
    #: dominant text direction is ROTATED. Set once in ``apply_born_digital``
    #: from the assessment flag of the same name, never re-derived (the
    #: ``text_is_rotated and has_tables`` conjunction fires on rotated SCANS
    #: too, where the refusal branch never ran -- see the note at
    #: ``orchestrator.py:2125``). Read by ``manifest.table_floor_text_for_source``,
    #: which refuses prose recovery on such a page: its ``get_text()`` order is
    #: not the page's reading order, so the "prose" comes back as confetti
    #: ("content despite / genuine / grid / sentence a / as rotated"), measured
    #: on GH-147's own fixture. ``native_rotated_text_shredded`` does NOT cover
    #: this shape -- it is False on that page.
    native_table_lane_refused_rotated: bool = False
    #: #1144 round 4: the page's /Rotate value. ``native_words`` are in
    #: UNROTATED coordinates and ``detected_table_bboxes`` in rotated ones, so on
    #: a non-zero rotation the prose floor's box rule compares two different
    #: spaces and matches nothing -- a /Rotate 90 page shipped its Yes/No grid as
    #: prose (Fable, PR #1158 round 4; 31 of 808 corpus floors are /Rotate 90, 15
    #: with a box). Read by ``manifest.table_floor_text_for_source``, which
    #: refuses the recovery rather than transforming coordinates: refusing is the
    #: safe default, and the transform is #1159's improvement to make.
    page_rotation: int = 0
    native_table_structure_failed: bool = False  # native table text lost its grid
    #: Backward-compatible aggregate of GH-226 raw emission, GH-190 raw
    #: content, and GH-151 parsed grid-shape defects. Deliberately a SEPARATE
    #: field from ``native_table_structure_failed`` above: ``_score_per_page``
    #: clears that flag on a passing heuristic score (orchestrator.py), which
    #: would silently erase this verdict if they were the same field. Set once
    #: in ``apply_born_digital``, never re-derived downstream.
    native_table_structure_defective: bool = False
    #: GH-226 exact raw-emission defect code, kept separate from the aggregate
    #: above so it remains exact emission provenance.
    native_table_emission_defect: str = ""
    # GH-303: the GH-190 empty-body term, carried separately so the audit can name
    # it instead of reporting it as GH-151's `grid_shape`.
    native_table_content_defect: str = ""
    #: GH-200: header-attribution HARD verdict (destroyed header band) found
    #: in the native markdown at extraction time. Same treatment as
    #: ``native_table_structure_defective`` immediately above: a SEPARATE
    #: field, set once in ``apply_born_digital``, never re-derived
    #: downstream, deliberately absent from ``needs_repair`` (see that
    #: property's docstring -- forcing repair under --native-only is barred).
    native_table_header_unattributed: bool = False
    native_table_unverifiable: bool = False  # TR-3: per-region verifier flagged hard-fail
    #: #1253 B3: the refusal reason on which this page's refused native grid was handed to the
    #: model ladder (empty = no retry ran). Read by ``d3_floor_kept_model_output``: on such a
    #: page a model reading that is not ACCEPTED never ships over the fail-closed floor.
    native_table_model_retry: str = ""
    #: GH-371: zero-based ordinals of native table regions whose per-region
    #: verifier hard-failed.  Empty when no failed region identity is available.
    native_table_unverifiable_ordinals: list[int] = field(default_factory=list)
    #: GH-371: number of native table regions examined by the per-region verifier.
    native_table_region_count: int = 0
    #: GH-375: per-ordinal ``table_grid_identity`` of the y0-sorted native
    #: regions. Empty when identity was not captured. A mismatch against
    #: ``find_table_blocks`` fails the regional splice closed.
    native_table_region_identities: list[str] = field(default_factory=list)
    #: GH-520: the DETECTION-level table count and bboxes, from
    #: ``find_tables()`` before any reconstruction ran. Unlike
    #: ``native_table_region_count`` above -- which the GFM parser produces and
    #: which therefore agrees with whatever that parser managed -- these two can
    #: contradict it, which is the only reason the structure-class floor is
    #: allowed to splice regionally again. Persisted and restored, so a resumed
    #: page reaches the same verdict as the run that measured it.
    detected_table_count: int = 0
    detected_table_bboxes: list[tuple[float, float, float, float]] = field(default_factory=list)
    #: TICKET-A1b (#634): raw ``page.get_text("words")`` tuples, populated once
    #: at extraction time alongside ``detected_table_bboxes`` above so S1
    #: selection can call ``row_corroboration.corroborate_rows`` before the
    #: structure-class floor discards a candidate sight-unseen. Deliberately
    #: RUNTIME-ONLY: the sidecar/manifest payload is built field-by-field (not
    #: ``asdict``), so this is never persisted and never restored on resume --
    #: a resumed page's fallback simply has no native-words evidence to
    #: consult, which only ever makes the fallback abstain, never mis-fire.
    native_words: list[tuple] = field(default_factory=list)
    #: Chart-masked, upright-projected copy of ``native_words`` used ONLY by
    #: ``table_truncated`` term (b) so chart ticks and 90-degree landscape
    #: columns do not count as missing table rows while ``native_words`` keeps
    #: its unrotated page-space coordinates for every other consumer.
    #: ``None`` when not populated (synthetic unit-test ``PageState``), in which
    #: case ``_truncated_grid_reading_ids`` falls back to ``native_words``.
    table_truncation_words: list[tuple] | None = None
    #: #1266 merge gate: ``page.get_text("words")`` for a born-digital page the lane
    #: heuristic flags as table-bearing but with no complete detector box. Read ONLY by
    #: ``manifest.boxless_failed_table_text``; kept apart from ``native_words`` so no other
    #: consumer's input changes. RUNTIME-ONLY like ``native_words``: never persisted.
    boxless_table_words: list[tuple] = field(default_factory=list)
    #: #1266 round 5: the floor body this page's last FRESH finalize certified (its shipped
    #: text), so the saved-body pass can tell its own bytes from altered ones. RUNTIME-ONLY.
    certified_floor_text: str = ""
    #: #1266 round 6-8: ``(base, bodies)``: every body a socr post-selection writer
    #: (``_preserve_chart_regions``, ``_describe_and_embed_figures``, ``_describe_crop_refs``)
    #: produced from a certified floor body, in order, and the certified body they started
    #: from. All of them count, because assemble's crash handlers fall back to an earlier
    #: writer's output. A later fresh finalize (the sidecar flush) overwrites
    #: ``certified_floor_text`` with the recomputed floor, so the writers' results live apart
    #: and count only while their base still equals that floor. RUNTIME-ONLY.
    floor_writer_chain: tuple[str, tuple[str, ...]] = ("", ())
    #: #1074: the page's paragraphs from its geometry, matched to the shipped lines at
    #: emit time (``native_paragraphs.reflow_native_prose``). RUNTIME-ONLY like
    #: ``native_words``: analyze runs on every run, resume included, and a replay that
    #: has none reads text that is already reflowed.
    native_paragraphs: tuple = ()
    #: #652 P2a: the live run's ``manifest._table_bbox_sane`` verdict for this
    #: page, evaluated once while ``native_words`` above still exists. Unlike
    #: those words this IS persisted in the sidecar and restored on resume,
    #: because a resumed page re-runs selection over restored bboxes with no
    #: words: without the recorded verdict the sanity check has no evidence and
    #: fails closed, floor-stamping a page the live run spliced. ``None`` means
    #: "never evaluated" (no bbox on the page, or an older sidecar), which is
    #: doubt, not sanity -- see ``_table_bbox_sane``.
    table_bbox_sane: bool | None = None
    scanned_table_evidence_failed: bool = False  # GH-90: source-evidence gate rejected table
    #: #658: the gate rejected the table because NOTHING READ THE PIXELS (no
    #: classical OCR backend, a crashed reader, an unrenderable page), not
    #: because a witness contradicted it. A sibling of the flag above rather
    #: than a value on it: the floor applies identically either way, and only
    #: the failure mode the floor stamps differs. Persisted in the page sidecar
    #: so a resumed run reports the same reason instead of silently falling
    #: back to "hallucination".
    scanned_table_no_witness: bool = False
    #: #1203: the scanned floor above was applied by ``_withhold_unconfirmed_table``
    #: because nothing confirmed this page's table's CELLS -- not because a witness
    #: refused them and not because no witness ran. Qualifies the flag above the same
    #: way ``scanned_table_no_witness`` does, and like it is DERIVED on resume from the
    #: persisted winning ``failure_mode`` rather than given a sidecar key of its own.
    scanned_table_withheld_unconfirmed: bool = False
    #: #1270: the scanned floor above was applied because the source-evidence witness could
    #: not EXAMINE this page's table (``FailureMode.TABLE_UNVERIFIED_WITNESS``). Recorded
    #: cause only, never control flow; DERIVED on resume like its two siblings.
    scanned_table_witness_unverifiable: bool = False
    #: What this page has actually SPENT, as a recorded fact rather than a
    #: derivation (cold review rounds 4-5). Every site that journals an
    #: ``EngineResult`` for this page adds to it: each ladder rung ``route_page``
    #: tried, the GH-96 escalation call INCLUDING its rejected branch (which pays
    #: for the call and then returns without appending a candidate), and the
    #: post-route crop re-judge.
    #:
    #: It cannot be recomputed from ``attempts``: that list never held the
    #: refused escalation candidate, and resume rebuilds it as the single frozen
    #: winner -- so a derivation lost the spend of every rung the ladder paid for
    #: and refused, and lost it again on every later sidecar rewrite.
    #:
    #: ``None`` means "unknown", exactly as ``DocumentState.total_cost`` uses it:
    #: one unmetered call makes the page total unknowable, and an unknown
    #: subtotal must never be treated as zero spend.
    page_cost_usd: float | None = 0.0
    d3_floor_png_ref: str = ""  # TR-3: image ref string for the D3 floor PNG (empty if not saved)
    #: #1048: set when the page shipped a rejected scanned-table candidate marked because no
    #: rung verified it: ``"disputed"`` or ``"unverified"``. The in-text marks follow THIS
    #: (persisted in the sidecar), not only the candidate's own fields, so a later replacement
    #: of the incumbent that carries neither field cannot ship unmarked. Cleared only by a
    #: re-judge that passes the source-evidence check.
    unchecked_table_kind: str = ""
    #: #1048: the disputed values the mark names (``", "``-joined); "" for ``"unverified"``.
    unchecked_table_values: str = ""
    #: #1125: the same tokens as a list so the mark can count without splitting
    #: ``unchecked_table_values`` on ``", "``. Empty when unverified or unknown.
    unchecked_table_value_list: list[str] = field(default_factory=list)
    #: #263: image ref for the shredded-rotated-page floor. Deliberately NOT
    #: ``d3_floor_png_ref``: that field means "the table region was routed to
    #: the image lane", and a consumer must be able to tell the two floors
    #: apart.
    rotated_shred_png_ref: str = ""
    #: #1027: image ref for the invisible-OCR-layer floor. Not persisted to the sidecar:
    #: that floor ships ``audit_passed=False``, so a resume never restores the page.
    invisible_scan_png_ref: str = ""
    #: #1156: the rendered page image the "earlier OCR, not re-read" marker links to.
    #: A key of its own rather than #1027's: that one also gates the scanned-figure
    #: caption lane, which keys on ``invisible_text_over_raster`` and must not start
    #: firing on this family.
    prior_ocr_page_png_ref: str = ""
    #: #1030: image ref for a scanned page whose text layer carries a figure caption. The page
    #: ships its own text PLUS this image (the figure box cannot be isolated on a scan, so the
    #: asset is the whole page). Persisted to the sidecar; ``scanned_figure_render_failed`` is not
    #: (a failed page is WARNING and is re-processed on resume).
    scanned_figure_png_ref: str = ""
    scanned_figure_render_failed: bool = False
    #: #1187: the crops of figures this page NAMES in its shipped body and does not show.
    #: One ref per region ``FigureExtractor`` located. Persisted to the sidecar, like
    #: ``scanned_figure_png_ref``, so a resumed page ships the same picture the first run did
    #: instead of silently degrading to a bare caption.
    unshipped_figure_refs: list[str] = field(default_factory=list)
    #: #1187: the caption lines that named them, for the alt text and (when nothing was
    #: located) for the verdict clause. Persisted for the same reason.
    unshipped_figure_captions: list[str] = field(default_factory=list)
    #: #1187: the figures this page NAMES and does not show whole. A page with these ships a
    #: mark, never a silent short caption. Persisted: the clause is the page's published
    #: verdict. Round 2: this is set on EVERY outcome the lane acts on, including the one that
    #: ships crops -- a crop is a picture, not a reading, and a caption count cannot establish
    #: how many figures a page carries (Argon P0-1).
    unshipped_figure_unlocated: list[str] = field(default_factory=list)
    #: #1187 round 2: WHICH outcome, so the page's mark says what actually happened to its
    #: figure rather than one hard-coded sentence. Persisted alongside the three lists.
    unshipped_figure_kind: str = ""
    #: #1027: the per-rung summary a skipped (resumed) page's sidecar carried. A skipped page
    #: ran no rung this run, so re-flushing must keep the original record instead of
    #: replacing it with the single restored winner.
    attempts_summary_restored: list | None = None
    chart_asset_render_failed: bool = False  # PP-7: chart-lane PNG render failed
    #: GH-318: chart ELIGIBILITY detection raised and the page fell through to
    #: the non-chart route. Distinct from ``chart_asset_render_failed`` above,
    #: which means the page WAS a chart and its PNG failed to render; here the
    #: pipeline never learned whether the page is a chart at all, so the routing
    #: decision is unresolved rather than wrong. Deliberately absent from
    #: ``needs_repair`` (below): a detector crash must not force the chart lane
    #: or a repair pass — it is honoured downstream at the document buckets.
    chart_asset_detection_failed: bool = False
    #: #1155: this page's body came from the chart floor, which has already
    #: accounted for EVERY chart region on it -- a crop (or a named reason why
    #: there is none) and one canonical mark each. ``_preserve_chart_regions``
    #: must therefore skip it: that pass places crops by matching anchor text,
    #: and the chart floor withholds the in-chart words those anchors are built
    #: from, so it cannot place them and injects an "Unresolved chart placement"
    #: banner plus a ``chart_region=FAIL`` mark that contradicts the per-region
    #: marks already on the page (#1155 PR 1 review, Argon 3).
    chart_floor_body: bool = False
    #: #1155: the chart floor's rendered crop references for this page, cached so
    #: the renderer runs ONCE. Selection runs again on a re-finalize and on a
    #: resume, and even when a ``saved_text`` override is about to discard its
    #: result, so without this the same crops were re-rendered each time.
    chart_floor_pictures: dict | None = None
    #: #1155: every clause record the chart floor wrote for this page -- one per chart
    #: region, plus a page-scoped ``native_coverage`` record when text of the page did
    #: not ship -- in the clause dict shape ``core.verdict.VerdictClause`` reads. Set
    #: only when a chart body actually replaced the page's bare marker. The verdict seam
    #: derives the page's clauses from THESE, and the page's own mark lines are rendered
    #: from the same records: a rendered line is not a record, and the first version of
    #: this lane marked every region on the page while its sidecar verdict carried none
    #: of them (#1155 PR 1 re-review, Astra and Argon both; the page-scoped lines had the
    #: same gap, found in round 3 review).
    chart_floor_clauses: tuple | None = None
    #: #1269: TRANSIENT, never persisted. What the last ``chart_floor_replacement``
    #: probe found on this page (``outcome`` plus counts), overwritten at every probe
    #: exit. It is NOT a claim that the chart floor decided the page: the probe also
    #: runs eagerly for pages that take another branch (table evidence, rotation,
    #: ordinary splice, refusals).
    chart_floor_probe: dict | None = None
    #: #1269: TRANSIENT, never persisted. True when the LAST selection without a saved
    #: body replaced this page's bare marker with a chart body. ``chart_floor_body``
    #: (#1155) is set once and never cleared, so it cannot say what the last selection
    #: did; the saved-body check on ``chart_floor_abstention`` reads this field instead.
    chart_floor_body_this_selection: bool = False
    #: #1269: PERSISTED. Set only where the chart floor actually declined a box-less,
    #: table-free page and it kept its bare whole-page marker: the probe's record (or
    #: ``probe_not_run`` / ``empty_body``; ``page_rotated`` on a /Rotate page, with the
    #: probe's own outcome kept as ``probe_outcome``). It travels with the sidecar
    #: because it explains bytes that carry no other trace of why no chart body shipped.
    chart_floor_abstention: dict | None = None
    #: GH-189: at least one detected chart region on this mixed chart+table page
    #: could not be rendered to a crop, so the chart ships as a visible marker and
    #: nothing else. Deliberately distinct from ``chart_asset_render_failed``
    #: above, which is the PAGE-level chart lane's whole-page PNG: here the page
    #: is not a chart, it CONTAINS one among tables and prose.
    chart_region_render_failed: bool = False
    #: GH-189: at least one detected chart region's crop is referenced from the
    #: page body, but its position relative to the surrounding text and tables
    #: could not be established from the source anchors, so it ships in a
    #: labelled unresolved-placement block. The content is preserved; the claim
    #: "in source order" is not made for it.
    chart_region_placement_unresolved: bool = False
    #: GH-189: the chart-region INVENTORY could not be built for this page (the
    #: detector or the PDF open raised), so the page's chart preservation was
    #: never checked at all. Deliberately its own flag: reusing the
    #: placement-unresolved flag above would report "the crop is preserved but
    #: unplaced" for a page from which no crop was ever retained.
    chart_region_inventory_failed: bool = False
    #: GH-674: this page had a detected equation region in scope for
    #: ``_attach_equation_latex_sidecars`` but never got a ``PageOutput``, so
    #: the region's crop PNG was left on disk with no sidecar attached
    #: (``equation_sidecar_skipped_no_page_output``, GH-157/#664). That event
    #: is audited but has no consumer on its own; this flag is what demotes
    #: the document so the run cannot ship a clean SUCCESS over an orphaned
    #: crop. Mirrors the three ``chart_region_*`` flags immediately above.
    equation_sidecar_skipped: bool = False
    #: #635 Stage 0: how many EMPTY markdown grids on this page were proven to
    #: be derivations of one of its charts and withheld from the published body.
    #: A count, not a flag, because the page note and the CLI line both report
    #: how many. Deliberately NOT part of ``needs_repair`` or any status guard:
    #: withholding a grid that carried no value removes no reading, so the page
    #: is not less complete than it was -- it is less misleading.
    chart_table_skeletons_suppressed: int = 0
    #: #635 Stage 1: how many of this page's chart regions had their counts
    #: READ off the source vector geometry and published as a real table. A
    #: count, like the line above, because the page note and the CLI both
    #: report how many. Deliberately NOT part of ``needs_repair`` or any status
    #: guard: a derivation adds a reading the page did not have, so a page with
    #: none is exactly as complete as it was before this lane existed.
    chart_derivations: int = 0
    #: #734 Stage B: how many FILLED markdown grids on this page were bound to
    #: one of its chart regions and compared, cell by cell, against the counts
    #: read from the page's own vector geometry. A count, like the two above,
    #: because the page note and the CLI both report how many.
    chart_grids_reconciled: int = 0
    #: #734 Stage B: how many cells of those grids CONTRADICTED geometry and had
    #: their value withheld from the published body. Unlike the two counters
    #: above this one IS a content loss -- a number the page carried no longer
    #: ships -- so it demotes the page's STATUS (never ``audit_passed``, which
    #: is the winner-SELECTION flag: flipping it discards the page's text, the
    #: #252 defect). Zero on every page where the two readings agreed or where
    #: geometry had no opinion.
    chart_grid_cells_contradicted: int = 0
    #: S1/MAJOR-7(b): persisted answer to ``structure_class_grid_winner(p) is
    #: not None`` from the run that produced the terminal sidecar, restored by
    #: ``_restore_terminal_page_state`` on resume. Needed because resume
    #: collapses ``p.attempts`` down to the single frozen winner, so a resumed
    #: run's own attempt list can no longer prove a non-native rung authored a
    #: grid on the ORIGINAL pass -- without this flag,
    #: ``_reaches_structure_class_branch``'s early-return mirror sees a clean
    #: non-native ``audit_passed`` winner and (correctly, by its own logic)
    #: treats it as an ordinary passing page, silently dropping it from
    #: ``structure_class_model_pages`` on the second run even though the same
    #: input produced it on the first.
    structure_class_model_kept_on_resume: bool = False
    #: P6 cold review round 2: the ``PageDisposition`` the run that produced the
    #: terminal sidecar published for this page, as its serialized dict, restored
    #: by ``_restore_terminal_page_state``. Same problem shape as the flag above --
    #: resume collapses ``p.attempts`` to the single frozen winner, so a resumed
    #: re-flush recomputes a DIFFERENT disposition for the same page (an accepted
    #: winner demoted by the ladder guard comes back as ``UNACCEPTED_OUTPUT_KEPT``
    #: rather than the ``ACCEPTED_OUTPUT`` run 1 recorded) and the sidecar bytes
    #: move on a run that reprocessed nothing.
    #:
    #: Read only when building the page's published disposition. Nothing in the
    #: resume GATE consults it, and no bucket is derived from it, so it cannot
    #: change which pages are skipped or how a document is scored.
    resumed_disposition: dict | None = None
    #: P4-R (cold review round 1, finding 5): the equation-region lane wanted to
    #: read this page and could not, because no available provider served the
    #: clean-equation model. That is TRANSIENT external state, not configuration,
    #: so the run fingerprint does not describe it -- and a page whose only
    #: defect is "the model was not up" would otherwise be written terminal
    #: SUCCESS and restored forever, leaving a default-on lane permanently inert
    #: on that page. Persisted in the page sidecar and read by
    #: ``_load_terminal_page``, which refuses to skip such a page so the next run
    #: with a provider actually reads it. Deliberately NOT a status demotion: the
    #: page's shipped bytes, status and audit verdict are exactly what they are
    #: with the lane switched off, per the no-provider parity requirement.
    equation_lane_retry_pending: bool = False
    #: GH-851: the page needed table escalation and did not get it (its own call
    #: timed out, or it was withheld behind a still-outstanding call). In-run only:
    #: it feeds the root-index latch so the DOCUMENT gate does not skip a document
    #: holding an unescalated table; the page itself is already not resumable via
    #: ``table_ladder_incomplete`` / the UNVERIFIED disposition.
    table_escalation_retry_pending: bool = False
    #: GH-353 TICKET-B1: the table judge ladder's page-level disposition
    #: (``FailureMode.TABLE_REJECTED`` / ``TABLE_UNVERIFIED`` / ``None``).
    #: This is the durable, pre-guard signal C3's manifest guard
    #: (``_apply_ladder_disposition_guard``) reads to demote a page AFTER
    #: winner selection, and C2's ``_table_ladder_terminal`` reads for
    #: document aggregation. Set once, in the agentic loop, by the gate;
    #: never derived from ``best_output`` (mutating a shipped attempt's
    #: ``audit_passed``/``failure_mode`` in place would make assemble
    #: discard the page's text -- the #252 round-1 rule).
    table_ladder_disposition: FailureMode | None = None
    #: ``--retry-failed-pages``: the page failed its first pass and was run once more.
    #: Holds the first attempt (status, failure mode, engine, ending, its audit event
    #: kinds) and the ladder order of the retry; ``None`` for a page not retried.
    page_retry: dict | None = None
    #: GH-359 (cubic P1): True when at least one emitted table on this page
    #: reached assemble with NO ladder terminal of its own. The disposition
    #: above is a page-level reduction, so a page holding one REJECTED table
    #: keeps ``TABLE_REJECTED`` even when a SECOND table was never witnessed.
    #: D1b's resume exception skips a REJECTED page on the grounds that "both
    #: rungs looked and said no" -- true of the rejected table, false of the
    #: unwitnessed one. This flag withholds that exception so the page is
    #: reprocessed and the unwitnessed table finally gets a look.
    table_ladder_incomplete: bool = False
    #: GH-367: per-table_id record of the last binding-contradiction
    #: adjudication on this page (``{"status": "lifted"|"held", ...}``).
    #: Restored from the sidecar so a resumed run does not silently
    #: re-clamp a table whose contradictions were already disproved.
    binding_adjudication: dict = field(default_factory=dict)
    #: Default-on per-cell native binding outcomes by ``table_id`` (see
    #: ``tables.native_cell_check`` and ``native_cell_check_*`` audit events).
    native_cell_binding: dict = field(default_factory=dict)
    #: #1267: per-``table_id`` outcome of the focused row-binding check
    #: (``tables.row_binding_check``), BOUND tables included; restored from the sidecar.
    row_binding: dict = field(default_factory=dict)
    #: #1267: 0-based indices of the page's tables whose row labels were PROVEN not to bind;
    #: those tables are WITHHELD (owner ruling 2026-11-05). Persisted.
    row_binding_contradicted_tables: list = field(default_factory=list)
    #: #1267: how many markdown tables the checked text held (the ordinals above index them).
    row_binding_table_count: int = 0
    #: #1267: tables whose row binding the text layer could not settle (the mark says so, and
    #: does not claim a contradiction). Persisted.
    row_binding_unverifiable_tables: list = field(default_factory=list)
    #: #1267 merge gate: the page is unverified ONLY because of the row-binding check, so the
    #: unverified mark goes on ``row_binding_unverifiable_tables`` alone, not on bound siblings.
    #: Persisted.
    row_binding_mark_only: bool = False
    #: #1282: ``table_id`` -> the cells restored from the text layer on this page, handed to
    #: ``_run_row_binding_check`` so the table's ``row_binding`` record (persisted) carries them.
    #: Transient: not persisted here; the committed repairs persist in ``row_binding[...]["repairs"]``
    #: and the sidecar's ``audit_events``, which a resumed page replays.
    point_repairs: dict = field(default_factory=dict)
    #: #1282: the ``table_point_repaired`` events of those repairs, buffered until the page's final
    #: output is settled (``_commit_point_repairs``).  Transient.
    point_repair_events: list = field(default_factory=list)
    #: P1 retry latch: transient external state absent from the run fingerprint.
    #: Set when at least one table on this page reached an UNVERIFIED terminal
    #: caused by an unavailable table judge rung (transport failure, missing
    #: binary, or unexpected exception), so resume re-judges the page when the
    #: rung returns rather than restoring a terminal caused by a temporary outage.
    table_judge_retry_pending: bool = False
    #: Which rung KINDS ("ollama", "gemini") were unavailable when that latch
    #: was set. Cold review round 3: a bare bit let a healthy rung 1 stand in
    #: for a rung 2 that was still down, so resume reopened the document and
    #: re-ran the whole ladder every time. Empty means "not recorded" -- a
    #: sidecar written before this field existed -- and the gate then falls
    #: back to asking about any rung.
    table_judge_retry_rungs: list[str] = field(default_factory=list)
    #: VI-B1: wall-clock seconds for this page's agentic loop.
    #: Exclusive keys: route, extract, tables, ladder, adjudication, figures,
    #: equations, flush. ``total`` is the independent page wall, not the sum
    #: of those keys — unattributed time is ``total - sum(exclusive)``. Nested
    #: children (extract under route for OCR; ladder and adjudication under
    #: tables) are subtracted from the parent. Measurement only: never
    #: consulted by resume, fingerprint, or winner selection. Empty when the
    #: page was never timed (old sidecar, or a flush that did not run the
    #: page loop).
    timings_s: dict[str, float] = field(default_factory=dict)

    def is_structure_class(self) -> bool:
        """C2: pages whose native branch may never author a GRID.

        Backed by ``has_tables`` -- the field ``apply_born_digital`` sets from
        detected table structures -- so the orchestrator's OCR-bypass routing
        (``_page_has_tables``) and the manifest's winner selection
        (``_winning_page_output``) read the same source and cannot diverge on
        what counts as structure-class.

        Equations are deliberately OUT of scope (BLOCKING 1 on #269): the S1
        case (i)/(iii) branch only accepts a GFM table as a "grid was
        authored" signal (``_grid_authored_attempt`` requires
        ``find_table_blocks``), so routing an equation page through the same
        branch cannot select anything a ``$...$``-reading model attempt
        produces -- it either ships an accepted hallucination or falls
        through to case (iii) and demotes a page that shipped a free native
        SUCCESS before S1 to WARNING, flipping the document to
        AUDIT_FAILED for no gain. Equations get the model-rung guarantee and
        grid-authorship rule once a non-GFM acceptance path exists to
        actually select between a native and model equation reading; until
        then this stays tables-only.
        """
        return bool(self.has_tables)

    @property
    def needs_repair(self) -> bool:
        """Whether this page still needs (re)processing.

        Born-digital pages with trusted native text never need repair.
        Born-digital pages with a known native-layer deficiency, or table pages
        that require structured OCR, need repair until a passing non-native
        attempt exists.
        If OCR has been attempted and failed, native_text serves as fallback
        (needs_repair returns False to avoid infinite repair loops) — UNLESS
        an audit explicitly rejected the output: a judge rejection or failed
        native table-structure gate means the existing reading is semantically
        wrong, so the page must get a real repair pass instead of silently
        reverting to flat native text.
        The explicit corrupt-math hybrid is handled but remains unverified: its
        crop-backed region candidate must not trigger a generic whole-page repair
        that can degrade surrounding native prose.
        The repair loop still terminates: the router excludes tried engines,
        so an audit-rejected page runs out of candidates and is skipped.
        """
        if self.corrupt_math_hybrid is not None:
            return False
        if self.is_born_digital and self.native_text:
            # GH-151 TICKET-B1: native_table_structure_defective is
            # DELIBERATELY absent from this condition. Adding it would force
            # a repair pass even under --native-only, which is settled as
            # forbidden (docs/plans/gh151-structural-gate/TICKETS.md
            # TICKET-B1). The flag is honoured downstream instead, at
            # ``_score_per_page`` and the manifest/ship surfaces.
            if (
                self.needs_ocr_enhancement
                or self.native_table_structure_failed
                or self.chart_asset_render_failed  # PP-7: render failure treated as deficient
            ):
                # Prefer enhancement for pages with deficient native text, but
                # if it has been attempted and none passed, fall back to native.
                if self.best_output and self.best_output.audit_passed:
                    return False  # OCR succeeded
                if (
                    self.judge_rejected
                    or self.native_table_structure_failed
                    or self.chart_asset_render_failed
                ):
                    return True  # audit rejection demands a real repair pass
                non_native_attempts = [
                    a for a in self.attempts if not (a.engine or "").startswith("native")
                ]
                if non_native_attempts:
                    return False  # OCR tried but failed; native text is fallback
                return True  # No OCR attempted yet; request it
            return False
        return not self.best_output or not self.best_output.audit_passed

    @property
    def best_attempt(self) -> PageOutput | None:
        """The most usable attempt when no passing ``best_output`` exists.

        Audit-passing attempts win (most recent first); otherwise the attempt
        with the most text. Returns None when no attempt carries any text.
        """
        with_text = [a for a in self.attempts if a.text and a.text.strip()]
        if not with_text:
            return None
        passing = [a for a in with_text if a.audit_passed]
        if passing:
            return passing[-1]
        return max(with_text, key=lambda a: len(a.text))


def add_page_cost(ps, cost: float | None) -> None:
    """Charge *cost* to a page's recorded spend (``None`` absorbing both ways).

    Rounds 4-6. Page spend is a RECORDED FACT, never derived: ``attempts`` never
    held a refused escalation candidate, and resume collapses it to the single
    frozen winner. ``None`` means unknown, exactly as ``total_cost`` uses it --
    an unmetered call makes the page total unknowable, and unknown never decays
    back to a number.

    Fails OPEN, loudly. The only caller that can raise here holds a page object
    without the field, and letting that propagate would abort a lane inside its
    own fail-open guard and silently keep the incumbent text. Under-recorded
    spend is a warning; lost content is not recoverable.
    """
    if ps is None:
        return
    try:
        if cost is None or getattr(ps, "page_cost_usd", 0.0) is None:
            ps.page_cost_usd = None
            return
        ps.page_cost_usd = (getattr(ps, "page_cost_usd", 0.0) or 0.0) + cost
    except Exception as exc:
        logger.warning("page spend not recorded (%s); the page total is understated", exc)


@dataclass
class DocumentState:
    """Central blackboard for the OCR pipeline.

    Constructed from a ``DocumentHandle``; pre-populates one ``PageState``
    per page.  Engine results are merged via ``apply_result``.
    """

    handle: DocumentHandle
    #: #1155: where chart crops are written for this document, as the processing
    #: loop computed it (``_doc_and_figures_dir``). Carried rather than re-derived:
    #: the structure-class FLOOR renders a crop when it replaces a whole-page
    #: marker, and a second derivation of the same path is how two code paths come
    #: to disagree about where a file went. ``None`` on paths that never set it, in
    #: which case the floor keeps the page's prose and says the picture is missing
    #: rather than rendering somewhere unexpected.
    figures_dir: object | None = None
    status: DocumentStatus = DocumentStatus.PENDING
    pages: dict[int, PageState] = field(default_factory=dict)
    #: #1074: the document's own witnesses for line-end hyphen splits, built once from the
    #: analyze-time native text. Runtime-only; ``None`` means no reflow (replay).
    native_vocabulary: NativeVocabulary | None = None
    whole_doc_attempts: list[PageOutput] = field(
        default_factory=list
    )  # page_num=0 from CLI engines
    #: PRIVATE. Cold review round 7: rounds 5-6 tried to hold the
    #: "journal and record page spend in one call" contract with an AST guard,
    #: and the review defeated it four ways -- an alias then ``append``, a
    #: ``list(...) + [...]`` reassignment, a ``getattr`` hop, and a subclass
    #: method that simply took the exempt name. A pattern-matcher cannot win
    #: that game, so the contract is enforced by ENCAPSULATION instead: the
    #: journal is private, ``engine_runs`` below is a read-only view, and every
    #: one of those shapes now raises where it is written.
    #: ``init=False``: the journal is not a constructor or ``dataclasses.replace``
    #: input either (cold review round 7) -- a fresh list installed that way
    #: would carry runs no page was charged for. Reflective writes
    #: (``object.__setattr__``, ``__dict__``) are Python, not a contract this
    #: class can close, and are out of scope.
    _engine_runs: list[EngineResult] = field(
        init=False, default_factory=list, repr=False
    )  # all EngineResult objects for telemetry
    events: list = field(default_factory=list)  # AuditEvent stream for the run audit log
    # Agentic routing ladder snapshot (B3) — populated by _phase_agentic, None otherwise.
    # Each entry: {provider_id, model, backend, cost_per_page_usd, tier}.
    agentic_ladder: list[dict] = field(default_factory=list)
    # #1183: whether an equation-reading lane (the region lane, or the legacy detect + recover-clean
    # pair) could attach a reading on this run. Set with the ladder; read only by the pass trace.
    equation_lane_enabled: bool = False
    # Judge model used for agentic routing (B3) — "" when heuristic judge was used.
    agentic_judge_model: str = ""
    # PP-2 cascade halt: non-empty when the page loop stopped early because the
    # backend went unresponsive (e.g. "PARTIAL_SAVE_VLM_TIMEOUT"). Set by
    # _phase_agentic, read by _phase_assemble to propagate into EngineResult.error.
    pp2_halt_reason: str = ""
    # GH-1001: the previous run in this output dir left ``halt_retry_pending`` on the
    # root index entry. Read once at the start of THIS run; never cached across runs.
    prior_halt_pending: bool = False
    # GH-993: readable-table counts (``TableCounts.to_dict()``) derived at assemble from
    # the finalized page outputs; ``None`` until then, and left ``None`` when they could
    # not be derived (metadata then omits the block: "not recorded", never zero).
    table_counts: dict | None = None
    #: Agentic Gemini OCR rollup (``summarize_gemini_attempts``); omitted when unset.
    gemini_run_stats: dict | None = None
    #: Set once when the Gemini quota/spending-cap circuit opens mid-run.
    paid_disabled: dict | None = None
    #: 1-indexed page numbers restored from terminal sidecars on this run (PP-5).
    resumed_pages: set[int] = field(default_factory=set)

    def __post_init__(self) -> None:
        for i in range(1, self.handle.page_count + 1):
            if i not in self.pages:
                self.pages[i] = PageState(page_num=i)

    # ------------------------------------------------------------------
    # Mutation helpers
    # ------------------------------------------------------------------

    @property
    def engine_runs(self) -> tuple[EngineResult, ...]:
        """The run journal, read-only.

        A tuple rather than the list itself, and a property with NO setter, so
        ``append`` / ``extend`` / ``insert`` raise, ``+=`` and plain assignment
        raise, and a ``getattr`` hop or a local alias inherits the same tuple --
        every bypass the round-6 review found now fails at the line that writes
        it. Readers only ever iterate, index or count, all of which a tuple does.
        """
        return tuple(self._engine_runs)

    def record_engine_run(
        self, result: EngineResult, page_nums: Sequence[int] | None = None
    ) -> None:
        """Journal an engine run AND charge its cost to the pages it ran on.

        Cold review round 6 closed the CLASS, not the instance. Rounds 4-5 made
        per-page spend a recorded fact and wired the sites that existed; the
        corrupt-math recovery lane still journaled a page run with an UNKNOWN
        cost and recorded nothing, so the page kept the default known zero and a
        resumed run read unmetered spend as no spend. That is what a two-call
        contract buys you: the obvious way to add a lane is the wrong way.

        So this is the ONE place the private journal is appended to. Round 7 made
        that structural rather than advisory: ``engine_runs`` is a read-only view,
        so there is no other way in, and a small scoped guard
        (``tests/test_p35_cold_review_round7.py``) keeps the private name from
        being reached for outside this class.

        ``page_nums`` names the pages the run is charged to. Omitted, it is taken
        from the result's own page outputs. An EMPTY sequence means "already
        recorded" -- the resume path, which restores the page's persisted fact
        verbatim and must not add to it.
        """
        self._engine_runs.append(result)
        charged = page_nums
        if charged is None:
            charged = [p.page_num for p in (result.pages or []) if getattr(p, "page_num", 0)]
        for num in dict.fromkeys(charged):
            add_page_cost(self.pages.get(num), result.cost)

    def apply_result(self, result: EngineResult) -> None:
        """Merge an engine's output into the blackboard."""
        self.record_engine_run(result)
        for page_out in result.pages:
            if page_out.page_num == 0:
                self.whole_doc_attempts.append(page_out)
            else:
                page_state = self.pages.get(page_out.page_num)
                if page_state:
                    page_state.attempts.append(page_out)
                    # A passing attempt is promoted when there is no best yet
                    # OR the current best has since FAILED audit (scoring
                    # demotes in place). Without the second clause, a failed
                    # round-1 repair pinned best_output forever and every
                    # later PASSING repair attempt was silently discarded.
                    #
                    # GH-34: also require non-empty text (same predicate used
                    # by PageState.best_attempt). An empty-but-audit_passed
                    # repair must never overwrite or become best_output.
                    if (
                        page_out.audit_passed
                        and page_out.text
                        and page_out.text.strip()
                        and (not page_state.best_output or not page_state.best_output.audit_passed)
                    ):
                        page_state.best_output = page_out

    def apply_born_digital(self, assessment: DocumentAssessment) -> None:
        """Apply born-digital detection results.

        Propagates the full content-type vector (has_tables, has_figures,
        has_equations) onto PageState so downstream routing gates can read
        directly from PageState without re-consulting _last_assessment.
        """
        self.native_vocabulary = native_vocabulary(
            [pa.native_text for pa in assessment.pages if pa.is_born_digital and pa.native_text]
        )
        for pa in assessment.pages:
            if pa.page_num in self.pages:
                ps = self.pages[pa.page_num]
                ps.native_paragraphs = tuple(getattr(pa, "native_paragraphs", ()) or ())
                ps.load_error = getattr(pa, "load_error", "") or ""
                ps.is_born_digital = pa.is_born_digital
                ps.refused_for_spacing_alone = getattr(pa, "refused_for_spacing_alone", False)
                ps.layer_refused_for_shape_alone = getattr(
                    pa, "layer_refused_for_shape_alone", False
                )
                ps.has_tables = pa.has_tables
                ps.has_figures = pa.has_figures
                ps.has_equations = pa.has_equations
                ps.has_math_font_typesetting = getattr(pa, "has_math_font_typesetting", False)
                ps.has_corrupt_math = pa.has_corrupt_math
                ps.has_unmapped_math_glyphs = getattr(pa, "has_unmapped_math_glyphs", False)
                ps.private_use_bullets_only = getattr(pa, "private_use_bullets_only", False)
                ps.has_encoding_hygiene_suspect = getattr(pa, "has_encoding_hygiene_suspect", False)
                ps.has_unrecovered_symbol_glyphs = getattr(
                    pa, "has_unrecovered_symbol_glyphs", False
                )
                ps.minus_as_digit_hits = getattr(pa, "minus_as_digit_hits", 0)
                ps.minus_as_digit_scan_failed = getattr(pa, "minus_as_digit_scan_failed", False)
                ps.native_numeric_defects = list(getattr(pa, "native_numeric_defects", ()) or ())
                ps.native_numeric_defect_scan_failed = getattr(
                    pa, "native_numeric_defect_scan_failed", False
                )
                ps.control_byte_digit_hits = getattr(pa, "control_byte_digit_hits", 0)
                ps.control_byte_scan_failed = getattr(pa, "control_byte_scan_failed", False)
                ps.invisible_text_over_raster = getattr(pa, "invisible_text_over_raster", False)
                ps.invisible_text_scan_failed = getattr(pa, "invisible_text_scan_failed", False)
                ps.prior_ocr_layer = getattr(pa, "prior_ocr_layer", False)
                ps.prior_ocr_layer_scan_failed = getattr(pa, "prior_ocr_layer_scan_failed", False)
                # #1203: the layer of a page an early return left with no native text.
                ps.prior_ocr_layer_text = getattr(pa, "prior_ocr_layer_text", "") or ""
                ps.own_layer_text = getattr(pa, "own_layer_text", "") or ""
                ps.own_layer_drop_reference = getattr(pa, "own_layer_drop_reference", "") or ""
                ps.own_layer_word_reference = getattr(pa, "own_layer_word_reference", "") or ""
                ps.own_layer_figure_words = getattr(pa, "own_layer_figure_words", "") or ""
                ps.own_layer_figure_short_tokens = (
                    getattr(pa, "own_layer_figure_short_tokens", "") or ""
                )
                ps.own_layer_split_fragments = getattr(pa, "own_layer_split_fragments", "") or ""
                ps.painted_layer_text = getattr(pa, "painted_layer_text", None)
                # #1156: a failed scan is "unknown", which is not trust. #1027 keeps its own,
                # narrower key (``invisible_text_over_raster``) and is not widened here.
                # BOTH detection routes feed suspicion: #961's render-mode route catches
                # layers this one cannot (and vice versa), and each is pinned by its own test.
                ps.prior_ocr_layer_suspect = (
                    ps.invisible_text_over_raster
                    or ps.invisible_text_scan_failed
                    or ps.prior_ocr_layer
                    or ps.prior_ocr_layer_scan_failed
                )
                ps.garbled_math_signals = dict(getattr(pa, "garbled_math_signals", None) or {})
                ps.garbled_math_scan_failed = getattr(pa, "garbled_math_scan_failed", False)
                ps.native_strikethrough_hits = int(getattr(pa, "native_strikethrough_hits", 0) or 0)
                ps.native_interleaved_columns = int(
                    getattr(pa, "native_interleaved_columns", 0) or 0
                )
                ps.native_prose_layout_scan_failed = bool(
                    getattr(pa, "native_prose_layout_scan_failed", False)
                )
                ps.possible_table_structure_not_reconstructed = getattr(
                    pa, "possible_table_structure_not_reconstructed", False
                )
                ps.table_not_reconstructed = getattr(pa, "table_not_reconstructed", False)
                if pa.is_born_digital:
                    # #688 round 2: the native reading is a CANDIDATE -- it is
                    # what ``manifest._winning_page_output`` ships when no
                    # engine output wins, and what D3's regional floor splices
                    # around. Canonicalise its table labels here, at ingestion,
                    # before any evidence, region identity or digest is built
                    # from it, so the fallback lane cannot ship rows the binder
                    # reads differently -- and so a fallback page's terminal
                    # bytes are the ones ``_load_terminal_page`` accepts on
                    # resume. The extractor's own bytes stay in
                    # ``native_text_raw``.
                    _identities = list(getattr(pa, "native_table_region_identities", []) or [])
                    ps.native_text_raw = pa.native_text
                    ps.native_text, _identities = canonical_native_text(pa.native_text, _identities)
                    ps.needs_ocr_enhancement = pa.needs_ocr_enhancement
                    # Propagate the backward-compatible native-table aggregate
                    # (raw emission, raw content, and parsed shape defects).
                    # Deliberately NOT added to needs_repair (state.py `needs_repair`
                    # property) so it can never force OCR under --native-only —
                    # that ruling is settled, see docs/plans/gh151-structural-gate/
                    # TICKETS.md TICKET-B1.
                    ps.native_table_structure_defective = getattr(
                        pa, "native_table_structure_defective", False
                    )
                    # Preserve the exact GH-226 raw-emission provenance
                    # separately; content and shape defects do not populate it.
                    ps.native_table_emission_defect = str(
                        getattr(pa, "native_table_emission_defect", "") or ""
                    )
                    # GH-303: same treatment for the GH-190 content term.
                    ps.native_table_content_defect = str(
                        getattr(pa, "native_table_content_defect", "") or ""
                    )
                    # GH-200: propagate the header-attribution defect flag.
                    # Same non-repair-forcing treatment as the line above.
                    ps.native_table_header_unattributed = getattr(
                        pa, "native_table_header_unattributed", False
                    )
                    # TR-3: propagate per-region verifier hard-fail flag so the
                    # D3 selection in _winning_page_output can route to the floor.
                    if getattr(pa, "has_unverifiable_table_region", False):
                        ps.native_table_unverifiable = True
                    # GH-371: preserve failed-region identity for the regional
                    # D3 splice and its sidecar resume path.
                    ps.native_table_unverifiable_ordinals = list(
                        getattr(pa, "native_table_unverifiable_ordinals", []) or []
                    )
                    ps.native_table_region_count = getattr(pa, "native_table_region_count", 0)
                    # #688: these travel WITH the text they were computed
                    # from -- see ``canonical_native_text``.
                    ps.native_table_region_identities = _identities
                    # GH-520: the independent signal, carried alongside the
                    # parser-derived one it exists to contradict.
                    ps.detected_table_count = getattr(pa, "detected_table_count", 0)
                    ps.detected_table_bboxes = [
                        tuple(b) for b in (getattr(pa, "detected_table_bboxes", []) or [])
                    ]
                    # GH-195: carry the text-strategy grid rejection onto the page
                    # so it can reach page status and document status.
                    if getattr(pa, "text_grid_rejections", None):
                        ps.text_grid_rejected = True
                    # GH-418 step 1: carry the orphan-word drop records onto the
                    # page so they reach the sidecar and the document-level count.
                    ps.orphan_word_drops = list(getattr(pa, "orphan_word_drops", []) or [])
                    # #263: carry the rotated-shredded verdict so the ship
                    # surface can refuse the confetti.
                    ps.native_rotated_text_shredded = getattr(
                        pa, "native_rotated_text_shredded", False
                    )
                    # #1144: carry GH-147's rotation refusal for the same
                    # reason -- the prose floor must refuse a page whose
                    # reading order is not the page's.
                    ps.native_table_lane_refused_rotated = bool(
                        getattr(pa, "native_table_lane_refused", False)
                    )
                    ps.page_rotation = int(getattr(pa, "page_rotation", 0) or 0)

    # ------------------------------------------------------------------
    # Read-only derived properties
    # ------------------------------------------------------------------

    @property
    def text(self) -> str:
        """Assemble current best document text.

        If only whole-doc attempts exist (CLI engines), return the last one.
        Otherwise, stitch per-page best outputs, preferring native text for
        born-digital pages.
        """
        has_per_page = any(p.best_output for p in self.pages.values())
        has_native = any(p.is_born_digital and p.native_text for p in self.pages.values())

        # If only whole-doc attempts exist (CLI engines) and at least one
        # passed audit, use the best passing attempt.
        if not has_per_page and self.whole_doc_attempts:
            passing = [w for w in self.whole_doc_attempts if w.audit_passed]
            if passing:
                return passing[-1].text
            # All whole-doc attempts failed audit. If we have born-digital
            # native text, prefer that over truncated/failed OCR.
            if has_native:
                return self._assemble_native_text()
            # Last resort: return the latest whole-doc attempt even if failed
            return self.whole_doc_attempts[-1].text

        texts: list[str] = []
        for i in range(1, self.handle.page_count + 1):
            p = self.pages[i]
            if p.corrupt_math_hybrid is not None:
                texts.append(p.corrupt_math_hybrid.text)
            elif p.best_output and p.best_output.audit_passed:
                # Prefer passing enhanced output where the native layer is known
                # deficient; otherwise native text below is authoritative.
                texts.append(p.best_output.text)
            elif p.is_born_digital and p.native_text:
                texts.append(p.native_text)
            elif p.best_output:
                texts.append(p.best_output.text)
            elif p.best_attempt:
                # A rejected-but-substantial attempt (e.g. judge-cleared
                # best_output) beats silently dropping the page.
                texts.append(p.best_attempt.text)
        return "\n\n---\n\n".join(texts)

    def _assemble_native_text(self) -> str:
        """Assemble document text from born-digital native text per page."""
        texts: list[str] = []
        for i in range(1, self.handle.page_count + 1):
            p = self.pages[i]
            if p.native_text:
                texts.append(p.native_text)
        return "\n\n---\n\n".join(texts)

    @property
    def pages_needing_repair(self) -> list[int]:
        """Page numbers (sorted) that still need (re)processing."""
        return [i for i, p in sorted(self.pages.items()) if p.needs_repair]

    @property
    def total_cost(self) -> float | None:
        """Sum known spend, or ``None`` when any executed run is unmetered."""
        costs = [run.cost for run in self.engine_runs]
        if any(cost is None for cost in costs):
            return None
        return sum(cost for cost in costs if cost is not None)

    @property
    def engines_used(self) -> list[str]:
        """Ordered unique list of engine names used so far."""
        return list(dict.fromkeys(r.engine for r in self.engine_runs))
