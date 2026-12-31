"""OCR result data structures for socr.

Canonical engine contract: all engines return EngineResult with structured
PageOutput list. CLI engines produce a single PageOutput (page_num=0) with
the full document text. HTTP engines produce per-page PageOutputs.
"""

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ocr_output_contract import Status

# Shared sentinel for the lost-content contract between _phase_assemble
# (which composes EngineResult.error) and the CLI (which exits non-zero when
# content was erased). A shared constant, not a magic string in two modules.
LOST_CONTENT_NOTE = "produced no usable output"


class DocumentStatus(str, Enum):
    """Status of document-level OCR processing."""

    PENDING = "pending"
    SUCCESS = "success"
    AUDIT_FAILED = "audit_failed"
    ERROR = "error"
    SKIPPED = "skipped"


class PageStatus(str, Enum):
    """Status of per-page OCR."""

    PENDING = "pending"
    SUCCESS = "success"
    WARNING = "warning"
    ERROR = "error"
    SKIPPED = "skipped"


class FailureMode(str, Enum):
    """Why an engine result or page failed.

    Used by downstream repair routing to decide what fallback strategy to use.
    """

    NONE = "none"
    TIMEOUT = "timeout"
    CLI_ERROR = "cli_error"
    EMPTY_OUTPUT = "empty_output"
    #: The provider answered the call but the answer held no text (Gemini: HTTP 200,
    #: empty candidate). A failed call, not a reading of a blank page:
    #: ``_run_engine_on_pages`` repeats it once and counts it.
    EMPTY_RESPONSE = "empty_response"
    API_ERROR = "api_error"
    MODEL_UNAVAILABLE = "model_unavailable"
    AUDIT_FAILED = "audit_failed"
    HALLUCINATION = "hallucination"
    #: #1270 (B4): a table-evidence witness (a second reader of the page pixels) read the
    #: page and its numbers disagree with the model's table. It says a second reader
    #: disagreed and NOTHING about which reader is wrong: on the measured corpus the
    #: witness is a classical OCR engine that misreads dense tables, so the old label
    #: ``HALLUCINATION`` published a verdict against the model that socr never reached
    #: (85 of 90 such pages in run 51270eb5 were this case). The ENDING is unchanged
    #: (ERROR, ``audit_passed`` False, the scanned-table floor): every control-flow site
    #: that read ``HALLUCINATION`` as "a witness refused this table" reads
    #: ``WITNESS_REJECT_MODES`` instead. Only the recorded cause differs.
    WITNESS_DISAGREES = "witness_disagrees"
    #: #1270 (B4): the witness could not EXAMINE the table (``verifiable`` False: no
    #: parseable table region, an HTML table it cannot read, a crop it could not
    #: localize). Nothing was contradicted and nothing was confirmed. Same family as
    #: ``TABLE_UNVERIFIED`` (could-not-check), kept a separate member because
    #: ``TABLE_UNVERIFIED`` is the table-judge ladder's terminal and drives its own
    #: retry/bucket logic; this one is the source-evidence gate's. Same ending.
    TABLE_UNVERIFIED_WITNESS = "table_unverified_witness"
    REFUSAL = "refusal"
    RECITATION = "recitation"  # Gemini copyright/recitation filter blocked verbatim output
    GARBAGE = "garbage"
    LOW_WORD_COUNT = "low_word_count"
    TRUNCATED = "truncated"
    NATIVE_TABLE_STRUCTURE_FAILED = "native_table_structure_failed"
    #: GH-226: the selected page text still contains table syntax that cannot
    #: be represented faithfully as GFM, or its raw delimiter disagrees with
    #: an otherwise rectangular grid. This is assigned only at final winner
    #: validation, after repair/routing has finished.
    TABLE_EMISSION_INVALID = "table_emission_invalid"
    #: #259: the model DID produce a page, but no ladder rung was accepted
    #: and the page carries a native-table-distrust flag. The model output
    #: stays the winner (native cannot arbitrate a grid it could not parse);
    #: this mode is what says the page ships flagged rather than clean.
    MODEL_OUTPUT_FLAGGED = "model_output_flagged"
    #: #263: the page's dominant text direction is rotated and its native layer
    #: came back as one glyph run per line. The fragments are not a reading of
    #: the page, so the page ships a failure marker plus an image ref instead.
    NATIVE_TEXT_SHREDDED = "native_text_shredded"
    #: #913/#990: a sign or symbol in the native text layer is unreliable: a minus sign
    #: encoded as the digit "2", or a control character directly before a number (or the
    #: scan for either could not run), so a negative value reads as a different or
    #: positive one. The page's text is retained and shipped WARNING, never clean SUCCESS.
    NATIVE_MINUS_AS_DIGIT = "native_minus_as_digit"
    #: #961: a scan whose invisible baked-in OCR text layer is what ships (the page is
    #: image-dominant with render-mode-3 text), or the scan for that failed. The text is
    #: retained and shipped WARNING, never clean SUCCESS.
    NATIVE_INVISIBLE_TEXT_SCAN = "native_invisible_text_scan"
    #: #1027: a scan whose native text is an invisible baked-in OCR layer (known garbage:
    #: one letter per line, stray axis ticks) and whose model ladder ran but accepted no
    #: reading. Neither the rejected model reading nor the layer ships; the page ships the
    #: fail-closed floor (marker + page image). WARNING, ``audit_passed`` False so a resume
    #: re-OCRs it, and the document cannot be SUCCESS.
    INVISIBLE_SCAN_UNREAD = "invisible_scan_unread"
    #: #960: the native text layer garbled the page's mathematics (private-use glyphs,
    #: math-alphanumeric codepoints, letters of a script the corpus is not written in, or a
    #: math font the region lane does not list), or the scan for that failed, and no OCR read
    #: replaced it. The text is retained and shipped WARNING, never clean SUCCESS.
    NATIVE_GARBLED_MATH = "native_garbled_math"
    #: #1503: the native text layer has interleaved two-column prose emission or vector
    #: strikethrough redlines (or the scan for those failed), and no OCR read replaced it.
    #: The text is retained and shipped WARNING, never clean SUCCESS.
    NATIVE_PROSE_LAYOUT_CORRUPT = "native_prose_layout_corrupt"
    #: #1513: the native text layer has vector strikethrough redlines
    #: (``native_strikethrough_hits > 0``) and a model reading won without encoding
    #: strikethrough markup (``~~...~~``, ``<del>``, ``<s>``, ``[strike``).
    #: The model reading is preserved and shipped WARNING, never clean SUCCESS.
    REDLINE_UNVERIFIED = "redline_unverified"
    NATIVE_NUMERIC_DEFECT = "native_numeric_defect"
    #: #1004: the native text layer is known bad (``needs_ocr_enhancement``), the model read
    #: of the page was never judged because the page judge TIMED OUT on it, so native ships.
    #: A timeout is a missing verdict, not evidence: the unjudged model bytes are not shipped
    #: and the native text is not trusted either. WARNING, document AUDIT_FAILED.
    NATIVE_UNTRUSTED_JUDGE_TIMEOUT = "native_untrusted_judge_timeout"
    #: GH-994: a "Table N" caption plus table structure on a page detection found no table
    #: on, so the grid was flattened to prose. The text is retained unchanged and ships
    #: WARNING, never clean SUCCESS. Not re-routed.
    TABLE_NOT_RECONSTRUCTED = "table_not_reconstructed"
    #: #1053: a figure crop with no native word inside it, so any words in its pixels are
    #: unread. The page keeps its exact native prose and the crop; it ships WARNING, never clean
    #: SUCCESS, and only the crop (never the page) is a candidate for a later read.
    FIGURE_WORDS_UNREAD = "figure_words_unread"
    #: #1050: trusted-native page whose ink looks like text with no visible text
    #: layer over it (vector-outlined figure labels, inserts). The native prose
    #: is kept and ships WARNING; uncovered regions are saved as PNGs. Not
    #: ``FIGURE_WORDS_UNREAD``: those regions are not inside a #1053 figure crop
    #: (``plan_figure_page`` returned None on the seats' hits).
    TEXT_INK_UNREAD = "text_ink_unread"
    #: #1050: the coverage check could not run or decide (render/analysis
    #: failure). Target 4 fail-closed: the page does not ship SUCCESS. Step 1
    #: does not call a model; whole-page escalation is step 2.
    TEXT_COVERAGE_UNKNOWN = "text_coverage_unknown"
    #: GH-995: the page loop halted (PARTIAL_SAVE_VLM_TIMEOUT) before reaching this page,
    #: so none of the per-page passes (route, extract, tables, equations) ran on it. The
    #: document-level figure phase may still touch it. Whatever text ships is the
    #: unprocessed native layer: it is retained, never clean SUCCESS, never terminal, and
    #: a re-run reprocesses the page (the halted document is recorded not-skippable, #1001; that applies only
    #: to entries written by this version, an older unlatched PARTIAL entry still needs
    #: `--reprocess`).
    PAGE_NOT_PROCESSED_AFTER_HALT = "page_not_processed_after_halt"
    #: Deprecated / deserialization-only: historically assigned when a
    #: structure-class page had no grid-authoring model attempt. Pre-P2 sidecars
    #: in old caches may still contain this string; modern runs fail closed to
    #: STRUCTURE_CLASS_LADDER_EXHAUSTED instead.
    STRUCTURE_CLASS_NO_MODEL_ATTEMPT = "structure_class_no_model_attempt"
    #: P2 / GH-317: a structure-class page (tables) reached selection with no
    #: attempt that authored a usable grid. The native grid is dropped and the
    #: page ships the fail-closed floor (whole-page unverifiable-table marker +
    #: rendered PNG ref; no native byte). Shipped as ERROR / audit_passed=False.
    STRUCTURE_CLASS_LADDER_EXHAUSTED = "structure_class_ladder_exhausted"
    #: #262: the TR-3 D3 fail-closed floor fired on the NATIVE lane, but a model
    #: attempt in the page's own run cache authored a grid. The marker's whole
    #: justification is that no better reading exists; when one does, the marker
    #: is content loss. The model's reading ships under this mode instead.
    #: Deliberately distinct from ``MODEL_OUTPUT_FLAGGED``: that one means "no
    #: rung accepted and native carries a table-distrust flag", this one means
    #: "a hard fail-closed floor was superseded", which is a stronger warning.
    MODEL_TABLE_OVER_FAILED_FLOOR = "model_table_over_failed_floor"
    #: GH-353: the table judge ladder ran to exhaustion on the FAIL branch --
    #: a rung returned a corroborated FAIL verdict (or a second rung agreed
    #: with the first FAIL) and no rung ever produced an accepted PASS. The
    #: page's table content is judged wrong, not merely unconfirmed; this is
    #: the stronger of the ladder's two terminals.
    TABLE_REJECTED = "table_rejected"
    #: GH-353: the table judge ladder ran to exhaustion on the S1 branch --
    #: every rung failed to produce a parseable verdict (timeout, transport
    #: error, missing binary, unparseable output) and none ever reached a
    #: PASS or FAIL. The ladder could not adjudicate the table at all, which
    #: is weaker than an active rejection: nothing said the table is wrong,
    #: but nothing could confirm it either.
    TABLE_UNVERIFIED = "table_unverified"
    #: P1 (owner ruling Q2, 2026-09-03): the readers rejected the table AND
    #: a blind third-vendor transcription of the exact cells they flagged read
    #: DIFFERENT tokens out of the crop. GH-575 narrowed this to a positive
    #: mismatch: the sole route is ``rejected and disposition is MISMATCHED``
    #: (``orchestrator.py``). A guard that merely failed to clear the table --
    #: adjudicator outage, refusal, typed null, budget exhaustion, empty doubt
    #: set, or a CONTRADICTED binding -- is NOT evidence against it and leaves
    #: the page ``TABLE_UNVERIFIED``, keeping the bytes. GH-579: this comment
    #: used to say "neither ruled guard could clear it", which described the
    #: pre-GH-575 formula and read as though any non-clearing withheld content.
    #:
    #: NOT a reuse of ``TABLE_REJECTED``, and the difference is the shipped
    #: bytes, not the wording. A REJECTED page ships its table text demoted
    #: under a warning, so a downstream reader who quotes the markdown quotes
    #: measured-bad numbers. A WITHHELD page ships NO table bytes at all: the
    #: table region is replaced by the fail-closed marker plus the page image
    #: reference, and the prose outside the region survives through the GH-520
    #: regional splice. Conflating them would make every historical rejected
    #: page look, on replay, like one whose content was withheld.
    TABLE_WITHHELD = "table_withheld"
    #: TICKET-A1c (#641): the shipped table came from A1b's row-corroboration
    #: fallback (``structure_class_grid_corroboration`` / a
    #: ``structure_class_row_corroborated`` audit event on the same page) --
    #: the strict grid-authored pool was empty, and the winning candidate was
    #: kept only because its ROWS measurably reproduce native, never because
    #: its HEADER binding was verified (that check does not exist; A1b's own
    #: docstring is explicit that native never arbitrates the grid). Distinct
    #: from ``MODEL_OUTPUT_FLAGGED``: that mode means "no rung accepted, and a
    #: native distrust flag fired"; this one fires regardless of the winning
    #: candidate's own ``audit_passed`` -- a clean-passing corroboration
    #: winner is EXACTLY the case this mode exists to stop from shipping
    #: silently as an undemoted SUCCESS.
    HEADER_BINDING_UNVERIFIED = "header_binding_unverified"
    #: #1145 slice 3: a model's reading of an equation crop was spliced into this page
    #: and its mathematics was never verified against the crop. The lane validates LaTeX
    #: SYNTAX only -- ``semantic_fidelity_verified`` is a hardcoded ``False`` and nothing
    #: computes it -- so a candidate that parses, and even one that aligns to the source
    #: span, is not a proof that it says what the crop says.
    #:
    #: Same purpose as ``HEADER_BINDING_UNVERIFIED`` above, one check over: these pages
    #: shipped SUCCESS / ``failure_mode=none`` / ``audit_passed=True`` with no mark, and
    #: this mode exists to stop them shipping silently as undemoted SUCCESS.
    #:
    #: The mode is what makes the demotion SELF-EXPLAINING, and that is not cosmetic. A
    #: status-only demotion left the page indistinguishable from one demoted by a guard
    #: that names nothing (``_apply_ditto_guard``), so re-running the seam over it could
    #: neither tell which clause justified the status nor keep its verdict stable. The
    #: mode closes both: ``core/verdict._MODE_CLAUSES`` maps it back to the same
    #: ``equation_fidelity=UNKNOWN`` clause the event produces on the first pass.
    EQUATION_FIDELITY_UNVERIFIED = "equation_fidelity_unverified"
    #: #1145 slice 3 (chart): the page shipped a chart as an IMAGE and nothing
    #: transcribed the labels and values drawn in it. The chart lane routes such a
    #: page to an image asset on purpose -- that is the lane working -- but the
    #: numbers a reader would cite are then present only as pixels, and the page
    #: said nothing about it: 210 pages of run 23192118 shipped SUCCESS /
    #: ``failure_mode=none`` / ``audit_passed=True`` with no mark.
    #:
    #: Like ``EQUATION_FIDELITY_UNVERIFIED``, this mode exists so the demotion
    #: explains itself, and like it, nothing can resolve it by reprocessing: the
    #: lane has no transcriber to run. ``core/verdict._MODE_CLAUSES`` maps it back
    #: to the same ``figure_text=UNKNOWN`` clause the event produces.
    VISUAL_VALUES_UNTRANSCRIBED = "visual_values_untranscribed"
    #: #1187: this page NAMES a figure that it does not show whole. Distinct from
    #: ``VISUAL_VALUES_UNTRANSCRIBED`` above, which says a picture of the chart DID ship and
    #: only its values are missing: on this lane's unlocated branch nothing shipped at all, so
    #: that mode was simply false about the page, and -- because it is in
    #: ``PERMANENTLY_UNRESOLVABLE_MODES`` -- it also made a TRANSIENT render failure
    #: unretryable on resume (Argon P0-3, reproduced).
    FIGURE_NOT_SHOWN = "figure_not_shown"
    #: #1187 round 4: the TRANSIENT half of the row above. A figure region WAS located and no
    #: crop of it could be saved -- a render or disk failure, which a re-run may fix. Split
    #: from ``FIGURE_NOT_SHOWN`` because that one is deterministic (same locator, same PDF,
    #: same answer) and therefore belongs in ``PERMANENTLY_UNRESOLVABLE_MODES``, while this
    #: one must stay out of it so a resume retries the page (Fable P1-1 / Argon P1-C).
    FIGURE_RENDER_FAILED = "figure_render_failed"
    #: #1156: the page ships an EARLIER OCR run's text layer, which nothing independent
    #: has read the page to check. Like the two modes above, it exists so the demotion
    #: carries its reason in the status as well as in the page's mark.
    PRIOR_OCR_LAYER_UNVERIFIED = "prior_ocr_layer_unverified"
    #: #1181: the native table verifier reached EXACT_PASS, so the page was ACCEPTED
    #: without any judge seeing it, at ``confidence=1.0``, while content outside the
    #: table (caption, panel heading, notes, prose, a chart shipped as an image) ships
    #: unexamined. The shipped bytes are a model reading -- ``engine=qwen`` on all 5 such
    #: pages of run 23319732 -- so this is not "no model wrote it" but "nothing checked
    #: what the model wrote": the one deterministic check that ran compared the numbers
    #: within each table row, and the oracle that could refute their binding
    #: (``tables/binding.py``) is reached only from the table-ladder path, which did not
    #: run on any of them (``table_ladder_disposition: null``).
    #:
    #: Like the two modes above, it exists so the demotion explains itself, and
    #: ``core/verdict._MODE_CLAUSES`` maps it back to the same ``page_judge=UNKNOWN``
    #: clause the audit event produces on the first pass. NOT in
    #: ``PERMANENTLY_UNRESOLVABLE_MODES``: a later run may route the page to a judge, so
    #: such a page must stay eligible for reprocessing.
    MODEL_OUTPUT_UNJUDGED = "model_output_unjudged"
    #: #1185: a model reading ships numbers the page's own text layer does not contain
    #: (``-8`` where the page prints ``-.8``). The page's mark names every one. In
    #: ``PERMANENTLY_UNRESOLVABLE_MODES``: the same config re-reads the same numbers.
    NUMBERS_DISAGREE_WITH_TEXT_LAYER = "numbers_disagree_with_text_layer"
    #: #1185: a model reading whose numbers nothing could check: the page has no text
    #: layer of its own, or the reading ships no number to compare. Until a second,
    #: independent reader exists (#1208) no run can do better, so it is permanent.
    NUMBERS_UNCHECKED = "numbers_unchecked"
    #: #1218: a model reading omits numbers the page's own text layer prints in table rows
    #: (``text_layer_drops`` FAIL). The reading is shipped, marked, never CHECKED. In
    #: ``PERMANENTLY_UNRESOLVABLE_MODES``: the same config re-reads the same page.
    NUMBERS_DROPPED_FROM_READING = "numbers_dropped_from_reading"
    #: #1294: the shipped page lacks words its own text layer prints (``text_layer_words``
    #: FAIL or UNKNOWN). Shipped, marked with the words, never CHECKED. In
    #: ``PERMANENTLY_UNRESOLVABLE_MODES``: the same config produces the same page.
    WORDS_MISSING_FROM_PAGE = "words_missing_from_page"
    #: #1306: the page's own text layer holds control bytes, shipped as U+FFFD under a mark.
    #: In ``PERMANENTLY_UNRESOLVABLE_MODES``: the same layer gives the same bytes.
    CONTROL_BYTES_REPLACED = "control_bytes_replaced"
    #: #1409: the page's numbers differ from a second, independent reading of its image
    #: (``second_reader_numbers`` FAIL). Shipped unchanged under a mark naming the rows. Set
    #: only by ``socr-refinalize-second-reader``. In ``PERMANENTLY_UNRESOLVABLE_MODES``: no
    #: run can re-run that check, and re-reading the page would only drop the mark.
    NUMBERS_DISAGREE_WITH_SECOND_READER = "numbers_disagree_with_second_reader"
    #: #1409: the second reading could not be compared (``second_reader_numbers`` UNKNOWN:
    #: its output was empty or cut off). Permanent for the same reason as the mode above.
    SECOND_READER_UNUSABLE = "second_reader_unusable"
    #: #1251 (C3): a model reading the page judge accepted and nothing independent confirmed.
    #: The judge is a model call on the same page, so its acceptance is not a check; the page
    #: ships under a ``page_judge=UNKNOWN`` mark until a page-scope check of the page's own text
    #: layer (words, and numbers when owed) passes on the shipped text. In
    #: ``PERMANENTLY_UNRESOLVABLE_MODES``: re-reading the page cannot produce that evidence
    #: (the same layer and config give the same absence), so a resume restores the page instead
    #: of re-reading it on every run. Kept apart from ``MODEL_OUTPUT_UNJUDGED``, whose pages a
    #: later judge can resolve and must stay reprocessable.
    READING_UNCORROBORATED = "reading_uncorroborated"
    #: #1346 (owner ruling 2026-11-16): the shipped reading came from a paid reader called
    #: AFTER the image check disputed an earlier reader's table. It passed every check, and it
    #: still ships under a ``reading_dispute=UNKNOWN`` mark: which of the two readings is right
    #: was never independently confirmed. In ``PERMANENTLY_UNRESOLVABLE_MODES``: re-reading
    #: would pay the reader again for a reading that may differ, and no check that could settle
    #: it exists.
    PAID_READING_AFTER_DISPUTE = "paid_reading_after_dispute"
    #: #658: a scanned table page failed the source-evidence gate because this
    #: host has NO classical OCR backend, so the gate never read the pixels and
    #: holds no evidence about the table at all.
    #:
    #: NOT a reuse of ``HALLUCINATION``, and the difference is what the operator
    #: must do. HALLUCINATION says a witness read the page and the model's
    #: numbers were not there -- distrust the model. This says no witness exists
    #: -- install tesseract and re-run. Measured on the Fed swap-line pages
    #: (1977/1982/1990 p3): candidates carrying 62/62, 67/67 and 66/66 of the
    #: page's numbers with zero extras were all marked fabrications by a host
    #: with no tesseract. The page still fails closed under this mode; only the
    #: reason changes.
    NO_WITNESS_BACKEND = "no_witness_backend"
    #: #1203: an early-return page whose PDF text layer is an earlier OCR run shipped the
    #: fail-closed floor because NO independent reader confirmed its table's cells --
    #: not because any reader refused them.
    #:
    #: NOT a reuse of ``HALLUCINATION``, which says a witness read the pixels and the
    #: model's numbers were not there. Nothing contradicted this table; a witness may
    #: even have corroborated it. And NOT a reuse of ``NO_WITNESS_BACKEND``, which says
    #: nothing read the pixels at all -- here something did. The owner's ruling
    #: (2026-10-18) is that a multiset or whole-page agreement is not a confirmation of
    #: CELLS, so the table is withheld until a reader that compares cells positionally
    #: exists; #1208 is that reader, and the model's reading is retained unshipped in the
    #: page sidecar's ``withheld_table_text`` so it can be released with no new OCR.
    #:
    #: The ENDING is unchanged (``SelectionProvenance.UNVERIFIABLE_TABLE_SCANNED``:
    #: marker + page image, ERROR, ``audit_passed`` False); only the recorded cause
    #: differs, which is exactly how #658 added ``NO_WITNESS_BACKEND``.
    TABLE_WITHHELD_UNCONFIRMED = "table_withheld_unconfirmed"
    #: #713: the PAGE judge never returned a verdict for this candidate -- the
    #: call timed out (infrastructure), so nothing rejected the reading and
    #: nothing confirmed it either. Deliberately NOT a reuse of ``TIMEOUT``
    #: (that one is a PROVIDER/extraction timeout, a page with no text at all)
    #: and NOT of ``AUDIT_FAILED`` (a completed verdict that said no). A page
    #: that fails closed because its only grid candidate carries this outcome
    #: must say so instead of ``STRUCTURE_CLASS_LADDER_EXHAUSTED``, which
    #: claims every candidate was refused or absent -- neither happened here.
    #: #734 Stage B: a FILLED chart grid on this page was compared, cell by
    #: cell, against the counts read from the page's own vector geometry, and
    #: at least one cell DISAGREED. Both readings are withheld from the body --
    #: nothing here adjudicates between them -- and the page ships demoted.
    #:
    #: Deliberately NOT a reuse of ``HALLUCINATION``. That mode says a witness
    #: read the page and the model's numbers were not there. This one says two
    #: independent readings of one cell do not agree, and says nothing about
    #: which is wrong: on the measured corpus 9 of 10 contradictions cluster on
    #: a single page, which is as consistent with a reader defect as with a
    #: model one. Calling it a hallucination would publish a verdict socr has
    #: not reached.
    CHART_GRID_CONTRADICTED = "chart_grid_contradicted"
    PAGE_JUDGE_TIMEOUT = "page_judge_timeout"
    #: #713: the page judge raised before returning a verdict (infrastructure),
    #: distinct from ``AUDIT_FAILED`` (a completed refusal) and from
    #: ``PAGE_JUDGE_TIMEOUT``.
    PAGE_JUDGE_EXCEPTION = "page_judge_exception"
    #: #713: the page judge timed out on a candidate whose EVERY emitted table
    #: was accepted by the table judge ladder, and a persisted acceptance
    #: credential binds that acceptance to these exact candidate bytes. The
    #: candidate ships, demoted, under this mode: its TABLE evidence passed
    #: while the PAGE-level check remained incomplete. It never means the
    #: surrounding prose was verified -- nothing verified it. Distinct from
    #: ``MODEL_OUTPUT_FLAGGED`` (no rung accepted at all) and from
    #: ``HEADER_BINDING_UNVERIFIED`` (rows corroborated, header binding never
    #: checked): here the ladder positively accepted every table.
    JUDGE_TIMEOUT_LADDER_ACCEPTED = "judge_timeout_ladder_accepted"
    #: #714 round 2 (Astra P1): the page's only grid candidate is a TEXT-bearing
    #: table -- prose cells, a small numeric subset, and no recurring numeric
    #: column lanes on the native page -- so A1b's row-shape reconciliation is
    #: not applicable to it and the numeric-row corroboration route cannot carry
    #: it. Two matching numeric rows are not evidence for arbitrary prose cells:
    #: measured, replacing one text row of the real BoE 2018 p1 candidate with a
    #: fabricated sentence leaves the corroboration byte-identical
    #: (bound=2, total=2, 0 extras). Deliberately NOT
    #: ``STRUCTURE_CLASS_LADDER_EXHAUSTED`` (which claims every candidate was
    #: refused or absent -- here one was declined a route it was never eligible
    #: for) and NOT ``HEADER_BINDING_UNVERIFIED`` (which SHIPS a candidate; this
    #: one withholds). The page is recoverable by evidence that CAN speak for
    #: text cells: a completed page-judge acceptance, or #713's table-acceptance
    #: credential.
    ROW_SHAPE_NOT_RECONCILABLE_TEXT_TABLE = "row_shape_not_reconcilable_text_table"
    #: #871: the input PDF could not be read at all -- the file opens and declares
    #: pages, but not one of them can be loaded (e.g. MuPDF "format error:
    #: non-page object in page tree"). Previously the first page load raised
    #: out of ``_phase_analyze`` and the whole run died with a traceback: no
    #: ``metadata.json``, no root-index entry, nothing an audit could count.
    #: Deliberately NOT ``EMPTY_OUTPUT`` or ``CLI_ERROR``, which describe what an
    #: ENGINE produced -- here no engine ever ran, because there was nothing to
    #: give it. The document is recorded FAILED, which the resume gate refuses,
    #: so the next run retries it rather than skipping it.
    UNREADABLE_INPUT = "unreadable_input"


#: #259 round 2: the ONE rejection disposition a page may be kept on. The
#: agentic ladder records only ``accepted`` (a bool), so a candidate the native
#: table verifier CERTAIN_FAIL-rejected for a numeric multiset or label-binding
#: mismatch is otherwise indistinguishable from one the verifier could not
#: adjudicate at all. This value is written on exactly one path -- the verifier
#: reached AMBIGUOUS, deferred to the inner judge, and the inner judge alone
#: refused -- and read as an ALLOWLIST: an empty ``rejection_class`` means "we
#: do not know why this was refused", which must behave as it always has.
REJECTION_AMBIGUOUS_DEFERRED = "ambiguous_deferred"

#: #262: the SECOND provably-soft disposition, recorded on the other path where
#: no deterministic gate refuted the reading -- the verifier found no issue at
#: all and the inner VLM judge alone refused. Like the value above it is written
#: BEFORE the structural gate runs, so a gate rejection can never be mistaken
#: for it, and it is read as part of an ALLOWLIST: an empty ``rejection_class``
#: still means "we do not know why this was refused".
#:
#: It exists because #260 only ever needed to separate soft from hard on the
#: AMBIGUOUS branch; #262 has to make the same distinction on every branch, and
#: reading "empty" as soft would have shipped a CERTAIN_FAIL grid over a
#: fail-closed floor. Deliberately NOT accepted by ``flagged_model_page_output``
#: (#259), whose fallback is a complete native reading rather than a marker and
#: whose allowlist is therefore narrower on purpose.
REJECTION_JUDGE_ONLY = "judge_only"

#: #162: the verifier itself RAISED, so no deterministic term ran and socr has
#: no evidence about this table at all. Strictly weaker than
#: ``REJECTION_AMBIGUOUS_DEFERRED``: AMBIGUOUS means the verifier looked and
#: could not adjudicate; this means it never looked. Recorded so the audit trail
#: can name the reason, and deliberately kept OUT of
#: ``D3_SUPERSEDING_REJECTIONS`` -- a crashed verifier is not a positively-soft
#: refusal, so it must not license shipping the reading over a fail-closed
#: floor. The allowlists stay allowlists.
REJECTION_VERIFIER_ERROR = "verifier_error"


#: #713: the TYPED outcome of the PAGE judge for one attempt, recorded on the
#: attempt's own ``PageOutput``. Empty means the page judge produced an ordinary
#: verdict (accept or reject) or never ran at all -- exactly as before this
#: ticket. The two values below are written ONLY by the judge-exception guard in
#: ``pipeline.agentic.route_page``, from the exception's TYPE.
#:
#: A typed field rather than a substring match on ``judge_reason``: the reason
#: string is built by interpolating an arbitrary exception's ``str()``, so any
#: provider, judge backend or transport is free to put the word "timeout" in it,
#: and a downstream gate that admits a candidate on that substring admits
#: whatever a model or a remote service chose to say. Nothing but the guard
#: writes these values, and free text cannot reach them.
JUDGE_OUTCOME_TIMEOUT = "page_judge_timeout"
#: The judge raised something that is NOT an availability timeout -- a defect, a
#: refusal, a malformed response. Recorded so "the judge crashed" can never be
#: read as "the judge timed out": only the value above licenses the #713
#: credentialed stand-in, and an untyped empty string never does.
JUDGE_OUTCOME_EXCEPTION = "page_judge_exception"
#: #713 round 2 (Astra P1-2): the page judge COMPLETED and returned a verdict --
#: accept or reject. Recorded at the judge boundary in
#: ``pipeline.agentic.route_page`` on the attempt's own ``PageOutput``, which is
#: the same object a previous rung may have stamped ``JUDGE_OUTCOME_TIMEOUT``.
#: Writing it here RETIRES that earlier timeout authority: a completed verdict
#: on this candidate supersedes a missing one, so the credentialed stand-in --
#: which admits only ``JUDGE_OUTCOME_TIMEOUT`` -- can no longer fire for it.
#: Without this a page whose judge timed out on one rung and then REFUSED the
#: same bytes on the next still shipped under the timeout exception.
JUDGE_OUTCOME_COMPLETED = "page_judge_completed"
#: #713 round 3 (Astra P2): the page judge never got to answer because the
#: deterministic table VERIFIER raised, so ``_UnverifiedTableRejection`` returned
#: a fail-closed negative decision INSTEAD of delegating to the inner judge (see
#: ``REJECTION_VERIFIER_ERROR`` above). A decision object came back, so the
#: boundary would otherwise stamp ``JUDGE_OUTCOME_COMPLETED`` and every gate that
#: reads "a completed refusal of these bytes" would treat an infrastructure
#: failure as a verdict -- retiring a credential the judge never contradicted.
#: This is a MISSING verdict, in the same family as the two outcomes above, and
#: it never supersedes anything.
JUDGE_OUTCOME_VERIFIER_ERROR = "page_judge_verifier_error"
#: #1125 r2: ``SourceEvidenceTableJudge`` rejected this attempt before the
#: page judge ran. A missing verdict in the same family as the three above:
#: the boundary must not stamp ``JUDGE_OUTCOME_COMPLETED``.
JUDGE_OUTCOME_SOURCE_EVIDENCE = "source_evidence_table"


#: #1270 (B4): every mode that means "the source-evidence witness refused this table or could
#: not examine it, so the model's table is not corroborated". ``HALLUCINATION`` is kept in the
#: set: pre-#1270 sidecars record it, and it is still the mode of a fabricated image
#: reference, which every one of these control-flow sites must also treat as a refusal. A new
#: member must be added HERE, never as a fresh ``is`` comparison at a site (that is how a
#: floor fails open).
WITNESS_REJECT_MODES: frozenset[FailureMode] = frozenset(
    {
        FailureMode.HALLUCINATION,
        FailureMode.WITNESS_DISAGREES,
        FailureMode.TABLE_UNVERIFIED_WITNESS,
    }
)


@dataclass
class FigureInfo:
    """Metadata for a detected figure.

    ``bbox`` carries the figure's bounding rectangle in page-space coordinates
    ``(x0, y0, x1, y1)``, persisted from ``ExtractedFigure.bbox`` (GH-47C).
    Used by the orchestrator to filter native word tokens inside the figure region
    via ``page.get_text("words")`` and record a recoverable-label set in the audit
    log.  ``None`` when the bbox was not determinable (xref images without a
    placement rect).
    """

    figure_num: int
    page_num: int
    figure_type: str  # chart, table, diagram, image
    description: str = ""
    image_path: str | None = None
    engine: str = ""
    bbox: tuple[float, float, float, float] | None = None

    def to_dict(self) -> dict:
        return {
            "figure_num": self.figure_num,
            "page_num": self.page_num,
            "figure_type": self.figure_type,
            "description": self.description,
            "image_path": self.image_path,
            "engine": self.engine,
            "bbox": list(self.bbox) if self.bbox is not None else None,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "FigureInfo":
        raw_bbox = d.get("bbox")
        bbox: tuple[float, float, float, float] | None = None
        if raw_bbox is not None:
            bbox = (
                float(raw_bbox[0]),
                float(raw_bbox[1]),
                float(raw_bbox[2]),
                float(raw_bbox[3]),
            )
        return cls(
            figure_num=d["figure_num"],
            page_num=d["page_num"],
            figure_type=d["figure_type"],
            description=d.get("description", ""),
            image_path=d.get("image_path"),
            engine=d.get("engine", ""),
            bbox=bbox,
        )


def _floor_credential_from_record(d: dict) -> bool:
    """#1266 round 3: whether a serialised output's ``table_floor_body`` credential holds.

    Only a real JSON ``true`` with a ``table_floor_digest`` equal to the sha256 of the
    record's own ``text``; anything else (absent, a string, a stale or missing digest) is no
    credential.
    """
    import hashlib

    if d.get("table_floor_body") is not True:
        return False
    digest = d.get("table_floor_digest")
    if not isinstance(digest, str) or not digest:
        return False
    text = d.get("text", "") or ""
    return hashlib.sha256(text.encode("utf-8")).hexdigest() == digest


@dataclass
class PageOutput:
    """Structured output for a single page.

    For CLI engines that process whole documents at once, a single PageOutput
    with page_num=0 holds the entire document text. For HTTP/per-page engines,
    each page gets its own PageOutput.
    """

    page_num: int
    text: str = ""
    status: PageStatus = PageStatus.PENDING
    failure_mode: FailureMode = FailureMode.NONE
    engine: str = ""
    processing_time: float = 0.0
    error: str = ""
    confidence: float = 0.0
    figures: list[FigureInfo] = field(default_factory=list)
    audit_passed: bool = True
    audit_notes: list[str] = field(default_factory=list)
    #: #649 round 3: this body was built by
    #: ``manifest.native_prose_floor_text`` -- the page's own trusted prose,
    #: flagged, around a withheld table. A TYPED field rather than a string in
    #: ``audit_notes`` deliberately: the recovery is reused verbatim when a
    #: resumed page cannot recompute it, so its credential must be one no model
    #: output can occupy. Astra reproduced the substring form being forged
    #: through ``orchestrator``'s ``dual-pass {action}: {summary}`` note, which
    #: quotes model-controlled cell text; every note author happens to prefix
    #: its text today, but a credential that depends on auditing every present
    #: and future formatter is not a credential. Nothing but this module sets
    #: this field, and free text cannot reach it.
    scanned_prose_recovered: bool = False
    #: #1266 merge gate (Astra round 2, P0): this body was WRITTEN BY one of socr's table
    #: floors (the structure-class floor, the D3 ending, the GH-90 scanned floor, the
    #: withheld-table floor, the box-less failed-table route). The TABLE_WITHHELD guard keeps
    #: such a body as it is (transform once) instead of re-deriving it; marker TEXT alone
    #: proved nothing, because a model reading can carry the marker line. Typed for the same
    #: reason as ``scanned_prose_recovered``: only ``core.manifest`` sets it, and no free
    #: text can reach it. Absent (old sidecars) means no credential.
    table_floor_body: bool = False
    #: #1266 round 3: sha256 of the exact text the credential certifies. It binds the
    #: credential to THAT body against a later rewrite of ``text`` (a guard that changed the
    #: body, a fragment that differs from the record): the credential holds only while
    #: ``text`` still hashes to it (``manifest.table_floor_credential_holds``), and
    #: ``from_dict`` drops both otherwise. It is NOT provenance: a record can carry a digest
    #: of its own text, so where the bytes came from is checked elsewhere (the saved-body
    #: comparison against a fresh selection, the fragment check in ``_load_terminal_page``).
    table_floor_digest: str = ""
    #: #1156 Part B: how many numbers of an earlier OCR layer this body withheld. Set
    #: only by the masked-layer ending, from the retained original, so a re-finalisation
    #: or a resume recomputes the same count rather than re-masking finalised text.
    numbers_withheld: int = 0
    escalated_from: str = ""  # engine that failed, triggering escalation
    cost_usd: float | None = 0.0  # estimated USD cost; None when the direct call is unmetered
    # Agentic routing provenance (B3) — empty for non-agentic runs
    provider_id: str = ""  # ProviderProfile.id that produced this output
    provider_model: str = ""  # resolved model name (e.g. qwen3-vl:30b-a3b-instruct)
    provider_backend: str = ""  # backend (e.g. ollama, gemini-api)
    llm_input_tokens: int | None = None
    llm_output_tokens: int | None = None
    skip_reason: str = ""  # why the rung was not tried (e.g. budget exceeded)
    #: GH-169: what the JUDGE said about this attempt -- kept for EVERY attempt,
    #: accepted or rejected. Distinct from ``skip_reason``, which documents why a
    #: rung was never tried; conflating them would make "budget exceeded" and
    #: "the judge rejected this reading" indistinguishable in the manifest.
    #:
    #: Before this field the reason survived only when the rejected output was
    #: EMPTY, so an ordinary semantic rejection -- a provider that produced a
    #: table the judge refused -- journaled as "none", and there was no way to
    #: audit why the ladder escalated past it.
    judge_reason: str = ""
    #: #259: how this output was refused, when socr can say. Empty means
    #: unknown -- see ``REJECTION_AMBIGUOUS_DEFERRED``, the only value written.
    rejection_class: str = ""
    #: What this reading gets wrong against the page: one missing Greek family, missing overbars
    #: (``overbar over phi x1``) or a fraction (``fraction (M)/(M t) upside down``). Set when
    #: that is the ONLY reason the page judge's acceptance was overturned (``VLMPageJudge``). Such a
    #: reading beats a native layer known to be garbled; "" means no such finding.
    native_glyph_missing: str = ""
    #: Whether VLMPageJudge evaluated deterministic math/formula checks on this attempt, and
    #: whether any deterministic math/formula check failed on a judge-refused attempt.
    deterministic_math_checked: bool = False
    deterministic_math_failed: bool = False
    #: TICKET-A1c (#641): the row-corroboration record behind a
    #: ``HEADER_BINDING_UNVERIFIED`` winner, so a consumer of the sidecar
    #: (``pages/NNN.json``'s ``winning_output``) can see the doubt without
    #: re-deriving it from ``audit_events``.  ``None`` on every other page.
    #: Shape: ``{engine, bound, total, share, extra_numbers,
    #: skipped_native_rows, unbound_rows, corroboration_region,
    #: coverage_share, header_text}`` -- see
    #: ``manifest._apply_row_corroboration_disclosure`` for how it is built.
    table_corroboration: dict | None = None
    #: #659: non-empty when this output's table shipped with every numeric
    #: token corroborated but at least one content-label token unconfirmed by
    #: the scanned-page evidence witness (``SourceEvidenceResult.
    #: content_unverified``, set by ``source_evidence.verify_table_tokens``).
    #: Deliberately a field on the CANDIDATE, not a page-level flag: it rides
    #: with the specific output that carries the doubt, so a resume or a later
    #: escalation that ships a DIFFERENT, fully-supported candidate for the
    #: same page does not inherit a warning that no longer applies to what
    #: shipped. "" means either no doubt, or this output never went through
    #: the scanned-table gate at all.
    table_label_unverified: str = ""
    #: #1048: non-empty when the scanned-table gate COULD NOT CHECK this
    #: output's table (``SourceEvidenceResult.verifiable`` False: no local
    #: evidence, no OCR witness, no verifiable tokens) and the output was
    #: accepted anyway. The value is the gate's reason. Owner ruling
    #: 2026-10-08: such a table ships, marked unverified. A table the evidence
    #: CONTRADICTS never sets this; it stays on the fail-closed floor.
    #: Candidate-associated for the same reason as ``table_label_unverified``.
    table_unverifiable: str = ""
    #: #1048 (owner ruling 2026-10-12): non-empty when the scanned-table gate
    #: CHECKED this output's table and the page evidence disputes it (numbers or
    #: labels unsupported), and the output was accepted anyway. The value is the
    #: gate's reason, which names the first unsupported tokens. Ships with the
    #: stronger "disputed" mark and a link to the page image.
    table_disputed: str = ""
    #: #1125: the disputed tokens as a list. ``table_disputed`` stays the
    #: ``", "``-joined form for sidecar / mark-text compat; the mark counts
    #: THIS, never by splitting that string.
    table_disputed_values: tuple[str, ...] = ()
    #: #1346: this output was read by a paid rung that ran after the image check disputed an
    #: earlier rung's table (``ProviderAttempt.paid_after_witness_dispute``, copied here at the
    #: attempt boundary so it travels with the bytes). The verdict derives a mark from it
    #: whenever this output ships, accepted or not; see ``verdict._paid_after_dispute_clause``.
    paid_after_witness_dispute: bool = False
    #: #1355: set by ``route_page`` on a paid reading run after a witness dispute, for the length
    #: of one judge call: ``(engine, text)`` of the EARLIER disputed reading of this page. The
    #: witness reads it to decide whether that second reading corroborates a sign or decimal point
    #: its own reading lost. NEVER serialised (``to_dict`` does not write it) and cleared by the
    #: router as soon as the judge returns, so it is not part of a page's record.
    witness_second_reading: tuple[str, str] | None = None
    #: #1355: the numeric tokens the witness did NOT support itself but a second reading by
    #: another engine carried and the witness's own digits allowed (a lost minus sign or decimal
    #: point). ``{"tokens": [...], "corroborated_by": <engine>, "engine": <this reading's engine>}``;
    #: ``None`` on every other page. Persisted, so a reader of the sidecar can tell the witness
    #: did not itself support these tokens. The page still ships marked ``reading_dispute``.
    table_witness_corroboration: dict | None = None
    #: #1359: this paid reading (``paid_after_witness_dispute``) carries no table although the
    #: earlier reading, which the image check disputed, did. Set only when the deterministic
    #: no-loss condition held (``agentic.paid_reading_keeps_disputed_table_tokens``) and the floor
    #: was lifted; the verdict's reading-dispute clause then says so in plain words.
    paid_reading_omits_disputed_table: bool = False
    #: #625: ditto marks (`"`, `''`, `”`, `″`, `〃`) detected verbatim in this
    #: winning candidate's shipped table cells. Owner ruling (2026-09-08,
    #: option 3): the mark is NOT resolved into the value it stands for --
    #: writing a value the page does not print is the failure mode this
    #: corpus most wants to avoid -- it is kept byte-for-byte and only its
    #: presence is surfaced. One entry per (table, column) that carries at
    #: least one ditto cell: ``{table_id, column_index, ditto_cells}``, see
    #: ``socr.tables.ditto.detect_ditto_columns``. Empty list (the default)
    #: means no ditto mark was detected in this candidate's text. Same
    #: candidate-associated shape as ``table_label_unverified`` above and for
    #: the same reason: it rides with the specific output that carries the
    #: doubt, so a later, cleaner candidate for the same page does not
    #: inherit a flag that no longer applies to what shipped.
    table_ditto_columns: list[dict] = field(default_factory=list)
    #: #713: the TYPED page-judge outcome for THIS attempt -- see
    #: ``JUDGE_OUTCOME_TIMEOUT`` / ``JUDGE_OUTCOME_EXCEPTION`` above. "" means
    #: the page judge returned a verdict, or never ran.
    judge_outcome: str = ""
    #: #1129: the page judge's accept/refuse verdict at route time.
    #: Distinct from ``audit_passed``, which C3 and other demotions may clear on
    #: the winner without changing whether the judge accepted the reading.
    #: ``None`` means unknown (pre-field sidecars); never treated as refusal.
    judge_accepted: bool | None = None
    #: #713: the persisted table-ladder acceptance credential for THIS
    #: candidate, or ``None``. Written only by
    #: ``orchestrator._mint_table_acceptance_credential`` when the ladder accepted
    #: EVERY table this candidate emits and the page judge timed out on it.
    #: Shape: see ``core.page_credential.TableAcceptanceCredential``. It is the
    #: ONLY thing that can admit a timed-out candidate at selection, so a table
    #: id or a markdown identity alone is deliberately not enough: the
    #: credential carries a SHA-256 of the complete canonical candidate bytes
    #: that were actually evaluated, plus the document checksum, page number,
    #: witness identities and judge/provider/config provenance.
    table_acceptance_credential: dict | None = None
    #: #1282: THIS reading's text was rewritten by the decimal-point repair
    #: (``UnifiedPipeline._repair_dropped_points``).  A transient provenance link, not data: set on
    #: the one ``PageOutput`` whose bytes were repaired, carried by ``dataclasses.replace`` into
    #: every finalized copy, and absent on any other reading (an older attempt, a native or floor
    #: body built fresh).  A repair is recorded only for an output that carries it, so a
    #: different reading that happens to print the same row is never credited with the repair.
    #: Not in ``to_dict`` / ``from_dict`` (no hash or sidecar changes) and not compared.
    point_repaired: bool = field(default=False, compare=False, repr=False)

    @property
    def word_count(self) -> int:
        return len(self.text.split()) if self.text else 0

    def needs_reprocessing(self) -> bool:
        if self.status == PageStatus.ERROR:
            return True
        return not self.audit_passed

    def to_dict(self) -> dict:
        """Serialize to a JSON-safe dict. Used for content-addressed caching.

        TICKET-A1c (#641): ``table_corroboration`` is omitted entirely (not
        emitted as ``None``) when unset, unlike every other field here. The
        content-addressed hash (``blob_ref`` / ``page_fingerprint``, see
        ``core.cache``) is computed over this exact dict, and this field did
        not exist before this ticket -- emitting it unconditionally would
        change the hash of every already-terminal page in every corpus,
        forcing a spurious reprocess-on-resume for pages that never touch
        row-corroboration. Omitting it when ``None`` keeps non-corroborated
        pages byte-identical to pre-#641 serialization; only a page that
        actually ships a corroboration record changes shape.
        """
        d = {
            "page_num": self.page_num,
            "text": self.text,
            "status": self.status.value,
            "failure_mode": self.failure_mode.value,
            "engine": self.engine,
            "processing_time": self.processing_time,
            "error": self.error,
            "confidence": self.confidence,
            "figures": [f.to_dict() for f in self.figures],
            "audit_passed": self.audit_passed,
            "audit_notes": list(self.audit_notes),
            "escalated_from": self.escalated_from,
            "cost_usd": self.cost_usd,
            "provider_id": self.provider_id,
            "provider_model": self.provider_model,
            "provider_backend": self.provider_backend,
            "skip_reason": self.skip_reason,
            "judge_reason": self.judge_reason,
            "rejection_class": self.rejection_class,
        }
        if self.judge_accepted is not None:
            d["judge_accepted"] = self.judge_accepted
        if self.native_glyph_missing:
            d["native_glyph_missing"] = self.native_glyph_missing
        if self.deterministic_math_checked:
            d["deterministic_math_checked"] = True
        if self.deterministic_math_failed:
            d["deterministic_math_failed"] = True
        if self.table_corroboration is not None:
            d["table_corroboration"] = self.table_corroboration
        # #649: same omit-when-unset convention, same reason -- this field
        # postdates every already-terminal page's sidecar, and emitting it
        # unconditionally would change the content-addressed fingerprint of
        # every page in every corpus, none of which ships recovered prose.
        # Its absence and ``False`` mean the same thing to ``from_dict``.
        if self.scanned_prose_recovered:
            d["scanned_prose_recovered"] = True
        # #1266: omit-when-unset, the same convention and reason as above.
        if self.table_floor_body:
            d["table_floor_body"] = True
            d["table_floor_digest"] = self.table_floor_digest
        # #1156 Part B: omit-when-unset, the same convention and reason as above.
        if self.numbers_withheld:
            d["numbers_withheld"] = self.numbers_withheld
        # #659: same omit-when-empty convention as ``table_corroboration``
        # just above, and for the same reason -- this field postdates every
        # already-terminal page's sidecar, and emitting it unconditionally
        # would change the content-addressed fingerprint of pages that never
        # touch the scanned-table label gate, forcing a spurious resume
        # reprocess across every existing corpus.
        if self.table_label_unverified:
            d["table_label_unverified"] = self.table_label_unverified
        # #1048: same omit-when-empty convention and reason as the field above.
        if self.table_unverifiable:
            d["table_unverifiable"] = self.table_unverifiable
        if self.table_disputed:
            d["table_disputed"] = self.table_disputed
        if self.table_disputed_values:
            d["table_disputed_values"] = list(self.table_disputed_values)
        # #1346: omit-when-unset, like every field above: it postdates every sidecar, and an
        # unconditional key would change the fingerprint of pages that never had a dispute.
        if self.paid_after_witness_dispute:
            d["paid_after_witness_dispute"] = True
        # #1355: same omit-when-unset convention and reason.
        if self.table_witness_corroboration:
            d["table_witness_corroboration"] = self.table_witness_corroboration
        # #1359: same omit-when-unset convention.
        if self.paid_reading_omits_disputed_table:
            d["paid_reading_omits_disputed_table"] = True
        # #625: same omit-when-empty convention, same reason -- this field
        # postdates every already-terminal page's sidecar; emitting it
        # unconditionally would change the content-addressed fingerprint of
        # pages that carry no ditto mark, forcing a spurious resume reprocess.
        if self.table_ditto_columns:
            d["table_ditto_columns"] = self.table_ditto_columns
        # #713: same omit-when-unset convention as every field above, same
        # reason -- both postdate every already-terminal page's sidecar, and
        # emitting them unconditionally would change the content-addressed
        # fingerprint of every page in every corpus (none of which carries a
        # page-judge timeout), forcing a spurious resume reprocess corpus-wide.
        if self.judge_outcome:
            d["judge_outcome"] = self.judge_outcome
        if self.table_acceptance_credential is not None:
            d["table_acceptance_credential"] = self.table_acceptance_credential
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "PageOutput":
        return cls(
            page_num=d["page_num"],
            text=d.get("text", ""),
            status=PageStatus(d.get("status", PageStatus.PENDING.value)),
            failure_mode=FailureMode(d.get("failure_mode", FailureMode.NONE.value)),
            engine=d.get("engine", ""),
            processing_time=d.get("processing_time", 0.0),
            error=d.get("error", ""),
            confidence=d.get("confidence", 0.0),
            figures=[FigureInfo.from_dict(f) for f in d.get("figures", [])],
            audit_passed=d.get("audit_passed", True),
            audit_notes=list(d.get("audit_notes", [])),
            # ``type(...) is bool`` rather than truthiness: a sidecar is parsed
            # JSON, and only a real boolean written by this dataclass counts.
            scanned_prose_recovered=(
                d.get("scanned_prose_recovered")
                if type(d.get("scanned_prose_recovered")) is bool
                else False
            ),
            # #1266 round 3: a real JSON boolean AND a digest of this record's own text, or
            # neither survives -- a sidecar cannot grant floor authority to bytes it carries.
            table_floor_body=_floor_credential_from_record(d),
            table_floor_digest=(
                d.get("table_floor_digest", "") if _floor_credential_from_record(d) else ""
            ),
            numbers_withheld=(
                d.get("numbers_withheld") if type(d.get("numbers_withheld")) is int else 0
            ),
            escalated_from=d.get("escalated_from", ""),
            cost_usd=d.get("cost_usd", 0.0),
            provider_id=d.get("provider_id", ""),
            provider_model=d.get("provider_model", ""),
            provider_backend=d.get("provider_backend", ""),
            skip_reason=d.get("skip_reason", ""),
            judge_reason=d.get("judge_reason", ""),
            rejection_class=d.get("rejection_class", ""),
            native_glyph_missing=d.get("native_glyph_missing", ""),
            deterministic_math_checked=bool(d.get("deterministic_math_checked", False)),
            deterministic_math_failed=bool(d.get("deterministic_math_failed", False)),
            judge_accepted=(
                d.get("judge_accepted") if type(d.get("judge_accepted")) is bool else None
            ),
            table_corroboration=d.get("table_corroboration"),
            table_label_unverified=d.get("table_label_unverified", ""),
            table_unverifiable=d.get("table_unverifiable", ""),
            table_disputed=d.get("table_disputed", ""),
            table_disputed_values=tuple(
                str(v) for v in d.get("table_disputed_values", ()) if str(v)
            ),
            paid_after_witness_dispute=d.get("paid_after_witness_dispute") is True,
            table_witness_corroboration=(
                d.get("table_witness_corroboration")
                if isinstance(d.get("table_witness_corroboration"), dict)
                else None
            ),
            paid_reading_omits_disputed_table=d.get("paid_reading_omits_disputed_table") is True,
            table_ditto_columns=list(d.get("table_ditto_columns", [])),
            # #713: a sidecar is parsed JSON, so both are read defensively --
            # a non-string outcome is no outcome, and a non-dict credential is
            # no credential. Neither may be forged into existence by a shape
            # this dataclass never wrote.
            judge_outcome=(
                d.get("judge_outcome") if isinstance(d.get("judge_outcome"), str) else ""
            ),
            table_acceptance_credential=(
                d.get("table_acceptance_credential")
                if isinstance(d.get("table_acceptance_credential"), dict)
                else None
            ),
        )


@dataclass
class EngineResult:
    """Canonical result from any OCR engine.

    Replaces raw markdown blobs with structured per-page outputs.
    Engines return: status, failure_mode, pages, model_version, cost.
    """

    document_path: Path
    engine: str
    status: DocumentStatus = DocumentStatus.PENDING
    failure_mode: FailureMode = FailureMode.NONE
    pages: list[PageOutput] = field(default_factory=list)
    model_version: str = ""
    cost: float | None = 0.0
    pages_processed: int = 0
    processing_time: float = 0.0
    error: str | None = None
    figures: list[FigureInfo] = field(default_factory=list)
    audit_passed: bool = True
    audit_notes: list[str] = field(default_factory=list)

    @property
    def markdown(self) -> str:
        """Assemble full document text from page outputs."""
        texts = [p.text for p in self.pages if p.text]
        if not texts:
            return ""
        if len(texts) == 1:
            return texts[0]
        return "\n\n---\n\n".join(texts)

    @property
    def word_count(self) -> int:
        return len(self.markdown.split()) if self.pages else 0

    @property
    def success(self) -> bool:
        return self.status == DocumentStatus.SUCCESS


def contract_status_for(result: "EngineResult") -> "Status":
    """The contract ``Status`` this document's outcome maps to.

    GH-177. ``ocr_output_contract.RunOutcome`` documents ONE policy for single
    files and batches alike -- "nonzero if ANY file or page failed, including
    partial documents" -- but only the batch path went through it. Single-file
    `socr process` exited 0 on ``AUDIT_FAILED`` unless the error carried
    ``LOST_CONTENT_NOTE``, so a script wrapping `process` and one wrapping
    `batch` saw OPPOSITE signals for the same document.

    Both paths now derive their status here, so the mapping cannot drift again:

    - ``SUCCESS``                -> COMPLETED (exit 0)
    - ``AUDIT_FAILED``           -> PARTIAL   (exit 1: output written, pages
                                               failed audit -- the contract's
                                               "partial" case exactly)
    - anything else              -> FAILED    (exit 1)

    Lost content is not a separate code: it is already ``AUDIT_FAILED`` and so
    already nonzero. What it changes is the MESSAGE, which the CLI still
    distinguishes -- a run that erased pages must not read like an ordinary
    warning.
    """
    from ocr_output_contract import Status

    if result.success and result.status is DocumentStatus.SUCCESS:
        return Status.COMPLETED
    if result.status is DocumentStatus.AUDIT_FAILED:
        return Status.PARTIAL
    return Status.FAILED
