"""Shared page predicates, selection provenance, and disclosure text."""

from __future__ import annotations

import re
from enum import Enum
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from socr.core.result import PageOutput


def _canonical_mark(n: int, line: str) -> bool:
    """The #1130 grammar: ``> [page N unchecked: <check>=FAIL|UNKNOWN; scope=S; reason=R]``."""
    pattern = rf"> \[page {n} unchecked: [^\];=]+=(?:FAIL|UNKNOWN); scope=[^\];]+; reason=.+\]"
    return re.fullmatch(pattern, line) is not None


def is_canonical_mark(line: str, page_num: int) -> bool:
    """Public accessor for the canonical grammar, argument order as a caller reads it.

    ``_canonical_mark`` keeps the ``(n, line)`` signature every ``MARK_FAMILIES`` predicate
    shares. Callers outside this module use this name instead of the private one, so a
    cross-package private import never has to exist.
    """
    return _canonical_mark(page_num, line)


# TR-3 and the other page floors use a closed, single-line marker.  Keep the
# reason generic because rotated-text and table-emission floors have their own
# marker text, but do not let a malformed/truncated first line pass as a page
# failure.
_PAGE_FAILED_ANY_RE = re.compile(r"^\[page \d+ failed:[^\]\r\n]+\]$")


_PAGE_FAILED_IMAGE_RE = re.compile(r"^!\[[^\]\r\n]*\]\([^\)\r\n]+\)$")


def socr_marker(note: str) -> str:
    """Build one socr marker, guaranteed to match :data:`SOCR_MARKER_RE`.

    Cold review round 4. The recognizer alone was a test oracle: it changed what
    a test compared while every emitter still assembled its own prose, so
    "socr's markers are not content" rested on nothing enforceable. Emitters
    build their marker HERE, which makes the exception a contract -- the
    recognizer cannot miss a marker, because the builder cannot emit one it
    would miss.

    The note is flattened to a single line and stripped of the closing bracket
    that would end the span early. That is what keeps the guarantee true for
    free-form text (a source path, a reason), so a marker may carry detail
    without the detail escaping the marker.
    """
    flattened = " ".join(str(note or "").split()).replace("]", ")")
    return f"[socr: {flattened}]" if flattened else "[socr: ]"


def is_page_failed_marker(text: str) -> bool:
    """True if a page's canonical text is a failure marker (not real content).

    Matches both the original ``[page N failed: no usable OCR output]`` marker
    AND the TR-3 D3 fail-closed variant ``[page N failed: unverifiable table …]``
    (which may be followed by a PNG image ref block).

    GH-371: Returns False if the text contains substantial prose beyond the marker
    and optional image reference, indicating a regional splice with preserved content.
    """
    stripped = text.strip()
    lines = stripped.splitlines()
    if not lines:
        return False

    # A whole-page body is exactly one closed marker, optionally followed by
    # one Markdown image block.  Blank lines are formatting around the optional
    # block; any other text means the marker is a regional splice or malformed
    # output and therefore represents usable page content (or an unknown body).
    marker = lines[0].strip()
    if not _PAGE_FAILED_ANY_RE.fullmatch(marker):
        return False
    content_lines = [line.strip() for line in lines[1:] if line.strip()]
    return len(content_lines) <= 1 and (
        not content_lines or _PAGE_FAILED_IMAGE_RE.fullmatch(content_lines[0]) is not None
    )


def judge_timeout_note(page_num: int) -> str:
    """#713: the in-body disclosure a credentialed timeout page ships.

    The page's status, failure mode and disposition all say what happened, but a
    citation corpus is read as markdown far more often than as a sidecar, so the
    body says it too. Worded to claim exactly what the credential proves and no
    more: the TABLES were accepted against their own witness images; the
    PAGE-level check never completed, so the prose is unverified.
    """
    return socr_marker(
        f"page {page_num}: the page-level judge TIMED OUT and never returned a verdict. "
        "Every table on this page was accepted by the table judge ladder against its own "
        "witness image, and that acceptance is bound to these exact bytes -- but the "
        "page-level check remains INCOMPLETE and the surrounding prose is unverified."
    )


def d3_superseded_note(page_num: int) -> str:
    """The in-body flag a superseded D3 page carries, in the #259 note's shape.

    The page ships a table every rung of the ladder refused, in place of a
    marker that said so in the document itself. Status and audit surfaces carry
    that, but a reader holding only the ``.md`` sees neither, so the flag has to
    be in the body as well. Phrased so it can never match
    ``is_page_failed_marker`` -- this page did not fail, it shipped flagged.
    """
    return (
        f"[page {page_num}: unverifiable table — kept a model reading over the "
        "failed-table marker; the native table region failed verification and no "
        "OCR rung was accepted — verify against the page image before citing]"
    )


#: #263 round 2: the engines whose winning text IS (or embeds) the page's
#: ``PageState.native_text``. ``native`` ships it directly; ``chart_asset``
#: (PP-7) ships ``native_text`` with a whole-page PNG ref appended. A flag that
#: says "this page's native text is not a reading of the page" therefore
#: contradicts a passing winner from EITHER lane, and keying the contradiction
#: guard below on ``engine.startswith("native")`` alone let the chart lane
#: return before the fail-closed floor could run (the #265 review finding).
#: Every other engine label is a real model output and is unaffected.
_NATIVE_TEXT_LANES = ("native", "chart_asset")


def engine_ships_native_text(engine: object) -> bool:
    """Does a winner from this engine ship the page's OWN ``native_text``?

    The public reading of ``_NATIVE_TEXT_LANES``, for callers outside this package. It
    matters wherever a flag about ``native_text`` has to cover the chart lane too, whose
    engine is ``chart_asset`` rather than ``native`` -- the gap #1156 round 1 found, where
    a passing chart winner on a prior-OCR page shipped the whole suspect layer.

    #1192 reads it from the resume ledger for the same reason: on a page whose text layer
    is an earlier OCR run, neither lane's output is an independent READING of the page, so
    neither can be the accepted reading that exception is about.
    """
    return str(engine or "").startswith(_NATIVE_TEXT_LANES)


def retained_prior_ocr_layer(p) -> str:
    """#1156: the earlier OCR layer exactly as the sidecar retains it (``native_text``
    first, else the copy an early born-digital rejection kept). ONE definition, read by
    the sidecar writer and by the masked ending, so the re-finalisation of a finished run
    starts from the same bytes a fresh run masked."""
    return getattr(p, "native_text", "") or getattr(p, "prior_ocr_layer_text", "") or ""


def prior_ocr_layer_found(p) -> bool:
    """#1156: a POSITIVE finding that this page's text layer is an EARLIER OCR run.

    Round 2 draws the line round 1 blurred. Suspicion has two different jobs and they take
    two different flags, so the predicate each gate reads IS the rule:

    * **The suspect layer is never EVIDENCE** -- ``prior_ocr_layer_suspect``, the union,
      which includes a FAILED scan. Nothing may pass, corroborate or credential a reading
      on the strength of this page's own text layer. Removing trust is always allowed,
      even when the result is that a model reading falls to the floor.
    * **The layer's OWN text is withheld only on a POSITIVE finding** -- this predicate.
      "Unknown" is not a finding, so on a failed scan alone the page keeps its layer under
      the mark (the recorded exception, measured at 0 of 318 probe pages) and every lane
      keeps its own artefacts: the chart figure link, the prose around table markers, the
      math splices. Round 1 wired four destructive gates to the union and a detector
      hiccup therefore deleted born-digital content (Argon 2.2, Grok P1).
    * **Routing to a model may use the union**, because it only ADDS a reading; the math
      gate in ``orchestrator`` keeps it.
    """
    return bool(
        getattr(p, "prior_ocr_layer", False) or getattr(p, "invisible_text_over_raster", False)
    )


#: Banner stamped above prose recovered by ``native_prose_floor_text``. The
#: page is still an unverified scan whose table was withheld, and the body no
#: longer starts with a failure marker, so the flag is what tells a reader --
#: and ``is_page_failed_marker``, which correctly stops calling this page
#: marker-only -- that these paragraphs are unverified. Deliberately NOT
#: matched by ``_PAGE_FAILED_ANY_RE``: this page ships content.
#: #1144: the page-KIND word. The lane now serves structure-class floors on
#: BORN-DIGITAL pages (Coca-Cola CDP 2022 p77, and the 674 corpus pages the
#: replay found), where "scan" is simply false -- Herbst-Johannsen p43 is a
#: born-digital page of three charts and opened "unverified scan". The rest of
#: the sentence is identical, so the two banners mean the same thing about the
#: same evidence; only the noun tracks the page type.
_PROSE_RECOVERY_TAIL = (
    " — the paragraphs below are this page's own text layer; every numeric row is withheld]"
)


SCANNED_PROSE_RECOVERED_FLAG = "[page {page_num}: unverified scan" + _PROSE_RECOVERY_TAIL


BORN_DIGITAL_PROSE_RECOVERED_FLAG = "[page {page_num}: unverified extraction" + _PROSE_RECOVERY_TAIL


#: #1266 merge gate (Fable P2): the KEEP-SENTENCES body (owner ruling 2026-11-05) ships a
#: digit-bearing line whose words outnumber its numerals, so "every numeric row is
#: withheld" is false under it. That body -- the born-digital geometry floor, the only
#: caller passing ``keep_sentences=True`` -- gets its own truthful tail. The scan banner and
#: the born-digital any-digit banner (the #1155 chart floor) keep their bytes, which are
#: true of their bodies, and every frozen body carrying the old form is still recognised.
_KEEP_SENTENCES_PROSE_RECOVERY_TAIL = (
    " — the paragraphs below are this page's own text layer; table boxes and "
    "numeral-dense lines are withheld, sentences carrying figures ship unchecked]"
)


BORN_DIGITAL_KEEP_SENTENCES_FLAG = (
    "[page {page_num}: unverified extraction" + _KEEP_SENTENCES_PROSE_RECOVERY_TAIL
)


#: Every form of the withholding banner. ``core.table_counts`` counts a
#: prose-recovery page by matching this banner, and it built its pattern from
#: the scan form's literal text -- so a second form added without touching it
#: would have gone UNCOUNTED, silently, on exactly the 674 pages #1144 adds.
#: Enumerated here, matched by an alternation there, and pinned by a test that
#: every member matches, so a third form cannot be invisible either.
PROSE_RECOVERED_FLAGS = (
    SCANNED_PROSE_RECOVERED_FLAG,
    BORN_DIGITAL_PROSE_RECOVERED_FLAG,
    BORN_DIGITAL_KEEP_SENTENCES_FLAG,
)


#: Banner for the OTHER shape ``native_prose_floor_text`` recovers: a scan that
#: reached the table floor whose native layer prints no numeral anywhere, so
#: there is no numeric band to withhold and nothing the marker can stand in
#: place of. #652 round 11 (Astra's ruling, 2026-09-10): such a page still has
#: trusted text, and collapsing it to the bare marker is an avoidable loss.
#: What ships is the page's own baseline lines, verbatim, and this banner says
#: exactly that -- the lines are UNVERIFIED and no table here was verified. It
#: claims nothing about a table having been read, which is the claim the
#: withholding banner's "every numeric row is withheld" would falsely imply on
#: a page that withheld nothing.
_NATIVE_TEXT_TAIL = (
    " — the lines below are this page's own text layer, verbatim and unverified; "
    "no table on this page could be verified]"
)


SCANNED_NATIVE_TEXT_FLAG = "[page {page_num}: unverified scan" + _NATIVE_TEXT_TAIL


BORN_DIGITAL_NATIVE_TEXT_FLAG = "[page {page_num}: unverified extraction" + _NATIVE_TEXT_TAIL


#: Both forms of the no-numeral banner, for the same reason as
#: ``PROSE_RECOVERED_FLAGS`` above.
NATIVE_TEXT_FLAGS = (SCANNED_NATIVE_TEXT_FLAG, BORN_DIGITAL_NATIVE_TEXT_FLAG)


#: Both recovery shapes together, for the consumers that do not care which it is.
#:
#: ``PROSE_RECOVERED_FLAGS`` and ``NATIVE_TEXT_FLAGS`` are #1144's (two members each: the
#: scan wording and the born-digital "unverified extraction" one). #1145 had declared
#: single-member versions of the same two names on its own branch, for the same reason, and
#: #1144's superseded them in the merge -- the point of both was that every consumer asking
#: "is this line one of this lane's banners" iterates a TUPLE rather than naming members,
#: because the failure is silent in both directions: a form the meter does not recognise
#: makes a marked page count as unmarked, and a form the restore path does not recognise
#: replaces a recovered page's prose with the bare failed-table marker on the next run.
PROSE_RECOVERY_FLAGS: tuple[str, ...] = (*PROSE_RECOVERED_FLAGS, *NATIVE_TEXT_FLAGS)


def _is_prose_recovery_body(text: str, page_num: int) -> bool:
    """Whether *text* is a body this module's prose-recovery lane authored.

    #1144 round 4: factored out of ``_is_restored_prose_recovery`` so the structure-class
    ending can record the recovery from the SAME evidence the restore path reads -- the
    banner this module stamps, in every one of its forms -- rather than from a separate flag
    that could disagree with the bytes. These banners are socr's own and no model attempt
    can forge them.

    #1145: the banner must be at the top of the BODY, not at byte 0 of the text, and the fix
    lives HERE rather than in the restore path alone so both callers get it. This lane's
    page ships real prose, and the ``scanned_flag`` family covers only the four table checks
    -- so an uncovered clause (a judge refusal, measured on the #1129 fixture in
    ``tests/test_gh649_scanned_prose_recovery.py``) writes a canonical line above the
    banner, and a bare ``startswith`` would then call the page NOT a recovery and replace
    its whole recovered text with the bare failed-table marker on the next run. That is the
    same resume loss #649 round 2 closed, reached through a new door, and it is content
    loss: the prose this lane exists to save.

    Only this module's OWN canonical lines are skipped, and only lines carrying THIS page's
    number: ``is_canonical_mark`` is page-strict, where ``CANONICAL_MARK_RE`` alone matches
    any page number and so would skip a line about page 9 above page 4's banner. Not "any
    leading line", which would be the forgeable rule the caller's docstring rejects -- a
    model echoing a banner mid-body is still not reached, because the first non-canonical
    line is what is tested.
    """
    body = text or ""
    # ``while body``, not ``while True`` (#1155 round 4). On an EMPTY or whitespace-only
    # body, ``"".partition("\n")`` returns ``("", "", "")``: the head is blank, ``sep`` is
    # empty, so the loop reassigned ``body = ""`` and span forever at 100% CPU. It was
    # latent while every caller passed a body that always carried at least a marker line;
    # round 4 added a caller that passes a SAVED fragment, which can be empty, and
    # ``tests/test_1100_blank_pages.py`` then hung the whole suite for 55 minutes. An
    # empty body carries no banner, so falling out here and returning False is also the
    # right answer.
    while body:
        head, sep, rest = body.partition("\n")
        if not head.strip():
            body = rest if sep else ""
            continue
        if is_canonical_mark(head.strip(), page_num):
            body = rest if sep else ""
            continue
        break
    return any(
        body.startswith(flag.format(page_num=page_num))
        for flag in (*PROSE_RECOVERED_FLAGS, *NATIVE_TEXT_FLAGS)
    )


class SelectionProvenance(str, Enum):
    """R7: which of ``_select_page_output_tagged``'s endings shipped this page.

    The cascade is 16 returns and **zero loops** (AST-verified), so exactly one
    ending runs per page and this tag is a total, exclusive classification of the
    SHIP axis. It is deliberately not a classification of the page: orthogonal
    alerts (``value_drift``, ``fabricated_ref``, ``text_grid_rejected``) co-occur
    with a page that ships perfectly well and are NOT members here.

    **It names the ending SELECTION took, not the final shipped bytes.**
    ``_winning_page_output`` applies ``_apply_table_emission_guard`` after the tag
    is dropped, and that guard can replace any selected output with a failure
    marker (``FailureMode.TABLE_EMISSION_INVALID``). A page tagged
    ``PASSING_BEST_OUTPUT`` can therefore still ship a marker. Consumers that need
    "what shipped" must still inspect the emitted text; the tag answers "which
    branch chose it".

    The tag exists so callers stop re-deriving "which branch shipped?" with mirror
    predicates that must be kept in lockstep with this function -- the drift that
    ``_reaches_structure_class_branch`` was written to repair. It is INTERNAL:
    ``_select_page_output`` drops it, so every existing caller sees byte-identical
    output.

    Order of definition follows the cascade's own order, which is the only
    authority on precedence. In particular ``CORRUPT_MATH_HYBRID`` outranks the
    model-kept endings; nothing in the codebase had to state that before, and
    re-deriving it elsewhere would mean inventing it.
    """

    #: native+math hybrid attempt kept over the ladder winner
    CORRUPT_MATH_HYBRID = "corrupt_math_hybrid"
    #: the ladder's passing best_output ships clean -- the ordinary success
    PASSING_BEST_OUTPUT = "passing_best_output"
    #: scanned page, source-evidence table check failed: fail-closed marker.
    #: ("D3" in the surrounding identifiers is Option D3 of the 2026-06-17 table-repair
    #: design menu -- a numbered choice, carrying no meaning. Named for what it does.)
    UNVERIFIABLE_TABLE_SCANNED = "unverifiable_table_scanned"
    #: #262: same conjunction, but an attempt authored a grid -- the model reading is
    #: kept over the fail-closed marker, shipped flagged
    UNVERIFIABLE_TABLE_MODEL_KEPT = "unverifiable_table_model_kept"
    #: born-digital page whose native table failed verification: fail-closed marker
    UNVERIFIABLE_TABLE_NATIVE = "unverifiable_table_native"
    #: rotated-text extraction shredded the native layer: fail-closed marker
    ROTATED_TEXT_SHREDDED = "rotated_text_shredded"
    #: #1027: invisible OCR layer over a raster scan, model ladder accepted nothing:
    #: fail-closed marker (neither the layer nor the rejected reading ships)
    #: #1156 Part B (owner ruling 2026-10-17): an earlier OCR layer, no reading of the
    #: page accepted, and the layer READS -- its prose ships with every number withheld,
    #: the original retained off the page. Declared FIRST of the three because the enum
    #: mirrors the cascade's return order and this branch is tried before #1027's floor
    #: and Part A's: those two keep only the layers in which no word survives.
    PRIOR_OCR_LAYER_MASKED = "prior_ocr_layer_masked"
    INVISIBLE_SCAN_UNREAD = "invisible_scan_unread"
    #: #1156: the page's text layer is an EARLIER OCR run and no reading of the page was
    #: accepted (rejected, or none ever ran): fail-closed marker plus the page image.
    #: Neither the layer, nor its numbers, nor the rejected reading ships; the layer is
    #: retained in the sidecar for a later comparison. Declared AFTER the #1027 member
    #: because the enum mirrors the cascade's return order and this branch is tried
    #: second -- #1027 keeps the render-mode family it already owns.
    PRIOR_OCR_LAYER_UNREAD = "prior_ocr_layer_unread"
    #: #259: ladder accepted nothing but the model produced a table -- kept flagged
    FLAGGED_MODEL_KEPT = "flagged_model_kept"
    #: TICKET-A1c (#641): the winner came from A1b's row-corroboration fallback
    #: (the strict grid-authored pool was empty) -- ships WARNING /
    #: ``FailureMode.HEADER_BINDING_UNVERIFIED`` UNCONDITIONALLY, regardless of
    #: the candidate's own ``audit_passed``, because only its ROW shape was ever
    #: checked, never its HEADER/column binding. Deliberately a SEPARATE member
    #: from ``STRUCTURE_CLASS_GRID_FLAGGED`` (R7: two endings must never share
    #: one tag) even though both map to the same base disposition below -- they
    #: are different SHIP reasons (a rescued fallback candidate vs. an
    #: ordinarily-authored one the judge rejected).
    STRUCTURE_CLASS_GRID_CORROBORATED = "structure_class_grid_corroborated"
    #: structure-class: an attempt authored a grid and it passed audit
    STRUCTURE_CLASS_GRID_PASSING = "structure_class_grid_passing"
    #: structure-class: grid winner kept but demoted to WARNING
    STRUCTURE_CLASS_GRID_FLAGGED = "structure_class_grid_flagged"
    #: #713 round 2: the credentialed page RESTORED from the ledger and selected
    #: again at assemble time. Its body is already finalized (candidate plus the
    #: disclosure notes), verified against the credential's ``finalized_sha256``
    #: and shipped VERBATIM, so a resumed document is byte-identical to the run
    #: that first shipped it. Its own member rather than a reuse of the fresh
    #: ending below: that one MINTS the shipped body, this one only re-verifies
    #: bytes that already exist, and conflating them would let a second note be
    #: appended on every resume.
    STRUCTURE_CLASS_JUDGE_TIMEOUT_RESTORED = "structure_class_judge_timeout_restored"
    #: #713: structure-class, and the ONE candidate that authored a grid had its
    #: PAGE judge time out -- no verdict, negative or positive -- while the table
    #: judge ladder positively accepted every table it emits, under a credential
    #: bound to these exact bytes. Ships the candidate demoted to WARNING /
    #: ``JUDGE_TIMEOUT_LADDER_ACCEPTED``. Deliberately its own member rather than
    #: a reuse of ``STRUCTURE_CLASS_GRID_FLAGGED``: that one means "the judge
    #: looked and refused", this one means "the judge never answered", and the
    #: two must never be counted as the same ship reason.
    STRUCTURE_CLASS_JUDGE_TIMEOUT_CREDENTIALED = "structure_class_judge_timeout_credentialed"
    #: structure-class (iii): no attempt authored a grid -- fail-closed floor
    #: (whole-page marker + image ref; no native byte ships)
    STRUCTURE_CLASS_FLOOR = "structure_class_floor"
    #: #713: the SAME fail-closed floor, for the page whose only grid candidate
    #: carries the typed page-judge timeout and whose credential did not verify
    #: (or was never minted). Split from ``STRUCTURE_CLASS_FLOOR`` because the
    #: floor's own reason is the thing #713 is about: "every candidate was
    #: refused or absent" and "nothing ever judged the candidate" are different
    #: facts and demand different operator actions.
    STRUCTURE_CLASS_PAGE_JUDGE_TIMEOUT_FLOOR = "structure_class_page_judge_timeout_floor"
    #: #714 round 2: the SAME fail-closed floor again, for the page whose only
    #: corroborating grid candidate is a TEXT table -- prose cells with a small
    #: numeric subset -- which A1b's row-shape reconciliation cannot speak for.
    #: Split from ``STRUCTURE_CLASS_FLOOR`` on #713's grounds: "every candidate
    #: was refused or absent" and "one candidate corroborated numerically but
    #: that is not evidence for its prose" are different facts and demand
    #: different operator actions (here: a completed page acceptance, or a
    #: table-acceptance credential).
    STRUCTURE_CLASS_TEXT_TABLE_FLOOR = "structure_class_text_table_floor"
    #: every reading was refused, but one lacked a single Greek family and nothing else, and
    #: the native layer it would lose to is garbled: that reading ships WARNING.
    GLYPH_SHORT_MODEL_KEPT = "glyph_short_model_kept"
    #: every reading was refused by the VLM page judge, one non-table reading passed all
    #: deterministic completeness/heuristics/math checks, and the native layer it would lose
    #: to has positive byte/glyph corruption: that reading ships WARNING under #1129 banner.
    JUDGE_REJECTED_MODEL_KEPT = "judge_rejected_model_kept"
    #: #1004: the SAME native-as-fallback ending for a page whose model read was never
    #: judged (page judge timeout) and whose native layer is known bad. Split from
    #: NATIVE_FALLBACK so it has its own bucket, event and CLI line and is counted once.
    NATIVE_UNTRUSTED_JUDGE_TIMEOUT = "native_untrusted_judge_timeout"
    #: native layer deficient, recovery tried and never passed: native as FALLBACK,
    #: shipped WARNING / audit_passed=False
    NATIVE_FALLBACK = "native_fallback"
    #: the SAME ending, undemoted: a born-digital page with native text and no
    #: distrust flag ships ordinary native SUCCESS. Split from NATIVE_FALLBACK
    #: because that ending's ``native_demoted`` switch produces two dispositions
    #: from one return -- tagging both as "fallback" would have made part two
    #: count every clean --native-only page as a fallback page, flipping the
    #: document to AUDIT_FAILED and emitting fallback warnings for healthy pages.
    NATIVE_CLEAN = "native_clean"
    #: text recovered from a whole-document attempt, split on ``## Page N``
    WHOLE_DOC_SECTION = "whole_doc_section"
    #: a per-page attempt that failed audit still beats an empty page
    BEST_OUTPUT_UNVERIFIED = "best_output_unverified"
    #: best_output was cleared; the rejected text in ``attempts`` ships flagged
    BEST_ATTEMPT_FLAGGED = "best_attempt_flagged"
    #: nothing anywhere produced text: explicit failure marker, never a silent gap
    NO_TEXT_MARKER = "no_text_marker"


def _positive_judge_refusal_evidence(output: PageOutput) -> bool:
    """True when the page judge refused, not when C3 demoted a judge-accepted winner.

    ``judge_accepted is True`` vetoes any stale ``rejection_class`` left on a
    #1048-promoted winner. Refusal is ``judge_accepted is False``, or
    ``judge_accepted is None`` with a non-empty ``rejection_class`` (legacy
    sidecars). ``judge_reason`` is banner text only, never evidence.
    """
    if getattr(output, "judge_accepted", None) is True:
        return False
    if getattr(output, "judge_accepted", None) is False:
        return True
    return bool((getattr(output, "rejection_class", "") or "").strip())


#: Endings that already ship an equivalent top-of-page disclosure on refused bytes.
#: Every other provenance gets the #1129 unaccepted banner when refusal evidence
#: is present (fail-closed by default — new provenances are covered without an
#: allowlist). Each member is pinned by a test that its own mark is present.
_UNACCEPTED_OUTPUT_MARK_EXCLUDED_PROVENANCES: frozenset[SelectionProvenance] = frozenset(
    {
        # Marker-first or native-recovery bodies (#649 / #652): no model prose
        # above the ending's own top disclosure.
        SelectionProvenance.NO_TEXT_MARKER,
        SelectionProvenance.UNVERIFIABLE_TABLE_NATIVE,
        SelectionProvenance.UNVERIFIABLE_TABLE_SCANNED,
        SelectionProvenance.ROTATED_TEXT_SHREDDED,
        SelectionProvenance.INVISIBLE_SCAN_UNREAD,
        # #1156: same reason as the #1027 member above -- the floor DELETED the rejected
        # reading, so "socr kept this model reading" would describe a body that is not
        # there.
        SelectionProvenance.PRIOR_OCR_LAYER_UNREAD,
        SelectionProvenance.STRUCTURE_CLASS_FLOOR,
        SelectionProvenance.STRUCTURE_CLASS_PAGE_JUDGE_TIMEOUT_FLOOR,
        SelectionProvenance.STRUCTURE_CLASS_TEXT_TABLE_FLOOR,
    }
)


#: Selection endings whose shipped body is a MODEL reading (not the native text layer).
#: Deliberately excludes CORRUPT_MATH_HYBRID (native text with spliced regions: its
#: coverage is exactly what the accounting judges) and BEST_OUTPUT_UNVERIFIED /
#: BEST_ATTEMPT_FLAGGED / WHOLE_DOC_SECTION, whose bytes may be native.
_MODEL_READING_PROVENANCES = frozenset(
    {
        SelectionProvenance.PASSING_BEST_OUTPUT,
        SelectionProvenance.UNVERIFIABLE_TABLE_MODEL_KEPT,
        SelectionProvenance.FLAGGED_MODEL_KEPT,
        SelectionProvenance.GLYPH_SHORT_MODEL_KEPT,
        SelectionProvenance.JUDGE_REJECTED_MODEL_KEPT,
        SelectionProvenance.STRUCTURE_CLASS_GRID_CORROBORATED,
        SelectionProvenance.STRUCTURE_CLASS_GRID_PASSING,
        SelectionProvenance.STRUCTURE_CLASS_GRID_FLAGGED,
        SelectionProvenance.STRUCTURE_CLASS_JUDGE_TIMEOUT_RESTORED,
        SelectionProvenance.STRUCTURE_CLASS_JUDGE_TIMEOUT_CREDENTIALED,
    }
)


def native_math_damage_ships(output: PageOutput, provenance: SelectionProvenance | None) -> bool:
    """#1005: does the native text layer's math-glyph damage reach the shipped bytes?

    The native-damage accounting describes the NATIVE text. When a model reading
    replaced it the page owes the damage no status: it takes that reading's own
    status. ``None`` (unknown ending) and every ending that may carry native bytes
    answer True, so the answer errs toward keeping the warning. A model body that
    still carries private-use codepoints shipped the damage regardless of author.
    """
    from socr.core.born_digital import count_pua_chars

    if provenance not in _MODEL_READING_PROVENANCES:
        return True
    engine = str(output.engine or "")
    if engine.startswith("native") or engine == "chart_asset":
        return True
    return count_pua_chars(output.text or "") > 0


def _base_engine_name(engine: str) -> str:
    """Strip the ``consensus(<engine>)`` wrapper to the underlying engine name.

    The LLM-consensus producer labels its output ``consensus(qwen)`` etc., which
    does not match any ``EngineResult.engine`` key in the model/fingerprint maps.
    Stripping the wrapper lets the fingerprint resolve the real model/prompt for
    the consensus-frozen page instead of recording an empty determinant.
    """
    if engine.startswith("consensus(") and engine.endswith(")"):
        return engine[len("consensus(") : -1]
    return engine
