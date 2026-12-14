"""W3-03: text-layer, prior-OCR, control-byte, and numeric-layer verdict checks."""

from __future__ import annotations

import re
from collections import Counter
from typing import Any

from socr.core.marks import SCOPE_PAGE, Check, CheckResult, line_is_mark
from socr.core.native_numeric_defects import has_unresolved_native_numeric_defect
from socr.core.page_predicates import (
    _base_engine_name,
    _is_prose_recovery_body,
    engine_ships_native_text,
    is_page_failed_marker,
    prior_ocr_layer_found,
    retained_prior_ocr_layer,
)
from socr.core.pass_trace import (
    PRIOR_OCR_AGREEMENT_REASON,
    SCOPE_TABLE_ROWS,
    CheckOutcome,
    TraceEntry,
    TraceResult,
    VerdictClause,
    _found,
    _not_applicable,
    _not_run,
    _passed,
)
from socr.core.result import FailureMode, PageOutput, PageStatus

#: Failure modes that name their own failed check. A mode absent from this map falls to
#: ``_fallback_clause`` rather than being guessed at.
#: #1156 / #1262: why a page whose text layer is an earlier OCR run is never CHECKED. The
#: reason depends on what shipped. The prior layer itself has not been re-read at all; a
#: model reading of the page image is ONE reading, and nothing independent agreed with it
#: (Part B's escape). The status is the same either way, only the explanation differs.
PRIOR_OCR_NATIVE_REASON = "earlier OCR, not re-read"
PRIOR_OCR_MODEL_REASON = "read once from the image, no second reading agreed"


def _flag(p: Any, name: str) -> bool:
    return bool(getattr(p, name, False))


def _is_model_reading(output: PageOutput) -> bool:
    """Whether *output* is a model's reading of the page image (#1185's engine set).

    The consensus producer labels its winner ``consensus(<engine>)``; that is still a model
    reading, so the wrapper is stripped first (cubic, PR #1263 review)."""
    return engine_is_model_reading(output.engine or "")


def engine_is_model_reading(engine: str) -> bool:
    """:func:`_is_model_reading` for a bare engine label (the refinalize tool has no
    ``PageOutput`` yet and must gate a page exactly as a fresh run does)."""

    return _base_engine_name(engine) in model_reading_engines()


#: #1185: the demotion modes of the ``text_layer_numbers`` clause, and the check each one
#: records. Both are permanent (``PERMANENTLY_UNRESOLVABLE_MODES``).
TEXT_LAYER_NUMBERS_MODES: dict[FailureMode, Check] = {
    FailureMode.NUMBERS_DISAGREE_WITH_TEXT_LAYER: Check.TEXT_LAYER_NUMBERS,
    FailureMode.NUMBERS_UNCHECKED: Check.TEXT_LAYER_NUMBERS,
}

#: #1218: the demotion mode of the ``text_layer_drops`` clause. Kept apart from
#: ``TEXT_LAYER_NUMBERS_MODES`` because the two checks say different things (a number the
#: reading SHIPS vs a number it OMITS); every consumer that must treat the three modes alike
#: (the resume WARNING guard, the status-explained test) reads ``NUMBER_CHECK_MODES``.
TEXT_LAYER_DROPS_MODES: dict[FailureMode, Check] = {
    FailureMode.NUMBERS_DROPPED_FROM_READING: Check.TEXT_LAYER_DROPS,
}
NUMBER_CHECK_MODES: dict[FailureMode, Check] = {
    **TEXT_LAYER_NUMBERS_MODES,
    **TEXT_LAYER_DROPS_MODES,
}
#: #1294: the demotion mode of the ``text_layer_words`` clause.
TEXT_LAYER_WORDS_MODES: dict[FailureMode, Check] = {
    FailureMode.WORDS_MISSING_FROM_PAGE: Check.TEXT_LAYER_WORDS,
}
#: #1409: the demotion modes of the ``second_reader_numbers`` clause (FAIL, UNKNOWN).
SECOND_READER_MODES: dict[FailureMode, Check] = {
    FailureMode.NUMBERS_DISAGREE_WITH_SECOND_READER: Check.SECOND_READER_NUMBERS,
    FailureMode.SECOND_READER_UNUSABLE: Check.SECOND_READER_NUMBERS,
}
#: Every mode a text-layer clause demotes a page with, for the consumers that treat them
#: alike (the resume WARNING guard, ``_mode_is_explained``).
LAYER_CHECK_MODES: dict[FailureMode, Check] = {
    **NUMBER_CHECK_MODES,
    **TEXT_LAYER_WORDS_MODES,
    # #1306: the control-byte clause is a fact about the page's own layer too.
    FailureMode.CONTROL_BYTES_REPLACED: Check.CONTROL_BYTES,
    # #1409: not a layer check (the witness is a second reading of the image), and treated
    # alike by both consumers: the status is explained when the clause is present, and the
    # modes are written only by the verdict demotion of a SUCCESS page.
    **SECOND_READER_MODES,
}

#: #1183 pass trace reasons. Named, not inlined: tests and the scoreboard read them by value.
NO_PROVIDER_LADDER_REASON = "no provider ladder in this run"


def _prior_ocr_layer_clause(output: PageOutput, p: Any) -> VerdictClause | None:
    """#1156: this page's text layer is an earlier OCR run, and nothing checked it.

    #1050's ink-vs-text coverage shows the layer covers the page's ink; it cannot show the
    layer is RIGHT, and on a scan that layer is a previous OCR run's reading, not the
    document's own characters. Measured on the Fed pilot: 63 of 79 scanned pages shipped
    one unverified prior reading and the meter counted every one CHECKED.

    So the page is demoted and marked. Part A has no comparator, so there is no record a
    page could carry to earn its way out of this clause: one reading of a scan is one
    reading, and the page is MARKED. (Part B adds the agreement record and the escape.)

    Round 3 (Argon): this covers a MODEL winner too. Restricting it to native winners
    left a qwen reading of such a scan shipping SUCCESS with no mark at all, while the
    meter's own rule flagged the same page ``prior_ocr_unchecked`` -- the page and the
    meter disagreeing about whether anything checked it. One reading of a scan, whoever
    produced it, is one reading.
    """
    return _prior_ocr_layer_outcome(output, p).clause


#: The audit event a document records for each page confirmed this way (#1381), and the sidecar key.
PRIOR_OCR_AGREEMENT_KIND = "prior_ocr_layer_agreement"
PRIOR_OCR_AGREEMENT_EVENT_DETAIL = (
    "this page's text layer is an earlier OCR run; a fresh reading of the page image agrees with "
    "it exactly (every word, short token, number as written, in order), so the page is confirmed "
    "by agreement with a prior OCR layer. The layer itself is still not evidence: no other check "
    "reads it (#1381)"
)
#: Engines whose reading cannot be shown independent of the page's embedded layer from this code:
#: marker is handed a one-page PDF and reads the embedded layer unless ``--force-ocr``
#: (``engines/marker.py``: ``fingerprint_determinants``, ``_build_command``).
LAYER_DEPENDENT_ENGINES = frozenset({"marker"})


def _same_digits_and_short_tokens(reading: str, reference: str) -> bool:
    """The #1378/#1379 comparison, one definition: the raw digit characters and the short tokens
    (``II``, ``C``, ``XIII``, ``\u00bd``), each in order, are equal."""
    from socr.tables.layer_words import short_tokens_in_order

    return _digit_characters(reading) == _digit_characters(reference) and short_tokens_in_order(
        reading
    ) == short_tokens_in_order(reference)


def _reading_matches_layer_exactly(reading: str, layer: str) -> bool:
    """Exact agreement: the two texts are the same sequence of whitespace-separated tokens,
    every character of every token equal.

    The ONLY normalisation is splitting on Unicode whitespace (``str.split()``): a line break,
    an indent or a run of spaces is layout, not a character of the text. Nothing else is
    folded or dropped: not punctuation, not a sign, a dash variant, a currency or percent mark,
    a comparison operator, a bracket, a Markdown mark, nor a hyphenated line break (refused
    outright, since whether its halves are one word is a guess). Splitting on whitespace and
    not deleting it keeps ``10 2`` apart from ``102``. This is finer than #1379's digits,
    short-token and word conjunction (it implies every part of it), so that conjunction is not
    repeated here; ``missing_words`` is not used because it rescues hyphen joins, ligatures and
    fused words on purpose and is one-directional."""
    from socr.tables.layer_words import has_line_break_hyphen

    if has_line_break_hyphen(reading) or has_line_break_hyphen(layer):
        return False
    return reading.split() == layer.split()


def prior_ocr_layer_agreement(output: PageOutput, p: Any) -> bool:
    """#1381: whether this scanned page's earlier OCR layer is confirmed by an independent reading.

    Every condition, fail-closed:

    * the layer is a POSITIVE finding (``prior_ocr_layer_found``) and neither detector scan failed
      (``prior_ocr_layer_scan_failed``, ``invisible_text_scan_failed`` stay UNKNOWN);
    * the shipped page is a model reading from an engine that reads the rendered page image
      (``_is_model_reading``: a native lane, a chart picture, ``reconciled(...)`` and
      ``native+equations`` are not), never :data:`LAYER_DEPENDENT_ENGINES`, and it is the page's
      own page-major attempt (``p.best_output``), not a slice of a whole-document run, which hands
      the engine the PDF and its layer;
    * the output is not a floor body (``table_floor_body``, ``scanned_prose_recovered``, ERROR),
      which carries the layer's own prose under the model's engine label, and no layer slice was
      spliced into the text after the reading (``layer_text_spliced``);
    * completeness: the scan's ink is accounted for by the layer's character boxes
      (``text_hidden_layer_ink_accounted``, :func:`socr.core.text_coverage.page_ink_is_fully_accounted`
      with the raster allowed, because the ink-vs-VISIBLE-layer fact of #1378 is never true on a
      scan: the raster is the page). Without it a layer that is a fragment of the page would
      agree with a reading that is the same fragment;
    * KNOWN LIMIT (#1383, accepted in the owner's ruling): the completeness fact is about ink
      OUTSIDE the layer's character boxes. Ink UNDER a box is never checked, so the same mistake
      in both readings passes: raster ``(7)`` with layer ``7`` whose box covers it and a reading
      ``7``, likewise ``-7`` and ``1.5`` read as ``15``; small print inside a large box and a
      superscript inside a line box are accounted; a lone mark smaller than the residual size
      floor outside every box is not seen. Each needs the old OCR and the fresh reading to
      make the same error. Two readings can agree and both be wrong.
    * the retained layer is non-empty and the SHIPPED text (every line of it: nothing is excluded
      from the comparison, so nothing ships that was not compared) is exactly the layer
      (:func:`_reading_matches_layer_exactly`).
    """

    if not (_flag(p, "prior_ocr_layer_suspect") and prior_ocr_layer_found(p)):
        return False
    if (
        _flag(p, "prior_ocr_layer_scan_failed")
        or _flag(p, "invisible_text_scan_failed")
        or has_unresolved_native_numeric_defect(p)
    ):
        return False
    if not _is_model_reading(output):
        return False
    engine = _base_engine_name(output.engine or "")
    if engine in LAYER_DEPENDENT_ENGINES:
        return False
    attempt = getattr(p, "best_output", None)
    if attempt is None or _base_engine_name(getattr(attempt, "engine", "") or "") != engine:
        return False
    if (
        output.status is PageStatus.ERROR
        or getattr(output, "table_floor_body", False)
        or getattr(output, "scanned_prose_recovered", False)
        or _flag(p, "layer_text_spliced")
    ):
        return False
    if not _flag(p, "text_hidden_layer_ink_accounted"):
        return False
    layer = retained_prior_ocr_layer(p)
    if not isinstance(layer, str) or not layer.strip():
        return False
    return _reading_matches_layer_exactly(output.text or "", layer)


PRIOR_OCR_NO_LAYER_REASON = (
    "this page has no text layer of its own, so none can be an earlier OCR run"
)
PRIOR_OCR_PASS_REASON = "page analysis found no earlier-OCR layer on this page's own text layer"


def _prior_ocr_layer_outcome(output: PageOutput, p: Any) -> CheckOutcome:
    """:func:`_prior_ocr_layer_clause` with its outcome. The page analysis scans every page
    (``BornDigitalDetector.assess``), and a failed scan counts as suspect, so a page that has
    its own layer and is not suspect is a recorded negative, not an absence."""
    if _flag(p, "prior_ocr_layer_suspect"):
        if prior_ocr_layer_agreement(output, p):
            return _passed(Check.PRIOR_OCR_LAYER, reason=PRIOR_OCR_AGREEMENT_REASON)
        return _found(
            VerdictClause(
                check=Check.PRIOR_OCR_LAYER,
                result=CheckResult.UNKNOWN,
                scope=SCOPE_PAGE,
                reason=PRIOR_OCR_MODEL_REASON
                if _is_model_reading(output)
                else PRIOR_OCR_NATIVE_REASON,
            )
        )
    own = getattr(p, "own_layer_text", "")
    if not (_flag(p, "is_born_digital") or (isinstance(own, str) and own.strip())):
        return _not_applicable(Check.PRIOR_OCR_LAYER, PRIOR_OCR_NO_LAYER_REASON)
    return _passed(Check.PRIOR_OCR_LAYER, reason=PRIOR_OCR_PASS_REASON)


#: #1185: the engines whose output is a MODEL READING of the page, by positive evidence:
#: the reading engines socr can be configured with. A native lane, a chart picture, a blank
#: receipt or an equation crop is not a reading of the page's characters by a model, and a
#: native lane compared with its own layer would agree by construction.
#: Legacy engine labels stamped on finished-run sidecars by
#: ``socr-refinalize-tables`` before ``_shipped_engine_name`` normalised non-gemini
#: winners to ``"vllm"``. Each named a model's reading of the page image, so a
#: page shipped under one of these labels is still checked AS a model reading (#1510:
#: ``"lighton"`` was silently skipped by ``socr-refinalize-own-text``).
#: ``"qwen3vl"`` is deliberately absent: it was never a shipped-engine label
#: (``_shipped_engine_name`` normalises to ``"vllm"``/``"gemini"``), and its distrust
#: rides on the dedicated header-unverified event (#1500), not on this set.
LEGACY_MODEL_READING_ENGINES: frozenset[str] = frozenset({"lighton", "ocria", "paddleocr"})


def model_reading_engines() -> frozenset[str]:
    from socr.core.config import EngineType

    return frozenset(e.value for e in EngineType if e is not EngineType.AUTO) | (
        LEGACY_MODEL_READING_ENGINES
    )


NO_OWN_TEXT_REASON = "this page has no text layer of its own to check the reading's numbers against"
NO_NUMBER_REASON = "the reading ships no number to check against the page's text layer"
#: #1378: the page prints no number a check could doubt. The digit characters of the reading are
#: exactly those of the page's own layer (both may be none), the layer is a clean one, and the
#: page carries no raster, no drawing and no glyph-sized ink outside the layer's visible
#: characters (``text_coverage.CoveragePage.ink_fully_accounted``), so no numeral can sit on the
#: page unread by the layer. NOT a PASS: agreement over nothing stays vacuous (``compared == 0``);
#: the check simply does not apply.
NO_NUMBER_ON_PAGE_REASON = (
    "the reading and this page's own text layer print the same digits (none besides any "
    "reference label), and the page holds no raster, no drawing and no glyph-sized ink outside "
    "that layer: there is no number to check"
)
#: The same, on a page whose own layer DOES print numbers: the reading may have dropped
#: them. Counted, not named -- they include page numbers and running heads, and checking
#: drops is issue #1218 (owner/orchestrator ruling, 2026-10-20).
NO_NUMBER_LAYER_HAS_SOME_REASON = (
    "the reading ships no number, while the page's text layer prints {count} "
    "(table-row numbers it omits are named by the text_layer_drops check; other numbers a "
    "reading drops are not checked: #1218)"
)
DAMAGED_LAYER_PREFIX = "this page's text layer is damaged, and it does not confirm: "
#: #1270 class 3: the layer the detector refused for its SHAPE alone (a contents page's dot
#: leaders, spaced digits, few characters) after every damage check it skipped had run and
#: passed. Its wording is the TRUE one: not damaged, not shown to be the whole page.
SHAPE_REFUSED_LAYER_PREFIX = (
    "this page's text layer was refused as a scan for its shape (not found damaged), and the "
    "reading disagrees with it, which may be the layer's fault: "
)
#: Agreement with that layer. Reworded, never removed: no independent page-scope evidence exists
#: for such a page, and agreement on the numbers the reading kept says nothing about the ones it
#: dropped.
SHAPE_REFUSED_LAYER_AGREES_REASON = (
    "the reading's numbers agree with this page's text layer, which was refused as a scan for its "
    "shape (not found damaged); no check covers what the reading omits"
)
#: The reading agrees with a layer socr's page analysis refused or found damaged. Not a
#: CHECK: the owner's ruling asks for the page's OWN born-digital text, and a refused layer
#: may be an earlier OCR run's the analysis could not name (Argon, PR #1219 review: #961's
#: invisible-OCR test runs after the analysis's early returns, so such a layer reached the
#: comparator as the page's own). Overrules the round-1 asymmetry (agreement counted).
DAMAGED_LAYER_AGREES_REASON = (
    "the reading's numbers agree with this page's text layer, but socr's page analysis "
    "refused that layer or found its digits damaged, so the agreement confirms nothing"
)

#: The detector's findings that a layer's DIGITS are unreliable on this page: a minus or a
#: control byte standing in for a sign or a decimal point, an unmapped symbol font. A
#: disagreement with such a layer may be the layer's fault (Argon, plan review: an eaten
#: ``1`` would make "text layer says 2.8, reading says 12.8" blame a faithful reading), so
#: it is reported as UNKNOWN, and so is an agreement with it (round 2: see
#: ``DAMAGED_LAYER_AGREES_REASON``).
_DAMAGED_LAYER_FLAGS = (
    "control_byte_digit_hits",
    "control_byte_scan_failed",
    "minus_as_digit_hits",
    "minus_as_digit_scan_failed",
    "has_unrecovered_symbol_glyphs",
)
#: #136's COSMETIC class (lost spaces, fused words): the detector routes digit damage to
#: OCR before it sets this, so the layer's numbers are its own and an agreement with them
#: is a CHECK. A fused pair (``2.32.5``) can still hide a number from the comparator, so a
#: DISPUTE on such a layer is UNKNOWN, as on a damaged one.
_COSMETIC_LAYER_FLAGS = ("has_encoding_hygiene_suspect",)


def _layer_is_damaged(p: Any) -> bool:
    # A page the detector refused as born-digital may carry its own characters (an eaten
    # digit, a garbage ratio) or an earlier OCR run's; it is compared so a dispute is
    # NAMED, and the refusal is the damage finding either way.
    return (
        not _flag(p, "is_born_digital")
        or any(_flag(p, f) for f in _DAMAGED_LAYER_FLAGS)
        or has_unresolved_native_numeric_defect(p)
    )


def _layer_is_shape_refused(p: Any) -> bool:
    """#1270 class 3: refused as a scan for a shape reason ONLY, shown clean, and carrying none
    of the digit-damage findings. ``layer_refused_for_shape_alone`` is set by the detector only
    after every check its early return skipped has run and passed. ``_DAMAGED_LAYER_FLAGS`` are
    read again here so a flag set later still wins. WORDING only: it never removes a mark."""
    return (
        not _flag(p, "is_born_digital")
        and _flag(p, "layer_refused_for_shape_alone")
        and not any(_flag(p, f) for f in _DAMAGED_LAYER_FLAGS)
        and not has_unresolved_native_numeric_defect(p)
    )


#: How socr's OWN quoted notes open, exactly: every quote opener socr emits (marks.py,
#: manifest.py and the chart and figure lanes). Their other lines continue the same quote
#: block. Any other quote is the model's transcription and is checked: the earlier prefixes
#: ``> **`` and ``> [`` also dropped a model's ``> **Note:** The rate was 9.31`` and a whole
#: ``> **Table 3 …**`` quoted table shipping a wrong ``-8`` (socr bot, PR #1219 decision).
_SOCR_QUOTE_OPENINGS = (
    "> [page ",
    "> [table unverified: ",
    "> [table disputed: ",
    "> **Chart region",
    "> **Chart grids on page",
    "> **Unresolved chart placement on page",
    "> *Figure description",
)
_PAGE_HEADER_RE = re.compile(r"#{1,6}\s*Page\s+\d+\s*", re.IGNORECASE)


def reading_numbers_text(text: str, page_num: int) -> str:
    """The part of a shipped page that is the model's reading: socr's own lines removed.

    Dropped: any recognised mark line (wherever it sits); every quote block that socr
    opened (``_SOCR_QUOTE_OPENINGS``) -- its page and region numbers are socr's, not the
    reading's; and a ``## Page N`` header, which assembly strips and which is not one of
    the page's numbers. A quote the MODEL transcribed is kept and checked: dropping every
    quote let a wrong number inside one ship on a page counted CHECKED (Argon, diff
    review).
    """
    kept = []
    in_socr_quote = False
    for line in (text or "").splitlines():
        stripped = line.strip()
        if not stripped.startswith(">"):
            in_socr_quote = False
        elif not in_socr_quote and stripped.startswith(_SOCR_QUOTE_OPENINGS):
            in_socr_quote = True
        if (
            not stripped
            or in_socr_quote
            or line_is_mark(stripped, page_num)
            or _PAGE_HEADER_RE.fullmatch(stripped)
        ):
            continue
        kept.append(line.lstrip("> ") if stripped.startswith(">") else line)
    return "\n".join(kept)


def text_layer_numbers_clause(output: PageOutput, p: Any) -> VerdictClause | None:
    """#1185: a model reading is CHECKED only if its numbers occur in the page's own text.

    Measured on the Fed calibration run: 2018 Tealbook p125 shipped ``-8`` for a printed
    ``-.8`` with ``judge_reason=faithful`` and nothing comparing the table's numbers with
    the layer. The comparison is ``tables.reading_agreement.compare_numbers`` (a page
    multiset; what it cannot see is stated there).

    * Not a model reading, no text, or a page-failed marker (no reading ships): no clause.
    * The page's layer is an earlier OCR run (#1156): no clause here -- #1156's own clause
      already marks the page, and #1217 is that layer's agreement path.
    * No text layer of its own: UNKNOWN. The seam for #1208: an independent reader's
      agreement would be the evidence that clears this; nothing produces one yet.
    * The reading ships no number: UNKNOWN. Agreement over nothing is vacuous (the owner's
      ruling: CHECKED requires ``compared > 0``). Except (#1378) a page whose layer holds no
      further number and whose ink the layer fully covers: no clause (``_page_prints_no_number``).
    * Numbers the layer has and the reading lacks are NOT checked here (issue #1218).
    * A shipped number the layer does not hold: FAIL, and every one is NAMED -- UNKNOWN
      when the detector refused the layer or found its digits damaged (still named).
    * Every number agrees, on a layer the detector refused or found damaged: UNKNOWN. Only
      agreement with a born-digital, undamaged layer is a CHECK.
    """
    return text_layer_numbers_outcome(output, p).clause


#: #1183 pass trace reasons of the two model-reading checks (numbers and drops).
NOT_A_MODEL_READING_REASON = "this page ships native text, not a model's reading of the page"
NO_TEXT_REASON = "this page ships no text"
FAILED_MARKER_REASON = "this page ships socr's failure marker, so no reading ships to compare"
PRIOR_OCR_LAYER_NOT_EVIDENCE_REASON = (
    "this page's text layer is an earlier OCR run, which is not evidence (#1156)"
)
NUMBERS_PASS_REASON = "every number the reading ships occurs in the page's own text layer"


def _not_a_reading(
    check: Check, output: PageOutput, providers_available: bool, scope: str = SCOPE_PAGE
) -> CheckOutcome:
    """The outcome of a model-reading check on a page that ships no model reading. With a
    provider the page simply is not one (NOT_APPLICABLE); with none, no reading could have
    existed, so the check COULD have applied and had nothing to run on (NOT_RUN)."""
    if not providers_available:
        return _not_run(
            check, f"{NO_PROVIDER_LADDER_REASON}: no model reading exists to compare", scope
        )
    return _not_applicable(check, NOT_A_MODEL_READING_REASON, scope)


def _digit_characters(text: str) -> str:
    """Every digit character of *text*, in order, whatever the number tokeniser makes of them."""
    return "".join(ch for ch in text if ch.isdigit())


def _page_prints_no_number(output: PageOutput, reference: str, record: Any, p: Any) -> bool:
    """#1378: whether a reading that ships no number faces a page that prints none either.

    Fail-closed on each: (1) the DIGIT CHARACTERS of the reading equal those of the layer, in
    order (both may be empty; ``I-58`` on both sides qualifies). This does not use the number
    tokeniser, so a glued ``USD25``, ``Q4`` or ``FY2023`` (which it reads as no number), a layer
    number fused to a dot leader, or a dash it does not split can not slip through; (2) the layer
    holds no number the reading lacks; (3) the layer is clean (born-digital, or refused for its
    shape alone after every damage scan passed) and carries no cosmetic-encoding flag, since a
    fused pair can hide a digit; (4) the strict ink fact: no raster, no drawing, and no
    glyph-sized ink outside the layer (``_ink_is_accounted_for``)."""
    if record.reference_only:
        return False
    reading = reading_numbers_text(output.text, output.page_num)
    # The words check ignores letter runs under ``MIN_WORD_LETTERS`` and every non-decimal numeral
    # (``II`` -> ``III``, ``Annex C`` -> ``G``, ``XII`` -> ``XIII``, ``1/2``), and the digit rule
    # sees none of them: the SHORT tokens must match too, in order.
    if not _same_digits_and_short_tokens(reading, reference):
        return False
    if _layer_is_damaged(p) and not _layer_is_shape_refused(p):
        return False
    if any(_flag(p, f) for f in _COSMETIC_LAYER_FLAGS):
        return False
    return _ink_is_accounted_for(p)


def _ink_is_accounted_for(p: Any) -> bool:
    """The run's own strict fact (``PageState.text_ink_fully_accounted``); absent is not shown."""
    return getattr(p, "text_ink_fully_accounted", False) is True


def text_layer_numbers_outcome(
    output: PageOutput, p: Any, providers_available: bool = True
) -> CheckOutcome:
    """:func:`text_layer_numbers_clause` with its outcome (#1183).

    PASS only when the comparison ran with ``compared > 0`` on an undamaged layer and every
    shipped number is in it. Every other no-clause exit names why it did not run."""
    from socr.tables.reading_agreement import (
        PROVENANCE_OWN_CHARACTERS,
        compare_numbers,
        describe_disputes,
    )

    check = Check.TEXT_LAYER_NUMBERS
    if not _is_model_reading(output):
        return _not_a_reading(check, output, providers_available)
    if not (output.text or "").strip():
        return _not_applicable(check, NO_TEXT_REASON)
    # A page that ships socr's ``[page N failed: ...]`` marker ships none of the reading,
    # so there is nothing to compare; its marker already marks it. Without this the
    # sidecar carried an UNKNOWN clause that no line on the page states, because
    # ``_apply_verdict_marks`` never writes above a whole-page failure marker -- one
    # surface saying what another does not (found by the p6 stage C oracle, page 9).
    if is_page_failed_marker(output.text):
        return _not_run(check, FAILED_MARKER_REASON)
    if _flag(p, "prior_ocr_layer_suspect"):
        return _not_run(check, PRIOR_OCR_LAYER_NOT_EVIDENCE_REASON)
    reference = getattr(p, "own_layer_text", "")
    if not isinstance(reference, str) or not reference.strip():
        return _found(VerdictClause(check, CheckResult.UNKNOWN, SCOPE_PAGE, NO_OWN_TEXT_REASON))
    record = compare_numbers(
        reference,
        reading_numbers_text(output.text, output.page_num),
        provenance=PROVENANCE_OWN_CHARACTERS,
    )
    if record.compared == 0 and _page_prints_no_number(output, reference, record, p):
        return _not_applicable(check, NO_NUMBER_ON_PAGE_REASON)
    if record.compared == 0:
        layer_count = record.reference_only
        reason = (
            NO_NUMBER_LAYER_HAS_SOME_REASON.format(count=layer_count)
            if layer_count
            else NO_NUMBER_REASON
        )
        return _found(VerdictClause(check, CheckResult.UNKNOWN, SCOPE_PAGE, reason))
    if _layer_is_damaged(p):
        if _layer_is_shape_refused(p):
            # #1270 class 3: the TRUE wording for a layer refused for its shape alone. Reworded,
            # never removed (see SHAPE_REFUSED_LAYER_AGREES_REASON).
            reason = (
                SHAPE_REFUSED_LAYER_PREFIX + describe_disputes(record)
                if record.disputed
                else SHAPE_REFUSED_LAYER_AGREES_REASON
            )
        else:
            reason = (
                DAMAGED_LAYER_PREFIX + describe_disputes(record)
                if record.disputed
                else DAMAGED_LAYER_AGREES_REASON
            )
        return _found(VerdictClause(check, CheckResult.UNKNOWN, SCOPE_PAGE, reason))
    if record.disputed and any(_flag(p, f) for f in _COSMETIC_LAYER_FLAGS):
        return _found(
            VerdictClause(
                check,
                CheckResult.UNKNOWN,
                SCOPE_PAGE,
                DAMAGED_LAYER_PREFIX + describe_disputes(record),
            )
        )
    if record.disputed:
        return _found(VerdictClause(check, CheckResult.FAIL, SCOPE_PAGE, describe_disputes(record)))
    return _passed(check, reason=NUMBERS_PASS_REASON)


#: #1218: the reason of a ``text_layer_drops`` FAIL. COUNT ONLY, never the numbers: a mark
#: that printed layer numbers would ship values socr withheld (a table refused for a dropped
#: minus) and loose table text (owner ruling: table regions never ship loose text). The
#: numbers are in the document audit event's ``data`` (``NUMBERS_DROPPED_KIND``). "At least":
#: the comparison is a multiset over a generous reading, so it can hide a drop and never
#: invent one.
TEXT_LAYER_DROPS_REASON = (
    "at least {count} number(s) printed in table rows on this page's own text layer are "
    "missing from this reading (listed in the audit log, #1218)"
)


def drops_count_from_reason(reason: str) -> int | None:
    """The count a ``text_layer_drops`` clause's reason states, or ``None`` if it states none.

    The inverse of :data:`TEXT_LAYER_DROPS_REASON`, built from it so the two cannot drift.
    ``socr-refinalize-own-text`` holds a persisted event to this count before it will repair
    or replace the event's numbers."""
    head, tail = TEXT_LAYER_DROPS_REASON.split("{count}")
    m = re.fullmatch(re.escape(head) + r"(\d+)" + re.escape(tail), str(reason or "").strip())
    return int(m.group(1)) if m else None


def _table_withheld_by_socr(output: PageOutput, p: Any) -> bool:
    """Whether socr itself withheld a table on this page (#1218 merge gate, Fable P2).

    The withheld numbers are missing BY DESIGN, so "the model reading omits them" would be a
    false attribution (and the audit event would list the withheld values). Three witnesses,
    any one enough: the page's failure mode, the table ladder's disposition, and the marker
    socr wrote into the body (``table_counts.carries_withheld_marker``)."""
    from socr.core.result import FailureMode
    from socr.core.table_counts import carries_withheld_marker

    withheld_modes = {FailureMode.TABLE_WITHHELD, FailureMode.TABLE_WITHHELD_UNCONFIRMED}
    return (
        output.failure_mode in withheld_modes
        or getattr(p, "table_ladder_disposition", None) is FailureMode.TABLE_WITHHELD
        or carries_withheld_marker(output.text)
    )


def page_dropped_numbers(output: PageOutput, p: Any) -> tuple[str, ...]:
    """#1218: the written forms, in reference order, of the table-row numbers the page's own
    layer prints and a model reading omits. ``()`` when the check does not apply.

    Same preconditions as :func:`text_layer_numbers_clause` (a model reading with text, not a
    page-failed marker, not an earlier OCR layer), and ``()`` -- never UNKNOWN -- when:

    * there is no own layer, or the layer is damaged (``_layer_is_damaged``): a damaged layer
      has fewer or wrong numbers, the wrong direction for counting omissions;
    * socr itself withheld a table on the page (``_table_withheld_by_socr``): the missing
      numbers are withheld, not dropped by the model;
    * the page's drop reference is EMPTY. Empty means NOT CHECKED (the assessment could not
      classify the layer, or no table row qualified), never "zero dropped".

    The cosmetic-layer flag does NOT suppress it (orchestrator decision, 2026-11-06): a fused
    pair can hide a layer number from the reference, which makes the count lower, not higher.
    Uses ``tables.reading_agreement.dropped_numbers`` over ``reading_numbers_text``. The
    reading's side is NOT reduced by the page's running heads and folios (see
    ``dropped_numbers``): the count is a lower bound, and a transcribed head MAY absorb a
    dropped body number of the same value.
    """
    return _dropped_numbers_outcome(output, p)[0]


DROPS_LAYER_NOT_USABLE_REASON = (
    "this page's own text layer is missing, damaged or an earlier OCR run, so it cannot "
    "count what a reading omitted"
)
DROPS_TABLE_WITHHELD_REASON = (
    "socr withheld a table on this page, so the numbers missing from it are missing by design"
)
DROPS_NO_REFERENCE_REASON = (
    "the page's drop reference is empty (not computed, or no table row qualified): not checked"
)
DROPS_PASS_REASON = "no number printed in this page's table rows is missing from the reading"


def _dropped_numbers_outcome(
    output: PageOutput, p: Any, providers_available: bool = True
) -> tuple[tuple[str, ...], CheckOutcome]:
    """The dropped numbers (``()`` when the check does not apply) and the check's outcome.
    The ONE body of :func:`page_dropped_numbers` and :func:`text_layer_drops_outcome`, so the
    list the clause counts and the outcome the trace records cannot come from two copies."""
    from socr.tables.reading_agreement import dropped_numbers

    check = Check.TEXT_LAYER_DROPS
    if not _is_model_reading(output):
        return (), _not_a_reading(check, output, providers_available, SCOPE_TABLE_ROWS)
    if not (output.text or "").strip():
        return (), _not_applicable(check, NO_TEXT_REASON, SCOPE_TABLE_ROWS)
    if is_page_failed_marker(output.text):
        return (), _not_run(check, FAILED_MARKER_REASON, SCOPE_TABLE_ROWS)
    if _flag(p, "prior_ocr_layer_suspect") or _layer_is_damaged(p):
        return (), _not_run(check, DROPS_LAYER_NOT_USABLE_REASON, SCOPE_TABLE_ROWS)
    if _table_withheld_by_socr(output, p):
        return (), _not_run(check, DROPS_TABLE_WITHHELD_REASON, SCOPE_TABLE_ROWS)
    own = getattr(p, "own_layer_text", "")
    reference = getattr(p, "own_layer_drop_reference", "")
    if not isinstance(own, str) or not own.strip():
        return (), _not_run(check, DROPS_LAYER_NOT_USABLE_REASON, SCOPE_TABLE_ROWS)
    if not isinstance(reference, str) or not reference.strip():
        return (), _not_run(check, DROPS_NO_REFERENCE_REASON, SCOPE_TABLE_ROWS)
    record = dropped_numbers(
        reference,
        reading_numbers_text(output.text, output.page_num),
    )
    dropped = tuple(record.dropped)
    if dropped:
        return dropped, _found(
            VerdictClause(
                check,
                CheckResult.FAIL,
                SCOPE_PAGE,
                TEXT_LAYER_DROPS_REASON.format(count=len(dropped)),
            )
        )
    return (), _passed(check, SCOPE_TABLE_ROWS, DROPS_PASS_REASON)


def text_layer_drops_outcome(
    output: PageOutput, p: Any, providers_available: bool = True
) -> CheckOutcome:
    """:func:`text_layer_drops_clause` with its outcome (#1183)."""
    return _dropped_numbers_outcome(output, p, providers_available)[1]


def text_layer_drops_clause(output: PageOutput, p: Any) -> VerdictClause | None:
    """#1218: FAIL (count only) when :func:`page_dropped_numbers` finds any; else nothing."""
    dropped = page_dropped_numbers(output, p)
    if not dropped:
        return None
    return VerdictClause(
        Check.TEXT_LAYER_DROPS,
        CheckResult.FAIL,
        SCOPE_PAGE,
        TEXT_LAYER_DROPS_REASON.format(count=len(dropped)),
    )


#: #1294: the reason of a ``text_layer_words`` clause. The words are named: they are the
#: page's own printed words, never a value socr withheld (a page where socr withheld a
#: table gets no clause), and a reader can judge in seconds whether they matter.
TEXT_LAYER_WORDS_REASON = (
    "{count} word(s) this page's own text layer prints are missing from it: {words}"
)
#: The same on a layer socr's page analysis refused or found glyph-damaged: the missing
#: words may be the layer's own damage, so the result is UNKNOWN, still named.
TEXT_LAYER_WORDS_DAMAGED_REASON = (
    "this page's text layer is damaged, and it prints {count} word(s) missing from the "
    "page: {words}"
)
_IMAGE_LINK_RE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.S)


def _word_layer_is_damaged(p: Any) -> bool:
    """A layer whose WORDS may not be the page's: refused by the page analysis, or set in a
    symbol font it could not map. The digit-damage flags of ``_layer_is_damaged`` say
    nothing about words, so they are not used here."""
    return not _flag(p, "is_born_digital") or _flag(p, "has_unrecovered_symbol_glyphs")


def _clean_short_layer_is_evidence(p: Any, reading: str) -> bool:
    """#1378: whether a layer the page analysis refused for its SHAPE alone (a divider or a short
    heading) still counts as the page's words, for a PASS.

    Three facts: the refusal was for shape alone after every damage scan passed
    (``_layer_is_shape_refused``, which already excludes unmapped symbol glyphs); the strict ink
    fact holds (``_ink_is_accounted_for``: no raster, no drawing, no ink outside the layer -- the
    #1050 ``passed`` verdict is NOT enough, it lets a lone number or a grid of figures through);
    and the agreement runs BOTH ways (``_reading_adds_nothing``): the words check only counts layer
    words missing from the reading, so a divider whose reading adds a sentence would pass it.
    Only the PASS uses this: a MISSING word is still UNKNOWN on such a layer, as before. The
    one-directional check on ordinary born-digital pages is unchanged (follow-up)."""
    return (
        _layer_is_shape_refused(p)
        and _ink_is_accounted_for(p)
        and _reading_adds_nothing(p, reading)
    )


def _reading_adds_nothing(p: Any, reading: str) -> bool:
    """The reading carries no word, and no short token, the layer lacks, as multisets over the
    layer's whole text (markup is not a token)."""
    from socr.tables.layer_words import short_tokens_in_order, word_tokens

    layer = "\n".join(
        str(getattr(p, name, "") or "") for name in ("own_layer_text", "own_layer_figure_words")
    )
    return not (word_tokens(reading) - word_tokens(layer)) and not (
        Counter(short_tokens_in_order(reading)) - Counter(short_tokens_in_order(layer))
    )


def _stripped_footnote_words(output: PageOutput, p: Any) -> str:
    """#1306: the words of the hidden footnote wrappers the damaged-layer guard stripped from
    this page, which its own layer (the words reference) holds twice (hidden and printed) and
    the page now ships once. Only for a page that ships the layer's own text: a model reading
    never carried the wrapper, and a field left by an earlier finalisation must not excuse it."""

    words = getattr(p, "hidden_footnote_words", "")
    if not isinstance(words, str) or not words:
        return ""
    return words if engine_ships_native_text(output.engine) else ""


def page_missing_words(output: PageOutput, p: Any) -> tuple[str, ...] | None:
    """#1294: the words the page's own layer prints and the shipped page lacks, in layer
    order; ``()`` when none; ``None`` when the check does not apply.

    Applies to every engine (a native page loses words to socr's own table, equation and
    column handling, a model reading to the model). Does not apply, and records nothing,
    when: the page ships no text or socr's page-failed marker; its layer is an earlier OCR
    run (#1156 marks it); socr withheld a table on it (those words are missing by design);
    or the reference is EMPTY (not computed, or no word), which means NOT CHECKED.
    """
    return _missing_words_outcome(output, p)[0]


WORDS_NO_REFERENCE_REASON = (
    "this page's own text layer gave no word reference (not computed on this run, or the "
    "layer holds no word): not checked"
)
WORDS_NO_LAYER_REASON = "this page has no text layer of its own to take words from"
WORDS_TABLE_WITHHELD_REASON = (
    "socr withheld a table on this page, so the words missing from it are missing by design"
)
WORDS_PASS_REASON = "every word this page's own text layer prints is on the page"
#: #1251: the PASS entry names how much it compared, so a pass on four words reads as one.
WORDS_PASS_COUNTED_REASON = (
    WORDS_PASS_REASON + " (compared {compared} word(s); the page ships {shipped})"
)
WORDS_NONE_OWED_REASON = (
    "the page's own text layer owes no word to compare (a figure ships in place of its "
    "words, or no word remains after the exclusions): nothing was checked"
)
WORDS_LAYER_NOT_EVIDENCE_REASON = (
    "this page's text layer was refused by the page analysis or is glyph-damaged, so its "
    "words agreeing with the page is not evidence: the check did not pass"
)


def _words_owed(output: PageOutput, p: Any) -> int:
    """How many words the page's own layer owes the shipped page: the ``compared`` count of the
    sidecar's ``text_layer_words`` record, from the one body (a figure that ships takes its words
    off the debt, as :func:`missing_words` does)."""
    from socr.tables.layer_words import word_tokens

    figure = getattr(p, "own_layer_figure_words", "") or ""
    owed = word_tokens(getattr(p, "own_layer_word_reference", "") or "")
    if not _IMAGE_LINK_RE.search(output.text or ""):
        owed += word_tokens(figure)
        # #1510: the short figure-box labels are owed too, never a compared word.
        owed += Counter((getattr(p, "own_layer_figure_short_tokens", "") or "").casefold().split())
    # The hidden footnote wrapper the page ships once instead of twice is not owed, exactly as
    # :func:`missing_words` subtracts it: a page whose only words are those has nothing compared.
    owed -= word_tokens(_stripped_footnote_words(output, p))
    return sum(owed.values())


def _words_clause(missing: tuple[str, ...], p: Any) -> VerdictClause:
    """The ``text_layer_words`` clause for a non-empty *missing* (UNKNOWN on a damaged layer)."""
    if _word_layer_is_damaged(p):
        result, template = CheckResult.UNKNOWN, TEXT_LAYER_WORDS_DAMAGED_REASON
    else:
        result, template = CheckResult.FAIL, TEXT_LAYER_WORDS_REASON
    reason = template.format(count=len(missing), words=_name_words(missing))
    return VerdictClause(Check.TEXT_LAYER_WORDS, result, SCOPE_PAGE, reason)


def _missing_words_outcome(
    output: PageOutput, p: Any
) -> tuple[tuple[str, ...] | None, CheckOutcome]:
    """The missing words (``None`` when the check does not apply) and the check's outcome: the
    ONE body of :func:`page_missing_words` and :func:`text_layer_words_outcome`."""
    from socr.tables.layer_words import WordReference, missing_words

    check = Check.TEXT_LAYER_WORDS
    text = output.text or ""
    if not text.strip():
        return None, _not_applicable(check, NO_TEXT_REASON)
    if is_page_failed_marker(text):
        return None, _not_run(check, FAILED_MARKER_REASON)
    if _flag(p, "prior_ocr_layer_suspect"):
        return None, _not_run(check, PRIOR_OCR_LAYER_NOT_EVIDENCE_REASON)
    if _table_withheld_by_socr(output, p):
        return None, _not_run(check, WORDS_TABLE_WITHHELD_REASON)
    reference = getattr(p, "own_layer_word_reference", "")
    figure = getattr(p, "own_layer_figure_words", "")
    figure_short = getattr(p, "own_layer_figure_short_tokens", "")
    reference = reference if isinstance(reference, str) else ""
    figure = figure if isinstance(figure, str) else ""
    figure_short = figure_short if isinstance(figure_short, str) else ""
    split_fragments = getattr(p, "own_layer_split_fragments", "")
    split_fragments = split_fragments if isinstance(split_fragments, str) else ""
    # Either field counts: a page whose only words sit in a chart is still checked --
    # including a chart whose only labels are short (``CPI`` alone, #1510).
    if not reference.strip() and not figure.strip() and not figure_short.strip():
        own = getattr(p, "own_layer_text", "")
        has_layer = _flag(p, "is_born_digital") or (isinstance(own, str) and bool(own.strip()))
        if not has_layer:
            return None, _not_applicable(check, WORDS_NO_LAYER_REASON)
        return None, _not_run(check, WORDS_NO_REFERENCE_REASON)
    shipped = _HTML_COMMENT_RE.sub(" ", _IMAGE_LINK_RE.sub(" ", text))
    missing = tuple(
        missing_words(
            WordReference(reference, figure, figure_short, split_fragments),
            reading_numbers_text(shipped, output.page_num),
            figure_shipped=bool(_IMAGE_LINK_RE.search(text)),
            excused=_stripped_footnote_words(output, p),
        )
    )
    if missing:
        return missing, _found(_words_clause(missing, p))
    # PASS only for a check that RAN with something to compare, on a layer whose words are
    # evidence. A damaged layer is asked first: agreement with it proves nothing (the numbers
    # check does the same), and it is not a clause (the verdict is unchanged), so it is NOT_RUN.
    if _word_layer_is_damaged(p) and not _clean_short_layer_is_evidence(
        p, reading_numbers_text(shipped, output.page_num)
    ):
        return missing, _not_run(check, WORDS_LAYER_NOT_EVIDENCE_REASON)
    owed = _words_owed(output, p)
    if owed == 0:
        return missing, _not_applicable(check, WORDS_NONE_OWED_REASON)
    from socr.tables.layer_words import word_tokens

    shipped_words = sum(word_tokens(shipped).values())
    return missing, _passed(
        check,
        reason=WORDS_PASS_COUNTED_REASON.format(compared=owed, shipped=shipped_words),
    )


def text_layer_words_outcome(output: PageOutput, p: Any) -> CheckOutcome:
    """:func:`text_layer_words_clause` with its outcome (#1183)."""
    return _missing_words_outcome(output, p)[1]


def _name_words(words: tuple[str, ...]) -> str:
    return ", ".join(dict.fromkeys(words))


#: #1306: the reason of a ``control_bytes`` clause. A control byte stands for a glyph the layer
#: could not map; in this corpus it is often a minus, so the numbers beside it may be wrong, and
#: the page ships U+FFFD where it stood rather than a clean-looking number.
CONTROL_BYTES_REASON = (
    "{count} control character(s) in this page's own text layer ({codes}) could not be read "
    "and ship as U+FFFD; each stood for a glyph (often a minus), so numbers beside them "
    "may be wrong"
)

CONTROL_BYTES_RAW_REASON = (
    "{count} raw control character(s) ({codes}) ship in this page's text; each can stand for a "
    "glyph (often a minus), so numbers beside them may be wrong"
)


def _recorded_control_bytes_clause(output: PageOutput, p: Any) -> VerdictClause | None:
    """The clause for control bytes the guard replaced (its record and U+FFFD in the bytes)."""
    from socr.core.damaged_layer import REPLACEMENT_CHAR

    found = getattr(p, "control_bytes_replaced", None)
    if isinstance(found, dict) and found and REPLACEMENT_CHAR in (output.text or ""):
        codes = ", ".join(f"{code} x{n}" for code, n in sorted(found.items()))
        reason = CONTROL_BYTES_REASON.format(count=sum(found.values()), codes=codes)
        return VerdictClause(Check.CONTROL_BYTES, CheckResult.FAIL, SCOPE_PAGE, reason)
    return None


def control_bytes_clause(output: PageOutput, p: Any) -> VerdictClause | None:
    """#1306: FAIL when the damaged-layer guard replaced control bytes in this page's text.

    Both halves are required: the guard's record on the page state, and U+FFFD in the bytes
    that ship. The record alone could be left by an earlier finalisation of a text a later
    one replaced; the character alone could be any reading's. Status-independent, so a page
    already WARNING for another reason gains the true second reason (see ``derive_clauses``).

    A raw control byte the guard never replaced is a finding of the TRACE only
    (:func:`control_bytes_outcome`): it does not move the status, which is the guard's to set.
    """
    return _recorded_control_bytes_clause(output, p)


CONTROL_BYTES_PASS_REASON = (
    "the damaged-layer guard scanned this page's text and found no control byte"
)


def control_bytes_outcome(output: PageOutput, p: Any) -> CheckOutcome:
    """:func:`control_bytes_clause` with its outcome (#1183). ``_apply_damaged_layer_guard``
    scans every shipped text that is not a failure marker, whatever its engine, so on such a
    page a clean scan is a recorded negative (PASS).

    The shipped bytes are the evidence, not the guard's bookkeeping: a tool that rewrote the page
    offline (a spliced layer cell, a masked body) never ran the guard, so a raw control byte in
    the text is a FAIL entry whatever the page state says, and PASS needs a clean scan of the
    text itself. That entry carries no clause: it records the finding without changing a status
    the guard did not set."""
    from socr.core.damaged_layer import CONTROL_BYTE_RE

    text = output.text or ""
    recorded = _recorded_control_bytes_clause(output, p)
    if recorded is not None:
        return _found(recorded)
    raw = Counter(f"U+{ord(m.group()):04X}" for m in CONTROL_BYTE_RE.finditer(text))
    if raw:
        codes = ", ".join(f"{code} x{n}" for code, n in sorted(raw.items()))
        reason = CONTROL_BYTES_RAW_REASON.format(count=sum(raw.values()), codes=codes)
        return CheckOutcome(
            TraceEntry(Check.CONTROL_BYTES.value, TraceResult.FAIL, SCOPE_PAGE, reason)
        )
    if not text.strip():
        return _not_applicable(Check.CONTROL_BYTES, NO_TEXT_REASON)
    if is_page_failed_marker(text):
        return _not_run(Check.CONTROL_BYTES, FAILED_MARKER_REASON)
    return _passed(Check.CONTROL_BYTES, reason=CONTROL_BYTES_PASS_REASON)


def output_ships_native_numeric_layer(output: PageOutput, p: Any) -> bool:
    """Whether the actual output contains native text affected by a numeric defect.

    Floor and splice provenance matters: an OCR engine label can survive replacement of
    its body with the page's native prose. A bare failure marker carries no such prose.
    """
    from socr.core.marks import is_canonical_mark

    text = output.text or ""
    lines = text.splitlines()
    while lines and (not lines[0].strip() or is_canonical_mark(lines[0].strip(), output.page_num)):
        lines.pop(0)
    body = "\n".join(lines).strip()
    if not body or is_page_failed_marker(body):
        return False
    return bool(
        engine_ships_native_text(output.engine)
        or (
            getattr(output, "scanned_prose_recovered", False)
            and _is_prose_recovery_body(text, output.page_num)
        )
        or _flag(p, "native_text_spliced")
    )


#: The checks whose outcome is a function of the shipped text and the page's own layer, which an
#: offline tool that holds the page state (the layer inputs) can run again on the text it wrote.
TEXT_DEPENDENT_CHECKS: frozenset[str] = frozenset(
    {
        Check.TEXT_LAYER_NUMBERS.value,
        Check.TEXT_LAYER_DROPS.value,
        Check.TEXT_LAYER_WORDS.value,
        Check.CONTROL_BYTES.value,
        Check.PRIOR_OCR_LAYER.value,
    }
)
